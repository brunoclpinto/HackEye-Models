"""Build the bird's-eye refiner dataset (v26.4.5 S1, plan docs/plans/v26.4.5.md).

    learned/birdseye/dataset.sh [--rec Chest-center-0004 ...] [--force]        (CPU, a one-off docker run; /media is read-only)
    python learned/birdseye/build_dataset.py --out DIR --runs-dir DIR --library DIR --runs-tsv FILE

One shard per library recording, ``<out>/<rec>.npz``, from the recording's Lab run (the c1 collision run's world map) and its
library reference. Keyframes are the reference's (2 fps) inside the run's range that have a world-map frame within 0.5 s.
  x     (N, 18, H, W) uint8  ``engine.birdseye.quantize(stack_frames(...))``: frame i, the frame nearest t - 1 s and t - 2 s
        (warped into frame i), 6 channels each (kind one-hot, conf, surface layer present, object layer present), value / 255.
        The two coordinate channels are not stored: ``engine.birdseye.add_coords`` recomputes them (20 channels in all).
  y     (N, H, W) uint8     hindsight labels in the ego frame of the REFERENCE pose: 255 unknown / 1 surface / 2 object
  t     (N,) float64        keyframe time; ``wmT`` the matched world-map frame time
  meta  JSON string         recording, runId, cid, mount, source size, cellM, origin, range, counts
``manifest.json`` lists the shards with the split by recording: test = the two Lab test clips, val = Chest-center-0003 and
Head-center-0005, the rest train; Head-center-0002 (suspect scale) is left out of train, Chest-center-0004 (scale doubt) is
flagged. Shards that exist are kept unless ``--force``; the manifest is rewritten from the shards on disk every time.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))

from engine import birdseye  # noqa: E402
from engine import reference as ref  # noqa: E402
from engine.core import config as core_config  # noqa: E402
from engine.worldmap import load_config as load_worldmap_config  # noqa: E402

MATCH_S = 0.5
TEST = ("Chest-center-0004", "Head-center-0001")
VAL = ("Chest-center-0003", "Head-center-0005")
EXCLUDED = {"Head-center-0002": "suspect scale: left out of training"}
FLAGS = {
    "Head-center-0002": "suspect scale",
    "Chest-center-0004": "scale doubt",
}
VERSION = "v26.4.5"


def split_of(rec: str) -> str:
    if rec in TEST:
        return "test"
    if rec in VAL:
        return "val"
    return "excluded" if rec in EXCLUDED else "train"


def nearest(times: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Index of the nearest element of the sorted ``times`` for every ``t``."""
    j = np.clip(np.searchsorted(times, t), 1, max(len(times) - 1, 1))
    j = np.minimum(j, len(times) - 1)
    prev = np.maximum(j - 1, 0)
    return np.where(np.abs(times[prev] - t) <= np.abs(times[j] - t), prev, j)


def build_shard(run_dir: Path, lib_rec: Path, rec: str, cid: str | None = None) -> dict[str, Any] | None:
    """The arrays of one recording's shard (``x``, ``y``, ``t``, ``wmT``, ``meta``) or None without a usable keyframe."""
    run = json.loads((run_dir / "run.json").read_text())
    cdirs = sorted(p.name for p in (run_dir / "collisions").iterdir() if (p / "worldmap.npz").exists())
    cid = cid or ("c1" if "c1" in cdirs else (cdirs[-1] if cdirs else None))
    if cid is None:
        raise RuntimeError(f"{run_dir.name}: no collision run with a world map")
    cdir = run_dir / "collisions" / cid
    try:
        cdoc = json.loads((cdir / "collision.json").read_text())
    except OSError:
        cdoc = {}
    wcfg = core_config.apply_overrides(load_worldmap_config(), cdoc.get("overrides") or {}, "worldmap")
    lut = birdseye.kind_lut(list(run["classNames"]), wcfg)
    with np.load(cdir / "worldmap.npz") as z:
        wm = {k: z[k] for k in ("classes", "conf", "surface", "object", "t", "pose", "cellM", "origin")}
    rdir = lib_rec / "reference"
    with np.load(rdir / "track.npz") as z:
        t_all, xy_all, head_all = (np.asarray(z[k], dtype=np.float64) for k in ("t", "xy", "headingDeg"))
    with np.load(rdir / "hindsight.npz") as z:
        hind = {k: z[k] for k in ("kind", "x0", "y0", "cellM")}
    req = run["request"]
    start, end = float(req["start"]), float(req["end"])
    wm_t = np.asarray(wm["t"], dtype=np.float64)
    sel = np.flatnonzero((t_all >= start - 1e-6) & (t_all <= end + 1e-6))
    if not len(sel) or not len(wm_t):
        return None
    near = nearest(wm_t, t_all[sel])
    keep = np.abs(wm_t[near] - t_all[sel]) <= MATCH_S
    sel, near = sel[keep], near[keep]
    if not len(sel):
        return None
    h, w = wm["classes"].shape[1:]
    fwd, right = ref.ego_grid(h, w, int(wm["origin"][0]), int(wm["origin"][1]), float(wm["cellM"]))
    x = np.empty((len(sel), birdseye.N_STORED, h, w), dtype=np.uint8)
    y = np.empty((len(sel), h, w), dtype=np.uint8)
    for r, (k, i) in enumerate(zip(sel, near, strict=True)):
        x[r] = birdseye.quantize(birdseye.stack_frames(wm, int(i), lut=lut))
        y[r] = birdseye.label_kinds(hind, xy_all[k], float(head_all[k]), fwd, right)
    meta = {
        "recording": rec,
        "runId": run["id"],
        "cid": cid,
        "mount": run.get("side"),
        "orientation": run.get("orientation"),
        "srcW": run.get("srcW"),
        "srcH": run.get("srcH"),
        "cellM": float(wm["cellM"]),
        "origin": [int(v) for v in wm["origin"]],
        "historyS": list(birdseye.HISTORY_S),
        "channels": birdseye.N_STORED,
        "range": [start, end],
        "keyframes": int(len(sel)),
        "split": split_of(rec),
        "version": VERSION,
    }
    return {"x": x, "y": y, "t": t_all[sel], "wmT": wm_t[near], "meta": np.array(json.dumps(meta))}


def write_shard(path: Path, arrays: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def write_manifest(out: Path, library: Path | None = None) -> dict[str, Any]:
    """``manifest.json`` from the shards on disk (reads each shard's meta + label shares only)."""
    out.mkdir(parents=True, exist_ok=True)
    shards: list[dict[str, Any]] = []
    for p in sorted(out.glob("*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        with np.load(p) as z:
            meta = json.loads(str(z["meta"]))
            y = z["y"]
        rec = str(meta["recording"])
        shards.append(
            {
                "recording": rec,
                "file": p.name,
                "runId": meta["runId"],
                "keyframes": int(y.shape[0]),
                "split": split_of(rec),
                "flag": FLAGS.get(rec),
                "labelShare": {
                    "unknown": round(float((y == 255).mean()), 4),
                    "surface": round(float((y == 1).mean()), 4),
                    "object": round(float((y == 2).mean()), 4),
                },
                "bytes": p.stat().st_size,
            }
        )
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": [], "excluded": []}
    for s in shards:
        splits[s["split"]].append(s["recording"])
    present = {s["recording"] for s in shards}
    missing = sorted(p.name for p in library.iterdir() if p.is_dir() and p.name not in present) if library else []
    man = {
        "version": VERSION,
        "channels": birdseye.N_STORED,
        "inputChannels": birdseye.N_INPUT,
        "historyS": list(birdseye.HISTORY_S),
        "labels": {"255": "unknown", "1": "surface", "2": "object"},
        "split": splits,
        "excluded": EXCLUDED,
        "flags": FLAGS,
        "missing": missing,
        "keyframes": {k: sum(s["keyframes"] for s in shards if s["split"] == k) for k in splits},
        "shards": shards,
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return man


def read_runs(tsv: Path) -> dict[str, str]:
    """``{recording: run id}`` of the finished runs in ``runs.tsv`` (``rec, run id, status``; the last line wins)."""
    done: dict[str, str] = {}
    if tsv.exists():
        for line in tsv.read_text().splitlines():
            parts = line.split("\t")
            if len(parts) >= 3 and parts[2].strip() == "done":
                done[parts[0]] = parts[1]
    return done


def build_all(
    out: Path,
    runs_dir: Path,
    library: Path,
    runs: dict[str, str],
    recs: list[str] | None = None,
    force: bool = False,
    log: Any = print,
) -> list[str]:
    """Build the missing shards of ``recs`` (default: every recording in ``runs``); returns the recordings built."""
    built: list[str] = []
    for rec in recs or sorted(runs):
        if rec not in runs:
            log(f"{rec}: no finished run yet")
            continue
        dst = out / f"{rec}.npz"
        if dst.exists() and not force:
            continue
        t0 = time.perf_counter()
        try:
            arrays = build_shard(runs_dir / runs[rec], library / rec, rec)
        except (OSError, RuntimeError, KeyError, ValueError) as exc:
            log(f"{rec}: FAILED {exc!r}")
            continue
        if arrays is None:
            log(f"{rec}: no keyframes")
            continue
        write_shard(dst, arrays)
        log(
            f"{rec}: {arrays['x'].shape[0]} keyframes, {dst.stat().st_size / 1e6:.0f} MB, {time.perf_counter() - t0:.0f} s"
        )
        built.append(rec)
    return built


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("/birdseye/ds-v1"))
    ap.add_argument("--runs-dir", type=Path, default=Path("/debug/lab/runs"))
    ap.add_argument("--library", type=Path, default=Path("/media/reference"))
    ap.add_argument("--runs-tsv", type=Path, default=Path("/birdseye/runs.tsv"))
    ap.add_argument("--rec", nargs="*", help="only these recordings")
    ap.add_argument("--force", action="store_true", help="rebuild shards that exist")
    a = ap.parse_args(argv)
    runs = read_runs(a.runs_tsv)
    build_all(a.out, a.runs_dir, a.library, runs, a.rec, a.force)
    man = write_manifest(a.out, a.library)
    print(json.dumps({"keyframes": man["keyframes"], "missing": man["missing"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
