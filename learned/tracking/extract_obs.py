"""Extract the tracking observations of the v26.4.5 Lab runs (v26.4.6 S1): one ``obs-v1/<rec>.npz`` per run.

    learned/tracking/extract.sh [--rec Chest-center-0004 ...] [--force]        (CPU, a one-off docker run; /media is read-only)
    python learned/tracking/extract_obs.py --out DIR --runs-dir DIR --runs-tsv FILE [--rec ...] [--force]

Source: ``<run>/collisions/c1/hazards.json`` (frames, hazards, worldTracks) and ``worldmap.npz`` (the pose of the Lab's
``_WorldMemory``, which the world tracks use). The Lab runs are wiped by a version bump, these files are what survives.

npz layout, F frames, H hazard rows, W world-track rows (rows are flat, ordered by frame; ``*Frame`` is the frame index):
  frames: ``t`` (F,) s; ``pose`` (F, 3) Lab pose (x east, y north, heading deg + right) of the world memory; ``egoSpeed`` (F,) m/s;
          ``egoHeadingDeg`` (F,) fused heading (deg, NaN when absent); ``egoScale`` (F,); ``stationary`` (F,) bool
  hazards: ``hFrame`` int32, ``hTrack`` int32 (image track id), ``hClass`` / ``hLabel`` / ``hGroup`` / ``hSource`` / ``hRole`` U,
          ``hMoving`` int8 (-1 unknown / 0 / 1), ``hBearingDeg`` / ``hDistance`` (m ahead, the world-track ``fwd``) / ``hLateral``
          (m right) / ``hDepth`` float32 (NaN = None), ``hBbox`` (H, 4) float32 (x0, y0, x1, y1, image fractions),
          ``hFlags`` uint8 (bit 0 coasting, bit 1 ghost, bit 2 lane part)
  world tracks (the ``rule`` tracker's output): ``wFrame`` int32, ``wId`` / ``wClass`` / ``wFamily`` / ``wGroup`` / ``wState`` U,
          ``wImageTracks`` U ("1390,1332"), ``wTrack`` int32 (-1 = none), ``wX`` ``wY`` ``wVx`` ``wVy`` ``wFwd`` ``wRight``
          ``wSigma`` ``wInnov`` ``wSpeed`` float32 (NaN = None), ``wFlags`` uint8 (bit 0 staticLike, bit 1 trusted, bit 2 promoted)
  v26.4.7, additive (files written before it lack them): ``hCollision`` int8 (the pass's collision flag), ``hUrgency`` U, ``hClosing`` /
          ``hLatVel`` float32 (m/s, NaN = None); ``wOnCourse`` int8, ``wCpaM`` / ``wCpaS`` / ``wTtcS`` float32 (NaN = None)
  ``meta``: JSON string (recording, runId, cid, collision version, mount, source size, settings, worldTracksSettings, counts)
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

TEST = ("Chest-center-0004", "Head-center-0001")
VAL = ("Chest-center-0003", "Head-center-0005")
EXCLUDED = ("Head-center-0002",)
VERSION = "v26.4.6"
OBS_VERSION = "obs-v1"


def split_of(rec: str) -> str:
    if rec in TEST:
        return "test"
    if rec in VAL:
        return "val"
    return "excluded" if rec in EXCLUDED else "train"


def _f(v: Any) -> float:
    return float("nan") if v is None else float(v)


def read_runs(tsv: Path) -> dict[str, str]:
    done: dict[str, str] = {}
    if tsv.exists():
        for line in tsv.read_text().splitlines():
            p = line.split("\t")
            if len(p) >= 3 and p[2].strip() == "done":
                done[p[0]] = p[1]
    return done


def extract_doc(doc: dict[str, Any], pose: np.ndarray, pose_t: np.ndarray) -> dict[str, Any]:
    """The obs arrays of one ``hazards.json`` document and the world-memory ``pose`` / ``pose_t`` of the same frames."""
    frames = doc["frames"]
    n = len(frames)
    if len(pose) != n or (n and float(np.abs(pose_t - np.array([fr["t"] for fr in frames])).max()) > 1e-3):
        raise ValueError(f"world map ({len(pose)} frames) does not match hazards.json ({n} frames)")
    t = np.array([fr["t"] for fr in frames], dtype=np.float64)
    ego = [fr.get("ego") or {} for fr in frames]
    out: dict[str, Any] = {
        "t": t,
        "pose": np.asarray(pose, dtype=np.float64),
        "egoSpeed": np.array([_f(e.get("speedMps")) for e in ego], dtype=np.float32),
        "egoHeadingDeg": np.array([_f(e.get("headingDeg")) for e in ego], dtype=np.float32),
        "egoScale": np.array([_f(e.get("scale")) for e in ego], dtype=np.float32),
        "stationary": np.array([bool(e.get("stationary")) for e in ego], dtype=bool),
    }
    hz: dict[str, list[Any]] = {k: [] for k in ("hFrame", "hTrack", "hClass", "hLabel", "hGroup", "hSource", "hRole", "hMoving")}
    hn: dict[str, list[float]] = {k: [] for k in ("hBearingDeg", "hDistance", "hLateral", "hDepth")}
    hb: list[list[float]] = []
    hf: list[int] = []
    hc: list[int] = []  # v26.4.7: the pass's collision flag
    hu: list[str] = []
    hx: list[list[float]] = []  # closing, latVel (m/s)
    wc: list[int] = []  # v26.4.7: onCourse
    wx: list[list[float]] = []  # cpaM, cpaS, ttcS
    wz: dict[str, list[Any]] = {k: [] for k in ("wFrame", "wId", "wClass", "wFamily", "wGroup", "wState", "wImageTracks", "wTrack")}
    wn: dict[str, list[float]] = {k: [] for k in ("wX", "wY", "wVx", "wVy", "wFwd", "wRight", "wSigma", "wInnov", "wSpeed")}
    wf: list[int] = []
    wp: list[list[list[float]]] = []  # v26.4.6 S3: learned predPath as ego displacement at 1 / 2 / 3 s (NaN = none)
    for i, fr in enumerate(frames):
        for h in fr.get("hazards") or []:
            hz["hFrame"].append(i)
            hz["hTrack"].append(-1 if h.get("trackId") is None else int(h["trackId"]))
            hz["hClass"].append(h.get("className") or "")
            hz["hLabel"].append(h.get("label") or "")
            hz["hGroup"].append(h.get("group") or "")
            hz["hSource"].append(h.get("source") or "")
            hz["hRole"].append(h.get("role") or "")
            m = h.get("moving")
            hz["hMoving"].append(-1 if m is None else int(bool(m)))
            hn["hBearingDeg"].append(_f(h.get("bearingDeg")))
            hn["hDistance"].append(_f(h.get("distanceM")))
            hn["hLateral"].append(_f(h.get("lateralM")))
            hn["hDepth"].append(_f(h.get("depthM")))
            hc.append(int(bool(h.get("collision"))))
            hu.append(h.get("urgency") or "")
            hx.append([_f(h.get("closingMps")), _f(h.get("latVelMps"))])
            hb.append([_f(v) for v in (h.get("bbox") or [None] * 4)])
            hf.append(int(bool(h.get("coasting"))) | int(bool(h.get("ghost"))) << 1 | int(bool(h.get("lanePart"))) << 2)
        for w in fr.get("worldTracks") or []:
            wz["wFrame"].append(i)
            wz["wId"].append(w["id"])
            wz["wClass"].append(w.get("class") or "")
            wz["wFamily"].append(w.get("family") or "")
            wz["wGroup"].append(w.get("group") or "")
            wz["wState"].append(w.get("state") or "")
            wz["wImageTracks"].append(",".join(str(v) for v in w.get("imageTracks") or []))
            wz["wTrack"].append(-1 if w.get("trackId") is None else int(w["trackId"]))
            for k, src in (
                ("wX", "x"),
                ("wY", "y"),
                ("wVx", "vx"),
                ("wVy", "vy"),
                ("wFwd", "fwd"),
                ("wRight", "right"),
                ("wSigma", "sigmaM"),
                ("wInnov", "innovM"),
                ("wSpeed", "speedMps"),
            ):
                wn[k].append(_f(w.get(src)))
            pp = w.get("predPath")
            nan = float("nan")
            if pp and len(pp) == 3 and w.get("fwd") is not None and w.get("right") is not None:
                wp.append([[float(q["fwd"]) - float(w["fwd"]), float(q["right"]) - float(w["right"])] for q in pp])
            else:
                wp.append([[nan, nan]] * 3)
            wc.append(int(bool(w.get("onCourse"))))
            wx.append([_f(w.get("cpaM")), _f(w.get("cpaS")), _f(w.get("ttcS"))])
            wf.append(
                int(bool(w.get("staticLike"))) | int(bool(w.get("trusted"))) << 1 | int(bool(w.get("promoted"))) << 2
            )
    out["hFrame"] = np.array(hz["hFrame"], dtype=np.int32)
    out["hTrack"] = np.array(hz["hTrack"], dtype=np.int32)
    for k in ("hClass", "hLabel", "hGroup", "hSource", "hRole"):
        out[k] = np.array(hz[k], dtype="U40")
    out["hMoving"] = np.array(hz["hMoving"], dtype=np.int8)
    for k, v in hn.items():
        out[k] = np.array(v, dtype=np.float32)
    out["hBbox"] = np.array(hb, dtype=np.float32).reshape(-1, 4)
    out["hFlags"] = np.array(hf, dtype=np.uint8)
    # v26.4.7 (additive; obs-v1 files written before it lack these keys): the pass's collision decision and the world-track course
    out["hCollision"] = np.array(hc, dtype=np.int8)
    out["hUrgency"] = np.array(hu, dtype="U12")
    hxa = np.array(hx, dtype=np.float32).reshape(-1, 2)
    out["hClosing"], out["hLatVel"] = hxa[:, 0].copy(), hxa[:, 1].copy()
    out["wOnCourse"] = np.array(wc, dtype=np.int8)
    wxa = np.array(wx, dtype=np.float32).reshape(-1, 3)
    out["wCpaM"], out["wCpaS"], out["wTtcS"] = wxa[:, 0].copy(), wxa[:, 1].copy(), wxa[:, 2].copy()
    out["wFrame"] = np.array(wz["wFrame"], dtype=np.int32)
    out["wTrack"] = np.array(wz["wTrack"], dtype=np.int32)
    for k in ("wId", "wClass", "wFamily", "wGroup", "wState", "wImageTracks"):
        out[k] = np.array(wz[k], dtype="U200" if k == "wImageTracks" else "U40")
    for k, v in wn.items():
        out[k] = np.array(v, dtype=np.float32)
    out["wFlags"] = np.array(wf, dtype=np.uint8)
    pred = np.array(wp, dtype=np.float32).reshape(-1, 3, 2)
    if len(pred) and not np.isnan(pred).all():  # only a learned run has predPath; rule obs files stay as they were
        out["wPred"] = pred
    return out


def extract_run(run_dir: Path, rec: str, cid: str = "c1") -> dict[str, Any]:
    run = json.loads((run_dir / "run.json").read_text())
    cdir = run_dir / "collisions" / cid
    doc = json.loads((cdir / "hazards.json").read_text())
    with np.load(cdir / "worldmap.npz") as z:
        pose, pose_t = np.asarray(z["pose"]), np.asarray(z["t"])
    arrays = extract_doc(doc, pose, pose_t)
    req = run.get("request") or {}
    meta = {
        "recording": rec,
        "runId": run["id"],
        "cid": cid,
        "split": split_of(rec),
        "version": VERSION,
        "obsVersion": OBS_VERSION,
        "collisionVersion": doc.get("version"),
        "mount": run.get("side"),
        "orientation": run.get("orientation"),
        "srcW": run.get("srcW"),
        "srcH": run.get("srcH"),
        "range": [req.get("start"), req.get("end")],
        "classNames": run.get("classNames"),
        "settings": doc.get("settings"),
        "worldTracksSettings": doc.get("worldTracksSettings"),
        "frames": int(len(arrays["t"])),
        "hazardRows": int(len(arrays["hFrame"])),
        "worldTrackRows": int(len(arrays["wFrame"])),
    }
    arrays["meta"] = np.array(json.dumps(meta))
    return arrays


def write_npz(path: Path, arrays: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def write_manifest(out: Path) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for p in sorted(out.glob("*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        with np.load(p) as z:
            meta = json.loads(str(z["meta"]))
            dur = float(z["t"][-1]) if len(z["t"]) else 0.0
        files.append(
            {
                "recording": meta["recording"],
                "file": p.name,
                "runId": meta["runId"],
                "split": meta["split"],
                "frames": meta["frames"],
                "durationS": round(dur, 1),
                "hazardRows": meta["hazardRows"],
                "worldTrackRows": meta["worldTrackRows"],
                "bytes": p.stat().st_size,
            }
        )
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": [], "excluded": []}
    for f in files:
        splits[f["split"]].append(f["recording"])
    man = {
        "version": VERSION,
        "obsVersion": OBS_VERSION,
        "source": "Lab c1 collision runs of the v26.4.5 batch (collision v26.2.14, rule world tracks)",
        "split": splits,
        "counts": {k: len(v) for k, v in splits.items()},
        "frames": {k: sum(f["frames"] for f in files if f["split"] == k) for k in splits},
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return man


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("/tracking/obs-v1"))
    ap.add_argument("--runs-dir", type=Path, default=Path("/debug/lab/runs"))
    ap.add_argument("--runs-tsv", type=Path, default=Path("/birdseye/runs.tsv"))
    ap.add_argument("--rec", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    runs = read_runs(a.runs_tsv)
    for rec in a.rec or sorted(runs):
        dst = a.out / f"{rec}.npz"
        if rec not in runs:
            print(f"{rec}: no finished run", file=sys.stderr)
            continue
        if dst.exists() and not a.force:
            continue
        t0 = time.perf_counter()
        arrays = extract_run(a.runs_dir / runs[rec], rec)
        write_npz(dst, arrays)
        print(f"{rec}: {len(arrays['t'])} frames, {len(arrays['hFrame'])} hazards, {len(arrays['wFrame'])} wt rows, "
              f"{dst.stat().st_size / 1e6:.1f} MB, {time.perf_counter() - t0:.0f} s")
    man = write_manifest(a.out)
    print(json.dumps({"counts": man["counts"], "frames": man["frames"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
