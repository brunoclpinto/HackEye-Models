"""Replay the causal world-track step over ``obs-v1`` files (v26.4.6 S2): training data, and the A/B of ``rule`` vs ``learned``.

    learned/tracking/run.sh replay.py --model rule|learned --split val --out /tracking/replay/rule [--weights FILE] [--assoc-min-p P]

The observations (hazard rows of the Lab runs) are fed to ``engine.worldtracks.WorldTracks`` frame by frame with the pose of the
Lab's world memory, as the pipeline does: the measurement of an item is its reported (forward, right) position, ``family`` is
the hazard label, ``static`` the rule of ``engine.roles.is_static_like``. What the Lab did with the online map (the
bottom-row distance, the hidden cells) is not in the obs files: the replay's tracks match the Lab's closely, not exactly, and
``rule`` and ``learned`` are always compared through the same replay.

``--out`` gets one obs-like file per recording (the obs arrays with the ``w*`` rows replaced by the replay's output and, for
``learned``, ``wPred`` ``(n, 3, 2)`` = the predicted displacement at 1 / 2 / 3 s in the ego frame), which
``learned/tracking/track_eval.py --obs-dir`` scores.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from engine.worldtracks.tracks import WorldTracks  # noqa: E402

OBS_DIR = "/tracking/obs-v1"
KINDS_DIR = "/tracking/kinds-v1"
PEOPLE = ("person", "cyclist", "rider", "pedestrian")
SPLITS = {
    "test": ("Chest-center-0004", "Head-center-0001"),
    "val": ("Chest-center-0003", "Head-center-0005"),
    "excluded": ("Head-center-0002",),
}


def split_of(rec: str) -> str:
    for k, v in SPLITS.items():
        if rec in v:
            return k
    return "train"


def load_npz(path: Path) -> dict[str, Any]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def is_static_like(group: str, moving: int, family: str) -> bool:
    """``engine.roles.is_static_like``: statics, and vehicles / things of unknown or stationary motion; people always move."""
    if group == "static":
        return True
    if group == "moving":
        return False if family in PEOPLE else moving != 1
    return False


def frame_measurements(obs: dict[str, Any], lo: int, hi: int) -> list[dict[str, Any]]:
    """The measurements of hazard rows ``lo:hi`` (one frame), as ``engine.pipeline.stages.worldtracks`` builds them."""
    out = []
    for k in range(lo, hi):
        if int(obs["hFlags"][k]) or int(obs["hTrack"][k]) < 0:
            continue
        fwd, right = float(obs["hDistance"][k]), float(obs["hLateral"][k])
        if not (np.isfinite(fwd) and np.isfinite(right)):
            continue
        fam = str(obs["hLabel"][k])
        bb = obs["hBbox"][k]
        out.append(
            {
                "tid": int(obs["hTrack"][k]),
                "cls": str(obs["hClass"][k]),
                "family": fam,
                "group": str(obs["hGroup"][k]),
                "static": is_static_like(str(obs["hGroup"][k]), int(obs["hMoving"][k]), fam),
                "fwd": fwd,
                "right": right,
                "depth": bool(np.isfinite(obs["hDepth"][k])),
                "bboxH": float(bb[3] - bb[1]) if np.isfinite(bb[3]) and np.isfinite(bb[1]) else 0.0,
            }
        )
    return out


def make_tracker(obs: dict[str, Any], overrides: dict[str, Any] | None = None) -> WorldTracks:
    meta = json.loads(str(obs["meta"]))
    st = meta["settings"]
    cfg = dict(meta.get("worldTracksSettings") or {})
    cfg.update(overrides or {})
    return WorldTracks(cfg, float(st["laneHalfWidthM"]), float(st["hfovDeg"]))


def kinds_provider(rec: str, kinds_dir: str = KINDS_DIR) -> Any:
    """``frame index -> (80, 80) kind grid`` (the stored frame at or before it), or None without the file."""
    p = Path(kinds_dir) / f"{rec}.npz"
    if not p.exists():
        return lambda _f: None
    z = load_npz(p)
    kinds, frames = z["kind"], z["frame"]

    def get(f: int) -> Any:
        j = int(np.searchsorted(frames, f, side="right")) - 1
        return kinds[max(j, 0)]

    return get


def replay(
    obs: dict[str, Any], wt: WorldTracks, kinds: Any = None, first: int = 0, last: int | None = None
) -> list[list[dict[str, Any]]]:
    """Per frame, the ``worldTracks`` rows (empty before ``first`` / after ``last``)."""
    t, pose = obs["t"], obs["pose"]
    n = len(t) if last is None else min(last, len(t))
    hf = obs["hFrame"]
    starts = np.searchsorted(hf, np.arange(len(t) + 1), side="left")
    out: list[list[dict[str, Any]]] = []
    for i in range(n):
        ms = frame_measurements(obs, int(starts[i]), int(starts[i + 1]))
        p = (float(pose[i, 0]), float(pose[i, 1]), float(pose[i, 2]))
        out.append(wt.step(float(t[i]), p, ms, 0.0, None, kinds(i) if kinds is not None else None))
    return out


def to_obs_like(obs: dict[str, Any], rows: list[list[dict[str, Any]]], model: str) -> dict[str, Any]:
    """The obs arrays with the world-track rows replaced by the replay's (the encoding of ``extract_obs.extract_doc``)."""

    def f(v: Any) -> float:
        return float("nan") if v is None else float(v)

    out = {k: v for k, v in obs.items() if not k.startswith("w")}
    cols: dict[str, list[Any]] = {k: [] for k in ("wFrame", "wId", "wClass", "wFamily", "wGroup", "wState", "wImageTracks", "wTrack", "wFlags")}
    num: dict[str, list[float]] = {k: [] for k in ("wX", "wY", "wVx", "wVy", "wFwd", "wRight", "wSigma", "wInnov", "wSpeed")}
    pred: list[list[list[float]]] = []
    for i, fr in enumerate(rows):
        for w in fr:
            cols["wFrame"].append(i)
            cols["wId"].append(w["id"])
            cols["wClass"].append(w.get("class") or "")
            cols["wFamily"].append(w.get("family") or "")
            cols["wGroup"].append(w.get("group") or "")
            cols["wState"].append(w.get("state") or "")
            cols["wImageTracks"].append(",".join(str(v) for v in w.get("imageTracks") or []))
            cols["wTrack"].append(-1 if w.get("trackId") is None else int(w["trackId"]))
            for k, src in (("wX", "x"), ("wY", "y"), ("wVx", "vx"), ("wVy", "vy"), ("wFwd", "fwd"), ("wRight", "right"), ("wSigma", "sigmaM"), ("wInnov", "innovM"), ("wSpeed", "speedMps")):
                num[k].append(f(w.get(src)))
            cols["wFlags"].append(int(bool(w.get("staticLike"))) | int(bool(w.get("trusted"))) << 1 | int(bool(w.get("promoted"))) << 2)
            pp = w.get("predPath")
            pred.append([[float("nan")] * 2] * 3 if pp is None else [[p["fwd"] - w["fwd"], p["right"] - w["right"]] for p in pp])
    out["wFrame"] = np.array(cols["wFrame"], dtype=np.int32)
    out["wTrack"] = np.array(cols["wTrack"], dtype=np.int32)
    for k in ("wId", "wClass", "wFamily", "wGroup", "wState", "wImageTracks"):
        out[k] = np.array(cols[k], dtype="U200" if k == "wImageTracks" else "U40")
    for k, v in num.items():
        out[k] = np.array(v, dtype=np.float32)
    out["wFlags"] = np.array(cols["wFlags"], dtype=np.uint8)
    if model == "learned":
        out["wPred"] = np.array(pred, dtype=np.float32).reshape(-1, 3, 2)
    meta = json.loads(str(obs["meta"]))
    meta["replay"] = model
    out["meta"] = np.array(json.dumps(meta))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=("rule", "learned"), default="rule")
    ap.add_argument("--weights", default="/hackeye-models/Tracks-HackEye26.4.6.pt")
    ap.add_argument("--assoc-min-p", type=float, default=0.0)
    ap.add_argument("--split", nargs="*", default=["val"])
    ap.add_argument("--rec", nargs="*")
    ap.add_argument("--obs-dir", default=OBS_DIR)
    ap.add_argument("--kinds-dir", default=KINDS_DIR)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-s", type=float, default=0.0, help="stop after this many seconds of each recording (0 = all)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(Path(a.obs_dir).glob("*.npz")):
        rec = p.stem
        if (a.rec and rec not in a.rec) or (not a.rec and split_of(rec) not in a.split):
            continue
        obs = load_npz(p)
        over: dict[str, Any] = {"model": a.model, "learnedWeights": a.weights, "assocMinP": a.assoc_min_p}
        wt = make_tracker(obs, over)
        if a.model == "learned" and wt.head is None:
            raise SystemExit(wt.fallback)
        last = int(np.searchsorted(obs["t"], a.max_s)) if a.max_s > 0 else None
        t0 = time.perf_counter()
        rows = replay(obs, wt, kinds_provider(rec, a.kinds_dir), last=last)
        np.savez_compressed(out / f"{rec}.npz", **to_obs_like(obs, rows, a.model))
        print(f"{rec} {a.model} {len(rows)} frames {time.perf_counter() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
