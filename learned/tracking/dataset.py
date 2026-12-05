"""Training sets of the learned tracking head (v26.4.6 S2): ``<out>/ds-v1/<rec>.npz`` from obs + labels + kinds.

    learned/tracking/run.sh dataset.py [--rec Chest-center-0001 ...] [--force]        (CPU)

The causal ``rule`` tracker is replayed over each recording's observations (``replay.py``) with two hooks of
``engine.worldtracks.WorldTracks``: ``collect`` sees every candidate (track, observation) pair of a re-identification (same
family, inside the loose pre-gate) and ``collect_pred`` the prediction inputs of every output track. Labels are the offline
objects (``labels-v1``): a pair is positive when the new image track and the track's last image track are the same label
object (pairs with an unlabelled side are dropped); a prediction sample's target is the label object's displacement at
1 / 2 / 3 s in the ego frame of the reference pose (a horizon the object does not span is masked).

  assoc  ``aX`` (N, ASSOC_DIM) f4, ``ay`` (N,) u1, ``aFrame`` (N,) i4, ``aStatic`` (N,) bool (the label object of the new track)
  pred   ``pX`` (M, PRED_DIM) f4, ``pBase`` (M, 6) f4, ``pY`` (M, 3, 2) f4, ``pOk`` (M, 3) bool, ``pStatic`` (M,) bool,
         ``pFrame`` (M,) i4, ``pRange`` (M,) f4 (m), ``pTrack`` (M,) i4 (world track id)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay as rp  # noqa: E402
from labels_io import Labels  # noqa: E402

from engine.worldtracks import learned  # noqa: E402

LABELS_DIR = "/tracking/labels-v1"
OUT_DIR = "/tracking/ds-v1"
PRED_EVERY = 2  # keep every 2nd frame's prediction rows (3 fps): neighbouring rows are near duplicates


def build(obs: dict[str, Any], lab: Labels, kinds: Any) -> dict[str, Any]:
    wt = rp.make_tracker(obs, {"model": "rule"})
    t, pose = obs["t"], obs["pose"]
    hf = obs["hFrame"]
    starts = np.searchsorted(hf, np.arange(len(t) + 1), side="left")
    cur = {"i": 0}
    a_x: list[Any] = []
    a_y: list[int] = []
    a_f: list[int] = []
    a_s: list[bool] = []
    p: dict[str, list[Any]] = {k: [] for k in ("x", "base", "y", "ok", "static", "frame", "range", "track")}

    def on_pairs(_t: float, rows: list[Any]) -> None:
        i = cur["i"]
        for tid, tr, _d2, feats in rows:
            om = lab.obj_of(tid, i)
            ot = lab.obj_of(tr.tid, lab.frame_at(tr.last_seen)) if tr.tid is not None else -1
            if om < 0 or ot < 0:
                continue
            a_x.append(feats)
            a_y.append(int(om == ot))
            a_f.append(i)
            a_s.append(bool(lab.static[om]))

    def on_pred(_t: float, trs: list[Any], xs: Any, bases: Any) -> None:
        i = cur["i"]
        if i % PRED_EVERY:
            return
        for tr, x, base in zip(trs, xs, bases, strict=True):
            if not tr.seen_now or tr.tid is None:
                continue
            o = lab.obj_of(tr.tid, i)
            if o < 0:
                continue
            y, ok = lab.displacement(o, i, learned.HORIZONS_S)
            if not ok.any():
                continue
            p["x"].append(x)
            p["base"].append(base)
            p["y"].append(y)
            p["ok"].append(ok)
            p["static"].append(bool(lab.static[o]))
            p["frame"].append(i)
            p["range"].append(float(np.hypot(tr.x[0] - pose[i, 0], tr.x[1] - pose[i, 1])))
            p["track"].append(tr.id)

    wt.collect = on_pairs
    wt.collect_pred = on_pred
    for i in range(len(t)):
        cur["i"] = i
        ms = rp.frame_measurements(obs, int(starts[i]), int(starts[i + 1]))
        wt.step(float(t[i]), (float(pose[i, 0]), float(pose[i, 1]), float(pose[i, 2])), ms, 0.0, None, kinds(i))
    return {
        "aX": np.array(a_x, dtype=np.float32).reshape(-1, learned.ASSOC_DIM),
        "ay": np.array(a_y, dtype=np.uint8),
        "aFrame": np.array(a_f, dtype=np.int32),
        "aStatic": np.array(a_s, dtype=bool),
        "pX": np.array(p["x"], dtype=np.float32).reshape(-1, learned.PRED_DIM),
        "pBase": np.array(p["base"], dtype=np.float32).reshape(-1, 6),
        "pY": np.array(p["y"], dtype=np.float32).reshape(-1, 3, 2),
        "pOk": np.array(p["ok"], dtype=bool).reshape(-1, 3),
        "pStatic": np.array(p["static"], dtype=bool),
        "pFrame": np.array(p["frame"], dtype=np.int32),
        "pRange": np.array(p["range"], dtype=np.float32),
        "pTrack": np.array(p["track"], dtype=np.int32),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rec", nargs="*")
    ap.add_argument("--obs-dir", default=rp.OBS_DIR)
    ap.add_argument("--labels-dir", default=LABELS_DIR)
    ap.add_argument("--kinds-dir", default=rp.KINDS_DIR)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for pth in sorted(Path(a.obs_dir).glob("*.npz")):
        rec = pth.stem
        if (a.rec and rec not in a.rec) or ((out / f"{rec}.npz").exists() and not a.force):
            continue
        obs = rp.load_npz(pth)
        d = build(obs, Labels(Path(a.labels_dir) / f"{rec}.npz"), rp.kinds_provider(rec, a.kinds_dir))
        d["meta"] = np.array(json.dumps({"recording": rec, "split": rp.split_of(rec), "assocDim": learned.ASSOC_DIM, "predDim": learned.PRED_DIM}))
        np.savez_compressed(out / f"{rec}.npz", **d)
        stats[rec] = {"assoc": len(d["ay"]), "assocPos": int(d["ay"].sum()), "pred": len(d["pBase"])}
        print(rec, stats[rec], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
