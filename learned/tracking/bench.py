"""CPU cost of the world-track step per frame, ``rule`` vs ``learned`` (v26.4.6 S2): the budget is 2 ms for 40 tracks.

    learned/tracking/run.sh bench.py [--rec Chest-center-0003] [--weights /hackeye-models/Tracks-HackEye26.4.6.pt]

Replays the recording's observations; times ``WorldTracks.step`` per frame (and the map-kind grid of the pipeline glue,
``learned.kind_grid`` on a 200 x 200 snapshot, apart) and reports mean / p95 / max over all frames and over the frames with at
least ``--busy`` output tracks. The learned extra is the difference of the two replays.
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
import replay as rp  # noqa: E402

from engine.worldtracks import learned  # noqa: E402


def timed(obs: dict[str, Any], over: dict[str, Any], kinds: Any) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    wt = rp.make_tracker(obs, over)
    t, pose = obs["t"], obs["pose"]
    starts = np.searchsorted(obs["hFrame"], np.arange(len(t) + 1), side="left")
    ms, n = [], []
    for i in range(len(t)):
        m = rp.frame_measurements(obs, int(starts[i]), int(starts[i + 1]))
        k = kinds(i) if wt.head is not None else None
        t0 = time.perf_counter()
        rows = wt.step(float(t[i]), (float(pose[i, 0]), float(pose[i, 1]), float(pose[i, 2])), m, 0.0, None, k)
        ms.append((time.perf_counter() - t0) * 1000.0)
        n.append(len(rows))
    return np.array(ms), np.array(n)


def stats(ms: np.ndarray[Any, Any]) -> dict[str, float]:
    return {"mean": round(float(ms.mean()), 3), "p95": round(float(np.percentile(ms, 95)), 3), "max": round(float(ms.max()), 3)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rec", default="Chest-center-0003")
    ap.add_argument("--weights", default="/hackeye-models/Tracks-HackEye26.4.6.pt")
    ap.add_argument("--busy", type=int, default=30)
    a = ap.parse_args()
    obs = rp.load_npz(Path(rp.OBS_DIR) / f"{a.rec}.npz")
    kinds = rp.kinds_provider(a.rec)
    timed(obs, {"model": "rule"}, kinds)  # warm-up
    rule_ms, n = timed(obs, {"model": "rule"}, kinds)
    lrn_ms, n2 = timed(obs, {"model": "learned", "learnedWeights": a.weights}, kinds)
    snap = np.random.default_rng(0).integers(0, 3, (200, 200)).astype(np.uint8)
    t0 = time.perf_counter()
    for _ in range(200):
        learned.kind_grid(snap, 0.1, (100, 200))
    grid_ms = (time.perf_counter() - t0) / 200 * 1000.0
    busy = n2 >= a.busy
    res = {
        "recording": a.rec,
        "frames": len(n),
        "tracksOut": {"mean": round(float(n2.mean()), 1), "max": int(n2.max())},
        "ruleMs": stats(rule_ms),
        "learnedMs": stats(lrn_ms),
        "learnedExtraMsMean": round(float(lrn_ms.mean() - rule_ms.mean()), 3),
        "busyFrames": int(busy.sum()),
        "ruleMsBusy": stats(rule_ms[busy]) if busy.any() else None,
        "learnedMsBusy": stats(lrn_ms[busy]) if busy.any() else None,
        "kindGridMs": round(grid_ms, 3),
    }
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
