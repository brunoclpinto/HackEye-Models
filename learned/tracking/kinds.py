"""Map-kind grids for the learned tracking head (v26.4.6 S2): ``<out>/kinds-v1/<rec>.npz`` from the Lab runs' world maps.

    learned/tracking/run.sh kinds.py [--rec Chest-center-0004 ...] [--force]        (CPU, one-off container)

The Lab run directories are wiped by the version bump, so the kinds of every frame's online world map are kept first: one
``(M, 80, 80)`` uint8 grid per kept frame (every ``--stride``-th world-map frame, default 2) at 0.25 m in the ego frame, forward
0 .. 20 m (row 0 = far end) and right -10 .. +10 m (col 0 = left), coded 0 unknown / ignored / mover, 1 surface, 2 object.
``engine.worldtracks.learned.kind_grid`` builds the same grid at inference time from the online map, so the learned head sees
the same thing in training and in the Lab. ``t`` is the world-map frame time of each kept frame.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))

from engine import birdseye  # noqa: E402
from engine.worldmap import load_config as load_worldmap_config  # noqa: E402
from engine.worldtracks import learned  # noqa: E402


def build(run_dir: Path, stride: int) -> dict[str, Any]:
    run = json.loads((run_dir / "run.json").read_text())
    lut = np.asarray(birdseye.kind_lut(list(run["classNames"]), load_worldmap_config()), dtype=np.uint8)
    with np.load(run_dir / "collisions" / "c1" / "worldmap.npz") as z:
        classes, t = z["classes"], z["t"]
        cell, origin = float(z["cellM"]), (int(z["origin"][0]), int(z["origin"][1]))
    idx = np.arange(0, len(t), stride)
    kinds = np.stack([learned.kind_grid(lut[classes[i]], cell, origin) for i in idx])
    return {"kind": kinds, "t": t[idx], "frame": idx.astype(np.int32), "meta": np.array(json.dumps({"runId": run["id"], "cellM": cell, "origin": origin, "stride": stride, "grid": learned.GRID_N, "gridCellM": learned.GRID_CELL_M}))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default="/debug/lab/runs")
    ap.add_argument("--runs-tsv", default="/birdseye/runs.tsv")
    ap.add_argument("--out", default="/tracking/kinds-v1")
    ap.add_argument("--rec", nargs="*")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [ln.split("\t") for ln in Path(a.runs_tsv).read_text().splitlines() if ln.strip()]
    for rec, run_id, status in ((r[0], r[1], r[2]) for r in rows):
        if status != "done" or (a.rec and rec not in a.rec) or ((out / f"{rec}.npz").exists() and not a.force):
            continue
        d = build(Path(a.runs_dir) / run_id, a.stride)
        np.savez_compressed(out / f"{rec}.npz", **d)
        print(rec, d["kind"].shape, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
