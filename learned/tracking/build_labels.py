"""Build the offline track labels ``labels-v1/<rec>.npz`` (v26.4.6 S1) from ``obs-v1`` and the library references.

    learned/tracking/labels.sh [--rec Chest-center-0004 ...] [--force]        (CPU, a one-off docker run)
    python learned/tracking/build_labels.py --obs DIR --library DIR --out DIR

One ``tracks-ref`` file per recording (format: ``src/engine/tracking/README.md``) from ``engine.tracking.offline`` and a
``manifest.json`` (counts per recording and split).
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

from engine.tracking import offline  # noqa: E402

VERSION = "v26.4.6"
LABELS_VERSION = "labels-v1"


def build_one(obs_path: Path, ref_track: Path, cfg: offline.OfflineConfig) -> dict[str, Any]:
    with np.load(obs_path) as z:
        obs = {k: z[k] for k in z.files}
    with np.load(ref_track) as z:
        ref_t, ref_xy, ref_h = (np.asarray(z[k], dtype=np.float64) for k in ("t", "xy", "headingDeg"))
    meta = json.loads(str(obs["meta"]))
    out = offline.build_tracks_ref(obs, ref_t, ref_xy, ref_h, cfg)
    cfg_dict = {k: v for k, v in cfg.__dict__.items() if k != "extra"}
    out["meta"] = np.array(
        json.dumps(
            {
                "recording": meta["recording"],
                "runId": meta["runId"],
                "split": meta["split"],
                "version": VERSION,
                "labelsVersion": LABELS_VERSION,
                "format": offline.LABEL_FORMAT,
                "config": cfg_dict,
                "frames": int(len(out["frameT"])),
                "objects": int(len(out["objClass"])),
                "segments": int(len(out["segTrack"])),
                "stateRows": int(len(out["sObj"])),
            },
            default=list,
        )
    )
    return out


def write_manifest(out: Path) -> dict[str, Any]:
    files = []
    for p in sorted(out.glob("*.npz")):
        if p.name.endswith(".tmp.npz"):
            continue
        with np.load(p) as z:
            meta = json.loads(str(z["meta"]))
            static = z["objStatic"]
            dur = float(z["frameT"][-1]) if len(z["frameT"]) else 0.0
        files.append(
            {
                "recording": meta["recording"],
                "file": p.name,
                "runId": meta["runId"],
                "split": meta["split"],
                "frames": meta["frames"],
                "durationS": round(dur, 1),
                "objects": meta["objects"],
                "staticObjects": int(static.sum()),
                "moverObjects": int((~static).sum()),
                "segments": meta["segments"],
                "stateRows": meta["stateRows"],
                "bytes": p.stat().st_size,
            }
        )
    splits: dict[str, list[str]] = {"train": [], "val": [], "test": [], "excluded": []}
    for f in files:
        splits[f["split"]].append(f["recording"])
    man = {
        "version": VERSION,
        "labelsVersion": LABELS_VERSION,
        "format": offline.LABEL_FORMAT,
        "split": splits,
        "counts": {
            k: {
                "recordings": len(v),
                "objects": sum(f["objects"] for f in files if f["split"] == k),
                "stateRows": sum(f["stateRows"] for f in files if f["split"] == k),
            }
            for k, v in splits.items()
        },
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    return man


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obs", type=Path, default=Path("/tracking/obs-v1"))
    ap.add_argument("--library", type=Path, default=Path("/media/reference"))
    ap.add_argument("--out", type=Path, default=Path("/tracking/labels-v1"))
    ap.add_argument("--rec", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    cfg = offline.OfflineConfig()
    recs = a.rec or sorted(p.stem for p in a.obs.glob("*.npz") if not p.name.endswith(".tmp.npz"))
    for rec in recs:
        dst = a.out / f"{rec}.npz"
        if dst.exists() and not a.force:
            continue
        t0 = time.perf_counter()
        arrays = build_one(a.obs / f"{rec}.npz", a.library / rec / "reference" / "track.npz", cfg)
        tmp = dst.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, dst)
        print(
            f"{rec}: {len(arrays['objClass'])} objects ({int(arrays['objStatic'].sum())} static), "
            f"{len(arrays['segTrack'])} segments, {len(arrays['sObj'])} state rows, {time.perf_counter() - t0:.0f} s",
            flush=True,
        )
    man = write_manifest(a.out)
    print(json.dumps(man["counts"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
