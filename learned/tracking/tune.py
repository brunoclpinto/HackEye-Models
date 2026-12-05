"""Sweep the learned association's thresholds on the VALIDATION recordings (v26.4.6 S2).

    learned/tracking/run.sh tune.py [--weights /hackeye-models/Tracks-HackEye26.4.6.pt] [--pre-gates 9.21 16 25 40] [--p 0.35 0.5 0.65 0.8]

Replays the tracker with ``worldTracks.model learned`` for each (assocPreGateChi2, assocMinP) pair and prints / writes the
``track_eval`` numbers next to the ``rule`` replay. The test clips are never read (the recordings come from the labels
manifest's ``val`` split).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay as rp  # noqa: E402
import train as tr  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="/hackeye-models/Tracks-HackEye26.4.6.pt")
    ap.add_argument("--pre-gates", type=float, nargs="*", default=[9.21, 16.0, 25.0, 40.0])
    ap.add_argument("--p", type=float, nargs="*", default=[0.35, 0.5, 0.65, 0.8])
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    manifest = json.loads((tr.LABELS_DIR / "manifest.json").read_text())
    recs = list(manifest["split"]["val"])
    table = [{"model": "rule", **tr.brief(tr.score_replay(recs, {"model": "rule"}, a.weights, rp.KINDS_DIR))}]
    for g in a.pre_gates:
        for p in a.p:
            over = {"model": "learned", "assocMinP": p, "assocPreGateChi2": g}
            table.append({"preGateChi2": g, "assocMinP": p, **tr.brief(tr.score_replay(recs, over, a.weights, rp.KINDS_DIR))})
    keys = ("preGateChi2", "assocMinP", "reidMedianM", "reidN", "correctShare", "fragmentation", "mergedShare", "idSwitchesPerMin", "staticSpeedMps", "fde2sMeanMovers", "fde2sMeanStatics")
    print("\t".join(keys))
    for r in table:
        print("\t".join(str(r.get(k, r.get("model") if k == "preGateChi2" else "")) for k in keys))
    if a.out:
        Path(a.out).write_text(json.dumps(table, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
