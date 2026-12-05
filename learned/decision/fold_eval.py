"""v26.4.8 S2: leave-one-review-out on the replayed fixtures. Each reviewed fixture is replayed under ``rule`` and under ``learned``
with the weights of the fold that did NOT train on it (``fold-<fixture>.pt``), like HackEye ``tools/course/course_fixtures.py``: speech and
collision beeps, the user's correct ticks kept (same words within 0.7 s; beeps apart) and the wrong ones (remove / incorrect) still said.

    learned/decision/run.sh fold_eval.py [--weights-dir /decision/runs/d1] [--final] [--json out.json]

``--final`` replays every fixture with ``final.pt`` instead (in-sample: it trained on all of them). The per-fold weights path goes
through ``HACKEYE_DECISION_WEIGHTS`` (the pass reads it before ``decision.weights``). Needs the replay stack (the hackeye-rnd image).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get("HACKEYE_RND", "/rnd"))
sys.path.insert(0, str(ROOT / "src"))
import engine.core.paths  # noqa: E402,F401  (load the real ``engine`` first: collision_score puts tests/ on the path too)

sys.path.insert(0, str(ROOT / "tools"))
import collision_score as cs  # noqa: E402

KEYS = ("sp", "bp", "n", "ex", "lb", "nbad", "bad")
ARMS = {"rule": {}, "learned": {"decision.model": "learned"}}


def totals(rows: list[dict[str, Any]]) -> dict[str, int]:
    return {k: int(sum(r[k] for r in rows)) for k in KEYS}


def reviewed_names() -> list[str]:
    return [n for n in cs.ALL_NAMES if json.loads((cs.FIXTURES / f"{n}.json").read_text()).get("annotations")]


def run_fold(name: str, weights: Path) -> dict[str, dict[str, int]]:
    """The fixture under ``rule`` and under ``learned`` with ``weights`` (raises when the weights do not load)."""
    from engine.decision import load_head

    load_head(weights)  # a missing / mismatched file must not turn into a silent rule fallback
    out: dict[str, dict[str, int]] = {}
    old = os.environ.get("HACKEYE_DECISION_WEIGHTS")
    try:
        for arm, ov in ARMS.items():
            os.environ["HACKEYE_DECISION_WEIGHTS"] = str(weights)
            out[arm] = totals(cs.run_variant(ov, [name]))
    finally:
        if old is None:
            os.environ.pop("HACKEYE_DECISION_WEIGHTS", None)
        else:
            os.environ["HACKEYE_DECISION_WEIGHTS"] = old
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", default="/decision/runs/d1")
    ap.add_argument("--final", action="store_true", help="every fixture with final.pt (in-sample)")
    ap.add_argument("--fixture", nargs="*")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    wdir = Path(a.weights_dir)
    result: dict[str, Any] = {}
    pooled: dict[str, dict[str, int]] = {arm: dict.fromkeys(KEYS, 0) for arm in ARMS}
    print(f"{'fixture':20} {'arm':8} {'speech':>6} {'beeps':>5} {'ticks':>5} {'kept':>5} {'exact':>5} {'wrong':>5} {'said':>4}")
    for name in a.fixture or reviewed_names():
        w = wdir / ("final.pt" if a.final else f"fold-{name}.pt")
        if not w.exists() and not a.final:
            # A fixture with no review rows (nothing matched a danger item) has no fold: no model ever trained on it, so final.pt
            # is already its held-out model.
            w = wdir / "final.pt"
        r = run_fold(name, w)
        result[name] = {"weights": str(w), **r}
        for arm, t in r.items():
            print(f"{name:20} {arm:8} {t['sp']:6d} {t['bp']:5d} {t['n']:5d} {t['lb']:5d} {t['ex']:5d} {t['nbad']:5d} {t['bad']:4d}", flush=True)
            for k in KEYS:
                pooled[arm][k] += t[k]
    for arm, t in pooled.items():
        print(f"{'POOLED':20} {arm:8} {t['sp']:6d} {t['bp']:5d} {t['n']:5d} {t['lb']:5d} {t['ex']:5d} {t['nbad']:5d} {t['bad']:4d}")
    result["pooled"] = pooled
    ru, le = pooled["rule"], pooled["learned"]
    result["gate"] = {
        "keptNotLower": le["lb"] >= ru["lb"],
        "saidNotHigher": le["bad"] <= ru["bad"],
        "oneStrictlyBetter": le["lb"] > ru["lb"] or le["bad"] < ru["bad"],
    }
    print("gate (fixtures, pooled):", result["gate"])
    if a.json:
        Path(a.json).write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
