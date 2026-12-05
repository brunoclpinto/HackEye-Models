"""Train the learned walking speed (v26.4.4, S2): ridge step length, leave-one-recording-out report, ``Steps-HackEye<version>.json``.

    learned/position/run.sh train_steps.py [--lam 10] [--no-write]

Training rows: walking windows (cadence known, not stationary, reference speed >= 0.3 m/s, anchored reference) of the
recordings that are not excluded (``build_steps_dataset.is_excluded``). The step length (reference speed / cadence) is the
target. LORO: for every recording a model fitted without it (a recording that is excluded from training is scored with
the model of all training recordings), then its speed ratio (model path / reference path over 10 s segments, the median;
the ``relative_pose_errors`` rule) against today's rule (``gps_step_length`` or the 0.70 m prior). The ridge strength is
picked from a small grid by the LORO score. The fit on all training recordings goes to ``/position/Steps.json`` by default (``--out``); ``--release /hackeye-models/Steps-HackEye<the HackEye
version it ships in>.json`` also writes the release file and refuses to overwrite an existing one.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))
sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd"))))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_steps_dataset import (  # noqa: E402
    EXCLUDED_NAMES,
    LIBRARY,
    OUT_DIR,
    RECORDINGS,
    SENSORS,
    build_dataset,
    is_excluded,
)

from engine.core.paths import find_common_dir  # noqa: E402
from engine.position import steps  # noqa: E402

__all__ = ["fit_all", "is_excluded", "loro", "main"]

LAMBDAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
VERSION = "v26.4.4"


def _recs(ds: dict[str, np.ndarray[Any, Any]]) -> list[str]:
    return list(dict.fromkeys(ds["rec"].tolist()))


def _train_mask(ds: dict[str, np.ndarray[Any, Any]], recs: list[str]) -> np.ndarray[Any, Any]:
    out: np.ndarray[Any, Any] = np.isin(ds["rec"], recs) & ds["walking"] & ~ds["excluded"]
    return out


def fit_all(ds: dict[str, np.ndarray[Any, Any]], recs: list[str], lam: float) -> dict[str, Any]:
    """Ridge fit of the step length on the training rows of ``recs``."""
    m = _train_mask(ds, recs)
    if not m.any():
        raise ValueError("no training windows")
    x = ds["x"][m]
    y = ds["ref_speed"][m] / x[:, 0]
    return steps.ridge_fit(x, y, lam)


def _median(v: list[float]) -> float | None:
    return float(np.median(v)) if v else None


def score_recording(ds: dict[str, np.ndarray[Any, Any]], rec: str, model: dict[str, Any]) -> dict[str, Any]:
    m = ds["rec"] == rec
    t, x, stat, ref_xy = ds["t"][m], ds["x"][m], ds["stationary"][m], ds["ref_xy"][m]
    full = steps.make_model(model)
    v_model = steps.fill_speed(t, steps.walking_speed(full, x, stat))
    v_rule = steps.fill_speed(t, ds["rule_speed"][m])
    r_model = steps.segment_speed_ratios(t, v_model, ref_xy)
    r_rule = steps.segment_speed_ratios(t, v_rule, ref_xy)
    w = ds["walking"][m]
    ref_v = ds["ref_speed"][m][w]
    win_model = np.abs(v_model[w] - ref_v) / ref_v if w.any() else np.array([])
    win_rule = np.abs(v_rule[w] - ref_v) / ref_v if w.any() else np.array([])
    return {
        "modelRatio": _median(r_model),
        "ruleRatio": _median(r_rule),
        "segments": len(r_model),
        "windows": int(w.sum()),
        "windowRelErrModel": float(np.median(win_model)) if w.any() else None,
        "windowRelErrRule": float(np.median(win_rule)) if w.any() else None,
        "excluded": bool(ds["excluded"][m][0]),
    }


def _dev(r: float | None) -> float:
    return abs(math.log(r)) if r else math.nan


def loro(ds: dict[str, np.ndarray[Any, Any]], lam: float) -> dict[str, Any]:
    """Leave-one-recording-out scores at ridge strength ``lam`` (see the module doc)."""
    recs = _recs(ds)
    train = [r for r in recs if not bool(ds["excluded"][ds["rec"] == r][0])]
    held = {h: o for h, o in steps.loro_splits(train)}
    all_fit = fit_all(ds, train, lam)
    per: dict[str, Any] = {}
    for r in recs:
        fit = fit_all(ds, held[r], lam) if r in held and held[r] else all_fit
        per[r] = score_recording(ds, r, fit)
    tr = [per[r] for r in train]
    summary = {
        "trainingRecordings": len(train),
        "modelMedianAbsLogRatio": float(np.nanmedian([_dev(p["modelRatio"]) for p in tr])) if tr else None,
        "ruleMedianAbsLogRatio": float(np.nanmedian([_dev(p["ruleRatio"]) for p in tr])) if tr else None,
        "modelMeanAbsLogRatio": float(np.nanmean([_dev(p["modelRatio"]) for p in tr])) if tr else None,
        "ruleMeanAbsLogRatio": float(np.nanmean([_dev(p["ruleRatio"]) for p in tr])) if tr else None,
    }
    return {"lambda": lam, "perRecording": per, "summary": summary}


def table(rep: dict[str, Any]) -> str:
    lines = [f"LORO lambda={rep['lambda']}", f"{'recording':20s} {'model':>7s} {'rule':>7s} {'segs':>5s} {'winErrM':>8s} {'winErrR':>8s}  note"]
    f = lambda v, d=3: "-" if v is None else f"{v:.{d}f}"  # noqa: E731
    for r, p in rep["perRecording"].items():
        note = "held out of training" if p["excluded"] else "LORO"
        lines.append(
            f"{r:20s} {f(p['modelRatio']):>7s} {f(p['ruleRatio']):>7s} {p['segments']:5d} "
            f"{f(p['windowRelErrModel']):>8s} {f(p['windowRelErrRule']):>8s}  {note}"
        )
    s = rep["summary"]
    lines.append(
        f"training recordings {s['trainingRecordings']}: median |log ratio| model {f(s['modelMedianAbsLogRatio'])} vs rule "
        f"{f(s['ruleMedianAbsLogRatio'])}; mean model {f(s['modelMeanAbsLogRatio'])} vs rule {f(s['ruleMeanAbsLogRatio'])}"
    )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--library", type=Path, default=LIBRARY)
    ap.add_argument("--sensors", type=Path, default=SENSORS)
    ap.add_argument("--recordings", type=Path, default=RECORDINGS)
    ap.add_argument("--lam", type=float, default=None, help="ridge strength (default: the best of the grid by LORO)")
    ap.add_argument("--out", type=Path, default=OUT_DIR / "Steps.json",
                    help="the fitted model (default /position/Steps.json)")
    ap.add_argument("--release", type=Path, default=None,
                    help="also write the model to this release path, e.g. /hackeye-models/Steps-HackEye26.4.11.json: pick the HackEye version "
                    "it ships in. Refuses if the file exists")
    ap.add_argument("--report", type=Path, default=OUT_DIR / "steps_loro.json")
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args()
    if args.release is not None and args.release.exists():
        raise SystemExit(f"refusing to overwrite an existing release file: {args.release} (pick the HackEye version this release ships in, e.g. Steps-HackEye26.4.11.json)")
    ds = build_dataset(args.library, args.sensors, args.recordings)
    if not ds:
        print("no recordings")
        return 1
    grid = (args.lam,) if args.lam is not None else LAMBDAS
    reports = [loro(ds, lam) for lam in grid]
    best = min(reports, key=lambda r: r["summary"]["modelMeanAbsLogRatio"] if r["summary"]["modelMeanAbsLogRatio"] is not None else 9e9)
    for r in reports:
        s = r["summary"]
        print(f"lambda {r['lambda']:8g}: mean |log ratio| model {s['modelMeanAbsLogRatio']:.4f}  median {s['modelMedianAbsLogRatio']:.4f}")
    print()
    print(table(best))
    recs = _recs(ds)
    train = [r for r in recs if not bool(ds["excluded"][ds["rec"] == r][0])]
    fit = fit_all(ds, train, best["lambda"])
    w, b = steps.raw_coefficients(fit)
    doc = steps.make_model(
        fit,
        version=VERSION,
        trainingRecordings=train,
        excludedRecordings=[r for r in recs if r not in train],
        excludedRule=f"names {list(EXCLUDED_NAMES)} and source height <= 1080",
        trainingWindows=int(_train_mask(ds, train).sum()),
        rawCoefficients={n: float(c) for n, c in zip(steps.FEATURES, w, strict=True)},
        rawIntercept=b,
        loro={"lambda": best["lambda"], "perRecording": best["perRecording"], "summary": best["summary"]},
    )
    print("\nraw coefficients (step length m = intercept + sum c * feature):")
    print(f"  intercept {b:+.4f}")
    for n, c in zip(steps.FEATURES, w, strict=True):
        print(f"  {n:12s} {c:+.4f}")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps({"grid": [r["summary"] | {"lambda": r["lambda"]} for r in reports], "best": best}, indent=1))
    if not args.no_write:
        args.out.write_text(json.dumps(doc, indent=1) + "\n")
        print(f"wrote {args.out}")
        if args.release is not None:
            args.release.parent.mkdir(parents=True, exist_ok=True)
            args.release.write_text(args.out.read_text())
            print(f"release {args.release}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
