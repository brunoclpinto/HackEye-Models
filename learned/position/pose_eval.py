"""Sensor-only pose evaluation against the library references (v26.4.4, S2). No GPU, no Lab run.

    learned/position/run.sh pose_eval.py [--model /hackeye-models/Steps-HackEye26.4.4.json] [--only Head-center-0001 ...]

Per library recording with a sensor cache, the pose of five variants is scored with ``relative_pose_errors`` (10 s
segments, 5 s step) against the reference track:

  base                  today's heading (gyro + slow GPS course) x today's speed (cadence x gps / prior step length)
  learned               the same heading with the learned speed (``engine.position.steps``)
  fused                 ``engine.position.fuse`` with today's speed
  fused+learned         ``fuse`` with the learned speed
  fused+learned-nogps   the same without any GPS (the phone without a fix)

The learned speed comes from ``--model`` when given, else from a leave-one-recording-out fit (the recording itself is
never in its own model; an excluded one gets the fit on all training recordings). The pose is integrated at the
reference keyframe times (2 fps) as the pass's world memory does (``DeadReckoner``: speed x dt along the mean heading,
the last speed held 5 s). Output: a table and ``<out>/pose_eval.json``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))
sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd"))))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_steps_dataset as bsd  # noqa: E402
import train_steps  # noqa: E402

from engine.core.pose import DeadReckoner  # noqa: E402
from engine.core.paths import find_common_dir  # noqa: E402
from engine.position import steps  # noqa: E402
from engine.reference import lab_pose_to_reference, relative_pose_errors  # noqa: E402

__all__ = ["format_table", "fuse_module", "main", "run"]

ALL_VARIANTS = ("base", "learned", "fused", "fused+learned", "fused+learned-nogps")
_GPS_KEYS = ("gps", "gps_t", "gps_fix", "gps_dop", "gps_utc")
FOCUS = ("Chest-center-0004", "Head-center-0001")


def fuse_module() -> ModuleType | None:
    try:
        return importlib.import_module("engine.position.fuse")
    except ImportError:
        return None


def _dead_reckon(t: np.ndarray[Any, Any], speed: np.ndarray[Any, Any], heading_deg: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """(N, 3) x east, y north, heading as the pass's world memory integrates them; ``speed`` nan = unknown (held 5 s)."""
    dr = DeadReckoner(5.0)
    out = np.zeros((len(t), 3))
    for i in range(len(t)):
        dt = 0.0 if i == 0 else float(t[i] - t[i - 1])
        sp = float(speed[i]) if np.isfinite(speed[i]) else None
        dr.advance(float(t[i]), dt, sp, float(heading_deg[i]))
        out[i] = (dr.x, dr.y, float(heading_deg[i]))
    return out


def _score(rd: bsd.RecordingData, pose: np.ndarray[Any, Any]) -> dict[str, Any]:
    lab_xy, lab_h = lab_pose_to_reference(pose)
    return relative_pose_errors(rd.ref_t, rd.ref_xy, rd.ref_heading, lab_xy, lab_h, 10.0, 5.0)


def _fused_pose(
    fuse: ModuleType, rd: bsd.RecordingData, speed: np.ndarray[Any, Any], gps: bool
) -> np.ndarray[Any, Any]:
    sens = rd.sensors if gps else {k: v for k, v in rd.sensors.items() if k not in _GPS_KEYS}
    o = fuse.run(rd.t_frames, sens, rd.cadence, rd.stationary, speed, None)
    h = np.degrees(np.unwrap(np.radians(np.asarray(o["headingDeg"], dtype=np.float64))))
    return np.column_stack([o["x"], o["y"], h])


def _summary(pe: dict[str, Any]) -> dict[str, Any]:
    return {k: pe[k] for k in ("segments", "transM", "headingDeg", "speedRatio")}


def _median(v: list[float | None]) -> float | None:
    got = [x for x in v if x is not None]
    return float(np.median(got)) if got else None


def run(
    library: Path,
    sensors_dir: Path,
    recordings_dir: Path,
    out_dir: Path,
    variants: tuple[str, ...] = ALL_VARIANTS,
    model_path: Path | None = None,
    names: list[str] | None = None,
    lam: float = 10.0,
) -> dict[str, Any]:
    cfg = bsd.load_cfg()
    todo = names if names is not None else sorted(p.name for p in library.iterdir() if (p / "reference").is_dir())
    rds = [rd for n in todo if (rd := bsd.load_recording(n, library, sensors_dir, recordings_dir, cfg)) is not None]
    fuse = fuse_module()
    want_fused = [v for v in variants if v.startswith("fused")]
    if want_fused and fuse is None:
        print("engine.position.fuse is not available: the fused variants are skipped", file=sys.stderr)
    fixed = steps.load_model(model_path) if model_path is not None else None
    ds: dict[str, np.ndarray[Any, Any]] = {}
    if fixed is None and any("learned" in v for v in variants):
        rows = [bsd.recording_rows(rd) for rd in rds]
        ds = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]} if rows else {}
    train = [rd.name for rd in rds if not rd.excluded]
    res: dict[str, Any] = {"recordings": {}, "variants": list(variants), "model": str(model_path) if model_path else f"LORO lambda={lam}"}
    pooled: dict[str, dict[str, list[Any]]] = {v: {"trans": [], "head": [], "speed": []} for v in variants}
    for rd in rds:
        if fixed is not None:
            model: dict[str, Any] | None = fixed
        elif ds:
            others = [r for r in train if r != rd.name]
            model = steps.make_model(train_steps.fit_all(ds, others, lam)) if others else None
        else:
            model = None
        x = steps.window_features(rd.sensors, rd.t_frames, rd.cadence, rd.user_height_m, rd.head)
        v_rule, step_info = bsd.rule_speed(rd)
        v_learn = steps.walking_speed(model, x, rd.stationary) if model is not None else None
        poses: dict[str, np.ndarray[Any, Any]] = {}
        if "base" in variants:
            poses["base"] = _dead_reckon(rd.ref_t, v_rule, rd.heading_gps)
        if "learned" in variants and v_learn is not None:
            poses["learned"] = _dead_reckon(rd.ref_t, v_learn, rd.heading_gps)
        if fuse is not None:
            if "fused" in variants:
                poses["fused"] = _fused_pose(fuse, rd, steps.fill_speed(rd.ref_t, v_rule), True)
            if v_learn is not None:
                if "fused+learned" in variants:
                    poses["fused+learned"] = _fused_pose(fuse, rd, steps.fill_speed(rd.ref_t, v_learn), True)
                if "fused+learned-nogps" in variants:
                    poses["fused+learned-nogps"] = _fused_pose(fuse, rd, steps.fill_speed(rd.ref_t, v_learn), False)
        per: dict[str, Any] = {"excluded": rd.excluded, "ruleStep": step_info}
        for v, pose in poses.items():
            pe = _score(rd, pose)
            per[v] = _summary(pe)
            pooled[v]["trans"] += pe["transErrM"]
            pooled[v]["head"] += pe["headingErrDeg"]
            pooled[v]["speed"] += pe["speedRatios"]
        res["recordings"][rd.name] = per
    res["overall"] = {
        v: {
            "segments": len(p["trans"]),
            "transM": _median(p["trans"]),
            "headingDeg": _median(p["head"]),
            "speedRatio": _median(p["speed"]),
        }
        for v, p in pooled.items()
        if p["trans"]
    }
    res["overallTraining"] = {
        v: _median([r[v]["transM"] for n, r in res["recordings"].items() if v in r and not r["excluded"]])
        for v in res["overall"]
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pose_eval.json").write_text(json.dumps(res, indent=1))
    return res


def format_table(res: dict[str, Any]) -> str:
    vs = [v for v in res["variants"] if v in res["overall"]]

    def cell(d: dict[str, Any] | None) -> str:
        if not d or d["transM"] is None:
            return f"{'-':^22s}"
        return f"{d['transM']:6.2f} {d['headingDeg']:6.2f} {d['speedRatio'] if d['speedRatio'] is not None else float('nan'):6.3f}  "

    lines = [f"model: {res['model']}   cells: translation m / heading deg / speed ratio (medians over 10 s segments)"]
    lines.append(f"{'recording':20s}" + "".join(f"{v:^22s}" for v in vs))
    for n, r in res["recordings"].items():
        lines.append(f"{n + ('*' if r['excluded'] else ''):20s}" + "".join(cell(r.get(v)) for v in vs))
    lines.append(f"{'ALL (pooled)':20s}" + "".join(cell(res["overall"].get(v)) for v in vs))
    lines.append("* excluded from the speed model's training")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--library", type=Path, default=bsd.LIBRARY)
    ap.add_argument("--sensors", type=Path, default=bsd.SENSORS)
    ap.add_argument("--recordings", type=Path, default=bsd.RECORDINGS)
    ap.add_argument("--out", type=Path, default=bsd.OUT_DIR)
    ap.add_argument("--model", type=Path, default=None, help="a steps json (default: leave-one-recording-out fits)")
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--variants", nargs="*", default=list(ALL_VARIANTS))
    args = ap.parse_args()
    lam = args.lam
    if lam is None:
        cfg_path = Path("/hackeye-models/Steps-HackEye26.4.4.json")
        lam = float(json.loads(cfg_path.read_text()).get("lambda", 10.0)) if cfg_path.exists() else 10.0
    res = run(args.library, args.sensors, args.recordings, args.out, tuple(args.variants), args.model, args.only, lam)
    print(format_table(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
