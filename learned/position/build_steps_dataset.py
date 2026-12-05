"""Training data of the learned walking speed (v26.4.4, S2): sensors + library reference per recording.

    learned/position/run.sh build_steps_dataset.py [--out /position/steps_dataset.npz]

Per library recording (``<library>/<rec>/reference/track.npz`` + ``<library>/<rec>/run.json`` for the run start), the
sensor cache (``<sensors>/<rec>.npz``, ``sensors.extract`` format) and the recording settings
(``<recordings>/<rec>.json``; the camera location falls back to the name hint, the user height to the Lab default
``body.defaultUserHeightM``): the sensor series of the collision pass at the reference keyframe times, the 2 s window
features (``engine.position.steps``), the reference speed over the same window and today's rule speed. A recording
without a library reference or a usable sensor cache is skipped.
"""

from __future__ import annotations

import argparse
import json
import re
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))
sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd"))))

from engine.core.paths import find_common_dir  # noqa: E402
from engine.egosignals import gpmf, imu, series  # noqa: E402
from engine.position import steps  # noqa: E402

# the Lab library / sensors / settings, inside the container (run.sh mounts /media/reference, /debug (HackEye debug/, ro) and /position)
LIBRARY = Path("/media/reference")
SENSORS = Path("/debug/lab/sensors")
RECORDINGS = Path("/debug/lab/recordings")
OUT_DIR = Path("/position")  # run.sh: ~/media/hackeye-models/learned/position (rw)

# Flagged in the v26.4.0 issues: scale doubt (Chest-center-0004), suspect scale (Head-center-0002); 1080p reads ~10% short.
EXCLUDED_NAMES = ("Chest-center-0004", "Head-center-0002")
MIN_REF_SPEED = 0.3  # m/s: below it the reference says standing and the row is no walking window
_NAME = re.compile(r"^(Chest|Head)-", re.IGNORECASE)


def is_excluded(name: str, src_h: int) -> bool:
    return name in EXCLUDED_NAMES or src_h <= 1080


def load_cfg() -> dict[str, Any]:
    """``ego`` and ``body`` of ``common/config/collision.json`` (read directly, not through the test-patched loader)."""
    doc: dict[str, Any] = json.loads((find_common_dir() / "config" / "collision.json").read_text())
    return {"ego": doc["ego"], "body": doc["body"]}


@dataclass
class RecordingData:
    name: str
    ref_t: np.ndarray[Any, Any]  # keyframe times, seconds from the run start
    t_frames: np.ndarray[Any, Any]  # the same on the recording's sensor time line
    ref_xy: np.ndarray[Any, Any]
    ref_heading: np.ndarray[Any, Any]
    carried: np.ndarray[Any, Any]  # bool, the reference scale is carried (unanchored) at that keyframe
    src_h: int
    sensors: dict[str, Any]  # cropped
    sser: dict[str, Any]
    cadence: np.ndarray[Any, Any]
    stationary: np.ndarray[Any, Any]
    heading_gps: np.ndarray[Any, Any]
    head: bool
    user_height_m: float
    excluded: bool
    ego_cfg: dict[str, Any]


def _settings(name: str, recordings_dir: Path, body: dict[str, Any]) -> tuple[bool, float]:
    stored: dict[str, Any] = {}
    try:
        stored = json.loads((recordings_dir / f"{name}.json").read_text())
    except (OSError, ValueError):
        pass
    m = _NAME.match(name)
    location = stored.get("cameraLocation") or (m.group(1).lower() if m else body.get("defaultCameraLocation", "chest"))
    height = stored.get("userHeightM")
    return location == "head", float(height if height is not None else body["defaultUserHeightM"])


def load_recording(
    name: str, library: Path, sensors_dir: Path, recordings_dir: Path, cfg: dict[str, Any]
) -> RecordingData | None:
    rdir = library / name
    try:
        with np.load(rdir / "reference" / "track.npz") as z:
            ref_t = np.asarray(z["t"], dtype=np.float64)
            ref_xy = np.asarray(z["xy"], dtype=np.float64)
            ref_h = np.asarray(z["headingDeg"], dtype=np.float64)
            carried = np.asarray(z["scaleSource"]) == "carried"
    except (OSError, KeyError, ValueError):
        return None
    sens = gpmf.load(sensors_dir / f"{name}.npz")
    if not sens:
        return None
    try:
        start = float(json.loads((rdir / "run.json").read_text())["request"].get("start", 0.0))
    except (OSError, ValueError, KeyError):
        start = 0.0
    try:
        src_h = int(json.loads((rdir / "reference" / "reference.json").read_text())["settings"]["srcH"])
    except (OSError, ValueError, KeyError):
        src_h = 0
    ego = cfg["ego"]
    t_frames = start + ref_t
    sser = series.sensor_series(sens, None, t_frames, ego, 100.0)
    if sser is None:
        return None
    stat = np.asarray(sser["stat_imu"], dtype=bool)
    series.sensor_heading(sser, stat, ego)
    head, height = _settings(name, recordings_dir, cfg["body"])
    return RecordingData(
        name=name,
        ref_t=ref_t,
        t_frames=t_frames,
        ref_xy=ref_xy,
        ref_heading=ref_h,
        carried=carried,
        src_h=src_h,
        sensors=sser["s"],
        sser=sser,
        cadence=np.asarray(sser["cad"], dtype=np.float64),
        stationary=stat,
        heading_gps=np.asarray(sser["heading_gps"], dtype=np.float64),
        head=head,
        user_height_m=height,
        excluded=is_excluded(name, src_h),
        ego_cfg=ego,
    )


def rule_speed(rd: RecordingData) -> tuple[np.ndarray[Any, Any], dict[str, Any]]:
    """Today's speed per frame (nan = unknown cadence; 0 standing) and its step-length info: ``gps_step_length`` (the
    pass's ``ego.stepLength`` "auto") when the recording has a usable GPS, else ``ego.priorStepLengthM``."""
    ego = rd.ego_cfg
    gst = imu.gps_step_length(
        rd.sser["s"],
        rd.t_frames,
        rd.cadence,
        rd.stationary,
        {**(ego.get("gps") or {}), **(ego.get("stepLength") or {})},
    )
    step = float(gst["stepM"]) if gst is not None else float(ego["priorStepLengthM"])
    v = np.where(rd.stationary, 0.0, rd.cadence * step)
    return v, {"stepM": step, "source": "gps" if gst is not None else "prior"}


def reference_speed(t: np.ndarray[Any, Any], xy: np.ndarray[Any, Any], carried: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Reference path length over ``(t - WINDOW_S, t]`` / its duration per keyframe; nan before a full window or when the
    window holds an unanchored (``carried``) keyframe."""
    cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    ccar = np.concatenate([[0], np.cumsum(carried.astype(int))])
    out = np.full(len(t), np.nan)
    for k in range(len(t)):
        j = int(np.searchsorted(t, t[k] - steps.WINDOW_S - 1e-6))
        dur = t[k] - t[j]
        if dur < 0.9 * steps.WINDOW_S or ccar[k + 1] - ccar[j] > 0:
            continue
        out[k] = (cum[k] - cum[j]) / dur
    return out


def recording_rows(rd: RecordingData) -> dict[str, np.ndarray[Any, Any]]:
    x = steps.window_features(rd.sensors, rd.t_frames, rd.cadence, rd.user_height_m, rd.head)
    ref_v = reference_speed(rd.ref_t, rd.ref_xy, rd.carried)
    rule_v, _ = rule_speed(rd)
    walking = np.isfinite(x).all(axis=1) & ~rd.stationary & (ref_v >= MIN_REF_SPEED)
    n = len(rd.ref_t)
    return {
        "rec": np.full(n, rd.name),
        "t": rd.ref_t,
        "x": x,
        "ref_speed": ref_v,
        "rule_speed": rule_v,
        "stationary": rd.stationary,
        "walking": walking,
        "excluded": np.full(n, rd.excluded),
        "ref_xy": rd.ref_xy,
    }


def build_dataset(
    library: Path = LIBRARY,
    sensors_dir: Path = SENSORS,
    recordings_dir: Path = RECORDINGS,
    names: list[str] | None = None,
) -> dict[str, np.ndarray[Any, Any]]:
    """Rows of every library recording with a usable sensor cache (all keyframes; ``walking`` marks the training rows),
    concatenated in recording order."""
    cfg = load_cfg()
    todo = names if names is not None else sorted(p.name for p in library.iterdir() if (p / "reference").is_dir())
    parts: list[dict[str, np.ndarray[Any, Any]]] = []
    for name in todo:
        rd = load_recording(name, library, sensors_dir, recordings_dir, cfg)
        if rd is None:
            print(f"skip {name}: no reference or usable sensors", file=sys.stderr)
            continue
        parts.append(recording_rows(rd))
    if not parts:
        return {}
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--library", type=Path, default=LIBRARY)
    ap.add_argument("--sensors", type=Path, default=SENSORS)
    ap.add_argument("--recordings", type=Path, default=RECORDINGS)
    ap.add_argument("--out", type=Path, default=OUT_DIR / "steps_dataset.npz")
    args = ap.parse_args()
    ds = build_dataset(args.library, args.sensors, args.recordings)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **ds)  # type: ignore[arg-type]
    recs = list(dict.fromkeys(ds["rec"].tolist()))
    for r in recs:
        m = ds["rec"] == r
        print(f"{r:20s} rows {int(m.sum()):5d}  walking {int(ds['walking'][m].sum()):5d}  excluded {bool(ds['excluded'][m][0])}")
    print(f"wrote {args.out}: {len(ds['rec'])} rows, {int(ds['walking'].sum())} walking windows, {len(recs)} recordings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
