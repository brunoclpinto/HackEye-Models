"""tools/position: the sensor-only pose evaluation on a tiny synthetic library (v26.4.4, S2)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

import build_steps_dataset as bsd  # noqa: E402
import pose_eval  # noqa: E402
import train_steps  # noqa: E402

SPEED, CAD = 1.4, 1.8


def make_library(root: Path, names: tuple[str, ...] = ("Chest-center-0001", "Head-center-0001")) -> dict[str, Path]:
    """A straight 1.4 m/s walk of 80 s at 1.8 Hz, no GPS, no turning: reference + sensor cache + settings."""
    lib, sens, recs = root / "lib", root / "sensors", root / "recordings"
    for d in (lib, sens, recs):
        d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for k, name in enumerate(names):
        t = np.arange(0.0, 80.5, 0.5)
        (lib / name / "reference").mkdir(parents=True)
        np.savez(
            lib / name / "reference" / "track.npz",
            t=t,
            xy=np.column_stack([SPEED * t, np.zeros_like(t)]),
            headingDeg=np.zeros_like(t),
            heightM=np.full_like(t, 1.3),
            window=np.zeros(len(t), dtype=np.int32),
            scale=np.ones_like(t),
            scaleSource=np.full(len(t), "plane"),
        )
        (lib / name / "reference" / "reference.json").write_text(json.dumps({"settings": {"srcW": 2704, "srcH": 1520}}))
        (lib / name / "run.json").write_text(json.dumps({"request": {"recording": name, "start": 0.0, "end": 80.0}}))
        ta = np.arange(0.0, 81.0, 1 / 200)
        accl = np.zeros((len(ta), 3))
        accl[:, 0] = 9.81 + (2.0 + 0.3 * k) * np.sin(2 * np.pi * CAD * ta) + rng.normal(0, 0.05, len(ta))
        accl[:, 1] = 0.8 * np.sin(np.pi * CAD * ta)
        tg = np.arange(0.0, 81.0, 1 / 400)
        np.savez(
            sens / f"{name}.npz",
            accl=accl,
            accl_t=ta,
            gyro=np.zeros((len(tg), 3)),
            gyro_t=tg,
        )
    return {"library": lib, "sensors": sens, "recordings": recs}


@pytest.fixture
def lib(tmp_path: Path) -> dict[str, Path]:
    return make_library(tmp_path)


def test_load_recording_reads_reference_sensors_and_defaults(lib: dict[str, Path]) -> None:
    rd = bsd.load_recording("Head-center-0001", lib["library"], lib["sensors"], lib["recordings"], bsd.load_cfg())
    assert rd is not None
    assert rd.head is True and rd.user_height_m == pytest.approx(1.78)
    assert len(rd.t_frames) == len(rd.ref_t)
    assert np.nanmedian(rd.cadence) == pytest.approx(CAD, abs=0.1)
    assert not rd.excluded


def test_dataset_rows_are_walking_windows_with_reference_speed(lib: dict[str, Path]) -> None:
    ds = bsd.build_dataset(lib["library"], lib["sensors"], lib["recordings"])
    assert set(ds["rec"]) == {"Chest-center-0001", "Head-center-0001"}
    assert ds["x"].shape[1] == 7
    assert np.nanmedian(ds["ref_speed"]) == pytest.approx(SPEED, rel=0.05)
    assert ds["walking"].sum() > 100


def test_missing_sensors_skip_the_recording(lib: dict[str, Path]) -> None:
    (lib["sensors"] / "Chest-center-0001.npz").unlink()
    ds = bsd.build_dataset(lib["library"], lib["sensors"], lib["recordings"])
    assert set(ds["rec"]) == {"Head-center-0001"}


def test_training_exclusions() -> None:
    assert train_steps.is_excluded("Chest-center-0004", 1520)
    assert train_steps.is_excluded("Head-center-0002", 2160)
    assert train_steps.is_excluded("Chest-center-0002", 1080)
    assert not train_steps.is_excluded("Head-center-0001", 1520)


def test_loro_training_reports_model_and_rule(lib: dict[str, Path]) -> None:
    ds = bsd.build_dataset(lib["library"], lib["sensors"], lib["recordings"])
    rep = train_steps.loro(ds, lam=1.0)
    assert set(rep["perRecording"]) == {"Chest-center-0001", "Head-center-0001"}
    for r in rep["perRecording"].values():
        assert r["modelRatio"] == pytest.approx(1.0, abs=0.12)
        assert r["ruleRatio"] == pytest.approx(0.7 * CAD / SPEED, abs=0.1)  # no GPS: the 0.70 m prior


def test_pose_eval_base_on_a_straight_walk(lib: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "out"
    res = pose_eval.run(
        lib["library"], lib["sensors"], lib["recordings"], out, variants=("base", "learned"), model_path=None
    )
    assert (out / "pose_eval.json").exists()
    for name in ("Chest-center-0001", "Head-center-0001"):
        base: dict[str, Any] = res["recordings"][name]["base"]
        assert base["segments"] > 10
        assert base["headingDeg"] == pytest.approx(0.0, abs=0.5)
        assert base["speedRatio"] == pytest.approx(0.7 * CAD / SPEED, abs=0.1)
        assert base["transM"] == pytest.approx(10 * (SPEED - 0.7 * CAD), abs=1.5)
        learned = res["recordings"][name]["learned"]
        assert learned["speedRatio"] == pytest.approx(1.0, abs=0.15)
    assert res["overall"]["base"]["transM"] is not None
    assert "base" in pose_eval.format_table(res)


def test_fused_variants_run_when_the_filter_exists(lib: dict[str, Path], tmp_path: Path) -> None:
    res = pose_eval.run(
        lib["library"],
        lib["sensors"],
        lib["recordings"],
        tmp_path / "o",
        variants=("base", "fused", "fused+learned", "fused+learned-nogps"),
        model_path=None,
    )
    rec = res["recordings"]["Head-center-0001"]
    if pose_eval.fuse_module() is None:
        assert "fused" not in rec
        return
    for v in ("fused", "fused+learned", "fused+learned-nogps"):
        assert rec[v]["segments"] > 10
        assert rec[v]["headingDeg"] == pytest.approx(0.0, abs=1.0)
    assert rec["fused+learned"]["speedRatio"] == pytest.approx(1.0, abs=0.2)
    assert "fused+learned-nogps" in pose_eval.format_table(res)
