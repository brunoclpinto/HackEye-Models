"""learned/tracking/track_eval.py on a hand-made hazards doc (v26.4.6, S1)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

import extract_obs  # noqa: E402
import track_eval as te  # noqa: E402

from engine.tracking import offline  # noqa: E402

FPS = 6.0
DUR = 14.0
V = 1.2  # the user walks straight ahead: reference (x = V t, y = 0); Lab (x = 0, y = V t), heading 0


def t_of(i: int) -> float:
    return i / FPS


def user(t: float) -> tuple[float, float]:
    return 0.0, V * t  # Lab world


def hz(track: int, cls: str, group: str, moving: bool | None, lab_xy: tuple[float, float], t: float) -> dict[str, Any]:
    ux, uy = user(t)
    return {
        "trackId": track,
        "className": cls,
        "label": cls,
        "group": group,
        "moving": moving,
        "source": "image",
        "role": "none",
        "bearingDeg": 0.0,
        "distanceM": lab_xy[1] - uy,
        "lateralM": lab_xy[0] - ux,
        "depthM": lab_xy[1] - uy,
        "bbox": [0.1, 0.1, 0.2, 0.2],
    }


def wt(wid: str, cls: str, state: str, tid: int | None, imgs: list[int], xy: tuple[float, float], v: tuple[float, float], t: float, innov: float | None = None, static: bool = False) -> dict[str, Any]:
    ux, uy = user(t)
    return {
        "id": wid, "class": cls, "family": cls, "group": "static" if static else "moving", "staticLike": static,
        "state": state, "imageTracks": imgs, "trackId": tid, "x": xy[0], "y": xy[1], "vx": v[0], "vy": v[1],
        "fwd": xy[1] - uy, "right": xy[0] - ux, "speedMps": float(np.hypot(*v)), "sigmaM": 0.2, "innovM": innov,
        "trusted": True, "promoted": False,
    }  # fmt: skip


def scene(
    vel_wt: tuple[float, float] = (0.0, 1.5),
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """A pole (image tracks 5 then 6, two world tracks W1 / W2) and a walker (reference velocity (1.5, 0) = Lab (0, 1.5),
    image tracks 20 then 21 after a 2 s gap, ONE world track W3 that re-identifies it)."""
    frames = []
    pole = (2.0, 15.0)  # Lab world (reference (15, -2))
    for i in range(int(DUR * FPS)):
        t = t_of(i)
        walker = (0.0, 10.0 + 1.5 * t)
        haz: list[dict[str, Any]] = []
        wts: list[dict[str, Any]] = []
        if t < 6:
            haz.append(hz(5, "pole", "static", False, pole, t))
            wts.append(wt("W1", "pole", "seen", 5, [5], pole, (0, 0), t, static=True))
        elif t < 7:
            pass
        elif t < 12:
            haz.append(hz(6, "pole", "static", False, pole, t))
            wts.append(wt("W2", "pole", "seen", 6, [6], pole, (0, 0), t, static=True))
        if 1 <= t < 4:
            haz.append(hz(20, "person", "moving", True, walker, t))
            wts.append(wt("W3", "person", "seen", 20, [20], walker, vel_wt, t))
        elif 4 <= t < 6:
            wts.append(wt("W3", "person", "out-of-view", None, [20], walker, vel_wt, t))
        elif 6 <= t < 12:
            haz.append(hz(21, "person", "moving", True, walker, t))
            wts.append(wt("W3", "person", "seen", 21, [20, 21], walker, vel_wt, t, innov=0.0 if abs(t - 6) < 0.1 else None))
        frames.append({"t": t, "ego": {"speedMps": V, "scale": 1.0}, "hazards": haz, "worldTracks": wts})
    pose = np.array([[0.0, V * f["t"], 0.0] for f in frames])
    ref_t = np.arange(0.0, DUR + 1, 0.5)
    return {"frames": frames}, pose, np.stack([ref_t, V * ref_t], axis=1)


def run(vel_wt: tuple[float, float] = (0.0, 1.5)) -> dict[str, Any]:
    doc, pose, ref = scene(vel_wt)
    obs = extract_obs.extract_doc(doc, pose, np.array([f["t"] for f in doc["frames"]]))
    lab_arrays = offline.build_tracks_ref(obs, ref[:, 0], np.stack([ref[:, 1], np.zeros(len(ref))], axis=1), np.zeros(len(ref)))
    acc = te.Acc()

    class Z:  # the npz interface of Labels
        files = list(lab_arrays)

        def __getitem__(self, k: str) -> Any:
            return lab_arrays[k]

    acc.add(obs, te.Labels(Z()))
    return acc.summary()


def test_labels_of_the_scene() -> None:
    doc, pose, ref = scene()
    obs = extract_obs.extract_doc(doc, pose, np.array([f["t"] for f in doc["frames"]]))
    lab = offline.build_tracks_ref(obs, ref[:, 0], np.stack([ref[:, 1], np.zeros(len(ref))], axis=1), np.zeros(len(ref)))
    assert sorted(lab["objClass"].tolist()) == ["person", "pole"]  # the two pole tracks and the two walker tracks link
    assert len(lab["segTrack"]) == 4


def test_identity_and_static_speed() -> None:
    s = run()
    assert s["worldTracks"]["total"] == 3 and s["worldTracks"]["matched"] == 3
    ident = s["identity"]
    assert ident["worldTracksPerObject"]["objects"] == 2
    assert ident["worldTracksPerObject"]["mean"] == 1.5  # the pole is split in W1 / W2, the walker is one track
    assert ident["worldTracksPerObject"]["fragmentedShare"] == 0.5
    assert ident["objectsPerWorldTrack"]["mergedShare"] == 0.0
    assert ident["idSwitches"]["n"] == 0
    assert s["staticSpeed"]["medianMps"] == 0.0


def test_reid_error_is_zero_for_the_exact_track_and_grows_with_a_wrong_velocity() -> None:
    exact = run()["reid"]
    assert exact["n"] == 1 and exact["correctShare"] == 1.0
    assert exact["errMedianM"] < 0.15
    stalled = run(vel_wt=(0.0, 0.0))["reid"]  # predicted still over the gap: off by the speed x the last frame step
    assert stalled["n"] == 1
    assert abs(stalled["errMedianM"] - 1.5 / FPS) < 0.02


def test_prediction_errors_follow_the_velocity() -> None:
    good = run()["prediction"]
    bad = run(vel_wt=(0.0, 0.0))["prediction"]
    assert good["model"] == "constant-velocity"
    g, b = good["movers/all"]["2s"], bad["movers/all"]["2s"]
    assert g["n"] > 5
    assert g["fdeMedianM"] < 0.3
    assert abs(b["fdeMedianM"] - 3.0) < 0.4  # standing still while the walker covers 1.5 m/s x 2 s
    assert good["statics/all"]["2s"]["fdeMedianM"] < 0.1
    assert len(good["movers/all"]["fde2sBands"]) == 5


def test_hazards_json_and_cli(tmp_path: Path) -> None:
    doc, pose, ref = scene()
    cdir = tmp_path / "c1"
    cdir.mkdir()
    (cdir / "hazards.json").write_text(json.dumps(doc))
    np.savez(cdir / "worldmap.npz", pose=pose, t=np.array([f["t"] for f in doc["frames"]]))
    obs = te.load_obs(cdir)
    lab = offline.build_tracks_ref(obs, ref[:, 0], np.stack([ref[:, 1], np.zeros(len(ref))], axis=1), np.zeros(len(ref)))
    lab["meta"] = np.array("{}")
    np.savez(tmp_path / "lab.npz", **lab)
    out = tmp_path / "o.json"
    assert te.main(["--hazards", str(cdir), "--labels", str(tmp_path / "lab.npz"), "--json", str(out)]) == 0
    assert json.loads(out.read_text())["run"]["worldTracks"]["matched"] == 3


def test_pred_path_points_replace_constant_velocity() -> None:
    doc, pose, ref = scene((0.0, 0.0))
    obs = extract_obs.extract_doc(doc, pose, np.array([f["t"] for f in doc["frames"]]))
    n = len(obs["wFrame"])
    obs["wPred"] = np.tile(np.array([[1.5, 0.0], [3.0, 0.0], [4.5, 0.0]]), (n, 1, 1))  # the walker's true path, ego fwd
    lab = offline.build_tracks_ref(obs, ref[:, 0], np.stack([ref[:, 1], np.zeros(len(ref))], axis=1), np.zeros(len(ref)))

    class Z:
        files = list(lab)

        def __getitem__(self, k: str) -> Any:
            return lab[k]

    acc = te.Acc()
    acc.add(obs, te.Labels(Z()))
    s = acc.summary()["prediction"]
    assert s["model"] == "predPath"
    assert s["movers/all"]["2s"]["fdeMedianM"] < 0.1


def test_hazards_pred_path_becomes_w_pred_with_nan_rows() -> None:
    """v26.4.6 S3: a learned run's ``predPath`` (ego positions after 1 / 2 / 3 s) is read as displacements; rows
    without one are NaN and fall back to constant velocity in the score."""
    doc, pose, ref = scene((0.0, 1.5))
    for fr in doc["frames"]:
        for w in fr["worldTracks"]:
            if w["id"] == "W3":
                w["predPath"] = [{"s": s, "fwd": w["fwd"] + 1.5 * s, "right": w["right"], "sigmaM": 1.0} for s in (1, 2, 3)]
    obs = extract_obs.extract_doc(doc, pose, np.array([f["t"] for f in doc["frames"]]))
    assert obs["wPred"].shape == (len(obs["wFrame"]), 3, 2)
    w3 = obs["wId"] == "W3"
    assert np.allclose(obs["wPred"][w3][:, 1], [3.0, 0.0], atol=1e-4)
    assert np.isnan(obs["wPred"][~w3]).all()
    plain = extract_obs.extract_doc(scene()[0], pose, np.array([f["t"] for f in doc["frames"]]))
    assert "wPred" not in plain
