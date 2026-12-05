"""tools/tracking: labels reader, replay, dataset building, the two trainers and the weights file, on synthetic data (v26.4.6, S2).

CPU only, tiny sizes; the real training runs in the GPU container (``learned/tracking/run.sh --gpu train.py``)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))

import assoc as assoc_mod  # noqa: E402
import dataset as ds  # noqa: E402
import predict as pred_mod  # noqa: E402
import replay as rp  # noqa: E402
from labels_io import Labels  # noqa: E402

from engine.worldtracks import learned  # noqa: E402

FPS = 6.0
N = 90


def make_obs() -> dict[str, Any]:
    """The user walks north at 1.2 m/s (Lab pose); a pole stands 12 m ahead, a person crosses from the left (image tracks 1 / 2)."""
    t = np.arange(N) / FPS
    pose = np.stack([np.zeros(N), 1.2 * t, np.zeros(N)], axis=1)
    rows: dict[str, list[Any]] = {k: [] for k in ("hFrame", "hTrack", "hClass", "hLabel", "hGroup", "hMoving", "hDistance", "hLateral", "hDepth", "hBbox")}
    for i in range(N):
        for tid, cls, grp, mov, wx, wy in ((1, "pole", "static", 0, 1.0, 15.0), (2, "person", "moving", 1, -4.0 + 1.0 * t[i], 8.0)):
            rows["hFrame"].append(i)
            rows["hTrack"].append(tid)
            rows["hClass"].append(cls)
            rows["hLabel"].append(cls)
            rows["hGroup"].append(grp)
            rows["hMoving"].append(mov)
            rows["hDistance"].append(wy - pose[i, 1])
            rows["hLateral"].append(wx)
            rows["hDepth"].append(wy - pose[i, 1])
            rows["hBbox"].append([0.1, 0.2, 0.2, 0.5])
    obs: dict[str, Any] = {
        "t": t,
        "pose": pose,
        "hFrame": np.array(rows["hFrame"], np.int32),
        "hTrack": np.array(rows["hTrack"], np.int32),
        "hClass": np.array(rows["hClass"], "U40"),
        "hLabel": np.array(rows["hLabel"], "U40"),
        "hGroup": np.array(rows["hGroup"], "U40"),
        "hMoving": np.array(rows["hMoving"], np.int8),
        "hDistance": np.array(rows["hDistance"], np.float32),
        "hLateral": np.array(rows["hLateral"], np.float32),
        "hDepth": np.array(rows["hDepth"], np.float32),
        "hBbox": np.array(rows["hBbox"], np.float32),
        "hFlags": np.zeros(len(rows["hFrame"]), np.uint8),
        "meta": np.array(json.dumps({"settings": {"laneHalfWidthM": 0.6, "hfovDeg": 118.0}, "worldTracksSettings": {}})),
    }
    return obs


def make_labels(tmp: Path) -> Labels:
    """Two label objects in a reference world where the user walks along +x: a static pole and a person walking at 1 m/s along +y."""
    t = np.arange(N) / FPS
    ref_pose = np.stack([1.2 * t, np.zeros(N), np.zeros(N)], axis=1)  # heading 0 = +x = forward
    s_obj = np.r_[np.zeros(N, np.int32), np.ones(N, np.int32)]
    s_frame = np.r_[np.arange(N), np.arange(N)].astype(np.int32)
    sx = np.r_[np.full(N, 15.0), np.full(N, 8.0)].astype(np.float32)
    sy = np.r_[np.full(N, -1.0), 4.0 - 1.0 * t].astype(np.float32)  # +y is left: the person walks to the right (-y)
    z = {
        "format": np.array("tracks-ref-v1"),
        "frameT": t,
        "refPose": ref_pose,
        "objStatic": np.array([True, False]),
        "sObj": s_obj,
        "sFrame": s_frame,
        "sX": sx,
        "sY": sy,
        "segTrack": np.array([1, 2], np.int32),
        "segObj": np.array([0, 1], np.int32),
        "segFrame0": np.array([0, 0], np.int32),
        "segFrame1": np.array([N - 1, N - 1], np.int32),
    }
    p = tmp / "lab.npz"
    np.savez(p, **z)
    return Labels(p)


def test_labels_object_and_displacement(tmp_path: Path) -> None:
    lab = make_labels(tmp_path)
    assert lab.obj_of(1, 10) == 0 and lab.obj_of(2, 10) == 1 and lab.obj_of(3, 10) == -1 and lab.obj_of(1, N + 5) == -1
    d, ok = lab.displacement(0, 10, (1.0, 2.0, 3.0))
    assert ok.all() and np.allclose(d, 0.0)
    d, ok = lab.displacement(1, 10, (1.0, 2.0, 3.0))  # walking -y while heading is +x: right = +1 m/s
    assert ok.all() and np.allclose(d[:, 0], 0.0, atol=1e-5) and np.allclose(d[:, 1], [1.0, 2.0, 3.0], atol=1e-4)
    _, ok = lab.displacement(1, N - 8, (1.0, 2.0, 3.0))  # the object ends before 2 s
    assert ok.tolist() == [True, False, False]


def test_replay_rule_and_obs_like() -> None:
    obs = make_obs()
    rows = rp.replay(obs, rp.make_tracker(obs, {"model": "rule"}))
    assert len(rows) == N and {r["class"] for fr in rows for r in fr} == {"pole", "person"}
    like = rp.to_obs_like(obs, rows, "rule")
    assert "wPred" not in like and len(like["wFrame"]) == sum(len(fr) for fr in rows) and like["wFwd"].dtype == np.float32
    assert json.loads(str(like["meta"]))["replay"] == "rule"


def test_dataset_samples_and_shapes(tmp_path: Path) -> None:
    obs, lab = make_obs(), make_labels(tmp_path)
    d = ds.build(obs, lab, lambda _i: None)
    assert d["aX"].shape[1] == learned.ASSOC_DIM and d["pX"].shape[1] == learned.PRED_DIM and len(d["pBase"]) > 20
    assert d["pY"].shape == (len(d["pBase"]), 3, 2) and d["pOk"][:, 0].any()
    st = d["pStatic"]
    assert st.any() and (~st).any()
    assert np.abs(d["pY"][st][d["pOk"][st]]).max() < 1e-4  # a static object does not move
    # the person's target is the label displacement (1 m/s to the right), the baseline the tracker's own velocity
    mv = (~st) & d["pOk"][:, 0]
    assert np.median(d["pY"][mv][:, 0, 1]) == pytest.approx(1.0, abs=0.05)


def test_trainers_weights_file_and_learned_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    n = 600
    x = rng.normal(size=(n, learned.ASSOC_DIM)).astype(np.float32)
    y = (x[:, 0] + 0.1 * rng.normal(size=n) > 0).astype(np.uint8)  # learnable from one feature
    msgs: list[str] = []
    anet, a_mu, a_sd, hist = assoc_mod.fit(x, y, x[:200], y[:200], "cpu", 30, msgs.append, batch=64)
    assert hist[-1]["valAuc"] > 0.9 and hist[-1]["valLoss"] < hist[0]["valLoss"]
    px = rng.normal(size=(n, learned.PRED_DIM)).astype(np.float32)
    base = rng.normal(size=(n, 6)).astype(np.float32)
    target = base.reshape(n, 3, 2) + 0.5  # a constant offset to learn
    d = {"x": px, "base": base, "y": target.astype(np.float32), "ok": np.ones((n, 3), bool), "static": rng.random(n) < 0.5}
    pnet, p_mu, p_sd, ph = pred_mod.fit(d, d, "cpu", 25, msgs.append, batch=64)
    assert ph[-1]["valMeanErrM"] < ph[0]["valMeanErrM"] and ph[-1]["valMeanErrM"] < 0.6 * ph[-1]["valCvMeanErrM"]
    err = pred_mod.errors(pnet, p_mu, p_sd, d)
    assert err["movers"]["2s"]["netMeanM"] < err["movers"]["2s"]["cvMeanM"]
    aw, ab = assoc_mod.export(anet)
    pw, pb = pred_mod.export(pnet)
    path = tmp_path / "Tracks-test.pt"
    learned.write_weights(path, (aw, ab, a_mu, a_sd), (pw, pb, p_mu, p_sd), {"assocMinP": 0.4, "assocPreGateChi2": 25.0})
    head = learned.load_head(path)
    assert head.assoc_min_p == 0.4 and head.pre_gate == 25.0
    # the numpy inference is the torch model
    import torch

    with torch.no_grad():
        want = anet(torch.from_numpy((x[:5] - a_mu) / a_sd)).sigmoid().numpy()
    assert np.allclose(head.assoc_prob(x[:5]), want, atol=1e-5)
    disp, sig = head.predict(px[:5], base[:5])
    with torch.no_grad():
        o = pnet(torch.from_numpy((px[:5] - p_mu) / p_sd)).numpy()
    assert np.allclose(disp, base[:5].reshape(5, 3, 2) + o[:, :6].reshape(5, 3, 2), atol=1e-4) and (sig > 0).all()
    # a learned replay with those weights writes predPath and the obs-like file carries wPred
    monkeypatch.setenv("HACKEYE_TRACKS_WEIGHTS", str(path))  # the conftest points it at nothing
    obs = make_obs()
    wt = rp.make_tracker(obs, {"model": "learned", "learnedWeights": str(path)})
    assert wt.head is not None
    rows = rp.replay(obs, wt)
    like = rp.to_obs_like(obs, rows, "learned")
    assert like["wPred"].shape == (len(like["wFrame"]), 3, 2) and np.isfinite(like["wPred"]).any()
