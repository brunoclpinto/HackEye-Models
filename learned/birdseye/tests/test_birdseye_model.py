"""tools/birdseye: the refiner model, the threshold rule, the scores from counts, training and evaluation (v26.4.5, S2)."""

from __future__ import annotations

import argparse
import json
import os
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))

import evaluate as ev  # noqa: E402
import train as tr  # noqa: E402
from engine.birdseye import net as bm  # noqa: E402
from engine import reference as ref  # noqa: E402

FWD, _ = bm.ego_axes()
BAND = bm.band_index(FWD)
SMALL = (6, 8, 10, 12)


def shard(root: Path, name: str, n: int = 8, seed: int = 0) -> None:
    """A synthetic shard: the reference ``y`` is a few object blobs on a surface floor (unknown in the far corners), the
    online kind channels are ``y`` with noise, the other channels are random."""
    rng = np.random.default_rng(seed)
    y = np.full((n, 200, 200), bm.SURFACE, dtype=np.uint8)
    y[:, :, :20] = bm.UNKNOWN
    for i in range(n):
        r, c = rng.integers(20, 150, 2)
        y[i, r : r + 20, c : c + 20] = bm.OBJECT
    online = y.copy()
    flip = rng.random(y.shape) < 0.1
    online[flip] = rng.choice([bm.UNKNOWN, bm.SURFACE, bm.OBJECT], size=int(flip.sum()))
    x = rng.integers(0, 255, (n, bm.STACK_CH, 200, 200)).astype(np.uint8)
    x[:, 0] = (online == bm.UNKNOWN) * 255
    x[:, 1] = (online == bm.SURFACE) * 255
    x[:, 2] = (online == bm.OBJECT) * 255
    np.savez_compressed(root / f"{name}.npz", x=x, y=y, t=np.arange(n) * 0.5)


def dataset(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    for k, name in enumerate(("a", "b", "c")):
        shard(root, name, seed=k)
    (root / "manifest.json").write_text(json.dumps({"splits": {"train": ["a", "b"], "val": ["c"], "test": ["c"]}}))
    return root


# ---- model ------------------------------------------------------------------------------------------------------------


def test_shapes_heads_and_size() -> None:
    net = bm.BirdsEyeNet()
    x = torch.rand(2, bm.IN_CH, 200, 200)
    out = net(x)
    assert out.shape == (2, 3, 200, 200)
    pk, po = bm.probabilities(out)
    assert pk.shape == po.shape == (2, 200, 200) and 0 <= float(pk.min()) and float(po.max()) <= 1
    assert 0.5e6 < net.n_params() < 2.5e6
    assert bm.BirdsEyeNet(widths=SMALL)(x[:1]).shape == (1, 3, 200, 200)  # not a multiple of 8 either way: padded and cropped


def test_to_input_appends_the_coordinate_channels_and_scales_uint8() -> None:
    x = torch.full((1, bm.STACK_CH, 200, 200), 255, dtype=torch.uint8)
    z = bm.to_input(x)
    assert z.shape == (1, bm.IN_CH, 200, 200) and float(z[0, 0, 0, 0]) == 1.0
    assert float(z[0, 18, 0, 0]) == pytest.approx(20.0 / 20.0) and float(z[0, 18, 199, 0]) == pytest.approx(0.1 / 20.0)
    assert float(z[0, 19, 0, 0]) == pytest.approx(-10.0 / 10.0) and float(z[0, 19, 0, 199]) == pytest.approx(9.9 / 10.0)
    z20 = bm.to_input(torch.cat([x, torch.zeros(1, 2, 200, 200, dtype=torch.uint8)], dim=1))  # stored coordinates are ignored
    assert torch.equal(z, z20)


def test_quantise_round_trips_within_half_a_step() -> None:
    v = np.random.default_rng(0).random((18, 4, 4)).astype(np.float32)
    assert np.abs(bm.quantise(v).astype(np.float32) / 255.0 - v).max() <= 0.5 / 255 + 1e-6


# ---- the rule and the scores from counts ----------------------------------------------------------------------------------


def test_decide_unknown_object_surface_per_band() -> None:
    thr = {"bands": [0, 5, 10, 15, 20], "tauKnown": [0.5, 0.5, 0.9, 0.5], "tauObj": [0.5, 0.5, 0.5, 0.2]}
    ahead = np.array([1.0, 6.0, 6.0, 12.0, 12.0, 17.0, 17.0])
    pk = np.array([0.4, 0.6, 0.6, 0.8, 0.95, 0.6, 0.6])
    po = np.array([0.9, 0.7, 0.3, 0.9, 0.9, 0.25, 0.1])
    got = bm.decide(pk, po, ahead, thr)
    assert got.tolist() == [255, 2, 1, 255, 2, 2, 1]


def test_confusion_and_scores_equal_map_band_scores() -> None:
    rng = np.random.default_rng(1)
    lab = rng.choice([255, 1, 2], size=(6, 200, 200), p=[0.2, 0.5, 0.3]).astype(np.uint8)
    rf = rng.choice([255, 1, 2], size=(6, 200, 200), p=[0.3, 0.4, 0.3]).astype(np.uint8)
    want = ref.map_band_scores(lab, rf, FWD, bm.BANDS_M)
    conf = bm.confusion_by_band(lab, rf, BAND, 4)
    for b, w in enumerate(want):
        s = bm.scores_from_confusion(conf[b])
        assert s["cells"] == w["cells"]
        for mine, theirs in (
            ("objPrecision", "objectPrecision"),
            ("objRecall", "objectRecall"),
            ("objIoU", "objectIoU"),
            ("surfaceAgree", "surfaceAgreement"),
            ("labUnknownShare", "labUnknownShare"),
        ):
            assert s[mine] == pytest.approx(w[theirs])


def test_histogram_confusion_matches_the_direct_decision() -> None:
    rng = np.random.default_rng(2)
    pk, po = rng.random((4, 200, 200)).astype(np.float32), rng.random((4, 200, 200)).astype(np.float32)
    rf = rng.choice([255, 1, 2], size=(4, 200, 200)).astype(np.uint8)
    hist = bm.count_histograms(pk, po, rf, BAND, 4)
    thr = {"bands": list(bm.BANDS_M), "tauKnown": [0.5] * 4, "tauObj": [0.25] * 4}  # on bin edges (64 bins)
    direct = bm.confusion_by_band(bm.decide(pk, po, FWD, thr), rf, BAND, 4)
    assert np.array_equal(ev.refined_confusion(hist, thr), direct)


def test_choose_thresholds_picks_the_best_feasible_pair() -> None:
    bins = bm.BINS
    h = np.zeros((1, 3, bins, bins), dtype=np.int64)
    k_hi, o_lo, o_hi = bins - 2, 4, bins - 4  # a known cell, p_obj low / high
    h[0, 1, k_hi, o_lo] = 1000  # reference surface, the net says surface
    h[0, 2, k_hi, o_hi] = 100  # reference object, the net says object
    h[0, 1, k_hi, o_hi] = 20  # a few surface cells with a high object score
    h[0, 2, 5, o_hi] = 100  # reference objects the net is unsure it knows (low p_known)
    online = [{"surfaceAgree": 0.9, "refKnownObjIoU": 0.1}]
    thr, info = bm.choose_thresholds(h, online)
    assert info[0]["feasible"] == "both"
    s = bm.scores_from_confusion(bm.confusion_at(h[0], thr["tauKnown"][0], thr["tauObj"][0]))
    assert s["objIoU"] == pytest.approx(200 / 220) and s["surfaceAgree"] >= 0.9
    # an unreachable online bound falls back to the surface-only rule, then to the best surface agreement
    thr2, info2 = bm.choose_thresholds(h, [{"surfaceAgree": 0.9, "refKnownObjIoU": 0.99}])
    assert info2[0]["feasible"] == "surface"
    thr3, info3 = bm.choose_thresholds(h, [{"surfaceAgree": 1.5, "refKnownObjIoU": 0.0}])
    assert info3[0]["feasible"] == "none" and thr3["tauObj"] and thr2["tauKnown"]


def test_choose_thresholds_every_group_must_meet_the_bound() -> None:
    bins = bm.BINS
    easy = np.zeros((1, 3, bins, bins), dtype=np.int64)
    easy[0, 1, 60, 4] = 1000
    easy[0, 2, 60, 58] = 100
    hard = easy.copy()
    hard[0, 1, 60, 58] = 300  # surface cells the net calls object with a high score: a low tau_obj costs surface agreement here
    hard[0, 2, 60, 40] = 100  # objects it is only moderately sure of
    online = [{"surfaceAgree": 0.99, "refKnownObjIoU": 0.0}]
    _, info_single = bm.choose_thresholds(easy, online)
    thr, info = bm.choose_thresholds([easy, hard], [online, online], slack=0.0)
    s = bm.scores_from_confusion(bm.confusion_at(hard[0], thr["tauKnown"][0], thr["tauObj"][0]))
    assert info[0]["feasible"] in ("both", "surface") and info_single[0]["feasible"] == "both"
    assert info[0]["feasible"] != "both" or s["surfaceAgree"] >= 0.99


# ---- training and evaluation ------------------------------------------------------------------------------------------------


def test_one_training_step_lowers_the_loss(tmp_path: Path) -> None:
    root = dataset(tmp_path / "ds")
    x, y = ev.load_shard(root, "a")
    xb, yb = bm.to_input(torch.from_numpy(x[:4])), torch.from_numpy(y[:4])
    w = torch.from_numpy(tr.class_weights(root, ["a"])).float()
    assert w.shape == (4, 2) and bool((w[:, 1] > w[:, 0]).all())  # rare objects weigh more
    torch.manual_seed(0)
    net = bm.BirdsEyeNet(widths=SMALL)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3)
    band = torch.from_numpy(BAND)
    first = float(tr.loss_fn(net(xb), yb, band, w, 0.5)["loss"])
    for _ in range(10):
        loss = tr.loss_fn(net(xb), yb, band, w, 0.5)["loss"]
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss) < first


def test_batches_flip_and_shapes(tmp_path: Path) -> None:
    root = dataset(tmp_path / "ds")
    got = list(tr.batches(root, ["a", "b"], 4, 2, np.random.default_rng(0), flip=True))
    assert len(got) == 4 and got[0][0].shape == (4, bm.STACK_CH, 200, 200) and got[0][1].shape == (4, 200, 200)


def test_train_end_to_end_writes_weights_and_evaluate_reads_them(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = dataset(tmp_path / "ds")
    args = argparse.Namespace(
        data=str(root), out=str(tmp_path / "runs"), name="t", epochs=2, batch=4, group=2, lr=3e-3, weight_decay=0.01, warmup=2,
        known_weight=0.5, max_steps=0, seed=0, resume=False, device="cpu", widths=list(SMALL),
    )
    rep = tr.train(args)
    run = tmp_path / "runs" / "t"
    assert (run / "weights.pt").exists() and (run / "log.jsonl").exists() and len(rep["thresholds"]["tauObj"]) == 4
    lines = [json.loads(ln) for ln in (run / "log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in lines] == [1, 2] and lines[1]["loss"] < lines[0]["loss"]
    net, thr = bm.load_checkpoint(run / "weights.pt")
    assert net.widths == SMALL and thr == rep["thresholds"]
    doc = ev.evaluate(net, thr, root, ev.manifest_splits(root), ["val", "test"], torch.device("cpu"))
    rows = doc["val"]["all"]
    assert [r["band"] for r in rows] == ["0-5", "5-10", "10-15", "15-20"] and "refKnownObjIoU" in rows[0]["refined"]
    assert doc["test"]["recordings"]["c"][0]["online"]["cells"] > 0
    text = ev.format_table("t", rows)
    assert "online" in text and "refined" in text
    cost = ev.cost(net, gpu=False, runs=3)
    assert cost["params"] == net.n_params() and cost["gflops"] > 0 and cost["msCpu"] > 0
    # resume continues from the saved epoch without error
    tr.train(argparse.Namespace(**{**vars(args), "resume": True, "epochs": 3}))
    assert len((run / "log.jsonl").read_text().splitlines()) == 3


def test_online_kind_reads_the_one_hot_channels() -> None:
    x = np.zeros((1, bm.STACK_CH, 2, 2), dtype=np.uint8)
    x[0, 0, 0, 0] = 255
    x[0, 1, 0, 1] = 255
    x[0, 2, 1, 0] = 255
    x[0, 0, 1, 1] = 255
    assert ev.online_kind(x)[0].tolist() == [[255, 1], [2, 255]]
    _: Any = None
