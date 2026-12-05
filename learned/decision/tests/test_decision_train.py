"""learned/decision/{tuning,train}.py on synthetic rows (v26.4.8 S2): targets, rehearsal, fine-tune, thresholds, the folds and the release.

CPU, tiny sizes; the real training runs in the GPU container (``learned/decision/run.sh --gpu train.py``)."""

# ruff: noqa: E501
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

import train as tr  # noqa: E402
from engine.decision import tuning as tu  # noqa: E402

from engine.decision import FEATURES, N_FEATURES, item_features, load_head  # noqa: E402


def make_rows(n: int, seed: int, split: str, fold: str) -> dict[str, np.ndarray]:
    """Danger rows whose rule beep is "close and in the lane" and whose speak is 1 except when very close; some non-danger rows."""
    rng = np.random.default_rng(seed)
    x = []
    for _ in range(n):
        h = {
            "group": "moving",
            "moving": True,
            "bbox": [0.4, 0.2, 0.5, 0.6],
            "distanceM": float(rng.uniform(1, 15)),
            "stepsTo": 0.0,
            "lateralM": float(rng.uniform(-2, 2)),
            "closingMps": float(rng.uniform(0, 3)),
            "latVelMps": 0.0,
            "areaFrac": 0.01,
        }
        h["stepsTo"] = h["distanceM"] / 0.7
        x.append(item_features(h, {"speedMps": 1.2, "stationary": False}, None, int(rng.integers(0, 50))))
    x = np.array(x, np.float32)
    d, lat = x[:, 0], x[:, 2]
    coll = (d < 6) & (np.abs(lat) < 0.9)
    return {
        "X": x,
        "frame": np.arange(n, dtype=np.int32),
        "fold": np.array([fold] * n, dtype="U64"),
        "split": np.array([split] * n, dtype="U64"),
        "yCollision": coll.astype(np.int8),
        "yDanger": (rng.random(n) < 0.8).astype(np.int8),
        "ySpeak": (~(d < 2)).astype(np.int8),
        "cCourse": np.where(rng.random(n) < 0.5, (np.abs(lat) < 1.0).astype(np.int8), -1).astype(np.int8),
        "rBeep": np.full(n, -1, np.int8),
        "rSpeak": np.full(n, -1, np.int8),
    }


def write_rows(root: Path) -> None:
    (root / "lab").mkdir(parents=True)
    for name, split, seed in (("A", "train", 1), ("B", "train", 2), ("C", "val", 3)):
        np.savez_compressed(root / "lab" / f"{name}.npz", **make_rows(300, seed, split, name))
    revs = []
    for k, fold in enumerate(("f1", "f2", "f3")):
        a = make_rows(60, 10 + k, "review", fold)
        # the user says: the beep of items within 3 m is wrong, speech of the others is fine
        a["rBeep"] = np.where(a["yCollision"] == 1, (a["X"][:, 0] > 3).astype(np.int8), -1).astype(np.int8)
        a["rSpeak"] = np.where(a["ySpeak"] == 1, 1, -1).astype(np.int8)
        a["yDanger"][:] = 1
        revs.append(a)
    np.savez_compressed(root / "reviews.npz", **{k: np.concatenate([r[k] for r in revs]) for k in revs[0]})


def test_targets_and_masks() -> None:
    a = make_rows(50, 0, "train", "A")
    y, m = tu.lab_targets(a)
    assert y.shape == m.shape == (50, 3) and (m[:, :2] == 1).all() and set(np.unique(m[:, 2])) <= {0.0, tu.AUX_WEIGHT}
    a["rBeep"][:5], a["rSpeak"][:5] = 1, 0
    ry, rm = tu.review_targets(a)
    assert rm[:5, 0].tolist() == [1] * 5 and ry[:5, 0].tolist() == [1] * 5 and ry[:5, 1].tolist() == [0] * 5 and rm[5:, :2].sum() == 0
    d = tu.danger(a)
    assert len(d["X"]) == int((a["yDanger"] == 1).sum()) and len(d["frame"]) == len(d["X"])


def test_replay_is_stratified_and_deterministic() -> None:
    a = tu.danger(make_rows(400, 0, "train", "A"))
    r1, r2 = tu.make_replay(a, 80, seed=3), tu.make_replay(a, 80, seed=3)
    assert np.array_equal(r1["X"], r2["X"], equal_nan=True) and 0 < len(r1["X"]) <= 80 and r1["X"].shape[1] == N_FEATURES
    assert set(np.unique(r1["y"][:, 0])) == {0.0, 1.0}


def test_finetune_moves_towards_the_reviews_and_is_deterministic() -> None:
    from engine.decision import fit
    from engine.decision.features import column_stats, model_input

    a = tu.danger(make_rows(300, 0, "train", "A"))
    mu, sd = column_stats(a["X"])
    p0 = fit.init_params(seed=0)
    p0 = fit.adam_fit(p0, model_input(a["X"], mu, sd), *tu.lab_targets(a), epochs=60)
    h0 = tu.build_head(p0, mu, sd, {})
    rev = make_rows(80, 5, "review", "f")
    rev["rBeep"] = np.where(rev["yCollision"] == 1, 0, -1).astype(np.int8)  # the user removes every beep
    ry, rm = tu.review_targets(rev)
    replay = tu.make_replay(a, 100)
    p1 = tu.finetune(p0, mu, sd, {"X": rev["X"], "y": ry, "m": rm}, replay, {"epochs": 80})
    p2 = tu.finetune(p0, mu, sd, {"X": rev["X"], "y": ry, "m": rm}, replay, {"epochs": 80})
    assert all(np.array_equal(x, y) for x, y in zip(p1["w"], p2["w"], strict=True))
    h1 = tu.build_head(p1, mu, sd, {})
    sel = rev["yCollision"] == 1
    assert h1.probs(rev["X"][sel])[:, 0].mean() < h0.probs(rev["X"][sel])[:, 0].mean() - 0.1


def test_thresholds_ignore_missing_labels_and_follow_the_data() -> None:
    from engine.decision import fit
    from engine.decision.features import column_stats

    a = tu.danger(make_rows(200, 0, "val", "C"))
    mu, sd = column_stats(a["X"])
    # a head with a constant 0.3 beep probability: the best threshold is at or below 0.3 when the data has positives
    p = fit.init_params(seed=0)
    for w in p["w"]:
        w[:] = 0.0
    p["b"][-1][:] = np.log(0.3 / 0.7)
    h = tu.build_head(p, mu, sd, {})
    y, m = tu.lab_targets(a)
    thr = tu.choose_thresholds(h, {"X": a["X"], "y": y, "m": m}, None)
    assert thr["beep"] <= 0.3 and thr["speak"] <= 0.3
    assert tu.choose_thresholds(h, None, None) == {"beep": 0.5, "speak": 0.5} or set(tu.choose_thresholds(h, None, None)) == {"beep", "speak"}


def test_review_counts() -> None:
    a = {"rBeep": np.array([1, 1, 0, 0, -1]), "rSpeak": np.array([-1, 1, -1, 0, 0])}
    c = tu.review_counts(a, np.array([1, 0, 1, 0, 0], bool), np.array([0, 1, 0, 1, 0], bool))
    assert (c["beepPos"], c["beepKept"], c["beepNeg"], c["beepWrongSaid"]) == (2, 1, 2, 1)
    assert (c["speakPos"], c["speakKept"], c["speakNeg"], c["speakWrongSaid"]) == (1, 1, 2, 1)


def test_train_end_to_end_on_synthetic_rows(tmp_path: Path) -> None:
    rows = tmp_path / "rows-v1"
    write_rows(rows)
    out, rel = tmp_path / "runs" / "d1", tmp_path / "models" / "Decision-HackEye26.4.pt"
    assert tr.main(["--rows", str(rows), "--out", str(out), "--release", str(rel), "--epochs", "3", "--device", "cpu", "--replay-n", "100"]) == 0
    rep = json.loads((out / "report.json").read_text())
    assert set(rep["folds"]) == {"f1", "f2", "f3"} and rep["distill"]["val"]["rows"] > 0 and "final" in rep
    for name in ("distilled.pt", "final.pt", "fold-f1.pt", "fold-f2.pt", "fold-f3.pt", "replay.npz"):
        assert (out / name).exists()
    h = load_head(rel)
    assert h.meta["kind"] == "final" and h.meta["features"] == list(FEATURES) and h.n_params < 20000
    assert load_head(out / "fold-f2.pt").meta["heldOutFold"] == "f2"
    assert load_head(rel.with_name(rel.stem + "-distilled.pt")).meta["kind"] == "distilled" and rel.with_name(rel.stem + "-replay.npz").exists() and rel.with_name(rel.stem + "-report.json").exists()
    # the held-out fold's weights never saw its rows: its meta counts only the other folds' review rows
    assert load_head(out / "fold-f1.pt").meta["reviewRows"] < load_head(out / "final.pt").meta["reviewRows"]


def test_release_default_stays_in_the_run_dir_and_never_overwrites(tmp_path: Path) -> None:
    rows = tmp_path / "rows-v1"
    write_rows(rows)
    args = ["--rows", str(rows), "--epochs", "2", "--device", "cpu", "--replay-n", "60"]
    out = tmp_path / "runs" / "d1"
    assert tr.main([*args, "--out", str(out)]) == 0
    assert (out / "Decision.pt").exists() and (out / "Decision-distilled.pt").exists() and (out / "Decision-report.json").exists()
    rel = tmp_path / "models" / "Decision-HackEye26.4.11.pt"
    assert tr.main([*args, "--out", str(out), "--release", str(rel)]) == 0
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        tr.main([*args, "--out", str(out), "--release", str(rel)])


def test_train_is_deterministic(tmp_path: Path) -> None:
    rows = tmp_path / "rows-v1"
    write_rows(rows)
    for tag in ("a", "b"):
        tr.main(["--rows", str(rows), "--out", str(tmp_path / tag), "--epochs", "2", "--device", "cpu", "--replay-n", "60"])
    pa, pb = load_head(tmp_path / "a" / "final.pt"), load_head(tmp_path / "b" / "final.pt")
    assert all(np.array_equal(x, y) for x, y in zip(pa.w, pb.w, strict=True))
    assert pytest is not None and Any is not None


def test_balanced_raises_the_negatives_to_the_weight_of_the_positives() -> None:
    y = np.zeros((6, 3), np.float32)
    m = np.zeros((6, 3), np.float32)
    y[:4, 0], m[:5, 0] = 1, 1  # 4 positives, 1 negative on the beep output
    y[:2, 1], m[:2, 1] = 1, 1  # positives only on the speak output: untouched
    b = tu.balanced(y, m)
    assert b[4, 0] == 4.0 and b[:4, 0].tolist() == [1.0] * 4 and b[:2, 1].tolist() == [1.0, 1.0]
    assert float(b[:, 0][y[:, 0] <= 0.5].sum()) == float(b[:, 0][y[:, 0] > 0.5].sum())
