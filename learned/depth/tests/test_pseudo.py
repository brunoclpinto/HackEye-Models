"""CPU tests of the D3 pseudo-label corpus (HKM26.1): depth / uncertainty encoding, chunk blobs, the manifest, the sample rules."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import pseudo_io as pio
import teacher_data as td

CFG = json.loads((Path(__file__).parents[1] / "pseudo.json").read_text())


def test_depth_round_trip_is_exact_to_the_centimetre_and_marks_invalid():
    rng = np.random.default_rng(0)
    d = rng.uniform(0.05, 300.0, (36, 64)).astype(np.float32)
    d[0, :4] = [0.0, -1.0, np.nan, np.inf]
    d[1, 0] = 900.0  # beyond u16 cm: clipped, not wrapped
    e = pio.encode_depth(d)
    assert e.dtype == np.uint16 and list(e[0, :4]) == [0, 0, 0, 0]
    assert e[1, 0] == 65535
    back = pio.decode_depth(e)
    ok = (d > 0.01) & (d < 600) & np.isfinite(d)
    assert np.abs(back[ok] - d[ok]).max() <= 0.005 + 1e-4
    assert (e[ok] >= 1).all()


def test_tiny_depth_is_one_centimetre_not_invalid():
    assert pio.encode_depth(np.array([[0.001]], np.float32))[0, 0] == 1


def test_uncertainty_round_trip_and_saturation():
    lr = np.array([[0.0, 0.002, 0.05, -0.05, 0.2, 5.0, np.nan]], np.float32)
    u = pio.encode_unc(lr)
    assert u.dtype == np.uint8
    assert list(u[0, :4]) == [0, 1, 25, 25]
    assert u[0, 4] == 100 and u[0, 5] == 255 and u[0, 6] == 255
    assert pio.decode_unc(u)[0, 2] == pytest.approx(0.05)


def test_chunk_blob_round_trip_and_manifest(tmp_path):
    rng = np.random.default_rng(1)
    for name, n, (h, w) in (("iphone-0019-00000", 3, (36, 64)), ("vistas-00000", 2, (50, 64))):
        recs = [{"id": f"{name}-{i}", "source": name.split("-")[0], "k": [1.0, 1.0, 2.0, 3.0]} for i in range(n)]
        ds = [pio.encode_depth(rng.uniform(0.3, 40, (h, w)).astype(np.float32)) for _ in range(n)]
        us = [pio.encode_unc(rng.uniform(0, 0.3, (h, w)).astype(np.float32)) for _ in range(n)]
        pio.write_chunk(tmp_path / "chunks" / name, recs, ds, us, 3, {"fps": 1.0})
        assert (tmp_path / "chunks" / f"{name}.json").exists() and not list((tmp_path / "chunks").glob("*.tmp"))
        if name.startswith("iphone"):
            keep = (ds, us)
    rows = pio.build_manifest(tmp_path)
    assert [r["id"] for r in rows][:3] == ["iphone-0019-00000-0", "iphone-0019-00000-1", "iphone-0019-00000-2"] and len(rows) == 5
    assert rows[0]["bin"] == "chunks/iphone-0019-00000.bin" and rows[3]["h"] == 50 and rows[3]["w"] == 64
    for i in range(3):  # random access in any order gives back what was written
        d, u = pio.read_sample(tmp_path, rows[2 - i])
        assert np.array_equal(d, keep[0][2 - i]) and np.array_equal(u, keep[1][2 - i])
    assert [r["id"] for r in pio.read_manifest(tmp_path / "manifest.jsonl")] == [r["id"] for r in rows]


def test_an_unfinished_chunk_without_json_is_not_in_the_manifest(tmp_path):
    (tmp_path / "chunks").mkdir()
    (tmp_path / "chunks" / "sanpo-00000.bin").write_bytes(b"partial")
    assert pio.build_manifest(tmp_path) == []


def test_net_size_matches_the_da3_input_of_16_9_and_handles_other_shapes():
    assert pio.net_size(1280, 720) == (504, 280)
    assert pio.net_size(720, 1280) == (280, 504)
    assert pio.net_size(1920, 1080) == (504, 280)
    w, h = pio.net_size(4032, 3024)
    assert (w, h) == (504, 378) and h % 14 == 0
    w, h = pio.net_size(100, 5000)
    assert h == 504 and w >= 14 and w % 14 == 0


def test_config_never_labels_the_test_recording_and_uses_the_plan_strides():
    assert "0021" not in CFG["iphone"]["recs"] and set(CFG["iphone"]["recs"]) == {"0014", "0018", "0019"}
    assert CFG["iphone"]["video_stride"] == 3  # 30 fps video -> 10 fps
    assert CFG["sanpo"]["stride"] == {"real_chest": 5, "real_head": 10, "synthetic": 5}
    assert CFG["sanpo"]["val_frac"] == 0.05
    assert CFG["vistas"]["width"] == 640


def test_sanpo_samples_exclude_the_d2_held_out_sessions(monkeypatch):
    import pseudo_label as pl

    sess = [f"s{i}" for i in range(400)]
    idx = {}
    for s in sess:
        idx[f"real/{s}/camera_chest"] = {"frames": list(range(23)), "k": [1000.0, 1000.0, 640.0, 360.0], "kind": "real_chest"}
        idx[f"real/{s}/camera_head"] = {"frames": list(range(23)), "k": [900.0, 900.0, 640.0, 360.0], "kind": "real_head"}
        idx[f"synthetic/{s}/camera_chest"] = {"frames": list(range(11)), "k": [800.0, 800.0, 640.0, 360.0], "kind": "synthetic"}
    monkeypatch.setattr(td, "build_sanpo_index", lambda *a, **k: idx)
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: "")  # empty manifest.jsonl
    rows = pl.sanpo_samples(CFG, {"sanpo": {"val_frac": 0.05}})
    val = {s for s in sess if td.session_is_val(s, 0.05)}
    assert val and len(val) < 60
    assert not ({r["session"] for r in rows} & val)  # held-out sessions never appear
    assert {r["session"] for r in rows} == set(sess) - val
    per = {k: [r for r in rows if r["kind"] == k and r["session"] == "s1"] for k in ("real_chest", "real_head", "synthetic")}
    if "s1" not in val:
        assert [r["frame"] for r in per["real_chest"]] == [0, 5, 10, 15, 20]
        assert [r["frame"] for r in per["real_head"]] == [0, 10, 20]
        assert [r["frame"] for r in per["synthetic"]] == [0, 5, 10]
    assert all(r["gt_path"].endswith(f"depth/{r['frame']:06d}.png") and r["k_wh"] == [1280, 720] for r in rows)


def test_chunks_cover_every_sample_once():
    import pseudo_label as pl

    cs = pl.chunks_of(1387, 500)
    assert [len(c) for c in cs] == [500, 500, 387] and sum(len(c) for c in cs) == 1387 and cs[1].start == 500
