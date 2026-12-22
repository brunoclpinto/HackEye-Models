"""CPU tests of the D2 teacher fine-tune (HKM26.1): geometry (K / crop / flip / rotation of image and depth), label weights, losses, loaders, LoRA, schedule."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import teacher_data as td
import teacher_geom as tg
import teacher_losses as tl

K = np.array([903.5, 903.5, 634.5, 356.3])


def _cfg():
    return td.load_config(Path(__file__).parents[1] / "teacher.json")


# ----------------------------------------------------------------------------------------------------------------------- geometry
def test_identity_geometry_is_the_da3_resize_and_its_focal_matches_the_wrapper():
    g = tg.build_geometry(K)
    assert g.identity
    # da3metric.metric_from_canonical: f = mean(fx * w / src_w, fy * h / src_h) of the network input
    assert g.f == pytest.approx(0.5 * (K[0] * 504 / 1280 + K[1] * 280 / 720))
    rgb = (np.random.default_rng(0).random((720, 1280, 3)) * 255).astype(np.uint8)
    assert np.array_equal(tg.warp_image(rgb, g), tg.da3_resize(rgb))
    assert tg.da3_resize(rgb).shape == (280, 504, 3)


def test_crop_scales_the_focal_and_moves_the_principal_point():
    g = tg.build_geometry(K, crop=(100.0, 50.0, 640.0, 360.0))  # half size crop -> 2x zoom
    sx, sy = 504 / 640, 280 / 360
    assert g.kt[0] == pytest.approx(K[0] * sx) and g.kt[1] == pytest.approx(K[1] * sy)
    assert g.kt[2] == pytest.approx((K[2] - 100) * sx) and g.kt[3] == pytest.approx((K[3] - 50) * sy)
    assert g.f == pytest.approx(0.5 * (K[0] * sx + K[1] * sy))


def test_flip_mirrors_the_principal_point_and_keeps_f():
    g0 = tg.build_geometry(K, crop=(0, 0, 1280, 720))
    g1 = tg.build_geometry(K, crop=(0, 0, 1280, 720), flip=True)
    assert g1.f == pytest.approx(g0.f)
    assert g1.kt[2] == pytest.approx(504 - g0.kt[2])


def test_warp_image_crop_matches_a_direct_crop_resize():
    rng = np.random.default_rng(1)
    rgb = cv2.GaussianBlur((rng.random((720, 1280, 3)) * 255).astype(np.uint8), (0, 0), 3)
    g = tg.build_geometry(K, crop=(320.0, 180.0, 640.0, 360.0))
    out = tg.warp_image(rgb, g).astype(np.float32)
    ref = cv2.resize(rgb[180:540, 320:960], (504, 280), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    assert np.abs(out - ref).mean() < 2.0


def test_flip_flips_the_image():
    rgb = cv2.GaussianBlur((np.random.default_rng(2).random((720, 1280, 3)) * 255).astype(np.uint8), (0, 0), 3)
    a = tg.warp_image(rgb, tg.build_geometry(K, crop=(0, 0, 1280, 720)))
    b = tg.warp_image(rgb, tg.build_geometry(K, crop=(0, 0, 1280, 720), flip=True))
    assert np.abs(a[:, ::-1].astype(float) - b).mean() < 1.5


def test_depth_warp_identity_crop_flip():
    d = np.full((360, 640), 5.0, np.float32)
    d[:, 320:] = 9.0
    out = tg.warp_depth(d, tg.build_geometry(K))
    assert out.shape == (280, 504)
    assert out[100, 100] == 5.0 and out[100, 400] == 9.0
    f = tg.warp_depth(d, tg.build_geometry(K, flip=True))
    assert f[100, 100] == 9.0 and f[100, 400] == 5.0
    c = tg.warp_depth(d, tg.build_geometry(K, crop=(640.0, 0.0, 640.0, 360.0)))
    assert (c[10:270, 10:490] == 9.0).all()


@pytest.mark.parametrize("roll,pitch", [(0.0, 0.08), (0.05, 0.0), (0.04, -0.06)])
def test_rotation_depth_is_the_z_of_the_rotated_points(roll, pitch):
    """A wall at z = 5 m seen by the source camera; after the camera rotation the depth map must hold the z of the rotated 3D points."""
    g = tg.build_geometry(K, roll=roll, pitch=pitch)
    wall = np.full((360, 640), 5.0, np.float32)
    out = tg.warp_depth(wall, g)
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(60):
        u, v = rng.uniform(100, 1180), rng.uniform(80, 640)  # a source pixel (continuous)
        xs = 5.0 * np.array([(u - K[2]) / K[0], (v - K[3]) / K[1], 1.0])
        xt = g.r @ xs
        pt = g.h @ np.array([u, v, 1.0])
        pt = pt[:2] / pt[2]
        i, j = int(pt[1]), int(pt[0])
        if 2 <= i < 278 and 2 <= j < 502 and out[i, j] > 0:
            assert out[i, j] == pytest.approx(xt[2], rel=2e-3)
            checked += 1
    assert checked > 20


def test_rotation_homography_agrees_with_the_projection_of_rotated_points():
    g = tg.build_geometry(K, roll=0.03, pitch=-0.05, crop=(100, 60, 900, 506))
    xs = np.array([1.2, -0.7, 6.0])
    ps = np.array([K[0] * xs[0] / xs[2] + K[2], K[1] * xs[1] / xs[2] + K[3], 1.0])
    xt = g.r @ xs
    kt = np.array([[g.kt[0], 0, g.kt[2]], [0, g.kt[1], g.kt[3]], [0, 0, 1.0]])
    pt = kt @ xt
    pt = pt[:2] / pt[2]
    ph = g.h @ ps
    assert ph[:2] / ph[2] == pytest.approx(pt, abs=1e-6)


def test_rotated_image_has_the_roll():
    img = np.zeros((720, 1280, 3), np.uint8)
    cv2.line(img, (0, 360), (1279, 360), (255, 255, 255), 9)  # a horizontal line
    out = tg.warp_image(img, tg.build_geometry(K, roll=np.radians(5)))
    ys, xs = np.nonzero(out[..., 0] > 128)
    slope = np.polyfit(xs, ys, 1)[0]
    assert abs(np.degrees(np.arctan(slope)) - 5) < 1.0


def test_sample_geometry_is_deterministic_and_inside_bounds():
    aug = _cfg()["aug"]
    a = tg.sample_geometry(np.random.default_rng(3), K, aug)
    b = tg.sample_geometry(np.random.default_rng(3), K, aug)
    assert np.array_equal(a.h, b.h)
    for s in range(200):
        g = tg.sample_geometry(np.random.default_rng(s), K, aug)
        assert g.f >= tg.build_geometry(K).f * 0.999  # a crop only zooms in
        assert np.degrees(np.arctan2(g.r[1, 0], g.r[0, 0])) <= aug["rot_max_deg"] + 1e-6


def test_color_jitter_range_and_off_switch():
    aug = dict(_cfg()["aug"])
    img = (np.random.default_rng(0).random((60, 80, 3)) * 255).astype(np.uint8)
    aug["p_color"] = 0.0
    assert np.array_equal(tg.color_jitter(img, np.random.default_rng(0), aug), img)
    aug["p_color"] = 1.0
    out = tg.color_jitter(img, np.random.default_rng(0), aug)
    assert out.dtype == np.uint8 and out.shape == img.shape


# ---------------------------------------------------------------------------------------------------------------------- labels
def test_tier2_quality_monotone_and_capped():
    c = _cfg()["labels"]["tier2_quality"]
    v = np.array([2, 5, 10, 40], np.uint8)
    q = tg.tier2_quality(v, np.full(4, 3, np.uint8), c)
    assert (np.diff(q) >= 0).all() and q.max() <= c["cap"] + 1e-6 and q.min() > 0
    s = tg.tier2_quality(np.full(4, 20, np.uint8), np.array([1, 4, 8, 20], np.uint8), c)
    assert (np.diff(s) <= 0).all()


def test_label_weights_tier1_all_tier2_valid_and_far_only():
    cfg = _cfg()
    tier = np.array([[1, 1, 2, 2, 2, 0]], np.uint8)
    depth = np.array([[200, 1000, 250, 400, 1500, 0]], np.uint16)  # cm
    views = np.full((1, 6), 20, np.uint8)
    sig = np.full((1, 6), 2, np.uint8)
    d, w = td.label_weights(tier, True, depth, views, sig, cfg)
    assert w[0, 0] == 255 and w[0, 1] == 255  # tier 1 always, near too
    assert w[0, 2] == 0 and d[0, 2] == 0  # tier 2 under 3 m dropped
    assert w[0, 3] > 0 and w[0, 4] > 0 and w[0, 5] == 0
    d2, w2 = td.label_weights(tier, False, depth, views, sig, cfg)  # an invalid frame keeps only tier 1
    assert (w2[0, 2:] == 0).all() and w2[0, 0] == 255


def test_sanpo_depth_rules(tmp_path):
    cfg = _cfg()
    png = np.array([[0, 20, 5000, 7960, 8000, 12000]], np.uint16)  # cm
    p = tmp_path / "d.png"
    cv2.imwrite(str(p), png)
    m = td.sanpo_depth(p, cfg)
    assert m.tolist() == [[0, 0, 50.0, 0, 0, 0]]  # < 0.3 m, the 80 m clamp (>= 79.5) and > 100 m are invalid
    assert td.sanpo_depth(tmp_path / "nope.png", cfg).sum() == 0


def test_session_split_fraction_and_stability():
    ids = [f"s{i}" for i in range(2000)]
    v = [td.session_is_val(s, 0.05) for s in ids]
    assert 0.03 < np.mean(v) < 0.07
    assert v == [td.session_is_val(s, 0.05) for s in ids]


def _fake_sanpo(root: Path):
    man = []
    for split, sess, cam, kind_frames in (("real", "-aa", "camera_chest", 4), ("real", "-aa", "camera_head", 3), ("synthetic", "bb", "camera_head", 2)):
        base = root / split / sess
        for sub in ("rgb", "depth"):
            (base / cam / sub).mkdir(parents=True, exist_ok=True)
        meta = base / "meta.json"
        ms = json.loads(meta.read_text()) if meta.exists() else {"cameras": {}}
        ms["cameras"][cam] = {"intrinsics_rgb_1280x720": {"fx": 1000.0, "fy": 1000.0, "cx": 640.0, "cy": 360.0}}
        meta.write_text(json.dumps(ms))
        for f in range(kind_frames):
            cv2.imwrite(str(base / cam / "rgb" / f"{f:06d}.jpg"), np.full((720, 1280, 3), 100 + f, np.uint8))
            cv2.imwrite(str(base / cam / "depth" / f"{f:06d}.png"), np.full((360, 640), 500, np.uint16))
        man.append({"session": sess, "split": split, "camera": cam, "frames": kind_frames})
    man.append({"session": "splits", "split": "synthetic", "camera": "camera_head", "frames": 0})
    (root / "manifest.jsonl").write_text("\n".join(json.dumps(m) for m in man))


def test_sanpo_index_and_dataset_item(tmp_path, monkeypatch):
    root = tmp_path / "sanpo"
    _fake_sanpo(root)
    monkeypatch.setattr(td, "SANPO_DIR", root)
    monkeypatch.setattr(td, "TEACHER_DIR", tmp_path / "teacher")
    idx = td.build_sanpo_index(root, tmp_path / "idx.json")
    assert set(idx) == {"real/-aa/camera_chest", "real/-aa/camera_head", "synthetic/bb/camera_head"}
    assert idx["real/-aa/camera_chest"]["kind"] == "real_chest" and idx["synthetic/bb/camera_head"]["kind"] == "synthetic"
    monkeypatch.setattr(td, "build_sanpo_index", lambda *a, **k: idx)
    cfg = _cfg()
    cfg["sanpo"]["val_frac"] = 0.0
    cfg["data"]["mix"] = {"real_chest": 1.0}
    ds = td.TeacherDataset(cfg, 8)
    it = ds[3]
    assert it["img"].shape == (3, 280, 504) and it["img"].dtype == np.uint8
    assert it["depth"].shape == (280, 504) and it["wt"].shape == (280, 504)
    valid = it["depth"] > 0
    assert valid.mean() > 0.3 and np.allclose(it["depth"][valid], 5.0, atol=0.2)
    assert it["f"] > 0 and it["dom"] == 1
    again = ds[3]
    assert np.array_equal(again["img"], it["img"]) and again["f"] == it["f"]  # deterministic per index


def test_sanpo_val_frames_are_val_sessions_only(tmp_path):
    idx = {f"real/s{i}/camera_chest": {"frames": list(range(50)), "k": [1, 1, 1, 1], "kind": "real_chest"} for i in range(400)}
    cfg = _cfg()
    cfg["sanpo"]["val_frac"] = 0.05
    fr = td.sanpo_val_frames(idx, cfg, 30)
    assert len(fr) == 30
    assert all(td.session_is_val(k.split("/")[1], 0.05) for k, _ in fr)
    tr, va = td.split_sanpo(idx, 0.05)
    assert not set(tr["real_chest"]) & set(va["real_chest"])


def test_config_arms_merge():
    a, b = td.load_config(arm="A"), td.load_config(arm="B")
    assert a["data"]["mix"] == {"iphone": 1.0}
    assert b["data"]["mix"]["iphone"] == 0.5 and sum(b["data"]["mix"].values()) == pytest.approx(1.0)
    assert b["data"]["mix"]["real_chest"] > b["data"]["mix"]["real_head"] > b["data"]["mix"]["synthetic"]


# ----------------------------------------------------------------------------------------------------------------------- losses
torch = pytest.importorskip("torch")


def test_label_loss_zero_at_match_and_weights():
    lg = torch.randn(2, 20, 20) * 0.3
    w = torch.ones(2, 20, 20)
    loss, p = tl.label_loss(lg.clone(), lg, w, min_px=10)
    assert loss.item() == pytest.approx(0, abs=1e-3)
    off = lg + 0.2
    l1, parts = tl.label_loss(off, lg, w, silog_weight=0.0, min_px=10)
    assert l1.item() == pytest.approx(0.2, abs=1e-5) and parts["l1"].item() == pytest.approx(0.2, abs=1e-5)
    # SILog (lambda 0.5) of a pure shift: sqrt(0.04 - 0.5 * 0.04)
    s, _ = tl.label_loss(off, lg, w, silog_weight=1.0, silog_lambda=0.5, min_px=10)
    assert s.item() == pytest.approx(0.2 + np.sqrt(0.02), abs=1e-4)
    # zero weight pixels do not count; an image without labels contributes nothing
    w2 = w.clone()
    w2[1] = 0
    bad = lg.clone()
    bad[1] += 5
    l2, _ = tl.label_loss(bad, lg, w2, min_px=10)
    assert l2.item() == pytest.approx(0, abs=1e-3)


def test_label_loss_weights_scale_the_pixels():
    lg = torch.zeros(1, 10, 10)
    lp = torch.zeros(1, 10, 10)
    lp[0, :5] = 1.0
    w = torch.ones(1, 10, 10)
    w[0, :5] = 0.25
    l1, _ = tl.label_loss(lp, lg, w, silog_weight=0.0, min_px=10)
    assert l1.item() == pytest.approx((0.25 * 50) / (0.25 * 50 + 50), rel=1e-4)


def test_gradient_match_ignores_level_and_penalises_structure():
    t = torch.randn(1, 32, 32)
    m = torch.ones(1, 32, 32)
    assert tl.gradient_match_loss(t + 3.0, t, m).item() == pytest.approx(0, abs=1e-6)  # a constant (scale) shift costs nothing
    ramp = torch.linspace(0, 1, 32).view(1, 1, 32).expand(1, 32, 32)
    assert tl.gradient_match_loss(t + ramp, t, m).item() > 0.01
    m2 = torch.zeros(1, 32, 32)
    assert tl.gradient_match_loss(t + ramp, t, m2).item() == 0.0  # masked out (sky)


def test_gradient_match_backprops():
    lp = torch.randn(1, 16, 16, requires_grad=True)
    tl.gradient_match_loss(lp, torch.zeros(1, 16, 16), torch.ones(1, 16, 16)).backward()
    assert lp.grad is not None and lp.grad.abs().sum() > 0


# ------------------------------------------------------------------------------------------------------------------ train pieces
def test_cosine_lr_shape():
    import train_teacher as tt

    assert tt.cosine_lr(0, 1000, 100, 0.02) == pytest.approx(0.01)
    assert tt.cosine_lr(99, 1000, 100, 0.02) == pytest.approx(1.0)
    assert tt.cosine_lr(100, 1000, 100, 0.02) == pytest.approx(1.0)
    assert tt.cosine_lr(1000, 1000, 100, 0.02) == pytest.approx(0.02)
    assert tt.cosine_lr(550, 1000, 100, 0.02) < 0.6


def test_selection_score_penalises_near_range_regression():
    import train_teacher as tt

    sel = _cfg()["select"]

    def res(near, far):
        b = {nm: {"absrel": 0.1, "n": 100.0} for nm in ("0-3", "3-6", "6-10", "10-20", "20-30")}
        b["0-3"]["absrel"], b["3-6"]["absrel"] = near
        b["6-10"]["absrel"], b["10-20"]["absrel"] = far
        return {"bands": b}

    good = tt.selection_score(res((0.10, 0.11), (0.09, 0.14)), sel)
    worse_near = tt.selection_score(res((0.15, 0.11), (0.09, 0.14)), sel)
    assert good == pytest.approx(0.115) and worse_near > good + 0.3


def test_lora_merge_equals_forward_and_state_dict_is_plain():
    import torch.nn as nn

    import train_teacher as tt

    cls = tt.make_lora_class()
    base = nn.Linear(8, 6)
    w = cls(base, rank=2)
    nn.init.normal_(w.b, std=0.1)
    x = torch.randn(5, 8)
    merged = nn.Linear(8, 6)
    merged.weight.data = w.merged().detach().clone()
    merged.bias.data = base.bias.detach().clone()
    assert torch.allclose(w(x), merged(x), atol=1e-5)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.l = nn.Linear(8, 6)
            self.o = nn.Linear(6, 1)

    net = Net()
    plain = {k: v.clone() for k, v in net.state_dict().items()}
    net.l = cls(net.l, 2)
    nn.init.normal_(net.l.b, std=0.1)
    sd = tt.merged_state_dict(net)
    assert set(sd) == set(plain)
    assert torch.allclose(sd["l.weight"], net.l.merged().detach())
    assert torch.allclose(sd["l.bias"], plain["l.bias"])


def test_ckpt_block_patch_keeps_keys_and_values():
    import train_teacher as tt

    class Blk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(4, 4)

        def forward(self, x, pos=None, attn_mask=None):
            return self.lin(x)

    class Pre(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Blk(), Blk()])

    class Bb(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.pretrained = Pre()

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = Bb()

    net = Net()
    keys = set(net.state_dict())
    x = torch.randn(3, 4, requires_grad=True)
    ref = net.backbone.pretrained.blocks[1](net.backbone.pretrained.blocks[0](x))
    tt.enable_checkpointing(net)
    out = net.backbone.pretrained.blocks[1](net.backbone.pretrained.blocks[0](x, pos=None, attn_mask=None), pos=None, attn_mask=None)
    assert torch.allclose(out, ref) and set(net.state_dict()) == keys
    out.sum().backward()
    assert x.grad is not None


def test_pooled_absrel_weighting():
    import train_teacher as tt

    res = {"bands": {"6-10": {"absrel": 0.1, "n": 100.0}, "10-20": {"absrel": 0.2, "n": 300.0}}}
    assert tt.pooled_absrel(res, ["6-10", "10-20"]) == pytest.approx(0.175)


def test_ground_plane_recovers_height_and_pitch():
    import diag_sanpo as ds

    h, pitch = 1.55, np.radians(12)
    k = np.array([400.0, 400.0, 320.0, 180.0])
    n = np.array([0, -np.cos(pitch), -np.sin(pitch)])
    v, u = np.mgrid[0:360, 0:640]
    ray = np.stack([(u + 0.5 - k[2]) / k[0], (v + 0.5 - k[3]) / k[1], np.ones_like(u, float)], -1)
    t = -h / (ray @ n)
    depth = np.where(t > 0, t, 0).astype(np.float32)
    depth[depth > 60] = 0
    gp = ds.ground_plane(depth, k, np.random.default_rng(0))
    assert gp is not None
    assert gp["height"] == pytest.approx(h, rel=0.03) and gp["pitch"] == pytest.approx(12, abs=1.0)
    assert gp["res_rel"] < 0.01


def test_stop_reason_rule():
    import train_teacher as tt

    ev = lambda *s: [(i * 500, v) for i, v in enumerate(s)]  # noqa: E731
    assert tt.stop_reason(ev(0.17), 8000) is None
    assert tt.stop_reason(ev(0.17, 0.15, 0.14), 8000) is None  # improving
    # 3 evals without a new best -> stop
    assert "no new best for 3 evals" in tt.stop_reason(ev(0.17, 0.13, 0.14, 0.15, 0.135), 8000)
    assert tt.stop_reason(ev(0.17, 0.13, 0.14, 0.12), 8000) is None  # a new best resets the counter
    assert tt.stop_reason(ev(0.17, 0.13, 0.14, 0.135), 8000) is None  # only 2 since best
    # the best is older than 20 % of the planned steps (1600 of 8000): best at 500, now 2500 (4 evals later is already patience; use a long eval gap)
    long_gap = [(0, 0.17), (1000, 0.12), (2700, 0.125)]
    assert "20%" in tt.stop_reason(long_gap, 8000)
    assert tt.stop_reason([(0, 0.17), (1000, 0.12), (2500, 0.125)], 8000) is None  # 1500 < 1600
    # 3 consecutive worse evals (the best is the start here and only 3 evals old -> patience also fires; check the worse rule alone with a best 4 back)
    worse = ev(0.2, 0.1, 0.11, 0.12, 0.13)
    assert tt.stop_reason(worse, 100000) is not None
    assert tt.stop_reason(ev(0.17, 0.12, 0.11, 0.115, 0.113), 100000) is None  # not monotone, within patience
    # the step-0 weights count as a baseline: never beating them stops after 3 evals
    assert tt.stop_reason(ev(0.17, 0.2, 0.19, 0.18), 8000) is not None
