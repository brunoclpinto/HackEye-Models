"""CPU tests of the D4 student training pieces (HKM26.1): losses, augmentation geometry, conditioning of a sample, the manifest loader interface,
the early-stop rule reuse and one synthetic training step of every loss. No data, no GPU."""
from __future__ import annotations

import json
import math

import cv2
import numpy as np
import pytest
import torch

import pseudo_io as pio
import student as S
import student_losses as sl
import teacher_data as td
import teacher_geom as tg
import train_student as ts
import train_teacher as tt


# ------------------------------------------------------------------------------------------------------------------------ losses
def test_laplacian_nll_downweights_uncertain_pixels():
    lp = torch.zeros(1, 8, 8)
    lt = torch.zeros(1, 8, 8)
    lt[0, :, 4:] = 0.5  # the right half is wrong by 0.5
    mask = torch.ones(1, 8, 8)
    sure = sl.laplacian_nll(lp, lt, torch.zeros(1, 8, 8), mask)[0]
    unc = torch.zeros(1, 8, 8)
    unc[0, :, 4:] = 0.5  # ... and the teacher knew (TTA disagreement on those pixels)
    doubtful = sl.laplacian_nll(lp, lt, unc, mask)[0]
    assert doubtful < sure
    perfect = sl.laplacian_nll(lt, lt, torch.zeros(1, 8, 8), mask)[0]
    assert perfect == pytest.approx(0.0, abs=1e-6)
    assert sl.laplacian_nll(lp, lt, unc, torch.zeros(1, 8, 8))[0] == 0  # nothing masked in


def test_laplacian_nll_gradient_points_to_the_teacher():
    lp = torch.zeros(1, 8, 8, requires_grad=True)
    lt = torch.full((1, 8, 8), 0.3)
    loss, _ = sl.laplacian_nll(lp, lt, torch.zeros(1, 8, 8), torch.ones(1, 8, 8))
    loss.backward()
    assert (lp.grad < 0).all()  # descent raises lp toward lt


def test_ssi_is_invariant_to_scale_and_shift_in_disparity():
    g = torch.Generator().manual_seed(0)
    lt = torch.rand(2, 16, 16, generator=g)
    mask = torch.ones(2, 16, 16)
    disp = torch.exp(-lt)
    # a student whose disparity is an affine function of the teacher's: loss 0
    lp = -torch.log(2.0 * disp + 0.7)
    assert sl.ssi_loss(lp, lt, mask) < 1e-5
    assert sl.ssi_loss(lt.flip(-1), lt, mask) > 1e-2  # a different structure is penalised


def test_temporal_loss_ignores_a_level_offset_and_catches_a_flip():
    b, h, w = 1, 24, 32
    kt = torch.tensor([[40.0, 40.0, w / 2, h / 2]])
    d0 = torch.full((b, h, w), 4.0)  # a fronto-parallel wall at 4 m
    w0 = torch.ones(b, h, w)
    rot, trans = torch.eye(3)[None], torch.tensor([[0.0, 0.0, -1.0]])  # the camera moves 1 m forward: the wall is at 3 m in frame t+1
    f = 40.0
    canon = lambda d: torch.log(torch.as_tensor(d) * 300.0 / f)  # noqa: E731
    lp0 = canon(d0)
    lp1 = canon(torch.full((b, h, w), 3.0))
    loss, used = sl.temporal_gm_loss(lp0, lp1, d0, w0, kt, rot, trans)
    assert loss < 1e-5 and used > 0.5
    loss_off, _ = sl.temporal_gm_loss(lp0 + 0.4, lp1 + 0.4, d0, w0, kt, rot, trans)  # the same wrong level in both frames
    assert loss_off < 1e-5
    loss_flip, _ = sl.temporal_gm_loss(lp0, lp1 + 0.2, d0, w0, kt, rot, trans)  # frame t+1 jumps by 0.2 (a step-count flip)
    assert loss_flip > 0.02
    # the gradient moves frame t+1 back towards the geometry
    lp1g = lp1.clone().requires_grad_(True)
    sl.temporal_gm_loss(lp0, lp1g + 0.2, d0, w0, kt, rot, trans)[0].backward()
    assert lp1g.grad.sum() > 0


def test_temporal_loss_skips_points_leaving_the_frame_or_behind_the_camera():
    b, h, w = 1, 16, 16
    kt = torch.tensor([[20.0, 20.0, 8.0, 8.0]])
    d0 = torch.full((b, h, w), 1.0)
    loss, used = sl.temporal_gm_loss(torch.zeros(b, h, w), torch.zeros(b, h, w), d0, torch.ones(b, h, w), kt, torch.eye(3)[None], torch.tensor([[0.0, 0.0, -2.0]]))
    assert used == 0 and loss == 0  # every point is 1 m ahead; moving 2 m forward puts them behind the camera


def test_flip_pose_mirrors_the_translation():
    rot = torch.eye(3)[None]
    t = torch.tensor([[0.2, 0.1, -0.5]])
    r2, t2 = sl.flip_pose(rot, t)
    assert torch.allclose(t2, torch.tensor([[-0.2, 0.1, -0.5]])) and torch.allclose(r2, rot)
    rz = torch.tensor([[[math.cos(0.1), -math.sin(0.1), 0], [math.sin(0.1), math.cos(0.1), 0], [0, 0, 1.0]]])
    assert torch.allclose(sl.flip_pose(rz, t)[0][0, 0, 1], -rz[0, 0, 1])  # a roll flips its sign in a mirrored camera


# ------------------------------------------------------------------------------------------------------------------- augmentation
def _aug():
    return ts.load_cfg()["aug"]


def test_geometry_output_size_focal_and_pitch_sign():
    k = np.array([903.5, 903.5, 634.5, 356.3])
    g, pitch = ts.sample_geometry(np.random.default_rng(0), k, (1280, 720), (512, 288), {**_aug(), "p_crop": 0.0, "p_pitch": 1.0, "p_roll": 0.0, "p_flip": 0.0})
    assert g.out_wh == (512, 288) and abs(pitch) <= 20.0
    assert g.f == pytest.approx(903.5 * 512 / 1280, rel=1e-6)  # no crop: the focal scales with the width
    # +pitch = the camera looks further down: a point straight ahead moves UP in the image (smaller y)
    g2 = tg.build_geometry(k, pitch=math.radians(10.0), out_wh=(512, 288))
    p = g2.h @ np.array([634.5, 356.3, 1.0])
    assert p[1] / p[2] < 356.3 * 288 / 720


def test_fov_crop_raises_the_focal():
    k = np.array([903.5, 903.5, 640.0, 360.0])
    rng = np.random.default_rng(1)
    fs = [ts.sample_geometry(rng, k, (1280, 720), (512, 288), {**_aug(), "p_crop": 1.0, "crop_min": 0.5, "p_pitch": 0.0, "p_roll": 0.0})[0].f for _ in range(20)]
    assert min(fs) >= 903.5 * 512 / 1280 - 1e-6 and max(fs) <= 2.0 * 903.5 * 512 / 1280 + 1e-6 and max(fs) > 1.2 * 903.5 * 512 / 1280


def test_still_geometry_has_no_rotation_or_flip():
    k = np.array([903.5, 903.5, 640.0, 360.0])
    for s in range(10):
        g, pitch = ts.sample_geometry(np.random.default_rng(s), k, (1280, 720), (512, 288), _aug(), still=True)
        assert pitch == 0.0 and np.allclose(g.r, np.eye(3))


def test_pitch_moves_the_conditioning_and_unknowns_are_zero():
    cfg = ts.load_cfg()
    c0 = ts.height_pitch_cond("iphone_chest", {"pitch_deg": 8.0}, 0.0, cfg)
    c1 = ts.height_pitch_cond("iphone_chest", {"pitch_deg": 8.0}, 12.0, cfg)
    assert np.allclose(c1, S.cond_features(1.35, 20.0).numpy()) and not np.allclose(c0, c1)
    assert np.all(ts.height_pitch_cond("vistas", {"pitch_deg": None}, 3.0, cfg) == 0)  # unknown height: no information
    assert np.all(ts.height_pitch_cond("real_head", {"pitch_deg": None}, 3.0, cfg) == 0)  # unknown pitch: no information
    assert np.allclose(ts.height_pitch_cond("real_head", {"pitch_deg": 0.0, "cam_height_m": 1.8}, 0.0, cfg), S.cond_features(1.8, 0.0).numpy())


def test_canonical_log_matches_the_teacher_convention():
    assert ts.canonical_log(np.array([[3.0]]), 450.0)[0, 0] == pytest.approx(math.log(3.0 * 300.0 / 450.0), rel=1e-6)


# ----------------------------------------------------------------------------------------------------------- manifest / dataset
def _fake_corpus(tmp_path):
    root = tmp_path / "pseudo"
    rows = []
    for j in range(3):
        d = np.full((360, 640), 5.0, np.float32)
        d[:, 320:] = 12.0
        u = np.full((360, 640), 0.02, np.float32)
        rows.append({"id": f"iphone-0014-{j:06d}", "source": "iphone", "split": "train", "session": "0014", "frame": j, "kind": "iphone_chest",
                     "k": [903.5, 903.5, 634.5, 356.3], "k_wh": [1280, 720], "pitch_deg": 9.0, "has_lidar_label": False, "d0_rec": None, "d0_id": -1,
                     "rgb_root": "depth", "rgb_path": f"img{j}.jpg", "gt_path": None, "relative_only": False})
        pio.write_chunk(root / "chunks" / f"iphone-{j:05d}", [rows[-1]], [pio.encode_depth(d)], [pio.encode_unc(u)])
    rows.append({**rows[0], "id": "iphone-0019-x", "split": "val"})  # a val row must never be trained on
    pio.build_manifest(root)
    for j in range(3):
        cv2.imwrite(str(tmp_path / f"img{j}.jpg"), (np.random.default_rng(j).random((720, 1280, 3)) * 255).astype(np.uint8))
    return root


def test_corpus_groups_train_rows_only(tmp_path):
    root = _fake_corpus(tmp_path)
    c = ts.Corpus(root)
    assert c.counts()["iphone_pseudo"] == 3 and all(r["split"] == "train" for r in c.rows)
    d, u = c.pseudo(c.by_dom["iphone_pseudo"][0])
    assert d.shape == (360, 640) and d[0, 0] == pytest.approx(5.0) and u[0, 0] == pytest.approx(0.02, abs=0.004)


def test_dataset_item_shapes_and_labels(tmp_path, monkeypatch):
    root = _fake_corpus(tmp_path)
    monkeypatch.setattr(td, "DEPTH_DIR", tmp_path)
    cfg = ts.load_cfg()
    cfg["paths"]["pseudo"] = str(root)
    cfg["data"]["mix"] = {"iphone_pseudo": 1.0}
    cfg["data"]["cond_dropout"] = 0.0
    ds = ts.StudentDataset(cfg, (256, 144), 10, use_teacher=True)
    assert ds.p[1] == 1.0 and ds.iphone is None
    it = ds[0]
    assert it["img"].shape == (3, 144, 256) and it["img"].dtype == np.uint8
    assert it["pseudo"].shape == (144, 256) and it["unc"].shape == (144, 256) and it["lidar"].shape == (144, 256)
    assert (it["pseudo"] > 0).mean() > 0.3 and it["f"] > 0 and it["cond"].shape == (4,) and np.any(it["cond"] != 0)
    assert np.array_equal(ds[3]["img"], ds[3]["img"])  # deterministic per index
    assert not np.array_equal(ds[0]["img"], ds[1]["img"])
    # the control run reads the same frames without the pseudo-labels term: the dataset then must not draw pseudo-label-only sources
    ds0 = ts.StudentDataset(cfg, (256, 144), 10, use_teacher=False)
    assert ds0.sanpo_labels == "gt"
    with pytest.raises(AssertionError):
        ts.StudentDataset(cfg, (256, 144), 10, use_teacher=False, sanpo_labels="teacher")


# -------------------------------------------------------------------------------------------------------- training step and rules
def test_early_stop_rule_is_the_teachers():
    assert ts.stop_reason is tt.stop_reason
    assert ts.stop_reason([(0, 0.2), (1000, 0.15), (2000, 0.16), (3000, 0.17), (4000, 0.18)], 40000, 3, 0.2)
    assert ts.stop_reason([(0, 0.2), (2000, 0.15), (4000, 0.14)], 40000, 3, 0.2) is None


def test_selection_score_and_run_dir():
    res = {"bands": {b: {"absrel": v} for b, v in zip(("0-3", "3-6", "6-10", "10-20"), (0.1, 0.2, 0.3, 0.4))}}
    assert ts.selection_score(res, ["0-3", "3-6", "6-10", "10-20"]) == pytest.approx(0.25)
    cfg = ts.load_cfg()
    assert ts.run_dir(cfg, "zip15", (512, 288), True).name == "zip15-512x288-noteacher"
    assert ts.run_dir(cfg, "zip15", (512, 288), False).name == "zip15-512x288"


@pytest.mark.parametrize("use_teacher", [True, False])
def test_one_synthetic_step_every_loss(use_teacher):
    cfg = ts.load_cfg()
    size = (128, 96)
    model = ts.make_model(cfg, "zip10", size, pretrained=False).train()
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    batch = ts.synthetic_batch(size, 4)
    loss, parts = ts.batch_loss(model, batch, cfg, use_teacher, torch.device("cpu"))
    assert math.isfinite(parts["loss"]) and "lidar" in parts and "gt" in parts and "grad" in parts and "temporal" in parts
    assert ("nll" in parts and "ssi" in parts) == use_teacher  # --no-teacher: no pseudo-label term, no Vistas SSI
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    opt.step()


def test_training_actually_fits_a_synthetic_scene():
    torch.manual_seed(0)
    cfg = ts.load_cfg()
    size = (64, 64)
    model = ts.make_model(cfg, "zip10", size, pretrained=False).train()
    opt = torch.optim.AdamW(model.parameters(), 3e-3)
    batch = ts.synthetic_batch(size, 4)
    first = None
    for i in range(25):
        loss, parts = ts.batch_loss(model, batch, cfg, True, torch.device("cpu"))
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else parts["loss"]
    assert parts["loss"] < 0.5 * first


def test_student_json_is_consistent():
    cfg = ts.load_cfg()
    assert set(cfg["data"]["mix"]) <= set(ts.DOMAINS) and set(cfg["cands"]) == set(S.CANDIDATES)
    assert cfg["aug"]["pitch_max_deg"] == 20.0 and cfg["aug"]["crop_min"] <= 0.5
    assert json.loads(json.dumps(cfg)) == cfg


def test_a_lone_temporal_pair_does_not_break_batchnorm():
    cfg = ts.load_cfg()
    model = ts.make_model(cfg, "zip10", (128, 96), pretrained=False).train()
    batch = ts.synthetic_batch((128, 96), 4)
    batch["has_pair"] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    loss, parts = ts.batch_loss(model, batch, cfg, True, torch.device("cpu"))
    assert "temporal" in parts and math.isfinite(parts["loss"])
    loss.backward()


def test_sanpo_head_gt_counts_only_where_the_teacher_agrees():
    cfg = ts.load_cfg()
    model = ts.make_model(cfg, "zip10", (128, 96), pretrained=False).train()
    head = ts.DOMAINS.index("sanpo_real_head")

    def run(scale: float, dom: int, use_teacher: bool = True) -> dict:
        b = ts.synthetic_batch((128, 96), 4)
        b["gt"][:] = b["pseudo"] * scale  # every sample has a GT; teacher vs GT differ by `scale`
        b["dom"][:] = dom
        return ts.batch_loss(model, b, cfg, use_teacher, torch.device("cpu"))[1]

    assert run(1.0, head)["gt_head"] > 0 and run(1.0, head)["gt"] == 0  # agrees: head GT used, at its own (low) weight
    assert run(2.0, head)["gt_head"] == 0  # |ln 2| = 0.69 > 0.3: dropped
    assert run(2.0, 0)["gt"] > 0  # chest / synthetic: GT is the truth whatever the teacher says
    assert run(2.0, head, use_teacher=False)["gt_head"] > 0  # control run: no teacher to check against, low weight only


# ------------------------------------------------------------------------------------------------------------------------ HKM26.1.5: EMA, accumulation, run names
def test_ema_follows_the_weights_and_warms_up():
    m = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 1), torch.nn.BatchNorm2d(2))
    ema = ts.Ema(m, 0.9)
    assert not ema.model.training and not any(p.requires_grad for p in ema.model.parameters())
    assert ema.rate() == pytest.approx(0.1)  # (1 + 0) / (10 + 0): the first updates move fast
    with torch.no_grad():
        m[0].weight.fill_(1.0)
        m[1].running_mean.fill_(2.0)
        m[1].num_batches_tracked.fill_(7)
    for _ in range(200):
        ema.update(m)
    assert ema.rate() == pytest.approx(0.9)  # capped at the decay
    assert torch.allclose(ema.model[0].weight, torch.ones(2, 1, 1, 1), atol=1e-3)
    assert torch.allclose(ema.model[1].running_mean, torch.full((2,), 2.0), atol=1e-3)
    assert int(ema.model[1].num_batches_tracked) == 7  # integer buffers are copied, not averaged
    # a slow decay lags: after one step from 0 to 1 the average is still near 0
    slow = ts.Ema(torch.nn.Linear(1, 1), 0.999)
    slow.n = 10_000
    lin = torch.nn.Linear(1, 1)
    with torch.no_grad():
        slow.model.weight.zero_()
        lin.weight.fill_(1.0)
    slow.update(lin)
    assert float(slow.model.weight) == pytest.approx(0.001, abs=1e-4)


def test_split_batch_covers_every_sample_once():
    b = ts.synthetic_batch((64, 32), 4)
    parts = ts.split_batch(b, 2)
    assert [len(p["img"]) for p in parts] == [2, 2]
    assert torch.equal(torch.cat([p["rel"] for p in parts]), b["rel"])
    assert all(set(p) == set(b) for p in parts)
    assert [len(p["img"]) for p in ts.split_batch(b, 3)] == [3, 1]


def test_accumulated_micro_batches_match_a_full_batch_for_a_linear_model():
    """Without BatchNorm the gradient of the mean of micro-batch losses equals the full-batch gradient (the effective batch stays 24)."""
    torch.manual_seed(0)
    lin = torch.nn.Linear(3, 1)
    x, y = torch.randn(8, 3), torch.randn(8, 1)
    lin.zero_grad()
    torch.nn.functional.mse_loss(lin(x), y).backward()
    full = lin.weight.grad.clone()
    lin.zero_grad()
    for i in range(0, 8, 2):
        (torch.nn.functional.mse_loss(lin(x[i:i + 2]), y[i:i + 2]) / 4).backward()
    assert torch.allclose(lin.weight.grad, full, atol=1e-6)


def test_batch_loss_runs_on_micro_batches_with_and_without_pairs():
    cfg = ts.load_cfg()
    model = ts.make_model({**cfg, "model": {**cfg["model"], "cond": True}}, "zip10", (64, 32), pretrained=False).train()
    for mb in ts.split_batch(ts.synthetic_batch((64, 32), 4), 2):  # pairs in the first micro-batch, none in the second
        loss, parts = ts.batch_loss(model, mb, cfg, True, torch.device("cpu"))
        assert math.isfinite(parts["loss"])
        loss.backward()


def test_run_dir_tag():
    cfg = {"paths": {"out": "/o"}}
    assert str(ts.run_dir(cfg, "fastvit", (640, 352), False)) == "/o/fastvit-640x352"
    assert str(ts.run_dir(cfg, "fastvit", (960, 544), False, "ft")) == "/o/fastvit-960x544-ft"
    assert str(ts.run_dir(cfg, "fastvit", (640, 352), True, "ft")) == "/o/fastvit-640x352-noteacher-ft"


def test_combined_score_is_mean_of_band_and_sanpo_chest():
    bands = ["0-3", "3-6", "6-10", "10-20"]
    res = {"0019": {"bands": {b: {"absrel": v} for b, v in zip(bands, (0.1, 0.2, 0.3, 0.4))}},
           "sanpo-real_chest": {"all": {"absrel": 0.35}}}
    sc, parts = ts.combined_score(res, "0019", {"bands": bands, "sanpo": "sanpo-real_chest"})
    assert parts == {"band": pytest.approx(0.25), "sanpo": pytest.approx(0.35)} and sc == pytest.approx(0.30)
    sc, _ = ts.combined_score(res, "0019", {"bands": bands, "sanpo": "sanpo-real_chest", "sanpo_weight": 0.25})
    assert sc == pytest.approx(0.75 * 0.25 + 0.25 * 0.35)
    sc, parts = ts.combined_score(res, "0019", {"bands": bands})  # no sanpo key: the old band score
    assert sc == pytest.approx(0.25) and set(parts) == {"band"}


def test_release_config_selection_and_mix():
    cfg = ts.load_cfg()
    assert cfg["select"]["sanpo"] == "sanpo-real_chest"
    assert sum(cfg["data"]["mix"].values()) == pytest.approx(1.0)
    assert cfg["data"]["mix"]["sanpo_real_chest"] == 0.20 and cfg["data"]["mix"]["vistas"] == 0.15
