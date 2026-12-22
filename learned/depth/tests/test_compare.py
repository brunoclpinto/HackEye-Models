"""CPU tests of the HKM26.1.5 resolution comparison (edge band, paired block bootstrap, subsets)."""
from __future__ import annotations

import numpy as np

import bench_metrics as bm
import compare_resolution as cr


def test_edge_band_marks_a_step_and_its_neighbourhood_only():
    gt = np.full((20, 40), 4.0, np.float32)
    gt[:, 20:] = 8.0  # a 100 % jump between columns 19 and 20
    tier = np.ones_like(gt, np.uint8)
    e = cr.edge_band(gt, tier, px=2)
    assert e[:, 18:22].all() and not e[:, :17].any() and not e[:, 23:].any()  # +-2 px around the step
    gt2 = np.full((20, 40), 4.0, np.float32)
    gt2[:, 20:] = 4.2  # 5 % < 10 %: no discontinuity
    assert not cr.edge_band(gt2, tier).any()
    gt3 = gt.copy()
    gt3[:, 19] = 0  # unlabelled pixels next to the step: no pair across the hole, so no discontinuity there
    assert cr.edge_band(gt3, np.where(gt3 > 0, 1, 0).astype(np.uint8)).sum() == 0
    v = np.full((20, 40), 4.0, np.float32)
    v[10:] = 9.0  # a vertical step is found as well
    assert cr.edge_band(v, tier)[8:12].all()


def test_edge_band_ignores_pixels_without_a_label():
    gt = np.full((10, 10), 4.0, np.float32)
    gt[:, 5:] = 8.0
    tier = np.ones_like(gt, np.uint8)
    tier[:, 6:] = 0  # the far side is not scored
    e = cr.edge_band(gt, tier)
    assert not e[:, 6:].any()


def test_paired_bootstrap_same_model_and_a_clearly_better_model():
    rng = np.random.default_rng(0)
    n = np.full(200, 100.0)
    b = np.stack([n, n * rng.uniform(0.15, 0.25, 200)], 1)
    same = cr.paired_block_bootstrap(b.copy(), b)
    assert same["diff"] == 0 and same["lo"] == 0 and same["hi"] == 0
    better = np.stack([n, b[:, 1] * 0.8], 1)  # 20 % lower AbsRel on every frame
    r = cr.paired_block_bootstrap(better, b)
    assert r["diff"] < 0 and r["hi"] < 0 and r["p_better"] == 1.0  # the CI excludes 0
    noisy = np.stack([n, b[:, 1] * rng.uniform(0.9, 1.1, 200)], 1)  # noise around the same level
    r2 = cr.paired_block_bootstrap(noisy, b)
    assert r2["lo"] < 0 < r2["hi"]
    assert abs(r["a"] - 0.8 * r["b"]) < 1e-9


def test_paired_bootstrap_handles_empty_subsets():
    z = np.zeros((50, 2))
    r = cr.paired_block_bootstrap(z, z)
    assert np.isnan(r["diff"]) and r["n_a"] == 0


def test_subset_masks_partition_and_thin_classes():
    names = [f"c{i}" for i in range(48)]
    for k, nm in {37: "pole", 39: "traffic-light", 40: "traffic-light pedestrians", 41: "traffic-sign", 35: "sidewalk-obstacle", 34: "sign"}.items():
        names[k] = nm
    gt = np.full((12, 16), 5.0, np.float32)
    gt[:, 8:] = 9.0
    tier = np.ones_like(gt, np.uint8)
    cls = np.zeros((12, 16), np.uint8)
    cls[2:5, 3] = 37
    cls[6, 12] = 41
    cls[1, 1] = 35
    m = cr.subset_masks(gt, tier, cls, names)
    assert m["all"] is None and (m["edge"] ^ m["flat"]).all()
    assert m["pole"].sum() == 3 and m["traffic-sign"].sum() == 1 and m["thin"].sum() == 4 and m["sidewalk-obstacle"].sum() == 1
    assert not (m["thin"] & m["sidewalk-obstacle"]).any()  # the extra rows are not part of ``thin``


def test_band_pool_and_fail_flags():
    st = np.zeros((3, 5, 2, bm.N_STAT))
    st[:, 2, 0] = [250, 50, 200, 100]  # n, sum AbsRel, d1 count, sum err
    st[1, 0, 0] = [300, 30, 10, 1]  # frame 1 is a failure (delta1 = 10 / 400)
    bp = cr.band_pool(st, [2])
    assert bp[:, 0].tolist() == [250, 250, 250] and bp[:, 1].tolist() == [50, 50, 50]
    f = cr.fail_flags(st)
    assert f.tolist() == [0.0, 1.0, 0.0]
