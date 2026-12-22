"""CPU tests of bench_metrics.py (HKM26.1 D1): bands, per-frame sums, alignment, bootstrap, scale failure, gravity horizon."""
from __future__ import annotations

import numpy as np
import pytest

import bench_metrics as bm
import da3metric


def _frame(gt_vals, pred_vals, tiers=None):
    g = np.asarray(gt_vals, np.float32).reshape(1, -1)
    p = np.asarray(pred_vals, np.float32).reshape(1, -1)
    t = np.ones_like(g, np.uint8) if tiers is None else np.asarray(tiers, np.uint8).reshape(1, -1)
    return p, g, t


def test_band_index_edges_and_outside():
    b = bm.band_index(np.array([0.0, 2.99, 3.0, 5.9, 6.0, 9.99, 10.0, 19.9, 20.0, 29.99, 30.0, 45.0, -1.0, np.nan]))
    assert b.tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, -1, -1, -1, -1]


def test_frame_stats_values_per_band_and_tier():
    # band 0: 2 m (tier 1), predicted 3 m -> AbsRel 0.5, |err| 1 m, delta1 fails; band 3: 10 m (tier 2) predicted 10 m
    p, g, t = _frame([2.0, 2.0, 10.0], [3.0, 2.0, 10.0], [1, 1, 2])
    s, h = bm.frame_stats(p, g, t)
    assert s.shape == (5, 2, bm.N_STAT) and h.shape == (5, 2, bm.HIST_N)
    assert s[0, 0].tolist() == pytest.approx([2, 0.5, 1, 1.0])  # n, sum absrel, delta1 count, sum |err|
    assert s[3, 1].tolist() == pytest.approx([1, 0.0, 1, 0.0])
    assert s[0, 1, 0] == 0 and s[3, 0, 0] == 0
    assert h.sum() == 3


def test_untiered_nonpositive_and_far_pixels_are_not_scored_and_holes_are_errors():
    p, g, t = _frame([2.0, 2.0, 2.0, 40.0, 0.0], [2.0, 2.0, np.nan, 40.0, 1.0], [1, 0, 1, 1, 1])
    s, _ = bm.frame_stats(p, g, t)
    # pixel 2 (tier 0) is ignored, pixel 3 (nan prediction) counts as a 0.1 m prediction, 40 m and gt 0 are outside the bands
    assert s[:, :, 0].sum() == 2
    assert s[0, 0, 1] == pytest.approx((0.0 + (2.0 - 0.1) / 2.0))


def test_hist_median_is_the_signed_bias():
    g = np.full((1, 1001), 4.0, np.float32)
    p = np.full((1, 1001), 4.0 * np.exp(0.2), np.float32)
    t = np.ones_like(g, np.uint8)
    _, h = bm.frame_stats(p, g, t)
    assert bm.hist_median_log_ratio(h[1, 0]) == pytest.approx(0.2, abs=0.011)
    p2 = g * np.exp(-0.3)
    _, h2 = bm.frame_stats(p2, g, t)
    assert bm.hist_median_log_ratio(h2[1, 0]) == pytest.approx(-0.3, abs=0.011)
    assert np.isnan(bm.hist_median_log_ratio(np.zeros(bm.HIST_N)))


def test_summarize_and_pool():
    s = np.zeros((2, 5, 2, bm.N_STAT))
    s[0, 0, 0] = [10, 2.0, 8, 5.0]
    s[1, 0, 0] = [10, 4.0, 6, 7.0]
    s[1, 0, 1] = [5, 0.5, 5, 1.0]
    r = bm.summarize(bm.pool(s, "1").sum((0, 1)))
    assert r == {"n": 20.0, "absrel": pytest.approx(0.3), "d1": pytest.approx(0.7), "mae": pytest.approx(0.6)}
    r2 = bm.summarize(bm.pool(s, "all").sum((0, 1)))
    assert r2["n"] == 25.0 and r2["absrel"] == pytest.approx(6.5 / 25)
    assert np.isnan(bm.summarize(np.zeros(bm.N_STAT))["absrel"])


def test_bootstrap_ci_brackets_the_mean_and_shrinks_with_frames():
    rng = np.random.default_rng(1)
    few = np.zeros((10, bm.N_STAT))
    many = np.zeros((400, bm.N_STAT))
    for a in (few, many):
        a[:, 0] = 100
        a[:, 1] = 100 * rng.uniform(0.0, 0.4, len(a))
    m1, lo1, hi1 = bm.bootstrap_absrel(few)
    m2, lo2, hi2 = bm.bootstrap_absrel(many)
    assert lo1 <= m1 <= hi1 and lo2 <= m2 <= hi2
    assert (hi2 - lo2) < (hi1 - lo1)
    assert bm.bootstrap_absrel(few, seed=3) == bm.bootstrap_absrel(few, seed=3)
    assert all(np.isnan(v) for v in bm.bootstrap_absrel(np.zeros((3, bm.N_STAT))))
    assert np.isnan(bm.bootstrap_absrel(few[:1])[1])


def test_scale_failure_rate_counts_frames_below_half_delta1():
    s = np.zeros((4, 5, 2, bm.N_STAT))
    for i, d1 in enumerate([0.9, 0.2, 0.49, 0.5]):  # frames 1 and 2 fail
        s[i, 0, 0] = [1000, 0, 1000 * d1, 0]
    s[3, 0, 0, 0] = 1000
    rate, n = bm.scale_failure_rate(s)
    assert (rate, n) == (0.5, 4)
    s[0, 0, 0, 0] = 50  # too few pixels: dropped
    s[0, 0, 0, 2] = 0
    assert bm.scale_failure_rate(s)[1] == 3


def test_oracle_scale_recovers_a_scaled_map_and_is_relative_error_optimal():
    rng = np.random.default_rng(0)
    g = rng.uniform(1, 25, (60, 80)).astype(np.float32)
    t = np.ones(g.shape, np.uint8)
    p = 0.37 * g
    assert bm.oracle_scale(p, g, t) == pytest.approx(1 / 0.37, rel=1e-5)
    noisy = g * np.exp(rng.normal(0, 0.1, g.shape)).astype(np.float32) * 2.0
    s = bm.oracle_scale(noisy, g, t)
    cost = lambda x: np.mean((x * noisy / g - 1) ** 2)  # noqa: E731
    assert cost(s) <= cost(s * 1.02) and cost(s) <= cost(s * 0.98)


def test_oracle_scale_shift_recovers_both():
    rng = np.random.default_rng(0)
    g = rng.uniform(1, 25, (60, 80)).astype(np.float32)
    t = np.ones(g.shape, np.uint8)
    p = (g - 0.8) / 1.9
    s, b = bm.oracle_scale_shift(p, g, t)
    assert (s, b) == pytest.approx((1.9, 0.8), rel=1e-4)
    out = bm.apply_scale_shift(p, s, b)
    assert np.allclose(out, g, rtol=1e-4)


def test_oracle_disparity_recovers_inverse_depth_and_clips():
    rng = np.random.default_rng(0)
    g = rng.uniform(1, 25, (60, 80)).astype(np.float32)
    t = np.ones(g.shape, np.uint8)
    p = (1.0 / g - 0.01) / 0.5  # affine-invariant inverse depth
    s, b = bm.oracle_disparity(p, g, t)
    assert (s, b) == pytest.approx((0.5, 0.01), rel=1e-4)
    assert np.allclose(bm.apply_disparity(p, s, b), g, rtol=1e-3)
    assert bm.apply_disparity(np.array([0.0]), 1.0, 0.0)[0] == bm.PRED_MAX_M  # 1/1e-3 clipped to the metric range


def test_alignment_ignores_unlabelled_far_and_invalid_pixels():
    g = np.array([[2.0, 4.0, 40.0, 3.0]], np.float32)
    p = np.array([[1.0, 2.0, 1000.0, np.nan]], np.float32)
    t = np.array([[1, 2, 1, 1]], np.uint8)
    assert bm.oracle_scale(np.tile(p, (5, 3)), np.tile(g, (5, 3)), np.tile(t, (5, 3))) == pytest.approx(2.0)
    assert np.isnan(bm.oracle_scale(p, g, t))  # fewer than 10 usable pixels


def test_disparity_to_depth_keeps_holes():
    d = bm.disparity_to_depth(np.array([0.5, 0.0, np.nan, 2.0]))
    assert d[0] == pytest.approx(2.0) and d[3] == pytest.approx(0.5) and np.isnan(d[1]) and np.isnan(d[2])


def test_gravity_horizon_and_pitch():
    k = np.array([900.0, 900.0, 640.0, 360.0])
    # camera level: up = -y (y down) -> horizon through the principal point
    assert bm.plane_horizon_row(np.array([0.0, -1.0, 0.0]), k, 720) == pytest.approx(360.0)
    assert bm.gravity_pitch_deg(np.array([0.0, -1.0, 0.0])) == pytest.approx(0.0)
    # looking down 20 degrees: the forward axis tips toward the ground, up gets a -z component
    a = np.radians(20)
    up = np.array([0.0, -np.cos(a), -np.sin(a)])
    assert bm.gravity_pitch_deg(up) == pytest.approx(20.0)
    assert bm.plane_horizon_row(up, k, 720) == pytest.approx(360.0 - 900.0 * np.tan(a), rel=1e-6)  # horizon above the centre


def test_da3_metric_scaling_uses_the_network_input_focal():
    d = np.full((280, 504), 2.0, np.float32)  # canonical depth of a 504 x 280 network input of a 1280 x 720 frame
    k = np.array([900.0, 900.0, 640.0, 360.0])
    m = da3metric.metric_from_canonical(d, k, (1280, 720))
    f = 0.5 * (900 * 504 / 1280 + 900 * 280 / 720)
    assert np.allclose(m, 2.0 * f / 300.0)
    # twice the focal (a longer lens) -> twice the metric depth for the same canonical output
    assert np.allclose(da3metric.metric_from_canonical(d, 2 * k, (1280, 720)), 2 * m)


def test_pooled_table_by_tier():
    p, g, t = _frame([2.0, 2.0, 12.0], [2.0, 4.0, 12.0], [1, 1, 2])
    s, h = bm.frame_stats(p, g, t)
    rows = bm.pooled_table(s[None], h[None], "all")
    assert rows[0]["n"] == 2 and rows[0]["absrel"] == pytest.approx(0.5) and np.isfinite(rows[0]["bias"])
    assert bm.pooled_table(s[None], h[None], "1")[3]["n"] == 0
    assert bm.pooled_table(s[None], h[None], "2")[3]["n"] == 1
