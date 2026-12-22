"""HKM26.1 D1: metric code of the depth benchmark (pure numpy, CPU tests in tests/test_bench_metrics.py).

Everything is planar z depth in metres against the D0 labels (``tier`` 1 = direct LiDAR, 2 = accumulated). Per frame the
predictions are reduced to small sums per band and tier (n, sum AbsRel, count delta1 < 1.25, sum |error| in metres, a
histogram of ln(pred / gt)), so that recordings, bands and tiers can be pooled afterwards, and a frame-level bootstrap
needs only the per-frame sums.
"""
from __future__ import annotations

from typing import Any

import numpy as np

Arr = np.ndarray
BAND_EDGES = (0.0, 3.0, 6.0, 10.0, 20.0, 30.0)
BAND_NAMES = ("0-3", "3-6", "6-10", "10-20", "20-30")
N_STAT = 4  # n, sum AbsRel, count delta1 < 1.25, sum |pred - gt| (m)
HIST_LO, HIST_HI, HIST_N = -2.0, 2.0, 400  # ln(pred / gt) histogram: 0.01 wide bins, outliers go to the end bins
PRED_MIN_M, PRED_MAX_M = 0.1, 200.0  # the Lab's clip of a metric depth map (lab.store.constants.DEPTH_MIN_M / MAX_M)


def band_index(gt: Arr, edges: tuple[float, ...] = BAND_EDGES) -> Arr:
    """Band of every depth (0..len(edges)-2), -1 outside [edges[0], edges[-1])."""
    b = np.searchsorted(np.asarray(edges), gt, side="right") - 1
    b[(gt < edges[0]) | (gt >= edges[-1]) | ~np.isfinite(gt)] = -1
    return b


def frame_stats(pred: Arr, gt: Arr, tier: Arr, edges: tuple[float, ...] = BAND_EDGES) -> tuple[Arr, Arr]:
    """Sums of one frame: ``stats`` (bands, 2 tiers, N_STAT) float64 and ``hist`` (bands, 2, HIST_N) int32.

    ``pred`` and ``gt`` are (h, w) metres, ``tier`` (h, w) uint8 (1 / 2, anything else is not scored). A pixel whose
    prediction is not finite or not positive counts as a prediction of PRED_MIN_M (a hole is an error, not a skip)."""
    nb = len(edges) - 1
    stats = np.zeros((nb, 2, N_STAT))
    hist = np.zeros((nb, 2, HIST_N), np.int32)
    ok = ((tier == 1) | (tier == 2)) & np.isfinite(gt) & (gt > 0)
    b = band_index(np.where(ok, gt, -1.0), edges)
    ok &= b >= 0
    if not ok.any():
        return stats, hist
    g = gt[ok].astype(np.float64)
    p = np.where(np.isfinite(pred[ok]) & (pred[ok] > 0), pred[ok], PRED_MIN_M).astype(np.float64)
    bb, tt = b[ok], (tier[ok] == 2).astype(np.int64)
    cell = bb * 2 + tt
    n = nb * 2
    ratio = np.maximum(p / g, g / p)
    stats.reshape(n, N_STAT)[:, 0] = np.bincount(cell, minlength=n)
    stats.reshape(n, N_STAT)[:, 1] = np.bincount(cell, weights=np.abs(p - g) / g, minlength=n)
    stats.reshape(n, N_STAT)[:, 2] = np.bincount(cell, weights=(ratio < 1.25).astype(np.float64), minlength=n)
    stats.reshape(n, N_STAT)[:, 3] = np.bincount(cell, weights=np.abs(p - g), minlength=n)
    lr = np.clip(np.log(p / g), HIST_LO, HIST_HI - 1e-9)
    hi = ((lr - HIST_LO) / (HIST_HI - HIST_LO) * HIST_N).astype(np.int64)
    flat = np.bincount(cell * HIST_N + hi, minlength=n * HIST_N)
    hist[:] = flat.reshape(nb, 2, HIST_N)
    return stats, hist


def hist_median_log_ratio(hist: Arr) -> float:
    """Median of ln(pred / gt) from a histogram (bin centre, 0.01 resolution); nan when empty."""
    h = np.asarray(hist, np.float64)
    tot = h.sum()
    if tot <= 0:
        return float("nan")
    c = np.cumsum(h)
    i = int(np.searchsorted(c, tot / 2.0))
    return float(HIST_LO + (i + 0.5) * (HIST_HI - HIST_LO) / HIST_N)


def pool(stats: Arr, tiers: str = "all") -> Arr:
    """(frames, bands, 2, N_STAT) -> (frames, bands, N_STAT) for ``tiers`` in {"1", "2", "all"}."""
    if tiers == "1":
        return stats[:, :, 0]
    if tiers == "2":
        return stats[:, :, 1]
    return stats[:, :, 0] + stats[:, :, 1]


def summarize(s: Arr) -> dict[str, float]:
    """AbsRel, delta1, MAE (m) and n from summed stats (N_STAT,)."""
    n = float(s[0])
    if n <= 0:
        return {"n": 0.0, "absrel": float("nan"), "d1": float("nan"), "mae": float("nan")}
    return {"n": n, "absrel": float(s[1] / n), "d1": float(s[2] / n), "mae": float(s[3] / n)}


def bootstrap_absrel(frame_stats_band: Arr, n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """(AbsRel, lo, hi) of one band: frames are resampled with replacement, the pooled AbsRel is recomputed (95 % CI).

    ``frame_stats_band`` is (frames, N_STAT); frames without pixels in the band are dropped first."""
    s = frame_stats_band[frame_stats_band[:, 0] > 0]
    if len(s) == 0:
        return float("nan"), float("nan"), float("nan")
    mean = float(s[:, 1].sum() / s[:, 0].sum())
    if len(s) < 2:
        return mean, float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), size=(n_boot, len(s)))
    num = s[:, 1][idx].sum(1)
    den = s[:, 0][idx].sum(1)
    v = num / den
    return mean, float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def frame_delta1(stats_frame: Arr) -> tuple[float, float]:
    """(delta1, n) of one frame over all bands and tiers; stats_frame is (bands, 2, N_STAT)."""
    t = stats_frame.sum((0, 1))
    return (float(t[2] / t[0]) if t[0] > 0 else float("nan")), float(t[0])


def scale_failure_rate(stats: Arr, min_px: int = 200, thr: float = 0.5) -> tuple[float, int]:
    """Share of frames (with at least ``min_px`` scored pixels) whose frame delta1 is below ``thr``; also the frame count."""
    d = [frame_delta1(s) for s in stats]
    d1 = np.array([x for x, n in d if n >= min_px])
    if len(d1) == 0:
        return float("nan"), 0
    return float((d1 < thr).mean()), int(len(d1))


# ------------------------------------------------------------------------------------------------------------- alignment
def _valid(pred: Arr, gt: Arr, tier: Arr, max_m: float = BAND_EDGES[-1]) -> Arr:
    return ((tier == 1) | (tier == 2)) & np.isfinite(gt) & (gt > 0) & (gt < max_m) & np.isfinite(pred)


def oracle_scale(pred: Arr, gt: Arr, tier: Arr) -> float:
    """Scale s minimising the sum of squared relative errors ((s p - g) / g)^2 over the labelled pixels: s = sum(p/g) / sum((p/g)^2)."""
    m = _valid(pred, gt, tier)
    if m.sum() < 10:
        return float("nan")
    r = pred[m].astype(np.float64) / gt[m]
    d = float((r * r).sum())
    return float(r.sum() / d) if d > 0 else float("nan")


def oracle_scale_shift(pred: Arr, gt: Arr, tier: Arr) -> tuple[float, float]:
    """(s, b) minimising the sum of squared relative errors ((s p + b - g) / g)^2: weighted least squares with weights 1 / g^2."""
    m = _valid(pred, gt, tier)
    if m.sum() < 10:
        return float("nan"), float("nan")
    p, g = pred[m].astype(np.float64), gt[m].astype(np.float64)
    w = 1.0 / g
    a = np.stack([p * w, w], 1)
    sol = np.linalg.lstsq(a, np.ones(len(g)), rcond=None)[0]
    return float(sol[0]), float(sol[1])


def oracle_disparity(pred: Arr, gt: Arr, tier: Arr) -> tuple[float, float]:
    """ZipDepth's own protocol: (s, b) of the plain least squares of the disparity 1 / gt on the predicted inverse depth."""
    m = _valid(pred, gt, tier)
    if m.sum() < 10:
        return float("nan"), float("nan")
    p, d = pred[m].astype(np.float64), 1.0 / gt[m].astype(np.float64)
    sol = np.linalg.lstsq(np.stack([p, np.ones_like(p)], 1), d, rcond=None)[0]
    return float(sol[0]), float(sol[1])


def apply_scale_shift(pred: Arr, s: float, b: float = 0.0) -> Arr:
    """s * pred + b as a metric depth, clipped to the Lab's metric range."""
    return np.clip(s * pred.astype(np.float64) + b, PRED_MIN_M, PRED_MAX_M).astype(np.float32)


def apply_disparity(pred: Arr, s: float, b: float) -> Arr:
    """Depth of an aligned inverse depth: 1 / clip(s p + b, 1e-3) (the evaluator of ZipDepth), clipped to the metric range."""
    return np.clip(1.0 / np.clip(s * pred.astype(np.float64) + b, 1e-3, None), PRED_MIN_M, PRED_MAX_M).astype(np.float32)


def disparity_to_depth(pred: Arr) -> Arr:
    """Inverse depth with no shift (plane anchor input of ZipDepth): 1 / pred (holes stay nan)."""
    p = pred.astype(np.float64)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p) & (p > 1e-3)
    out[ok] = 1.0 / p[ok]
    return out.astype(np.float32)


def plane_horizon_row(up_cam: Arr, k: Arr, h: float) -> float:
    """Image row (pixels of a frame with height ``h``, intrinsics ``k`` = fx, fy, cx, cy) of the horizon at the principal
    column, from the gravity direction in the camera frame (x right, y down, z forward): the rays with
    up . (x, y, 1) = 0 are level; row = cy - fy * uz / uy."""
    ux, uy, uz = (float(v) for v in up_cam)
    if abs(uy) < 1e-6:
        return float("nan")
    return float(k[3] - k[1] * uz / uy)


def gravity_pitch_deg(up_cam: Arr) -> float:
    """Camera pitch below the horizon (+ = looking down) from the up vector in the camera frame (up . forward = -sin pitch)."""
    return float(np.degrees(np.arcsin(np.clip(-float(up_cam[2]) / max(float(np.linalg.norm(up_cam)), 1e-9), -1, 1))))


def pooled_table(stats: Arr, hist: Arr, tiers: str = "all") -> list[dict[str, Any]]:
    """Per band: pooled summary (n, AbsRel, delta1, MAE, bias = median ln ratio) of the frames given (frames, bands, 2, N_STAT)."""
    s = pool(stats, tiers).sum(0)
    h = hist.sum(0)
    h = h[:, 0] if tiers == "1" else h[:, 1] if tiers == "2" else h.sum(1)
    rows = []
    for i in range(s.shape[0]):
        r = summarize(s[i])
        r["bias"] = hist_median_log_ratio(h[i])
        rows.append(r)
    return rows
