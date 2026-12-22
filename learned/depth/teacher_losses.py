"""HKM26.1 D2: losses of the teacher fine-tune (torch, CPU tests in tests/test_teacher.py).

All depths are log *canonical* depth (the network's own output space, metres = canonical * f / 300), (B, H, W).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def label_loss(lp: torch.Tensor, lg: torch.Tensor, w: torch.Tensor, silog_weight: float = 0.5, silog_lambda: float = 0.5,
               min_px: int = 64) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Weighted L1 on log depth plus SILog against the labels, per image, then averaged over the images that have labels.

    ``w`` (B, H, W) >= 0 is the label weight (0 = no label). Returns (loss, parts); zero when no image has enough labels."""
    d = lp - lg
    sw = w.sum((1, 2))
    ok = ((w > 0).sum((1, 2)) >= min_px).float()
    swc = sw.clamp_min(1e-6)
    l1 = (w * d.abs()).sum((1, 2)) / swc
    mean = (w * d).sum((1, 2)) / swc
    var = (w * d * d).sum((1, 2)) / swc - silog_lambda * mean * mean
    silog = torch.sqrt(var.clamp_min(1e-8))
    n = ok.sum().clamp_min(1.0)
    l1m, slm = (l1 * ok).sum() / n, (silog * ok).sum() / n
    return l1m + silog_weight * slm, {"l1": l1m.detach(), "silog": slm.detach()}


def gradient_match_loss(lp: torch.Tensor, lt: torch.Tensor, mask: torch.Tensor, scales: tuple[int, ...] = (1, 2, 4, 8)) -> torch.Tensor:
    """Multi-scale gradient matching of the student to the frozen teacher: the spatial gradient of (student - teacher) log depth is
    pushed to zero, so structure (edges, relative layout) is the teacher's while the scale / level may move (MiDaS / Depth Anything
    practice). ``mask`` (B, H, W) in {0, 1}: pixels that count (non-sky)."""
    g0 = (lp - lt)[:, None]
    m0 = mask[:, None].float()
    total = lp.new_zeros(())
    for s in scales:
        g, m = g0, m0
        if s > 1:
            g = F.avg_pool2d(g0, s, s)
            m = -F.max_pool2d(-m0, s, s)  # a cell counts only when all its pixels do
        mx = m[..., :, 1:] * m[..., :, :-1]
        my = m[..., 1:, :] * m[..., :-1, :]
        dx = (g[..., :, 1:] - g[..., :, :-1]).abs() * mx
        dy = (g[..., 1:, :] - g[..., :-1, :]).abs() * my
        total = total + dx.sum() / mx.sum().clamp_min(1.0) + dy.sum() / my.sum().clamp_min(1.0)
    return total / len(scales)


def sky_loss(sky: torch.Tensor, sky_t: torch.Tensor) -> torch.Tensor:
    """The sky head stays where the original teacher has it (the package sets sky pixels to the 99th percentile depth)."""
    return (sky - sky_t).abs().mean()
