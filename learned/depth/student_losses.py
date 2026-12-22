"""HKM26.1 D4: losses of the depth student (torch, CPU tests in tests/test_student_train.py).

All depths are log *canonical* depth (B, H, W), like ``teacher_losses.py`` (which supplies the label and gradient terms); metres =
canonical * f / 300. Masks / weights are (B, H, W) floats, 0 = ignore.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

import teacher_losses as tl

label_loss = tl.label_loss  # L1 on log depth + SILog against sparse LiDAR labels (tier 1 / 2), weights = label weights
gradient_match_loss = tl.gradient_match_loss  # multi-scale gradient / edge matching to a dense target


def laplacian_nll(lp: torch.Tensor, lt: torch.Tensor, unc: torch.Tensor, mask: torch.Tensor, b_min: float = 0.05, k: float = 1.0,
                  b_max: float = 0.6) -> tuple[torch.Tensor, torch.Tensor]:
    """Heteroscedastic Laplacian NLL of the student against the teacher's pseudo-label with the flip-TTA disagreement as the scale:
    b = clamp(b_min + k * unc, b_max) per pixel (unc = |ln d - ln d_flip|, ``pseudo_io.decode_unc``), loss = |lp - lt| / b + ln(b / b_min).
    Where the teacher disagrees with itself (edges, glass, sky) the pixel counts less, and the ln b term keeps the scale honest.
    Returns (loss averaged over the masked pixels of each image then over the images that have any, mean |error|)."""
    b = (b_min + k * unc).clamp(max=b_max)
    err = (lp - lt).abs()
    nll = err / b + torch.log(b / b_min)
    m = mask.float()
    n = m.sum((1, 2))
    ok = (n >= 16).float()
    per = (nll * m).sum((1, 2)) / n.clamp_min(1.0)
    l1 = (err * m).sum((1, 2)) / n.clamp_min(1.0)
    cnt = ok.sum().clamp_min(1.0)
    return (per * ok).sum() / cnt, ((l1 * ok).sum() / cnt).detach()


def ssi_loss(lp: torch.Tensor, lt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Scale-and-shift-invariant loss in inverse depth (MiDaS / Depth Anything practice) for the relative-only data (Vistas): the student's
    disparity is least-squares aligned (scale + shift, per image) to the teacher's, then |aligned - target| / mean target."""
    pd, td = torch.exp(-lp), torch.exp(-lt)
    m = mask.float()
    n = m.sum((1, 2)).clamp_min(1.0)
    mp, mt = (pd * m).sum((1, 2)) / n, (td * m).sum((1, 2)) / n
    dp, dt = (pd - mp[:, None, None]) * m, (td - mt[:, None, None]) * m
    s = (dp * dt).sum((1, 2)) / (dp * dp).sum((1, 2)).clamp_min(1e-8)
    al = s[:, None, None] * (pd - mp[:, None, None]) + mt[:, None, None]
    ok = (m.sum((1, 2)) >= 64).float()
    per = ((al - td).abs() * m).sum((1, 2)) / n / mt.clamp_min(1e-6)
    return (per * ok).sum() / ok.sum().clamp_min(1.0)


def temporal_gm_loss(lp0: torch.Tensor, lp1: torch.Tensor, d0: torch.Tensor, w0: torch.Tensor, kt: torch.Tensor, rot: torch.Tensor,
                     trans: torch.Tensor, z_min: float = 0.3, plausible: float = 0.693) -> tuple[torch.Tensor, torch.Tensor]:
    """Temporal gradient matching with the D0 poses. Frame t has the label depth ``d0`` (metres, 0 = none; weights ``w0``); a label pixel's
    3D point is moved into frame t+gap with (``rot``, ``trans``: p1 = R p0 + t, camera t -> camera t+gap) and seen at pixel u1 with depth z1.
    The *change* of the predicted log depth must follow the geometry:  (lp1(u1) - lp0(u0)) = ln z1 - ln d0 , so a constant level error
    (which the label loss owns) costs nothing while step-count flips (the same wall at two depths in two frames) do. Pixels whose
    predicted change deviates from the geometric one by more than ``plausible`` (ln 2) are skipped (occlusion / dynamic / pose error).
    kt (B, 4) = fx, fy, cx, cy of the network input (continuous pixel coordinates); lp0 / lp1 / d0 at the same (H, W).
    Returns (loss, fraction of label pixels used)."""
    b, h, w = lp0.shape
    v, u = torch.meshgrid(torch.arange(h, device=lp0.device) + 0.5, torch.arange(w, device=lp0.device) + 0.5, indexing="ij")
    fx, fy, cx, cy = (kt[:, i].view(b, 1, 1) for i in range(4))
    z0 = d0.clamp_min(1e-3)
    p0 = torch.stack([(u[None] - cx) / fx * z0, (v[None] - cy) / fy * z0, z0], dim=-1)  # (B, H, W, 3)
    p1 = torch.einsum("bij,bhwj->bhwi", rot, p0) + trans[:, None, None, :]
    z1 = p1[..., 2]
    u1 = fx * p1[..., 0] / z1.clamp_min(1e-3) + cx
    v1 = fy * p1[..., 1] / z1.clamp_min(1e-3) + cy
    inside = (u1 > 0.5) & (u1 < w - 0.5) & (v1 > 0.5) & (v1 < h - 0.5) & (z1 > z_min)
    grid = torch.stack([u1 / w * 2 - 1, v1 / h * 2 - 1], dim=-1)
    s1 = F.grid_sample(lp1[:, None], grid, mode="bilinear", padding_mode="border", align_corners=False)[:, 0]
    ln_z1 = torch.log(z1.clamp_min(1e-3))
    # canonical offset of the target: lp is ln(d * 300 / f), the same f in both frames, so ln z1 - ln d0 is the expected change of lp
    exp_delta = ln_z1 - torch.log(z0)
    pred_delta = s1 - lp0
    with torch.no_grad():
        # plausibility, on the change of level (the shared level error cancels)
        level_ok = (pred_delta - exp_delta).abs() < plausible
    m = (w0 > 0) & (d0 > 0.3) & inside & level_ok
    wm = w0 * m
    loss = (wm * F.smooth_l1_loss(pred_delta, exp_delta, reduction="none", beta=0.05)).sum() / wm.sum().clamp_min(1.0)
    frac = m.float().sum() / ((w0 > 0) & (d0 > 0.3)).float().sum().clamp_min(1.0)
    return loss, frac.detach()


def flip_pose(rot: torch.Tensor, trans: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Relative pose of horizontally mirrored cameras: S R S, S t with S = diag(-1, 1, 1)."""
    s = torch.tensor([-1.0, 1.0, 1.0], device=rot.device, dtype=rot.dtype)
    return rot * s[None, :, None] * s[None, None, :], trans * s[None]
