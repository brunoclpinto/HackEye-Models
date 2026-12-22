"""HKM26.1 D2: image / depth geometry of the teacher fine-tune (pure numpy + cv2, CPU tests in tests/test_teacher.py).

Convention: continuous pixel coordinates (the top-left corner of the top-left pixel is (0, 0), a pixel centre is i + 0.5); cv2 index
coordinates are continuous - 0.5. ``K`` = (fx, fy, cx, cy) of the 1280x720 source frame.

A sample is one homography H (source -> network input) built from, in this order:
  1. a camera rotation R (roll about the optical axis, pitch about x): p' = K R K^-1 p  (GroCo-style, small angles),
  2. a crop of the rotated image (box x0, y0, w, h in source pixels) scaled to the network input (504 x 280),
  3. an optional horizontal flip of the network input.
The target camera is Kt = F C K (a rotation does not change K), so the *canonical* depth the network must predict is
``depth_m * 300 / f_t`` with ``f_t = (fx_t + fy_t) / 2`` in network-input pixels, exactly the focal handling of ``da3metric.py``.
A rotation changes the z of every point: z_t = z_s * (r3 . K^-1 p_s) (r3 = third row of R, p_s = the source pixel).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

CANONICAL_FOCAL = 300.0
NET_W, NET_H = 504, 280  # network input of a 1280x720 frame at process_res 504 (long side 504, short side rounded to 14)
SRC_W, SRC_H = 1280, 720
LABEL_W, LABEL_H = 640, 360


def k_matrix(k: np.ndarray) -> np.ndarray:
    return np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1.0]], np.float64)


def rotation(roll: float, pitch: float) -> np.ndarray:
    """R (X_t = R X_s) for a roll about z (optical axis) and a pitch about x, radians. Camera axes: x right, y down, z forward."""
    cr, sr, cp, sp = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch)
    rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1.0]])
    rx = np.array([[1.0, 0, 0], [0, cp, -sp], [0, sp, cp]])
    return rz @ rx


@dataclass
class Geometry:
    h: np.ndarray  # 3x3 source -> network input, continuous coordinates
    kt: np.ndarray  # (fx, fy, cx, cy) of the network input
    r: np.ndarray  # 3x3 rotation
    k: np.ndarray  # source K (fx, fy, cx, cy)
    out_wh: tuple[int, int]
    identity: bool  # full frame, no rotation, no flip: the exact DA3 resize path

    @property
    def f(self) -> float:
        """Focal of the network input as da3metric.metric_from_canonical uses it: mean of fx, fy (pixels of the input)."""
        return 0.5 * float(self.kt[0] + self.kt[1])


def build_geometry(k: np.ndarray, crop: tuple[float, float, float, float] | None = None, roll: float = 0.0, pitch: float = 0.0,
                   flip: bool = False, src_wh: tuple[int, int] = (SRC_W, SRC_H), out_wh: tuple[int, int] = (NET_W, NET_H)) -> Geometry:
    """Homography of one sample. ``crop`` = (x0, y0, w, h) in the (rotated) source frame; None = the full frame."""
    sw, sh = src_wh
    ow, oh = out_wh
    x0, y0, cw, ch = (0.0, 0.0, float(sw), float(sh)) if crop is None else crop
    km = k_matrix(k)
    r = rotation(roll, pitch)
    sx, sy = ow / cw, oh / ch
    c = np.array([[sx, 0, -x0 * sx], [0, sy, -y0 * sy], [0, 0, 1.0]])
    f = np.array([[-1.0, 0, ow], [0, 1, 0], [0, 0, 1.0]]) if flip else np.eye(3)
    kt_m = f @ c @ km
    h = kt_m @ r @ np.linalg.inv(km)
    kt = np.array([abs(kt_m[0, 0]), kt_m[1, 1], kt_m[0, 2], kt_m[1, 2]])
    identity = crop is None and roll == 0.0 and pitch == 0.0 and not flip
    return Geometry(h, kt, r, np.asarray(k, np.float64), out_wh, identity)


def _to_index(h: np.ndarray) -> np.ndarray:
    """Continuous-coordinate homography -> cv2 index-coordinate homography (p_idx = p_cont - 0.5)."""
    tp = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])
    tm = np.array([[1, 0, -0.5], [0, 1, -0.5], [0, 0, 1.0]])
    return tm @ h @ tp


def da3_resize(rgb: np.ndarray, out_wh: tuple[int, int] = (NET_W, NET_H)) -> np.ndarray:
    """The two-step INTER_AREA resize of the DA3 input processor (long side 504, then rounded to a multiple of 14)."""
    h, w = rgb.shape[:2]
    scale = out_wh[0] / float(w)
    mid = (out_wh[0], max(1, int(round(h * scale))))
    img = cv2.resize(rgb, mid, interpolation=cv2.INTER_AREA)
    if mid != tuple(out_wh):
        img = cv2.resize(img, tuple(out_wh), interpolation=cv2.INTER_AREA)
    return img


def warp_image(rgb: np.ndarray, g: Geometry) -> np.ndarray:
    """RGB uint8 (720, 1280, 3) -> (out_h, out_w, 3). The identity geometry is exactly the DA3 resize; otherwise the source is shrunk
    (INTER_AREA) until the remaining downscale is at most ~1.25x and warped bilinearly (reflect border)."""
    if g.identity:
        return da3_resize(rgb, g.out_wh)
    sh, sw = rgb.shape[:2]
    ow, oh = g.out_wh
    # scale of the homography at the image centre (source px -> output px), largest axis
    cx, cy = sw / 2, sh / 2
    pts = np.array([[cx, cy, 1], [cx + 1, cy, 1], [cx, cy + 1, 1]]).T
    q = g.h @ pts
    q = q[:2] / q[2:]
    s = max(np.linalg.norm(q[:, 1] - q[:, 0]), np.linalg.norm(q[:, 2] - q[:, 0]))  # output px per source px
    a = float(min(1.0, s * 1.25))  # pre-shrink factor of the source
    if a < 0.999:
        w1, h1 = max(1, int(round(sw * a))), max(1, int(round(sh * a)))
        rgb = cv2.resize(rgb, (w1, h1), interpolation=cv2.INTER_AREA)
        sm = np.diag([w1 / sw, h1 / sh, 1.0])
        h_use = g.h @ np.linalg.inv(sm)  # shrunk-source continuous -> output
    else:
        h_use = g.h
    return cv2.warpPerspective(rgb, _to_index(h_use), (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def warp_depth(depth: np.ndarray, g: Geometry, scale_to_src: float = 2.0) -> np.ndarray:
    """Depth label (label_h, label_w) float metres, 0 = invalid, of the *source* camera -> the network-input grid, in metres of the
    target camera (z' = z * r3 . K^-1 p_s for a rotation). Nearest neighbour; pixels whose source falls outside the label are 0.
    ``scale_to_src`` = source pixels per label pixel (2 for 640x360 labels of a 1280x720 frame)."""
    ow, oh = g.out_wh
    lh, lw = depth.shape
    u, v = np.meshgrid(np.arange(ow) + 0.5, np.arange(oh) + 0.5)
    p = np.stack([u, v, np.ones_like(u)], 0).reshape(3, -1)
    ps = np.linalg.inv(g.h) @ p
    ps = ps[:2] / ps[2:]  # source continuous pixels, (2, n)
    ray = np.stack([(ps[0] - g.k[2]) / g.k[0], (ps[1] - g.k[3]) / g.k[1], np.ones(ps.shape[1])], 0)
    zfac = (g.r[2] @ ray).reshape(oh, ow)
    mx = (ps[0] / scale_to_src - 0.5).reshape(oh, ow).astype(np.float32)
    my = (ps[1] / scale_to_src - 0.5).reshape(oh, ow).astype(np.float32)
    out = cv2.remap(depth.astype(np.float32), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    out = out * zfac.astype(np.float32)
    out[(zfac <= 0.05) | ~np.isfinite(out)] = 0
    return out.astype(np.float32)


def warp_weight(w: np.ndarray, g: Geometry, scale_to_src: float = 2.0) -> np.ndarray:
    """Per-pixel weight map (label grid) -> the network-input grid (nearest, 0 outside)."""
    ow, oh = g.out_wh
    u, v = np.meshgrid(np.arange(ow) + 0.5, np.arange(oh) + 0.5)
    p = np.stack([u, v, np.ones_like(u)], 0).reshape(3, -1)
    ps = np.linalg.inv(g.h) @ p
    ps = ps[:2] / ps[2:]
    mx = (ps[0] / scale_to_src - 0.5).reshape(oh, ow).astype(np.float32)
    my = (ps[1] / scale_to_src - 0.5).reshape(oh, ow).astype(np.float32)
    return cv2.remap(w.astype(np.float32), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def sample_geometry(rng: np.random.Generator, k: np.ndarray, aug: dict) -> Geometry:
    """Random geometry from the config's ``aug`` block (crop fraction, roll / pitch sd, flip)."""
    crop = None
    if rng.random() < aug["p_crop"]:
        frac = rng.uniform(aug["crop_min"], 1.0)
        cw, ch = SRC_W * frac, SRC_H * frac
        crop = (rng.uniform(0, SRC_W - cw), rng.uniform(0, SRC_H - ch), cw, ch)
    roll = pitch = 0.0
    if rng.random() < aug["p_rot"]:
        lim = np.radians(aug["rot_max_deg"])
        roll = float(np.clip(rng.normal(0, np.radians(aug["roll_sd_deg"])), -lim, lim))
        pitch = float(np.clip(rng.normal(0, np.radians(aug["pitch_sd_deg"])), -lim, lim))
    flip = bool(rng.random() < aug["p_flip"])
    return build_geometry(k, crop, roll, pitch, flip)


def color_jitter(img: np.ndarray, rng: np.random.Generator, aug: dict) -> np.ndarray:
    """Brightness, contrast, saturation, gamma and a little noise on a uint8 RGB image (applied with probability ``p_color``)."""
    if rng.random() >= aug["p_color"]:
        return img
    x = img.astype(np.float32) / 255.0
    x = x * rng.uniform(1 - aug["brightness"], 1 + aug["brightness"])
    m = x.mean()
    x = (x - m) * rng.uniform(1 - aug["contrast"], 1 + aug["contrast"]) + m
    gray = x.mean(2, keepdims=True)
    x = (x - gray) * rng.uniform(1 - aug["saturation"], 1 + aug["saturation"]) + gray
    x = np.clip(x, 0, 1) ** rng.uniform(1 - aug["gamma"], 1 + aug["gamma"])
    if rng.random() < 0.3:
        x = x + rng.normal(0, aug["noise_sd"], x.shape).astype(np.float32)
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def tier2_quality(views: np.ndarray, sig: np.ndarray, cfg: dict) -> np.ndarray:
    """Weight of an accumulated (tier 2) label from its observation count and pose sigma (cm): in (0, cfg['cap']]."""
    qv = np.clip(views.astype(np.float32) / cfg["views_full"], cfg["views_min"], 1.0)
    qs = np.clip(1.0 - (sig.astype(np.float32) - cfg["sig_free_cm"]) / cfg["sig_span_cm"], cfg["sig_min"], 1.0)
    return (cfg["cap"] * qv * qs).astype(np.float32)
