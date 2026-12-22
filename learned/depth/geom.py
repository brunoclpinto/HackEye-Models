"""Geometry shared by the depth-label tools (HKM26.1 D0): camera frame, rotations from the phone attitude, LiDAR cleaning,
back-projection and the label-resolution projection.

Conventions
-----------
* Camera frame: x right, y down, z forward (OpenCV). Depth is planar z (what the LiDAR map holds).
* World frame: CoreMotion's reference frame ``xMagneticNorthZVertical`` (x north, y west, z up), metres.
* ``q`` = CoreMotion attitude [x y z w]; ``Rot(q)`` maps device-frame vectors into the world frame (verified against the
  gravity channel to < 1e-4 deg, see ``tests/test_geom.py`` and README).
* The device frame -> camera frame map comes from the engine's ``iphone.AXIS_MAP`` of the recording's ``video.orientation``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter, minimum_filter
from scipy.spatial.transform import Rotation, Slerp

HERE = Path(__file__).resolve().parent
Arr = np.ndarray


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    return json.loads(Path(path or HERE / "config.json").read_text())


# ----------------------------------------------------------------------------------------------------------------- rotations
def device_to_camera(orientation: str | None) -> Arr:
    """R_dc (3x3): columns are the camera x (right), y (down), z (forward) axes expressed in the CoreMotion device frame."""
    from engine.egosignals import iphone

    m = iphone.AXIS_MAP.get(orientation or "portrait", iphone.AXIS_MAP["portrait"])
    (au, su), (ar, sr), (ab, sb) = m  # up, right, back as signed device axes

    def axis(a: int, s: float) -> Arr:
        v = np.zeros(3)
        v[a] = s
        return v

    up, right, back = axis(au, su), axis(ar, sr), axis(ab, sb)
    return np.stack([right, -up, -back], axis=1)


def fused_attitude(t_imu: Arr, q: Arr, gyro_dev: Arr, tau_s: float) -> Rotation:
    """Complementary filter of the attitude: the device-frame gyro (rad/s, CoreMotion ``rotationRate``) integrated between samples,
    pulled to ``q`` with time constant ``tau_s``. CoreMotion's own fusion lets the accelerometer disturb the attitude at every
    footfall (a few degrees at the gait frequency, 2 Hz); the gyro is clean over short spans, so the result keeps ``q``'s slow
    reference (gravity, magnetic north) and the gyro's fast motion. Returns the device -> world rotations at ``t_imu``."""
    ok = np.isfinite(q).all(axis=1) & np.isfinite(gyro_dev).all(axis=1)
    t, qq, gy = t_imu[ok], q[ok], gyro_dev[ok]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, qq, gy = t[keep], qq[keep], gy[keep]
    rq = Rotation.from_quat(qq)
    n = len(t)
    out = np.empty((n, 4))
    cur = rq[0]
    out[0] = cur.as_quat()
    dts = np.diff(t)
    for k in range(1, n):
        dt = min(dts[k - 1], 0.1)
        cur = cur * Rotation.from_rotvec(0.5 * (gy[k] + gy[k - 1]) * dt)  # body-frame increment
        a = 1.0 - np.exp(-dt / tau_s)
        err = (cur.inv() * rq[k]).as_rotvec()
        cur = cur * Rotation.from_rotvec(a * err)
        out[k] = cur.as_quat()
    return Rotation.from_quat(out)


def camera_rotations_from(rots: Rotation, t_rot: Arr, orientation: str | None, t_query: Arr) -> Arr:
    """R_wc (n, 3, 3) at the query times from device -> world rotations ``rots`` given at ``t_rot`` (slerp, then device -> camera)."""
    tq = np.clip(t_query, t_rot[0], t_rot[-1])
    r_wd = Slerp(t_rot, rots)(tq)
    return (r_wd * Rotation.from_matrix(device_to_camera(orientation))).as_matrix()


def camera_rotations(imu_t: Arr, q: Arr, orientation: str | None, t_query: Arr) -> Arr:
    """R_wc (n, 3, 3) at the query times (video seconds): slerp of the attitude, then device -> camera."""
    ok = np.isfinite(q).all(axis=1) & (np.abs(np.linalg.norm(q, axis=1) - 1) < 0.01)
    t, qq = imu_t[ok], q[ok]
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, qq = t[keep], qq[keep]
    rots = Rotation.from_quat(qq)
    tq = np.clip(t_query, t[0], t[-1])
    r_wd = Slerp(t, rots)(tq)
    return (r_wd * Rotation.from_matrix(device_to_camera(orientation))).as_matrix()


def up_in_camera(r_wc: Arr) -> Arr:
    """World-up (z) expressed in the camera frame for each rotation (n, 3)."""
    return np.einsum("nji,j->ni", r_wc, np.array([0.0, 0.0, 1.0]))


# ------------------------------------------------------------------------------------------------------- LiDAR back-projection
def backproject(depth: Arr, fx: float, fy: float, cx: float, cy: float) -> Arr:
    """(h, w, 3) camera-frame points of a planar depth map (NaN stays NaN)."""
    h, w = depth.shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    z = depth.astype(np.float32)
    return np.stack([(u + 0.5 - cx) / fx * z, (v + 0.5 - cy) / fy * z, z], -1)


def clean_lidar(depth: Arr, cfg: dict[str, Any]) -> tuple[Arr, Arr]:
    """Remove flying pixels and out-of-range values. Returns (cleaned depth with NaN = removed, edge mask).

    A pixel is an edge when it differs from any 8-neighbour by more than max(abs_m, rel x depth) (the LiDAR map is a
    filled-in interpolation, so a depth step is bridged by a ramp of flying pixels); edge pixels are dilated and removed.
    Ground seen at a grazing angle changes by about 2 % per pixel at 8 m, below the relative threshold.
    """
    c = cfg["lidar"]
    d = depth.astype(np.float32).copy()
    d[~np.isfinite(d) | (d <= c["min_m"]) | (d >= c["max_m"])] = np.nan
    big = np.float32(1e3)
    lo = np.where(np.isfinite(d), d, big)
    hi = np.where(np.isfinite(d), d, -big)
    mn = minimum_filter(lo, size=3, mode="nearest")
    mx = maximum_filter(hi, size=3, mode="nearest")
    thr = np.maximum(c["edge_abs_m"], c["edge_rel"] * d)
    edge = np.isfinite(d) & (((mx - d) > thr) | ((d - mn) > thr))
    # isolated pixels (almost no valid neighbour) are unreliable too
    nvalid = np.isfinite(d).astype(np.float32)
    iso = np.isfinite(d) & (_count3(nvalid) <= c["min_neighbours"])
    bad = binary_dilation(edge, iterations=int(c["edge_dilate_px"])) | iso
    d[bad] = np.nan
    return d, edge


def _count3(m: Arr) -> Arr:
    from scipy.ndimage import uniform_filter

    return uniform_filter(m, size=3, mode="constant") * 9.0 - m


def grid_normals(pts: Arr, max_step: float = 0.25) -> Arr:
    """(h, w, 3) unit normals (camera frame, facing the camera) from central differences of an organised point grid; NaN
    where a neighbour is missing or the neighbours are more than ``max_step`` x depth apart."""
    h, w, _ = pts.shape
    n = np.full_like(pts, np.nan)
    dx = pts[1:-1, 2:] - pts[1:-1, :-2]
    dy = pts[2:, 1:-1] - pts[:-2, 1:-1]
    c = np.cross(dx, dy)
    nn = np.linalg.norm(c, axis=-1, keepdims=True)
    z = pts[1:-1, 1:-1, 2:3]
    ok = (nn > 1e-9) & (np.linalg.norm(dx, axis=-1, keepdims=True) < max_step * z) & (
        np.linalg.norm(dy, axis=-1, keepdims=True) < max_step * z
    )
    c = np.where(ok, c / np.maximum(nn, 1e-12), np.nan)
    flip = (c * pts[1:-1, 1:-1]).sum(-1, keepdims=True) > 0  # the normal faces the camera: n . p < 0
    n[1:-1, 1:-1] = np.where(flip, -c, c)
    return n


# --------------------------------------------------------------------------------------------------------------- projection
def project(pts_cam: Arr, k: Arr) -> tuple[Arr, Arr, Arr]:
    """Pixel (u, v) and z of camera-frame points for K = (fx, fy, cx, cy)."""
    z = pts_cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = pts_cam[:, 0] / z * k[0] + k[2]
        v = pts_cam[:, 1] / z * k[1] + k[3]
    return u, v, z


def scale_k(k: Arr, s: float) -> Arr:
    return np.asarray(k, dtype=np.float64) * s


def zbuffer(u: Arr, v: Arr, z: Arr, w: int, h: int, radius: int = 0) -> tuple[Arr, Arr]:
    """Min-depth z-buffer of points at pixel coordinates (floor), optionally splatted over a (2 radius + 1)^2 window.
    Returns (depth (h, w) float32 with inf = empty, index of the winning point (h, w) int64, -1 = none)."""
    ui = np.floor(u).astype(np.int64)
    vi = np.floor(v).astype(np.int64)
    zb = np.full(w * h, np.inf, np.float32)
    win = np.full(w * h, -1, np.int64)
    idx = np.arange(len(z))
    for dv in range(-radius, radius + 1):
        for du in range(-radius, radius + 1):
            uu, vv = ui + du, vi + dv
            ok = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h) & np.isfinite(z) & (z > 0)
            lin = vv[ok] * w + uu[ok]
            zz = z[ok].astype(np.float32)
            order = np.argsort(-zz, kind="stable")  # farthest first, so the nearest write wins
            lin_o, zz_o, id_o = lin[order], zz[order], idx[ok][order]
            upd = zz_o < zb[lin_o]
            zb[lin_o[upd]] = zz_o[upd]
            win[lin_o[upd]] = id_o[upd]
    return zb.reshape(h, w), win.reshape(h, w)
