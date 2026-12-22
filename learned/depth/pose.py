"""HKM26.1 D0: metric 6-DoF camera pose per LiDAR frame.

Rotation: the CoreMotion attitude ``q`` (100 Hz, slerped to the frame time) mapped into the camera frame. Translation:
scan-to-local-map point-to-plane ICP on static, cleaned LiDAR points with the rotation fixed to ``q`` and a weak constant-
velocity prior (the prior only matters along the directions the scene does not constrain, e.g. forward on a bare floor).
A global sparse least squares then smooths the chain: anisotropic ICP step weights, zero-velocity updates when the IMU says
the phone is still, and weak GPS window anchors (displacement over >= 30 s windows, hAcc ~5 m). Drift is reported against
the DA3 multi-view reference track (0014) and the GPS path length.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import geom

Arr = np.ndarray


# ------------------------------------------------------------------------------------------------------- per-frame points
def static_mask_lidar(mask_bits: Arr, lw: int = 320, lh: int = 180) -> Arr:
    """(180, 320) bool of LiDAR pixels that are NOT a mover / sky at the 640x360 label mask (any hit in the 2x2 block)."""
    import build_labels as B

    mv = B.unpack_mask(mask_bits[0])
    sk = B.unpack_mask(mask_bits[1])
    m = (mv | sk).reshape(lh, 2, lw, 2).any(axis=(1, 3))
    return ~m


def prep_frame(depth16: Arr, static: Arr, k4: Arr, cfg: dict[str, Any], stride: int) -> tuple[Arr, Arr]:
    """Cleaned static points (m, 3) and unit normals (m, 3) of one LiDAR frame, camera frame, sampled every ``stride`` px."""
    d, _ = geom.clean_lidar(depth16.astype(np.float32), cfg)
    d[~static] = np.nan
    pts = geom.backproject(d, *[float(v) for v in k4])
    nrm = geom.grid_normals(pts, cfg["pose"]["normal_max_step"])
    sel = np.zeros(d.shape, bool)
    sel[stride // 2 :: stride, stride // 2 :: stride] = True
    ok = sel & np.isfinite(d) & np.isfinite(nrm[..., 0])
    return pts[ok].astype(np.float64), nrm[ok].astype(np.float64)


# --------------------------------------------------------------------------------------------------- 6-DoF scan-to-map solve
def _skew(v: Arr) -> Arr:
    z = np.zeros(len(v))
    return np.stack([np.stack([z, -v[:, 2], v[:, 1]], 1), np.stack([v[:, 2], z, -v[:, 0]], 1), np.stack([-v[:, 1], v[:, 0], z], 1)], 1)


def solve_pose(
    p_c: Arr, n_c: Arr, r_q: Arr, tree: cKDTree, q_pts: Arr, q_nrm: Arr, t_init: Arr, t_prior: Arr, lam_t: float, pc: dict[str, Any],
    vo: tuple[Arr, Arr, float] | None = None, rot_fixed: bool = False, along: tuple[Arr, float, float] | None = None,
) -> dict[str, Any]:
    """Gauss-Newton for one frame's pose: R = Exp(w) r_q (a small correction of the IMU attitude), T.

    Terms: point-to-plane distances of the frame's static LiDAR points to the local map (sigma ``icp_sigma_m``); the angular
    ray residual of the tracked features whose 3D position is known (``vo`` = world points, camera-frame rays, focal px;
    sigma ``vo_sigma_px``); a Gaussian prior on T (constant velocity / stillness, ``lam_t`` = information 1/m^2) and on the
    attitude correction (``rot_sigma_rad``). Returns T, R, the 3x3 information of T marginalised over the rotation, the
    rms point-to-plane residual and the inlier counts (rms NaN: too few correspondences, the pose then rests on VO / the prior).
    """
    sig_i2 = pc["icp_sigma_m"] ** 2
    lam_r = 1e12 if rot_fixed else 1.0 / pc["rot_sigma_rad"] ** 2
    w_acc = np.zeros(3)
    t = t_init.copy()
    iters = int(pc["icp_iters"])
    rms, ninl, nvo = float("nan"), 0, 0
    h6 = np.zeros((6, 6))
    rot = _rot(w_acc) @ r_q
    for it in range(iters):
        rot = _rot(w_acc) @ r_q
        dmax = pc["max_corr_m"] + (pc["min_corr_m"] - pc["max_corr_m"]) * it / max(iters - 1, 1)
        a_c = p_c @ rot.T
        p = a_c + t
        h6 = np.zeros((6, 6))
        g6 = np.zeros(6)
        dist, idx = tree.query(p, k=1, distance_upper_bound=dmax)
        ok = np.isfinite(dist)
        if ok.sum() >= pc["min_points"]:
            idx = idx[ok]
            nq = q_nrm[idx]
            n_w = n_c[ok] @ rot.T
            ok2 = (nq * n_w).sum(1) > 0.8
            idx, nq, pp, aa = idx[ok2], nq[ok2], p[ok][ok2], a_c[ok][ok2]
            res = ((pp - q_pts[idx]) * nq).sum(1)
            w = np.minimum(1.0, pc["huber_m"] / np.maximum(np.abs(res), 1e-9)) / sig_i2
            j6 = np.concatenate([np.cross(aa, nq), nq], axis=1)
            h6 += (j6 * w[:, None]).T @ j6
            g6 += (j6 * (w * res)[:, None]).sum(0)
            rms, ninl = float(np.sqrt(np.mean(res**2))), int(len(res))
        else:
            rms, ninl = float("nan"), int(ok.sum())
        if vo is not None:
            xw, ray_c, fpx = vo
            ray = ray_c @ rot.T
            ray /= np.linalg.norm(ray, axis=1, keepdims=True)
            d = xw - t
            rho = np.linalg.norm(d, axis=1)
            u = d / rho[:, None]
            e = np.cross(ray, u)
            en = np.linalg.norm(e, axis=1)
            thr = pc["vo_huber_px"] / fpx
            cut = max(6 * thr, float(np.percentile(en, 70)) * 2.0) if it < 2 else 6 * thr
            wv = np.minimum(1.0, thr / np.maximum(en, 1e-9)) * (en < cut) / (pc["vo_sigma_px"] / fpx) ** 2
            nvo = int((wv > 0).sum())
            j_w = ray[:, :, None] * u[:, None, :] - (ray * u).sum(1)[:, None, None] * np.eye(3)[None]
            pu = np.eye(3)[None] - u[:, :, None] * u[:, None, :]
            j_t = -(_skew(ray) @ pu) / rho[:, None, None]
            j3 = np.concatenate([j_w, j_t], axis=2)  # (m, 3, 6)
            h6 += np.einsum("n,nki,nkj->ij", wv, j3, j3)
            g6 += np.einsum("n,nki,nk->i", wv, j3, e)
        prior = np.zeros(6)
        prior[:3] = lam_r
        prior[3:] = lam_t
        gp = prior * np.concatenate([w_acc, t - t_prior])
        if along is not None:  # the step along the walk is the visual pass's (the attitude correction may not soak it up)
            u_dir, target, lam_u = along
            h6[3:, 3:] += lam_u * np.outer(u_dir, u_dir)
            gp[3:] += lam_u * u_dir * (u_dir @ t - target)
        dx = -np.linalg.solve(h6 + np.diag(prior), g6 + gp)
        w_acc = (_rotation(dx[:3]) * _rotation(w_acc)).as_rotvec()
        # the attitude correction is boxed: tilt about the horizontal world axes (gravity is known to a degree or so), yaw about the vertical one
        lim = np.radians([pc["rot_tilt_max_deg"], pc["rot_tilt_max_deg"], pc["rot_yaw_max_deg"]])
        w_acc = np.clip(w_acc, -lim, lim)
        t = t + dx[3:]
        if np.linalg.norm(dx[3:]) < 2e-4 and np.linalg.norm(dx[:3]) < 2e-5:
            break
    rot = _rot(w_acc) @ r_q
    a_rr = h6[:3, :3] + lam_r * np.eye(3)
    h_t = h6[3:, 3:] - h6[3:, :3] @ np.linalg.solve(a_rr, h6[:3, 3:])
    return {"T": t, "R": rot, "info": 0.5 * (h_t + h_t.T), "rms": rms, "ninl": ninl, "nvo": nvo, "rot_corr_deg": float(np.degrees(np.linalg.norm(w_acc)))}


def _rotation(v: Arr) -> Any:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(v)


def _rot(v: Arr) -> Arr:
    return _rotation(v).as_matrix()


# ------------------------------------------------------------------------------------------------------ visual odometry
def vo_features(gray: Arr, depth_clean: Arr, k_rgb: Arr, pc: dict[str, Any]) -> tuple[Arr, Arr] | None:
    """Corners of ``gray`` (1280x720) that fall on a valid static LiDAR pixel: (pixel xy (m, 2), camera-frame 3D (m, 3))."""
    import cv2

    h, w = gray.shape
    valid = np.isfinite(depth_clean)
    m = cv2.resize(valid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    m = cv2.erode(m, np.ones((9, 9), np.uint8))
    pts = cv2.goodFeaturesToTrack(gray, int(pc["vo_max_features"]), float(pc["vo_quality"]), float(pc["vo_min_dist_px"]), mask=m * 255)
    if pts is None or len(pts) < 20:
        return None
    xy = pts.reshape(-1, 2)
    z = depth_clean[np.clip((xy[:, 1] / 4).astype(int), 0, 179), np.clip((xy[:, 0] / 4).astype(int), 0, 319)]
    ok = np.isfinite(z)
    xy, z = xy[ok], z[ok].astype(np.float64)
    fx, fy, cx, cy = (float(v) for v in k_rgb)
    x3 = np.stack([(xy[:, 0] - cx) / fx * z, (xy[:, 1] - cy) / fy * z, z], 1)
    return xy.astype(np.float32), x3


def track_points(xy0: Arr, gray0: Arr, gray1: Arr, k1: Arr, pc: dict[str, Any]) -> tuple[Arr, Arr] | None:
    """Pyramidal LK of the features into the next frame with a forward-backward check. Returns (kept mask over ``xy0``,
    camera-frame rays (m, 3) of the tracked pixels for intrinsics ``k1``)."""
    import cv2

    p1, st, _ = cv2.calcOpticalFlowPyrLK(gray0, gray1, xy0.reshape(-1, 1, 2), None, winSize=(21, 21), maxLevel=3)
    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(gray1, gray0, p1, None, winSize=(21, 21), maxLevel=3)
    p1, p0b = p1.reshape(-1, 2), p0b.reshape(-1, 2)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm(p0b - xy0, axis=1) < pc["vo_fb_px"])
    if ok.sum() < pc["vo_min_inliers"]:
        return None
    fx, fy, cx, cy = (float(v) for v in k1)
    ray_c = np.stack([(p1[ok, 0] - cx) / fx, (p1[ok, 1] - cy) / fy, np.ones(int(ok.sum()))], 1)
    return ok, ray_c


def stationary_flags(sens: dict[str, Any], t: Arr, pc: dict[str, Any]) -> Arr:
    """Per frame: True when the phone has been still (accel + gyro activity below ``stationary_energy``) for
    ``stationary_min_s``. Uses ``engine.egosignals.imu.motion_energy``, the Lab's stillness signal."""
    from engine.egosignals import imu

    te, e = imu.motion_energy(sens, 0.5)
    quiet = e < pc["stationary_energy"]
    ei = np.interp(t, te, quiet.astype(float)) > 0.99
    out = np.zeros(len(t), bool)
    spans = imu.spans(t, ei, pc["stationary_min_s"])
    for a, b in spans:
        out[(t >= a) & (t <= b)] = True
    return out


def run_icp_chain(d: Path, sens: dict[str, Any], cfg: dict[str, Any], limit: int | None = None, r_override: Arr | None = None,
                  mode: str = "joint", speed_ref: Arr | None = None) -> dict[str, Arr]:
    """One pass over the frames. ``mode`` "vo": the attitude stays ``r_override`` (the IMU's), the translation comes from the
    LiDAR-scaled visual rays (which carry the metric travel), with the geometry as a weak term (``vo_icp_sigma_m``). ``mode``
    "joint": the same rays and the geometry (``icp_sigma_m``) also correct the attitude per frame (prior ``rot_sigma_rad``)."""
    import cv2

    pc = cfg["pose"]
    meta = np.load(d / "meta.npz")
    raw = np.load(d / "lidar_raw.npy", mmap_mode="r")
    masks = np.load(d / "masks.npy", mmap_mode="r")
    t = meta["t"]
    r_q = meta["r_wc"] if r_override is None else r_override
    k_l = meta["k_lidar"]
    k_rgb = meta["k_rgb"]
    n = len(t) if not limit else min(limit, len(t))
    stat = stationary_flags(sens, t[:n], pc)
    T = np.zeros((n, 3))
    R = np.array(r_q[:n], dtype=float)
    info = np.zeros((n, 3, 3))
    rms = np.full(n, np.nan)
    ninl = np.zeros(n, int)
    vo_n = np.zeros(n, int)
    rot_corr = np.zeros(n)
    sig_step = np.zeros(n)
    vel = np.zeros(3)
    use_vo = bool(pc["use_vo"])
    pcs = dict(pc)
    if mode == "vo":
        pcs["icp_sigma_m"] = pc["vo_icp_sigma_m"]
        pcs["rot_sigma_rad"] = 1.0
    prev_gray = None
    prev_feat: tuple[Arr, Arr] | None = None
    frames: list[tuple[Arr, Arr]] = []  # (world points, world normals) of recent frames
    tree: cKDTree | None = None
    q_pts = q_nrm = None
    stride = int(pc["icp_stride"])
    t_start = time.time()
    for i in range(n):
        p_c, n_c = prep_frame(raw[i], static_mask_lidar(masks[i]), k_l[i], cfg, stride)
        gray = cv2.imread(str(d / "rgb" / f"{i:06d}.jpg"), cv2.IMREAD_GRAYSCALE) if use_vo else None
        if i > 0 and tree is not None:
            dt = t[i] - t[i - 1]
            still = bool(stat[i])
            t_pred = T[i - 1] + (0.0 if still or dt > 0.4 else vel * dt)
            lam_t = 1e8 if still else 1.0 / pc["prior_sigma_t_m"] ** 2
            vo = None
            if use_vo and prev_feat is not None and prev_gray is not None and gray is not None and dt < 0.2 and not still:
                got = track_points(prev_feat[0], prev_gray, gray, k_rgb[i], pc)
                if got is not None:
                    ok, ray_c = got
                    vo = (prev_feat[1][ok] @ R[i - 1].T + T[i - 1], ray_c, float(k_rgb[i][0]))
            # step 1: attitude correction + translation from the geometry alone (the visual rays could trade rotation against
            # forward translation); step 2: the visual rays and the geometry fix the translation at that attitude
            along = None
            k0 = max(0, i - 1 - int(pc["along_dir_frames"]))
            if speed_ref is not None and mode == "joint" and not still and i - 1 - k0 >= 5:
                past = T[i - 1] - T[k0]
                if np.linalg.norm(past) > 0.3:
                    u_dir = past / np.linalg.norm(past)
                    along = (u_dir, float(u_dir @ T[i - 1] + speed_ref[i] * dt), 1.0 / pc["along_sigma_m"] ** 2)
            sol = solve_pose(p_c, n_c, r_q[i], tree, q_pts, q_nrm, t_pred, t_pred, lam_t, pcs, vo, rot_fixed=(mode == "vo"), along=along)
            T[i], R[i], info[i], rms[i], ninl[i], vo_n[i], rot_corr[i] = (sol["T"], sol["R"], sol["info"], sol["rms"], sol["ninl"], sol["nvo"], sol["rot_corr_deg"])
            have = np.isfinite(rms[i]) or vo is not None
            a = info[i] + (lam_t if lam_t < 1e7 else 1e4) * np.eye(3)
            sig_step[i] = np.sqrt(2.5e-5 + np.trace(np.linalg.inv(a)) / 3.0)
            if dt > 0 and not still and have:
                vel = pc["vel_smooth"] * vel + (1 - pc["vel_smooth"]) * (T[i] - T[i - 1]) / dt
            elif still:
                vel = vel * 0.0
        if use_vo and gray is not None:
            dcl, _e = geom.clean_lidar(raw[i].astype(np.float32), cfg)
            dcl[~static_mask_lidar(masks[i])] = np.nan
            prev_feat = vo_features(gray, dcl, k_rgb[i], pc)
            prev_gray = gray
        frames.append((p_c @ R[i].T + T[i], n_c @ R[i].T))
        frames = frames[-int(pc["map_frames"]) :]
        if i % int(pc["keyframe_every"]) == 0 or tree is None:
            q_pts = np.concatenate([f[0] for f in frames])
            q_nrm = np.concatenate([f[1] for f in frames])
            tree = cKDTree(q_pts)
        if i % 1000 == 0:
            print(f"[pose] {d.name}: icp {i}/{n} ({(i + 1) / (time.time() - t_start):.1f} fps)", flush=True)
    return {"T_icp": T, "R": R, "info": info, "rms": rms, "ninl": ninl, "sig_step": sig_step, "stationary": stat, "vo_inliers": vo_n,
            "rot_corr_deg": rot_corr}


def visual_speed(t_a: Arr, t: Arr, win_s: float) -> Arr:
    """Speed (m/s) of the visual chain: net 3D displacement over a centred window (position noise telescopes, step noise does not)."""
    fps = 1.0 / float(np.median(np.diff(t)))
    h = max(int(win_s * fps) // 2, 1)
    idx = np.arange(len(t))
    lo, hi = np.clip(idx - h, 0, len(t) - 1), np.clip(idx + h, 0, len(t) - 1)
    return np.linalg.norm(t_a[hi] - t_a[lo], axis=1) / np.maximum(t[hi] - t[lo], 1e-3)


# ----------------------------------------------------------------------------------------------------------- smoothing
def gps_track(sens: dict[str, Any], max_hacc: float) -> tuple[Arr, Arr, Arr, Arr]:
    """GPS in the CoreMotion world frame (x north, y west): (t, x, y, hAcc); fixes with hAcc > max_hacc dropped."""
    from engine.egosignals import imu

    e, nth = imu.gps_xy(sens)
    gt = np.asarray(sens["gps_t"], float)
    hacc = np.asarray(sens["gps_dop"], float) * 5.0
    ok = (np.asarray(sens["gps_fix"]) >= 2) & (hacc <= max_hacc) & np.isfinite(e) & np.isfinite(nth)
    return gt[ok], nth[ok], -e[ok], hacc[ok]


def smooth_chain(t: Arr, chain: dict[str, Arr], sens: dict[str, Any], cfg: dict[str, Any], use_gps: bool = True) -> tuple[Arr, dict[str, Any]]:
    """Global least squares over all positions (n x 3). See the module docstring."""
    pc = cfg["pose"]
    n = len(t)
    T0 = chain["T_icp"]
    info = chain["info"]
    stat = chain["stationary"]
    rows: list[Any] = []
    cols: list[Any] = []
    vals: list[float] = []
    rhs = np.zeros(3 * n)
    # normal equations accumulated directly: A (3n x 3n sparse), b
    blocks_i: list[Arr] = []
    blocks_j: list[Arr] = []
    blocks_v: list[Arr] = []

    def add_pair(a: int, b: int, w3: Arr, delta: Arr) -> None:
        """Term (T[b] - T[a] - delta)^T W (T[b] - T[a] - delta)."""
        for (p, q_, s) in ((a, a, 1.0), (b, b, 1.0), (a, b, -1.0), (b, a, -1.0)):
            ii, jj = np.meshgrid(np.arange(3) + 3 * p, np.arange(3) + 3 * q_, indexing="ij")
            blocks_i.append(ii.ravel())
            blocks_j.append(jj.ravel())
            blocks_v.append(s * w3.ravel())
        wd = w3 @ delta
        rhs[3 * b : 3 * b + 3] += wd
        rhs[3 * a : 3 * a + 3] -= wd

    floor2 = pc["smooth_icp_sigma_m"] ** 2
    weak2 = pc["smooth_weak_axis_sigma_m"] ** 2
    for i in range(1, n):
        delta = T0[i] - T0[i - 1]
        if stat[i]:
            w3 = np.eye(3) / pc["zupt_sigma_m"] ** 2
            delta = np.zeros(3)
        else:
            h = info[i]
            lam, v = np.linalg.eigh(h)
            lam = np.maximum(lam, 0.0)
            sig2 = floor2 + (np.maximum(chain["rms"][i], 0.02) ** 2 if np.isfinite(chain["rms"][i]) else 0.05**2) / np.maximum(lam, 1e-6)
            sig2 = np.minimum(sig2, weak2)
            w3 = (v / sig2) @ v.T
        add_pair(i - 1, i, w3, delta)
    n_gps = 0
    gps_info: dict[str, Any] = {}
    if use_gps:
        gt, gx, gy, gh = gps_track(sens, pc["gps_min_hacc_m"])
        if len(gt) > 4:
            w = pc["gps_window_s"]
            starts = np.arange(t[0], t[-1] - w, pc["gps_stride_s"])
            for s0 in starts:
                a = int(np.searchsorted(t, s0))
                b = int(np.searchsorted(t, s0 + w))
                if b >= n or b - a < 10:
                    continue
                ga = _gps_at(gt, gx, gy, gh, t[a])
                gb = _gps_at(gt, gx, gy, gh, t[b])
                if ga is None or gb is None:
                    continue
                sig = pc["gps_sigma_scale"] * np.sqrt(ga[2] ** 2 + gb[2] ** 2)
                wxy = np.diag([1 / sig**2, 1 / sig**2, 0.0])
                add_pair(a, b, wxy, np.array([gb[0] - ga[0], gb[1] - ga[1], 0.0]))
                n_gps += 1
    gps_info["windows"] = n_gps
    # gauge: T[0] fixed
    blocks_i.append(np.arange(3))
    blocks_j.append(np.arange(3))
    blocks_v.append(np.full(3, 1e9))
    a_mat = sp.coo_matrix((np.concatenate(blocks_v), (np.concatenate(blocks_i), np.concatenate(blocks_j))), shape=(3 * n, 3 * n)).tocsc()
    a_mat = a_mat + sp.identity(3 * n, format="csc") * 1e-9
    x = spla.spsolve(a_mat, rhs)
    return x.reshape(n, 3), gps_info


def _gps_at(gt: Arr, gx: Arr, gy: Arr, gh: Arr, t: float) -> tuple[float, float, float] | None:
    j = int(np.searchsorted(gt, t))
    c = [k for k in (j - 1, j) if 0 <= k < len(gt)]
    if not c:
        return None
    k = min(c, key=lambda m: abs(gt[m] - t))
    if abs(gt[k] - t) > 3.0:
        return None
    return float(gx[k]), float(gy[k]), float(gh[k])


# ----------------------------------------------------------------------------------------------------------- drift report
def kabsch2d(a: Arr, b: Arr) -> tuple[Arr, Arr]:
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    s = np.diag([1.0, float(np.sign(np.linalg.det(vt.T @ u.T)) or 1.0)])
    r = vt.T @ s @ u.T
    return r, cb - r @ ca


def path_len(xy: Arr) -> float:
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def drift_report(t: Arr, T: Arr, sens: dict[str, Any], cfg: dict[str, Any], ref_track: Path | None, name: str) -> dict[str, Any]:
    out: dict[str, Any] = {"rec": name}
    xy = T[:, :2]
    out["path_m"] = path_len(xy)
    out["duration_s"] = float(t[-1] - t[0])
    gt, gx, gy, gh = gps_track(sens, 30.0)
    if len(gt) > 10:
        g = np.stack([gx, gy], 1)
        out["gps_path_m_raw"] = path_len(g)
        # per 60 s window: displacement and path length of ours vs GPS (GPS path is inflated by noise, so displacement is the fair test)
        rows = []
        for s0 in np.arange(t[0], t[-1] - 60.0, 30.0):
            a, b = int(np.searchsorted(t, s0)), int(np.searchsorted(t, s0 + 60.0))
            ga, gb = _gps_at(gt, gx, gy, gh, t[a]), _gps_at(gt, gx, gy, gh, t[min(b, len(t) - 1)])
            if ga is None or gb is None or b >= len(t):
                continue
            dg = np.array([gb[0] - ga[0], gb[1] - ga[1]])
            do = xy[b] - xy[a]
            if np.linalg.norm(dg) < 15.0:
                continue
            rows.append((np.linalg.norm(do) / np.linalg.norm(dg), np.linalg.norm(do - dg), np.degrees(_ang(do, dg))))
        if rows:
            r = np.array(rows)
            out["gps_windows_60s"] = {
                "n": len(r),
                "disp_ratio_median": float(np.median(r[:, 0])),
                "disp_ratio_p10_p90": [float(np.percentile(r[:, 0], 10)), float(np.percentile(r[:, 0], 90))],
                "disp_err_m_median": float(np.median(r[:, 1])),
                "heading_diff_deg_median_abs": float(np.median(np.abs(r[:, 2]))),
            }
        # whole-track GPS fit (rigid 2D, no scale)
        ours = np.stack([np.interp(gt, t, xy[:, 0]), np.interp(gt, t, xy[:, 1])], 1)
        inr = (gt >= t[0]) & (gt <= t[-1])
        if inr.sum() > 10:
            rr, tt = kabsch2d(ours[inr], g[inr])
            err = np.linalg.norm(ours[inr] @ rr.T + tt - g[inr], axis=1)
            out["gps_rigid_fit_rms_m"] = float(np.sqrt(np.mean(err**2)))
    if ref_track is not None and ref_track.exists():
        z = np.load(ref_track, allow_pickle=True)
        rt, rxy = np.asarray(z["t"], float), np.asarray(z["xy"], float)
        m = (rt >= t[0]) & (rt <= t[-1])
        rt, rxy = rt[m], rxy[m]
        ours = np.stack([np.interp(rt, t, xy[:, 0]), np.interp(rt, t, xy[:, 1])], 1)
        best = None
        for flip in (1.0, -1.0):  # the reference's handedness is unknown: keep the better of the two, report which
            o2 = ours * np.array([1.0, flip])
            rr, tt = kabsch2d(o2, rxy)
            e = np.linalg.norm(o2 @ rr.T + tt - rxy, axis=1)
            if best is None or e.mean() < best[0]:
                best = (float(e.mean()), flip, e, rr, tt)
        assert best is not None
        _, flip, e, _, _ = best
        seg = []
        wlen = int(30.0 / 0.5)
        o2 = ours * np.array([1.0, flip])
        for a in range(0, len(rt) - wlen, wlen // 2):
            b = a + wlen
            rr, tt = kabsch2d(o2[a:b], rxy[a:b])
            ee = np.linalg.norm(o2[a:b] @ rr.T + tt - rxy[a:b], axis=1)
            seg.append((ee.mean(), path_len(rxy[a:b])))
        seg_a = np.array(seg)
        out["da3_reference"] = {
            "seconds": float(rt[-1] - rt[0]),
            "ref_path_m": path_len(rxy),
            "our_path_m": path_len(ours),
            "path_ratio": path_len(ours) / max(path_len(rxy), 1e-9),
            "whole_track_rigid_err_m_mean": float(e.mean()),
            "whole_track_rigid_err_m_p90": float(np.percentile(e, 90)),
            "end_point_err_m": float(e[-1]),
            "mirrored": bool(flip < 0),
            "window_30s_local_err_m_mean": float(seg_a[:, 0].mean()) if len(seg_a) else None,
            "window_30s_local_err_pct_of_path": float(100 * (seg_a[:, 0] / np.maximum(seg_a[:, 1], 1e-9)).mean()) if len(seg_a) else None,
        }
    return out


def travel_gate(t: Arr, T: Arr, sens: dict[str, Any], cfg: dict[str, Any], da3_track: Path | None = None) -> dict[str, Any]:
    """Gate (a): the pose's horizontal displacement over ``travel_window_s`` windows against the GPS displacement, where both end fixes have
    hAcc <= ``travel_max_hacc_m`` and the GPS moved more than ``travel_min_gps_m``. Also the path length against the DA3 reference
    (0014), with and without the camera-height scale correction (``height_scale_da3``: LiDAR 1.35 m against the reference's 1.28 m)."""
    gc = cfg["gate"]
    gt, gx, gy, gh = gps_track(sens, gc["travel_max_hacc_m"])
    rows = []
    w = gc["travel_window_s"]
    for s0 in np.arange(t[0], t[-1] - w, gc["travel_stride_s"]):
        a, b = int(np.searchsorted(t, s0)), int(np.searchsorted(t, s0 + w))
        if b >= len(t):
            continue
        ga, gb = _gps_at(gt, gx, gy, gh, t[a]), _gps_at(gt, gx, gy, gh, t[b])
        if ga is None or gb is None:
            continue
        dg = np.array([gb[0] - ga[0], gb[1] - ga[1]])
        if np.linalg.norm(dg) < gc["travel_min_gps_m"]:
            continue
        rows.append(np.linalg.norm(T[b, :2] - T[a, :2]) / np.linalg.norm(dg))
    r = np.array(rows)
    out: dict[str, Any] = {"windows": int(len(r))}
    if len(r):
        med, p10, p90 = float(np.median(r)), float(np.percentile(r, 10)), float(np.percentile(r, 90))
        rng = np.random.default_rng(0)
        boots = np.array([np.median(rng.choice(r, len(r))) for _ in range(int(gc["travel_bootstrap"]))])
        lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
        out.update(ratio_median=med, ratio_p10=p10, ratio_p90=p90, ci_lo=lo, ci_hi=hi,
                   passed_relaxed=bool(lo <= 1.0 <= hi or abs(med - 1.0) <= gc["travel_relaxed_abs"]),
                   bias_m_at_10m=float(abs(med - 1.0) * 10.0), bias_m_at_20m=float(abs(med - 1.0) * 20.0),
                   passed=bool(len(r) >= 2 and gc["travel_median"][0] <= med <= gc["travel_median"][1]
                               and p10 >= gc["travel_p10_p90"][0] and p90 <= gc["travel_p10_p90"][1]))
    else:
        out["passed"] = False
        out["passed_relaxed"] = False
    if da3_track is not None and da3_track.exists():
        z = np.load(da3_track, allow_pickle=True)
        rt, rxy = np.asarray(z["t"], float), np.asarray(z["xy"], float)
        m = (rt >= t[0]) & (rt <= t[-1])
        ours = np.stack([np.interp(rt[m], t, T[:, 0]), np.interp(rt[m], t, T[:, 1])], 1)
        ratio = path_len(ours) / path_len(rxy[m])
        out["da3"] = {"path_ratio_raw": float(ratio), "path_ratio_height_corrected": float(ratio / gc["height_scale_da3"])}
    return out


def _ang(a: Arr, b: Arr) -> float:
    return float(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))


# ----------------------------------------------------------------------------------------------------------------- stage
def stage_pose(d: Path, paths: dict[str, Path], cfg: dict[str, Any], force: bool = False, limit: int | None = None, redo_vo: bool = False) -> None:
    from engine.egosignals import mobile

    out = d / "pose.npz"
    if out.exists() and not force:
        print(f"[pose] {d.name}: done already")
        return
    sens = mobile.extract(str(paths["tel"]))
    assert sens is not None
    meta = np.load(d / "meta.npz")
    t = meta["t"]
    # the attitude: CoreMotion's q drifts from its own gyro by degrees over a few seconds (median 0.1-1.3 deg, p90 5-10 deg per 3 s,
    # up to 22 deg), so the camera attitude is a complementary filter: the gyro integrated, pulled to q with ``attitude_tau_s``. Read
    # 35 ms before the frame time (the IMU clock leads the frame clock; fitted by the ICP residual on 0014 + 0018).
    from engine.egosignals import iphone

    imu = iphone.read_telemetry(str(paths["tel"]))["imu"]
    t_imu = imu["t"] - mobile.first_frame_t(str(paths["tel"]))
    rots = geom.fused_attitude(t_imu, imu["q"], imu["gyro"], cfg["pose"]["attitude_tau_s"])
    r_wc = geom.camera_rotations_from(rots, t_imu, str(meta["orientation"]), t + cfg["pose"]["rot_time_offset_s"])
    cache = d / "pose_icp.npz"
    if cache.exists() and not force:
        ch = dict(np.load(cache))
    else:
        # pass A ("vo"): the attitude stays the IMU's, the translation comes from the LiDAR-scaled visual rays. Its travel matches the
        # GPS and the DA3 reference (the drift report quotes it), but it is noisy per frame and the IMU attitude is not good enough
        # for a consistent map. Pass B ("joint"): the same rays plus the geometry and a per-frame attitude correction; this is the
        # pose the labels use (local consistency), and it travels only 0.7-0.9 of the visual / GPS displacement (README, results).
        if (d / "pose_vo.npz").exists() and not redo_vo:  # pass A does not depend on pass B: reuse it unless asked
            ch_a = dict(np.load(d / "pose_vo.npz"))
        else:
            ch_a = run_icp_chain(d, sens, cfg, limit, r_wc, "vo")
            np.savez(d / "pose_vo.npz", **ch_a)
        ch = run_icp_chain(d, sens, cfg, limit, r_wc, "joint", visual_speed(ch_a["T_icp"], t[: len(ch_a["T_icp"])], cfg["pose"]["speed_window_s"]) if cfg["pose"]["along_from_visual"] else None)
        ch["T_joint"] = ch["T_icp"].copy()
        ch["T_vo"] = ch_a["T_icp"]
        np.savez(cache, **ch)
    ch["T_icp"] = ch["T_joint"]  # (a cache written by an older version may hold a rescaled chain here)
    n = len(ch["T_icp"])
    t = t[:n]
    t_s0 = time.time()
    T_s, ginfo = smooth_chain(t, ch, sens, cfg, use_gps=True)
    T_nogps, _ = smooth_chain(t, ch, sens, cfg, use_gps=False)
    print(f"[pose] {d.name}: smoothing {time.time() - t_s0:.0f} s, gps windows {ginfo['windows']}")
    cumvar = np.cumsum(ch["sig_step"] ** 2)
    ref = Path("/media/reference") / d.name / "reference" / "track.npz"
    rep = {
        "vo_pass": drift_report(t, ch["T_vo"], sens, cfg, ref, d.name),
        "joint_raw": drift_report(t, ch["T_icp"], sens, cfg, ref, d.name),
        "smoothed_no_gps": drift_report(t, T_nogps, sens, cfg, ref, d.name),
        "smoothed_gps": drift_report(t, T_s, sens, cfg, ref, d.name),
        "icp_stats": {
            "rms_median_m": float(np.nanmedian(ch["rms"])),
            "rms_p90_m": float(np.nanpercentile(ch["rms"], 90)),
            "inliers_median": float(np.median(ch["ninl"][1:])),
            "failed_frames": int(np.isnan(ch["rms"][1:]).sum()),
            "rot_corr_deg_p50_p90": [float(np.percentile(ch["rot_corr_deg"], 50)), float(np.percentile(ch["rot_corr_deg"], 90))],
            "stationary_share": float(ch["stationary"].mean()),
            "step_m_median": float(np.median(np.linalg.norm(np.diff(T_s, axis=0), axis=1))),
            "sigma_step_m_median": float(np.median(ch["sig_step"][1:])),
        },
        "gps_windows": ginfo["windows"],
    }
    np.savez(out, T=T_s, T_icp=ch["T_icp"], T_joint=ch["T_joint"], T_vo=ch["T_vo"], T_nogps=T_nogps, R=ch["R"], R_q=r_wc[:n], t=t, cumvar=cumvar,
             sig_step=ch["sig_step"], stationary=ch["stationary"], rms=ch["rms"])
    (d / "pose_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
