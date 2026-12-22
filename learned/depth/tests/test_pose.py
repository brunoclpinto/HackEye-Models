"""CPU tests of pose.py (HKM26.1 D0): ICP translation, smoothing chain, drift helpers."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import geom
import pose

CFG = geom.load_config()


def _corner_scene(rng, n=6000):
    """Three orthogonal planes (floor, wall ahead, wall on the left) seen from the origin, world == camera frame."""
    pts, nrm = [], []
    for ax, off, sign in ((1, 1.3, 1), (2, 5.0, -1), (0, -3.0, 1)):  # y = 1.3 (down), z = 5, x = -3
        m = rng.uniform(-4, 4, (n, 3))
        m[:, 2] = np.abs(m[:, 2]) + 1.0
        m[:, ax] = off
        pts.append(m)
        v = np.zeros(3)
        v[ax] = -sign if ax != 2 else -1.0
        nrm.append(np.tile(v, (n, 1)))
    return np.concatenate(pts), np.concatenate(nrm)


def _solve(src, nsrc, r_q, tree, q_pts, q_nrm, t0, prior, lam, vo=None):
    return pose.solve_pose(src, nsrc, r_q, tree, q_pts, q_nrm, t0, prior, lam, CFG["pose"], vo)


def test_solve_recovers_a_known_translation():
    rng = np.random.default_rng(0)
    q_pts, q_nrm = _corner_scene(rng)
    tree = cKDTree(q_pts)
    true = np.array([0.12, -0.04, 0.09])
    idx = rng.permutation(len(q_pts))[:3000]
    src, nsrc = q_pts[idx] - true, q_nrm[idx]  # the scan as seen after moving by `true`
    s = _solve(src, nsrc, np.eye(3), tree, q_pts, q_nrm, np.zeros(3), np.zeros(3), 1e-3)
    assert np.allclose(s["T"], true, atol=5e-3)
    assert s["ninl"] > 1000 and np.linalg.eigvalsh(s["info"]).min() > 1e4  # a corner constrains all three axes


def test_solve_corrects_a_small_attitude_error():
    rng = np.random.default_rng(3)
    q_pts, q_nrm = _corner_scene(rng)
    tree = cKDTree(q_pts)
    idx = rng.permutation(len(q_pts))[:3000]
    err = Rotation.from_rotvec([0.01, -0.012, 0.006]).as_matrix()  # ~1 deg of IMU error
    src, nsrc = q_pts[idx], q_nrm[idx]
    # the camera really has rotation `err.T`, the IMU says identity: points in the camera frame are err @ world points
    src_c, nsrc_c = src @ err.T, nsrc @ err.T
    s = _solve(src_c, nsrc_c, np.eye(3), tree, q_pts, q_nrm, np.zeros(3), np.zeros(3), 1e4)
    assert np.allclose(s["R"], err.T, atol=2e-3)
    assert s["rms"] < 5e-3


def test_solve_degenerate_axes_stay_at_the_prior():
    rng = np.random.default_rng(1)
    m = rng.uniform(-4, 4, (6000, 3))
    m[:, 1] = 1.3  # only a floor: x / z unconstrained
    q_nrm = np.tile([0.0, -1.0, 0.0], (6000, 1))
    tree = cKDTree(m)
    prior = np.array([0.3, 0.0, 0.5])
    s = _solve(m[:3000] - [0, 0.05, 0], q_nrm[:3000], np.eye(3), tree, m, q_nrm, prior, prior, 1e4)
    t = s["T"]
    assert abs(t[0] - 0.3) < 0.02 and abs(t[2] - 0.5) < 0.02  # prior kept where the data says nothing
    assert abs(t[1] - 0.05) < 5e-3  # the floor pins the vertical


def test_visual_rays_constrain_the_forward_axis_of_a_bare_floor():
    rng = np.random.default_rng(2)
    m = rng.uniform(-4, 4, (6000, 3))
    m[:, 1] = 1.3
    q_nrm = np.tile([0.0, -1.0, 0.0], (6000, 1))
    tree = cKDTree(m)
    k = np.array([900.0, 900.0, 640.0, 360.0])
    # texture points on the floor, seen from camera 0 at the origin and camera 1 at T = (0, 0, 0.09)
    pts = np.stack([rng.uniform(-2, 2, 300), np.full(300, 1.3), rng.uniform(1.5, 6.0, 300)], 1)
    step = np.array([0.0, 0.0, 0.09])
    x1 = pts - step
    ray_c = np.stack([x1[:, 0] / x1[:, 2], x1[:, 1] / x1[:, 2], np.ones(300)], 1)
    prior = np.zeros(3)  # a wrong prior (standing still)
    s = _solve(pts - step, q_nrm[:300] * 0 + [0, -1, 0], np.eye(3), tree, m, q_nrm, prior, prior, 1e4, (pts, ray_c, 900.0))
    assert abs(s["T"][2] - 0.09) < 5e-3
    assert s["nvo"] > 250


def test_track_points_returns_rays_for_the_tracked_pixels(monkeypatch):
    import cv2

    xy = np.array([[100.0, 100.0], [200.0, 150.0], [300.0, 250.0]] * 20, np.float32)

    def fake_lk(a, b, pts, nxt, **kw):
        ok = np.ones((len(pts), 1), np.uint8)
        if np.allclose(pts.reshape(-1, 2), xy):
            return (xy + 2.0).reshape(-1, 1, 2), ok, None
        return (xy).reshape(-1, 1, 2), ok, None

    monkeypatch.setattr(cv2, "calcOpticalFlowPyrLK", fake_lk)
    ok, ray = pose.track_points(xy, None, None, np.array([900.0, 900.0, 640.0, 360.0]), CFG["pose"])
    assert ok.all() and ray.shape == (60, 3)
    assert np.allclose(ray[0], [(102 - 640) / 900, (102 - 360) / 900, 1.0])


def _chain(n=200, dt=0.067):
    t = np.arange(n) * dt
    T = np.zeros((n, 3))
    T[:, 1] = 1.4 * t
    info = np.tile(np.eye(3) * 4000.0, (n, 1, 1))
    return t, T, {"T_icp": T.copy(), "info": info, "rms": np.full(n, 0.015), "stationary": np.zeros(n, bool)}


def _sens(t, gps_xy=None):
    return {"gps_t": np.array([0.0]), "gps": np.zeros((1, 5)), "gps_fix": np.array([3.0]), "gps_dop": np.array([1.0])}


def test_smoothing_without_gps_keeps_a_consistent_chain():
    t, T, ch = _chain()
    out, info = pose.smooth_chain(t, ch, _sens(t), CFG, use_gps=False)
    assert np.allclose(out, T, atol=1e-3)


def test_zupt_freezes_a_stationary_span():
    t, T, ch = _chain()
    ch["stationary"][100:150] = True
    ch["T_icp"][100:150] += np.random.default_rng(1).normal(0, 0.02, (50, 3)).cumsum(0)  # ICP wanders while standing
    ch["T_icp"][150:] += ch["T_icp"][149] - T[149]
    out, _ = pose.smooth_chain(t, ch, _sens(t), CFG, use_gps=False)
    assert np.abs(out[149] - out[100]).max() < 0.01


def test_kabsch2d_and_path_len():
    a = np.array([[0, 0], [1, 0], [2, 0], [2, 1.0]])
    th = np.radians(40)
    r = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    b = a @ r.T + [3, -2]
    rr, tt = pose.kabsch2d(a, b)
    assert np.allclose(a @ rr.T + tt, b, atol=1e-9)
    assert np.isclose(pose.path_len(a), 3.0)
    assert np.isclose(pose.path_len(np.array([[0, 0], [3, 4.0]])), 5.0)


def test_visual_speed_is_the_net_displacement_rate():
    t = np.arange(300) * 0.067
    rng = np.random.default_rng(0)
    pos = np.stack([1.4 * t, 0 * t, 0 * t], 1) + rng.normal(0, 0.05, (300, 3))  # noisy positions, true speed 1.4 m/s
    sp = pose.visual_speed(pos, t, 2.0)
    assert abs(float(np.median(sp)) - 1.4) < 0.1


def test_travel_gate_passes_a_true_scale_and_fails_a_short_chain():
    n = 3600  # 240 s at 15 Hz
    t = np.arange(n) / 15.0
    lat0, lon0 = 38.7, -9.1
    speed = 1.4
    north = speed * t  # walking north
    gps_t = np.arange(0, t[-1], 1.0)
    lat = lat0 + (speed * gps_t) / 110540.0
    sens = {"gps_t": gps_t, "gps": np.stack([lat, np.full_like(lat, lon0), 0 * lat, 0 * lat, 0 * lat], 1),
            "gps_fix": np.full(len(gps_t), 3.0), "gps_dop": np.full(len(gps_t), 1.0)}
    T = np.stack([north, 0 * t, 0 * t], 1)  # world x = north
    ok = pose.travel_gate(t, T, sens, CFG)
    assert ok["passed"] and abs(ok["ratio_median"] - 1.0) < 0.01
    short = pose.travel_gate(t, T * 0.8, sens, CFG)
    assert not short["passed"] and abs(short["ratio_median"] - 0.8) < 0.01
