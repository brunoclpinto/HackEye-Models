"""CPU tests of geom.py (HKM26.1 D0): camera frame, rotations from q, LiDAR cleaning, normals, z-buffer."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import geom

CFG = geom.load_config()


@pytest.mark.parametrize("orient", ["portrait", "portraitUpsideDown", "landscapeLeft", "landscapeRight"])
def test_device_to_camera_is_a_proper_rotation_and_looks_out_of_the_back(orient):
    r = geom.device_to_camera(orient)
    assert np.allclose(r.T @ r, np.eye(3))
    assert np.isclose(np.linalg.det(r), 1.0)
    assert np.allclose(r[:, 2], [0, 0, -1])  # camera forward = -z of the device (the back camera)


def test_landscape_left_up_is_plus_x_of_the_device():
    r = geom.device_to_camera("landscapeLeft")
    assert np.allclose(-r[:, 1], [1, 0, 0])  # camera up (-y_cam) = +x_dev


def test_camera_rotations_put_gravity_where_the_gravity_channel_says():
    # device lying landscapeLeft, camera level: the device x axis points up, so the world up in device axes is +x
    q = Rotation.from_euler("y", 90, degrees=True) * Rotation.from_euler("z", 30, degrees=True)  # arbitrary attitude
    qa = np.tile(q.as_quat(), (5, 1))
    t = np.linspace(0, 1, 5)
    r = geom.camera_rotations(t, qa, "landscapeLeft", np.array([0.2, 0.5]))
    up_dev = q.inv().apply([0, 0, 1])  # what the device sees as up (the convention checked against the telemetry)
    up_cam = geom.up_in_camera(r)[0]
    assert np.allclose(up_cam, geom.device_to_camera("landscapeLeft").T @ up_dev)


def test_slerp_between_attitudes():
    q0, q1 = Rotation.identity(), Rotation.from_euler("z", 60, degrees=True)
    q = np.vstack([q0.as_quat(), q1.as_quat()])
    r = geom.camera_rotations(np.array([0.0, 1.0]), q, "portrait", np.array([0.5]))
    expect = (Rotation.from_euler("z", 30, degrees=True) * Rotation.from_matrix(geom.device_to_camera("portrait"))).as_matrix()
    assert np.allclose(r[0], expect, atol=1e-6)


def _plane_depth(h=180, w=320, z=3.0):
    return np.full((h, w), z, np.float32)


def test_clean_keeps_a_plane_and_removes_a_depth_step_ramp():
    d = _plane_depth()
    d[:, 160:] = 6.0  # a wall edge: 3 m -> 6 m
    d[:, 160] = 4.5  # the flying pixel between
    c, edge = geom.clean_lidar(d, CFG)
    assert np.isnan(c[90, 160]) and np.isnan(c[90, 159])  # the ramp and its dilation are gone
    assert np.isfinite(c[90, 100]) and np.isfinite(c[90, 250])
    assert edge[90, 160]


def test_clean_drops_out_of_range_and_isolated_pixels():
    d = _plane_depth()
    d[10, 10] = 9.5
    d[50:, :] = np.nan
    d[20, 20] = 3.0
    d[19:22, 19:22] = np.nan
    d[20, 20] = 3.0  # an isolated pixel inside a hole
    c, _ = geom.clean_lidar(d, CFG)
    assert np.isnan(c[10, 10]) and np.isnan(c[20, 20])


def test_grazing_ground_is_not_an_edge():
    h, w = 180, 320
    v = np.arange(h)[:, None].astype(np.float32)
    z = 1.3 * 235.0 / np.maximum(v - 90.0, 1.0)  # flat ground 1.3 m below the camera
    d = np.broadcast_to(np.clip(z, 0.5, 7.9), (h, w)).copy()
    c, _ = geom.clean_lidar(d, CFG)
    assert np.isfinite(c[150:170]).mean() > 0.95


def test_normals_of_a_tilted_plane_face_the_camera():
    k = (235.0, 235.0, 160.0, 90.0)
    v, u = np.mgrid[0:180, 0:320].astype(np.float32)
    # plane z = 3 + 0.2 x
    z = 3.0 / (1 - 0.2 * (u + 0.5 - k[2]) / k[0])
    p = geom.backproject(z, *k)
    n = geom.grid_normals(p)
    nn = n[90, 160]
    assert np.isclose(np.linalg.norm(nn), 1.0, atol=1e-5)
    assert nn @ p[90, 160] < 0
    assert abs(nn[0] / nn[2] + 0.2) < 0.02 or abs(nn[0] / nn[2] - 0.2) < 0.02


def test_project_round_trip():
    k = np.array([300.0, 300.0, 160.0, 90.0])
    p = geom.backproject(np.full((180, 320), 2.5, np.float32), *k)
    u, v, z = geom.project(p.reshape(-1, 3), k)
    uu, vv = np.meshgrid(np.arange(320) + 0.5, np.arange(180) + 0.5)
    assert np.allclose(u, uu.ravel(), atol=1e-3) and np.allclose(v, vv.ravel(), atol=1e-3) and np.allclose(z, 2.5)


def test_zbuffer_nearest_wins_and_reports_the_winner():
    u = np.array([5.2, 5.7, 9.0])
    v = np.array([3.1, 3.4, 3.0])
    z = np.array([4.0, 2.0, 7.0])
    zb, win = geom.zbuffer(u, v, z, 20, 10)
    assert zb[3, 5] == 2.0 and win[3, 5] == 1
    assert zb[3, 9] == 7.0 and win[3, 9] == 2
    assert np.isinf(zb[0, 0]) and win[0, 0] == -1


def test_fused_attitude_follows_the_gyro_fast_and_q_slowly():
    t = np.arange(0, 60, 0.01)
    true = Rotation.from_rotvec(np.stack([0 * t, 0 * t, 0.3 * np.sin(t)], 1))  # slow yaw wobble
    rate = np.stack([0 * t, 0 * t, 0.3 * np.cos(t)], 1)  # body rate of the true motion (z is the rotation axis)
    # a q with a 5 deg bump between 20 and 25 s (CoreMotion fusion error)
    bump = np.where((t > 20) & (t < 25), np.radians(5), 0.0)
    qn = Rotation.from_rotvec(np.stack([0 * t, 0 * t, bump], 1)) * true
    f = geom.fused_attitude(t, qn.as_quat(), rate, 30.0)
    err_bump = np.degrees((f[2300].inv() * true[2300]).magnitude())
    err_q = np.degrees((qn[2300].inv() * true[2300]).magnitude())
    assert err_q > 4.5 and err_bump < 1.5  # the bump is mostly rejected
    assert np.degrees((f[5000].inv() * true[5000]).magnitude()) < 1.0
