"""CPU tests of accumulate.py (HKM26.1 D0): voxel merge, rendering, tier rules, frame selection."""
from __future__ import annotations

import numpy as np

import accumulate as acc
import build_labels as bl
import geom

CFG = geom.load_config()
VOX = CFG["accumulate"]["voxel_m"]


def test_select_frames_keeps_nearest_record_per_video_frame_within_gap():
    ft = np.arange(0, 3, 1 / 30)
    lv = np.array([0.0, 1 / 15 + 0.001, 2 / 15, 0.5 + 0.2, 1.0, 1.0 + 0.001])
    recs, vids, gap = bl.select_frames(ft, lv, 0.035)
    assert len(vids) == len(set(vids.tolist()))
    assert 3 not in recs.tolist() or gap[recs.tolist().index(3)] <= 0.035
    assert (gap <= 0.035 + 1e-9).all()
    assert 4 in recs.tolist() and 5 not in recs.tolist()  # two records on one frame: the closer one


def test_pack_unpack_mask_round_trip():
    m = np.random.default_rng(0).random((360, 640)) > 0.7
    assert (bl.unpack_mask(bl.pack_mask(m)) == m).all()


def test_voxel_keys_are_unique_per_cell():
    p = np.array([[0.01, 0.01, 0.01], [0.04, 0.04, 0.04], [0.06, 0.01, 0.01], [-0.01, 0.0, 0.0]])
    k = acc.voxel_keys(p, VOX)
    assert k[0] == k[1] and len({int(x) for x in k}) == 3


def _part(pos, nrm=(0, 0, -1.0), rng=3.0):
    pos = np.asarray(pos, np.float32).reshape(-1, 3)
    return {"key": acc.voxel_keys(pos.astype(np.float64), VOX), "pos": pos, "nrm": np.tile(np.array(nrm, np.float32), (len(pos), 1)),
            "rng": np.full(len(pos), rng, np.float32), "cnt": np.ones(len(pos), np.int32)}


def test_merge_requires_two_views_and_agreement():
    a = _part([[1.0, 0.0, 3.0], [2.0, 0.0, 3.0]])
    b = _part([[1.01, 0.01, 3.0]])  # same voxel as the first point of `a`
    vm = acc.merge_frames([a, b], np.array([0.0, 0.0]), CFG)
    assert len(vm) == 1 and vm.views[0] == 2
    assert abs(vm.pos[0, 0] - 1.005) < 1e-3


def test_render_places_a_voxel_and_the_nearer_one_wins():
    vm = acc.VoxelMap(np.array([[0.0, 0.0, 4.0], [0.0, 0.0, 2.0]], np.float32), np.tile([0, 0, -1.0], (2, 1)).astype(np.float32),
                      np.array([3, 5], np.int32), np.array([4.0, 2.0], np.float32), np.zeros(2, np.float32), np.zeros(2, np.float32))
    k = np.array([472.0, 472.0, 320.0, 180.0])
    out = acc.render_map(vm, np.eye(3), np.zeros(3), k, 0.0, CFG)
    assert np.isclose(out["z"][180, 320], 2.0)
    assert out["views"][180, 320] == 5
    assert np.isinf(out["z"][10, 10])


def test_render_uses_the_patch_plane_for_a_tilted_voxel():
    n = np.array([0.5, 0.0, -1.0])
    n /= np.linalg.norm(n)
    vm = acc.VoxelMap(np.array([[0.0, 0.0, 3.0]], np.float32), n[None].astype(np.float32), np.array([2], np.int32),
                      np.array([3.0], np.float32), np.zeros(1, np.float32), np.zeros(1, np.float32))
    k = np.array([472.0, 472.0, 320.0, 180.0])
    out = acc.render_map(vm, np.eye(3), np.zeros(3), k, 0.0, CFG)
    row = out["z"][180]
    xs = np.flatnonzero(np.isfinite(row))
    assert len(xs) >= 3 and row[xs[-1]] != row[xs[0]]  # depth changes across the patch


class _Rd:
    def __init__(self, direct, lidar, mover=None, sky=None):
        self._d, self._l = direct, lidar
        self._m = mover if mover is not None else np.zeros((360, 640), bool)
        self._s = sky if sky is not None else np.zeros((360, 640), bool)

    def direct_depth(self, i, cfg):
        return self._d

    def raw_depth_up(self, i):
        return self._l

    def mover_sky(self, i):
        return self._m, self._s


def _rend(z):
    return {"z": z, "views": np.full(z.shape, 4, np.uint8), "meas": np.full(z.shape, 30, np.uint8), "sig": np.full(z.shape, 5, np.uint8)}


def test_label_tiers_direct_first_accumulated_second_movers_and_hidden_rejected():
    d = np.full((360, 640), np.nan, np.float32)
    d[:, :100] = 3.0  # direct everywhere left
    z = np.full((360, 640), 9.0, np.float32)
    lidar = d.copy()
    mover = np.zeros((360, 640), bool)
    mover[:, 400:450] = True
    lidar[100:110, 300:310] = 2.0  # a nearer own-LiDAR surface in front of the far accumulated one
    out = acc.label_frame(_Rd(d, lidar, mover), 0, _rend(z), CFG)
    assert out["tier"][50, 50] == 1 and out["depth_cm"][50, 50] == 300  # direct wins over the accumulated value
    assert out["tier"][50, 200] == 2 and out["depth_cm"][50, 200] == 900
    assert out["tier"][50, 420] == 0  # mover
    assert out["tier"][105, 305] == 0  # hidden behind the nearer own-LiDAR surface
    assert out["views"][50, 200] == 4 and out["sig"][50, 200] == 5


def test_label_rejects_a_pixel_next_to_a_much_nearer_rendered_surface():
    d = np.full((360, 640), np.nan, np.float32)
    z = np.full((360, 640), 12.0, np.float32)
    z[100:120, 100:120] = 4.0  # a near surface; the far pixels around it leak through the gap
    out = acc.label_frame(_Rd(d, np.full_like(d, np.nan)), 0, _rend(z), CFG)
    assert out["tier"][110, 110] == 2 and out["tier"][110, 120] == 0  # far pixel adjacent to the near surface is dropped
    assert out["tier"][300, 300] == 2
