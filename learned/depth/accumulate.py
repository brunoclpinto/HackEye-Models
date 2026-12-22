"""HKM26.1 D0: accumulated static LiDAR map per frame, projection with occlusion, labels, and the gate.

For frame t the static points of the frames in [t - past_s, t + future_s] (cleaned, no movers / sky) are put in one world
frame with the pose of ``pose.py`` and merged into 5 cm voxels. A voxel keeps the number of views (distinct frames), the mean
position and normal, the nearest measuring distance and the mean random-walk pose variance of its views. The voxels that
at least ``min_views`` frames saw within ``max(agree_abs, agree_rel x range)`` of each other are rendered into frame t as
tilted square patches (the voxel normal gives the depth across the patch) with a min-depth z-buffer at 640x360.

Tiers: 1 = the frame's own cleaned LiDAR (direct); 2 = accumulated, only where there is no direct label, outside the mover /
sky masks, and where no nearer own-LiDAR surface or nearer rendered surface sits next to the pixel (hidden-point rejection);
0 = none. The held-out test renders the same map for a frame with the sources within +-``heldout_exclude_s`` removed and compares
it with that frame's own direct LiDAR.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.ndimage import minimum_filter

import geom
import pose as pose_mod

Arr = np.ndarray
KEY_BITS = 21
KEY_OFF = 1 << (KEY_BITS - 1)


# ----------------------------------------------------------------------------------------------------------------- data
class RecData:
    """One recording's per-frame arrays (memory-mapped where large)."""

    def __init__(self, d: Path, pose_source: str = "icp", n_limit: int | None = None) -> None:
        self.d = Path(d)
        self.name = self.d.name
        m = np.load(self.d / "meta.npz")
        self.meta = {k: m[k] for k in m.files}
        self.raw = np.load(self.d / "lidar_raw.npy", mmap_mode="r")
        self.masks = np.load(self.d / "masks.npy", mmap_mode="r")
        pz = self._load_pose(pose_source)
        n = len(pz["T"])
        self.n = min(n, n_limit) if n_limit else n
        self.t = pz["t"][: self.n]
        self.T = pz["T"][: self.n]
        self.R = pz["R"][: self.n]
        self.cumvar = pz["cumvar"][: self.n]
        self.k_lidar = self.meta["k_lidar"][: self.n]
        self.k_label = self.meta["k_rgb"][: self.n] / 2.0  # 1280x720 -> 640x360
        self.pose_source = pose_source

    def _load_pose(self, source: str) -> dict[str, Arr]:
        z = dict(np.load(self.d / ("pose.npz" if source in ("icp", "icp_raw", "icp_nogps") else f"pose_{source}.npz")))
        key = {"icp": "T", "icp_raw": "T_icp", "icp_nogps": "T_nogps"}.get(source, "T")
        z["T"] = z[key]
        return z

    def static_lidar(self, i: int) -> Arr:
        return pose_mod.static_mask_lidar(self.masks[i])

    def mover_sky(self, i: int) -> tuple[Arr, Arr]:
        import build_labels as B

        return B.unpack_mask(self.masks[i][0]), B.unpack_mask(self.masks[i][1])

    def direct_depth(self, i: int, cfg: dict[str, Any]) -> Arr:
        """(360, 640) float32 cleaned own-LiDAR depth upsampled 2x (NaN = none). Movers / sky stay (the LiDAR measured them)."""
        d, _ = geom.clean_lidar(self.raw[i].astype(np.float32), cfg)
        return np.repeat(np.repeat(d, 2, axis=0), 2, axis=1)

    def raw_depth_up(self, i: int) -> Arr:
        d = self.raw[i].astype(np.float32)
        d[~np.isfinite(d) | (d <= 0)] = np.nan
        return np.repeat(np.repeat(d, 2, axis=0), 2, axis=1)


# ------------------------------------------------------------------------------------------------------------------- voxels
def voxel_keys(p: Arr, size: float) -> Arr:
    ij = np.floor(p / size).astype(np.int64) + KEY_OFF
    return (ij[:, 0] << (2 * KEY_BITS)) | (ij[:, 1] << KEY_BITS) | ij[:, 2]


def frame_voxels(rd: RecData, i: int, cfg: dict[str, Any]) -> dict[str, Arr]:
    """Static cleaned points of frame ``i`` in the world frame, reduced to one entry per 5 cm voxel."""
    ac = cfg["accumulate"]
    d, _ = geom.clean_lidar(rd.raw[i].astype(np.float32), cfg)
    d[~rd.static_lidar(i)] = np.nan
    pts = geom.backproject(d, *[float(v) for v in rd.k_lidar[i]])
    nrm = geom.grid_normals(pts, cfg["pose"]["normal_max_step"])
    ok = np.isfinite(d)
    pc = pts[ok].astype(np.float64)
    nc = np.nan_to_num(nrm[ok], nan=0.0).astype(np.float64)
    if len(pc) == 0:
        z = np.zeros((0, 3), np.float32)
        return {"key": np.zeros(0, np.int64), "pos": z, "nrm": z, "rng": np.zeros(0, np.float32), "cnt": np.zeros(0, np.int32)}
    rng = np.linalg.norm(pc, axis=1)
    pw = pc @ rd.R[i].T + rd.T[i]
    nw = nc @ rd.R[i].T
    keys = voxel_keys(pw, ac["voxel_m"])
    uk, inv = np.unique(keys, return_inverse=True)
    cnt = np.bincount(inv, minlength=len(uk))
    pos = np.stack([np.bincount(inv, weights=pw[:, c], minlength=len(uk)) for c in range(3)], 1) / cnt[:, None]
    ns = np.stack([np.bincount(inv, weights=nw[:, c], minlength=len(uk)) for c in range(3)], 1)
    rmin = np.full(len(uk), np.inf)
    np.minimum.at(rmin, inv, rng)
    return {"key": uk, "pos": pos.astype(np.float32), "nrm": ns.astype(np.float32), "rng": rmin.astype(np.float32), "cnt": cnt.astype(np.int32)}


class VoxelMap:
    """Merged voxels of a set of source frames."""

    def __init__(self, pos: Arr, nrm: Arr, views: Arr, rng: Arr, cv: Arr, spread: Arr) -> None:
        self.pos, self.nrm, self.views, self.rng, self.cv, self.spread = pos, nrm, views, rng, cv, spread

    def __len__(self) -> int:
        return len(self.pos)


def merge_frames(parts: list[dict[str, Arr]], cv_per_frame: Arr, cfg: dict[str, Any]) -> VoxelMap:
    ac = cfg["accumulate"]
    keep_p = [j for j, p in enumerate(parts) if len(p["key"])]
    cv_per_frame = np.asarray(cv_per_frame)[keep_p]
    parts = [parts[j] for j in keep_p]
    if not parts:
        e3 = np.zeros((0, 3), np.float32)
        return VoxelMap(e3, e3, np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32))
    key = np.concatenate([p["key"] for p in parts])
    pos = np.concatenate([p["pos"] for p in parts]).astype(np.float64)
    nrm = np.concatenate([p["nrm"] for p in parts]).astype(np.float64)
    rng = np.concatenate([p["rng"] for p in parts])
    cv = np.concatenate([np.full(len(p["key"]), c) for p, c in zip(parts, cv_per_frame, strict=True)])
    uk, inv = np.unique(key, return_inverse=True)
    m = len(uk)
    views = np.bincount(inv, minlength=m)
    mean = np.stack([np.bincount(inv, weights=pos[:, c], minlength=m) for c in range(3)], 1) / views[:, None]
    sq = np.bincount(inv, weights=(pos**2).sum(1), minlength=m) / views
    spread = np.sqrt(np.maximum(sq - (mean**2).sum(1), 0.0))
    ns = np.stack([np.bincount(inv, weights=nrm[:, c], minlength=m) for c in range(3)], 1)
    rmin = np.full(m, np.inf)
    np.minimum.at(rmin, inv, rng)
    cvm = np.bincount(inv, weights=cv, minlength=m) / views
    nn = np.linalg.norm(ns, axis=1)
    nrm_u = np.where(nn[:, None] > 0.3 * views[:, None], ns / np.maximum(nn[:, None], 1e-9), 0.0)
    keep = (views >= ac["min_views"]) & (spread <= np.maximum(ac["agree_abs_m"], ac["agree_rel"] * rmin))
    return VoxelMap(mean[keep].astype(np.float32), nrm_u[keep].astype(np.float32), views[keep].astype(np.int32),
                    rmin[keep].astype(np.float32), cvm[keep].astype(np.float32), spread[keep].astype(np.float32))


# --------------------------------------------------------------------------------------------------------------- rendering
def render_map(vm: VoxelMap, r_wc: Arr, t_wc: Arr, k: Arr, cv_t: float, cfg: dict[str, Any], w: int = 640, h: int = 360) -> dict[str, Arr]:
    """Min-depth z-buffer of the voxel map in a camera: depth (h, w) float32 (inf none), views / range / sigma maps (uint8)."""
    ac = cfg["accumulate"]
    out = {"z": np.full((h, w), np.inf, np.float32), "views": np.zeros((h, w), np.uint8), "meas": np.zeros((h, w), np.uint8),
           "sig": np.zeros((h, w), np.uint8)}
    if len(vm) == 0:
        return out
    pc = (vm.pos.astype(np.float64) - t_wc) @ r_wc  # R^T (p - T)
    z = pc[:, 2]
    fx, fy, cx, cy = (float(v) for v in k)
    ok = (z > ac["min_label_m"]) & (z < ac["max_label_m"])
    with np.errstate(divide="ignore", invalid="ignore"):
        u = pc[:, 0] / z * fx + cx
        v = pc[:, 1] / z * fy + cy
    half = 0.5 * ac["voxel_m"] * fx / np.maximum(z, 1e-3)
    rr = np.clip(np.floor(half + 0.5), 0, ac["rmax_px"]).astype(np.int32)
    ok &= (u > -rr - 1) & (u < w + rr) & (v > -rr - 1) & (v < h + rr)
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return out
    order = idx[np.argsort(-rr[idx], kind="stable")]
    rs = rr[order]
    pcs, zs = pc[order], z[order]
    uf, vf = np.floor(u[order]).astype(np.int64), np.floor(v[order]).astype(np.int64)
    ns = vm.nrm[order].astype(np.float64)
    n_ge = np.array([int((rs >= kk).sum()) for kk in range(int(rs.max()) + 2)])
    tol = ac["patch_tol_m"] + ac["patch_tol_rel"] * zs
    lin_l: list[Arr] = []
    z_l: list[Arr] = []
    id_l: list[Arr] = []
    rmax = int(rs.max())
    for a in range(-rmax, rmax + 1):
        for b in range(-rmax, rmax + 1):
            kk = max(abs(a), abs(b))
            nn = n_ge[kk]
            if nn == 0:
                continue
            uu = uf[:nn] + a
            vv = vf[:nn] + b
            inb = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            sel = np.flatnonzero(inb)
            if len(sel) == 0:
                continue
            uu, vv = uu[sel], vv[sel]
            ray_x = (uu + 0.5 - cx) / fx
            ray_y = (vv + 0.5 - cy) / fy
            nv = ns[sel]
            den = nv[:, 0] * ray_x + nv[:, 1] * ray_y + nv[:, 2]
            num = (nv * pcs[sel]).sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                zp = num / den
            zc = zs[sel]
            good = np.isfinite(zp) & (np.abs(den) > 0.15) & (np.abs(zp - zc) <= tol[sel]) & (zp > 0)
            zp = np.where(good, zp, zc)
            lin_l.append(vv * w + uu)
            z_l.append(zp.astype(np.float32))
            id_l.append(sel)
    if not lin_l:
        return out
    lin = np.concatenate(lin_l)
    zz = np.concatenate(z_l)
    ids = np.concatenate(id_l)
    zb = np.full(w * h, np.inf, np.float32)
    np.minimum.at(zb, lin, zz)
    win = np.full(w * h, -1, np.int64)
    hit = zz <= zb[lin]
    win[lin[hit]] = ids[hit]
    gap = ac.get("cluster_gap_rel", 0.0)
    if gap > 0:  # the mean of the nearest cluster (writes within gap of the minimum), not the single nearest of the noisy writes
        inc = zz <= zb[lin] * (1.0 + gap)
        cnt = np.bincount(lin[inc], minlength=w * h)
        ssum = np.bincount(lin[inc], weights=zz[inc].astype(np.float64), minlength=w * h)
        zb = np.where(cnt > 0, ssum / np.maximum(cnt, 1), zb).astype(np.float32)
    out["z"] = zb.reshape(h, w)
    win = win.reshape(h, w)
    m = win >= 0
    orig = order[win[m]]
    out["views"][m] = np.minimum(vm.views[orig], 255)
    out["meas"][m] = np.clip(np.round(vm.rng[orig] * 10), 0, 255)
    sig = np.sqrt(np.abs(cv_t - vm.cv[orig].astype(np.float64)))  # random-walk pose sigma between frame t and the voxel's views
    out["sig"][m] = np.clip(np.round(sig * 100), 0, 255)
    return out


def label_frame(rd: RecData, i: int, rend: dict[str, Arr], cfg: dict[str, Any]) -> dict[str, Arr]:
    """Combine the frame's direct LiDAR with the rendered accumulated map. Returns depth_cm u16, tier u8, views / meas / sig u8."""
    ac = cfg["accumulate"]
    direct = rd.direct_depth(i, cfg)
    mover, sky = rd.mover_sky(i)
    z = rend["z"].copy()
    d1 = np.isfinite(direct)
    # hidden-point rejection 1: a nearer surface in the frame's own raw LiDAR within a few pixels
    lid = rd.raw_depth_up(i)
    lid_f = np.where(np.isfinite(lid), lid, np.inf)
    nb = ac["own_lidar_nb_px"]
    lid_min = minimum_filter(lid_f, size=2 * nb + 1, mode="nearest")
    margin = ac["occlusion_abs_m"] + ac["occlusion_rel"] * z
    with np.errstate(invalid="ignore"):
        hid = lid_min < (z - margin)
    # hidden-point rejection 2: conservative neighbourhood min-depth test on the rendered map itself
    zf = np.where(np.isfinite(z), z, np.inf)
    nbm = minimum_filter(zf, size=2 * ac["map_nb_px"] + 1, mode="nearest")
    with np.errstate(invalid="ignore"):
        hid |= nbm < (z - (ac["map_nb_abs_m"] + ac["map_nb_rel"] * z))
    acc = np.isfinite(z) & ~d1 & ~mover & ~sky & ~hid
    depth = np.zeros(z.shape, np.float32)
    tier = np.zeros(z.shape, np.uint8)
    depth[d1] = direct[d1]
    tier[d1] = 1
    depth[acc] = z[acc]
    tier[acc] = 2
    views = np.where(acc, rend["views"], 0).astype(np.uint8)
    meas = np.where(acc, rend["meas"], np.where(d1, np.clip(np.round(direct * 10), 0, 255), 0)).astype(np.uint8)
    sig = np.where(acc, rend["sig"], 0).astype(np.uint8)
    return {"depth_cm": np.clip(np.round(depth * 100), 0, 65535).astype(np.uint16), "tier": tier, "views": views, "meas": meas, "sig": sig}


# ------------------------------------------------------------------------------------------------------------ workers
class Worker:
    """Builds maps with a per-process cache of frame voxels (consecutive blocks share most sources)."""

    def __init__(self, d: str, pose_source: str, cfg: dict[str, Any], n_limit: int | None) -> None:
        self.rd = RecData(Path(d), pose_source, n_limit)
        self.cfg = cfg
        self.cache: dict[int, dict[str, Arr]] = {}

    def frame(self, i: int) -> dict[str, Arr]:
        c = self.cache.get(i)
        if c is None:
            c = frame_voxels(self.rd, i, self.cfg)
            self.cache[i] = c
        return c

    def trim(self, lo: int, hi: int) -> None:
        for k in [k for k in self.cache if k < lo or k > hi]:
            del self.cache[k]

    def build(self, src: Arr) -> VoxelMap:
        parts = [self.frame(int(j)) for j in src]
        return merge_frames(parts, self.rd.cumvar[src], self.cfg)

    def sources(self, t0: float, t1: float) -> Arr:
        return np.flatnonzero((self.rd.t >= t0) & (self.rd.t <= t1))

    def render(self, vm: VoxelMap, i: int) -> dict[str, Arr]:
        return render_map(vm, self.rd.R[i], self.rd.T[i], self.rd.k_label[i], float(self.rd.cumvar[i]), self.cfg)


_W: Worker | None = None


def _init(d: str, pose_source: str, cfg: dict[str, Any], n_limit: int | None) -> None:
    global _W
    _W = Worker(d, pose_source, cfg, n_limit)


def _blocks(t: Arr, block_s: float) -> list[Arr]:
    out: list[Arr] = []
    start = 0
    for i in range(1, len(t) + 1):
        if i == len(t) or t[i] - t[start] > block_s:
            out.append(np.arange(start, i))
            start = i
    return out


def _label_block(args: tuple[int, Arr]) -> tuple[int, dict[str, Any]]:
    bi, ids = args
    w = _W
    assert w is not None
    ac = w.cfg["accumulate"]
    rd = w.rd
    src = w.sources(rd.t[ids[0]] - ac["past_s"], rd.t[ids[-1]] + ac["future_s"])
    w.trim(int(src[0]), int(src[-1]))
    vm = w.build(src)
    res: dict[str, list[Arr]] = {k: [] for k in ("depth_cm", "tier", "views", "meas", "sig")}
    for i in ids:
        lab = label_frame(rd, int(i), w.render(vm, int(i)), w.cfg)
        for k in res:
            res[k].append(lab[k])
    path = rd.d / "labels" / f"blk_{bi:05d}.npz"
    np.savez_compressed(path, ids=ids, **{k: np.stack(v) for k, v in res.items()})
    return bi, {"voxels": len(vm), "frames": len(ids)}


def _compare(w: Worker, i: int, src: Arr, direct: Arr, mover: Arr, sky: Arr, band: tuple[float, float] | None = None,
             only_structure: bool = False, per_class: int = 0) -> tuple[Arr, Arr, float, int, Arr]:
    """Render the map of ``src`` into frame ``i`` and compare with the direct LiDAR in the overlap band, after the same hidden-point
    rejection as the labels. Returns (relative errors, direct depths, share of the band's direct pixels covered, voxels)."""
    ac = w.cfg["accumulate"]
    lo, hi = band or w.cfg["gate"]["overlap_m"]
    rd = w.rd
    vm = w.build(src)
    z = w.render(vm, i)["z"]
    lid = rd.raw_depth_up(i)
    lid_f = np.where(np.isfinite(lid), lid, np.inf)
    lid_min = minimum_filter(lid_f, size=2 * ac["own_lidar_nb_px"] + 1, mode="nearest")
    zf = np.where(np.isfinite(z), z, np.inf)
    nbm = minimum_filter(zf, size=2 * ac["map_nb_px"] + 1, mode="nearest")
    with np.errstate(invalid="ignore"):
        hid = lid_min < (z - (ac["occlusion_abs_m"] + ac["occlusion_rel"] * z))
        hid |= nbm < (z - (ac["map_nb_abs_m"] + ac["map_nb_rel"] * z))
    # vertical structure (walls, poles, curbs, vegetation): points more than ``struct_min_h_m`` above the frame's ground (the mode of the
    # height histogram at 1.5-5 m). A ground plane does not move when the pose slips along it; these pixels do.
    h, w_ = direct.shape
    k = rd.k_label[i]
    vv, uu = np.mgrid[0:h, 0:w_]
    zz = np.where(np.isfinite(direct), direct, 0.0)
    up = rd.meta["up_cam"][i]
    hgt = ((uu + 0.5 - k[2]) / k[0] * zz) * up[0] + ((vv + 0.5 - k[3]) / k[1] * zz) * up[1] + zz * up[2]
    gband = np.isfinite(direct) & (direct > 1.5) & (direct < 5.0)
    if gband.sum() > 500:
        hist, edges = np.histogram(hgt[gband], bins=np.arange(-3.0, 1.0, 0.02))
        ground = edges[int(np.argmax(hist))] + 0.01
        struct_all = hgt > ground + ac["struct_min_h_m"]
    else:
        struct_all = np.zeros(direct.shape, bool)
    sel = np.isfinite(z) & np.isfinite(direct) & ~mover & ~sky & ~hid & (direct >= lo) & (direct <= hi)
    if only_structure:
        sel &= struct_all
    dband = np.isfinite(direct) & (direct >= lo) & (direct <= hi) & ~mover & ~sky
    cover = float((np.isfinite(z) & dband).sum() / max(dband.sum(), 1))
    rng = np.random.default_rng(1000 + i)
    flag = struct_all[sel]
    if per_class:  # up to ``per_class`` pixels of each class (floor / structure)
        perm = rng.permutation(len(flag))
        take = np.concatenate([perm[flag[perm]][:per_class], perm[~flag[perm]][:per_class]])
    else:
        take = rng.permutation(int(sel.sum()))[:4000]
    return (((z[sel] - direct[sel]) / direct[sel])[take].astype(np.float32), direct[sel][take].astype(np.float32), cover, len(vm),
            flag[take])


def _heldout_frame(i: int) -> dict[str, Any]:
    """Held-out tests of frame ``i`` against its own direct LiDAR: the map of the sources outside +-``heldout_exclude_s`` (the gate)
    and outside +-``heldout_exclude_far_s`` (the sources are then at least that far away in time, so travel-scale and drift
    errors show); and far agreement of two maps built from disjoint 2-s time bins."""
    w = _W
    assert w is not None
    ac = w.cfg["accumulate"]
    rd = w.rd
    ti = rd.t[i]
    src_all = w.sources(ti - ac["past_s"], ti + ac["future_s"])
    w.trim(int(src_all[0]), int(src_all[-1]))
    direct = rd.direct_depth(i, w.cfg)
    mover, sky = rd.mover_sky(i)
    dtv = np.abs(rd.t[src_all] - ti)
    src = src_all[dtv > ac["heldout_exclude_s"]]
    rel, zdir, cover, nvox, st = _compare(w, i, src, direct, mover, sky)
    rel_f, zdir_f, cover_f, _, st_f = _compare(w, i, src_all[dtv > ac["heldout_exclude_far_s"]], direct, mover, sky)
    gl = w.cfg["gate"]
    rel_l, zdir_l, _, _, _ = _compare(w, i, src_all[dtv >= ac["heldout_exclude_long_s"]], direct, mover, sky,
                                      tuple(gl["long_band_m"]), only_structure=True)
    rng = np.random.default_rng(2000 + i)
    par = np.floor(rd.t[src] / 2.0).astype(int) % 2
    zs = [w.render(w.build(src[par == p]), i)["z"] for p in (0, 1)]
    both = np.isfinite(zs[0]) & np.isfinite(zs[1]) & ~mover & ~sky
    zm = 0.5 * (zs[0][both] + zs[1][both])
    agree = np.abs(zs[0][both] - zs[1][both]) / zm
    far = rng.permutation(len(agree))[:20000]
    return {"i": int(i), "t": float(ti), "rel": rel, "zdir": zdir, "struct": st, "struct_far": st_f, "cover_2_6": cover, "rel_far": rel_f, "rel_long": rel_l, "zdir_long": zdir_l, "zdir_far": zdir_f,
            "cover_far": cover_f, "far_agree": agree[far].astype(np.float32), "far_z": zm[far].astype(np.float32), "voxels": nvox}


def stage_accumulate(d: Path, cfg: dict[str, Any], heldout: bool = False, pose_source: str = "icp", limit: int | None = None) -> None:
    ac = cfg["accumulate"]
    rd = RecData(d, pose_source, limit)
    t0 = time.time()
    nw = int(ac["workers"])
    ctx = mp.get_context("fork")
    if heldout:
        ids = np.arange(0, rd.n, int(ac["heldout_every"]))
        with ctx.Pool(nw, initializer=_init, initargs=(str(d), pose_source, cfg, limit)) as pool:
            # contiguous chunks so each worker's frame cache is reused
            chunks = [c for c in np.array_split(ids, nw * 4) if len(c)]
            res: list[dict[str, Any]] = []
            for part in pool.imap(_heldout_chunk, chunks):
                res.extend(part)
        res.sort(key=lambda r: r["i"])
        out = d / f"heldout_{pose_source}.npz"
        np.savez_compressed(
            out, i=np.array([r["i"] for r in res]), t=np.array([r["t"] for r in res]),
            rel=np.concatenate([r["rel"] for r in res]), rel_frame=np.concatenate([np.full(len(r["rel"]), r["i"]) for r in res]),
            zdir=np.concatenate([r["zdir"] for r in res]), cover=np.array([r["cover_2_6"] for r in res]),
            far_agree=np.concatenate([r["far_agree"] for r in res]),
            far_z=np.concatenate([r["far_z"] for r in res]), rel_far=np.concatenate([r["rel_far"] for r in res]),
            rel_far_frame=np.concatenate([np.full(len(r["rel_far"]), r["i"]) for r in res]),
            rel_long=np.concatenate([r["rel_long"] for r in res]), zdir_long=np.concatenate([r["zdir_long"] for r in res]),
            rel_long_frame=np.concatenate([np.full(len(r["rel_long"]), r["i"]) for r in res]),
            zdir_far=np.concatenate([r["zdir_far"] for r in res]), struct=np.concatenate([r["struct"] for r in res]),
            struct_far=np.concatenate([r["struct_far"] for r in res]), cover_far=np.array([r["cover_far"] for r in res]),
            voxels=np.array([r["voxels"] for r in res]))
        print(f"[accumulate] {d.name}: heldout {len(res)} frames in {time.time() - t0:.0f} s -> {out.name}")
        return
    (d / "labels").mkdir(exist_ok=True)
    for old in (d / "labels").glob("blk_*.npz"):
        old.unlink()
    blocks = _blocks(rd.t, ac["block_s"])
    with ctx.Pool(nw, initializer=_init, initargs=(str(d), pose_source, cfg, limit)) as pool:
        done = 0
        for bi, info in pool.imap(_label_block, list(enumerate(blocks)), chunksize=1):
            done += info["frames"]
            if bi % 20 == 0:
                print(f"[accumulate] {d.name}: {done}/{rd.n} frames, {done / (time.time() - t0):.1f} fps, voxels {info['voxels']}", flush=True)
    (d / "labels" / "index.json").write_text(json.dumps({"blocks": [[int(b[0]), int(b[-1])] for b in blocks], "pose_source": pose_source,
                                                           "frames": rd.n, "seconds": round(time.time() - t0, 1)}))
    print(f"[accumulate] {d.name}: labels for {rd.n} frames in {time.time() - t0:.0f} s")


def _score_frame(i: int) -> tuple[int, Arr, Arr]:
    """Absolute relative errors of the accumulated render (sources >= ``baseline_s`` away) against the frame's own LiDAR at ``band_m``:
    (frame, non-floor errors, floor errors)."""
    w = _W
    assert w is not None
    cc = w.cfg["curate"]
    rd = w.rd
    ti = rd.t[i]
    ac = w.cfg["accumulate"]
    src_all = w.sources(ti - ac["past_s"], ti + ac["future_s"])
    w.trim(int(src_all[0]), int(src_all[-1]))
    direct = rd.direct_depth(i, w.cfg)
    mover, sky = rd.mover_sky(i)
    src = src_all[np.abs(rd.t[src_all] - ti) >= cc["baseline_s"]]
    rel, _, _, _, flag = _compare(w, i, src, direct, mover, sky, tuple(cc["band_m"]), per_class=int(cc["max_px_per_class"]))
    a = np.abs(rel)
    return i, a[flag].astype(np.float32), a[~flag].astype(np.float32)


def _score_chunk(ids: Arr) -> list[tuple[int, Arr, Arr]]:
    return [_score_frame(int(i)) for i in ids]


def stage_curate(d: Path, cfg: dict[str, Any], pose_source: str = "icp") -> dict[str, Any]:
    """Per-frame validity of the tier-2 labels. Every ``stride``-th frame is scored (accumulated render without the sources within
    ``baseline_s`` vs its own LiDAR, non-floor and floor pixels at ``band_m``); a frame's score pools the scored frames within
    ``window_s`` (so a frame without enough non-floor pixels borrows its neighbours', and an episode is removed whole). Valid when the
    non-floor median / p90 absolute relative error are within the limits (floor pixels decide when there are too few non-floor ones in the
    window). Tier-2 pixels of invalid frames are removed from the label files (direct tier kept) and the scores are written into them."""
    cc = cfg["curate"]
    rd = RecData(d, pose_source)
    ids = np.arange(0, rd.n, int(cc["stride"]))
    ctx = mp.get_context("fork")
    t0 = time.time()
    nw = int(cfg["accumulate"]["workers"])
    with ctx.Pool(nw, initializer=_init, initargs=(str(d), pose_source, cfg, None)) as pool:
        res = [r for part in pool.imap(_score_chunk, [c for c in np.array_split(ids, nw * 4) if len(c)]) for r in part]
    res.sort(key=lambda r: r[0])
    sid = np.array([r[0] for r in res])
    st = rd.t[sid]
    n = rd.n
    out = {k: np.full(n, np.nan, np.float32) for k in ("nf_median", "nf_p90", "fl_median", "fl_p90")}
    n_nf = np.zeros(n, np.int32)
    valid = np.zeros(n, bool)
    used_floor = np.zeros(n, bool)
    lo = np.searchsorted(st, rd.t - cc["window_s"], side="left")
    hi = np.searchsorted(st, rd.t + cc["window_s"], side="right")
    for i in range(n):
        sel = range(lo[i], hi[i])
        nf = np.concatenate([res[j][1] for j in sel]) if hi[i] > lo[i] else np.zeros(0, np.float32)
        fl = np.concatenate([res[j][2] for j in sel]) if hi[i] > lo[i] else np.zeros(0, np.float32)
        n_nf[i] = len(nf)
        if len(fl) >= 200:
            out["fl_median"][i], out["fl_p90"][i] = np.percentile(fl, [50, 90])
        if len(nf) >= cc["min_struct_px"]:
            out["nf_median"][i], out["nf_p90"][i] = np.percentile(nf, [50, 90])
            valid[i] = out["nf_median"][i] <= cc["median_absrel"] and out["nf_p90"][i] <= cc["p90_absrel"]
        elif np.isfinite(out["fl_median"][i]):
            used_floor[i] = True
            valid[i] = out["fl_median"][i] <= cc["median_absrel"] and out["fl_p90"][i] <= cc["p90_absrel"]
    # apply to the label files
    bands = cfg["gate"]["bands_m"]
    before = np.zeros(len(bands) - 1)
    after = np.zeros(len(bands) - 1)
    t2_before = t2_after = 0
    for f in sorted((d / "labels").glob("blk_*.npz")):
        z = {k: v for k, v in np.load(f).items()}
        ids_b = z["ids"]
        dep = z["depth_cm"].astype(np.float32) / 100.0
        t2 = z["tier"] == 2
        bad = ~valid[ids_b]
        for bi, (b0, b1) in enumerate(zip(bands[:-1], bands[1:], strict=True)):
            m = t2 & (dep >= b0) & (dep < b1)
            before[bi] += m.sum()
            after[bi] += m[~bad].sum()
        t2_before += t2.sum()
        t2_after += t2[~bad].sum()
        drop = t2 & bad[:, None, None]
        for k in ("depth_cm", "tier", "views", "meas", "sig"):
            z[k] = np.where(drop, 0, z[k]).astype(z[k].dtype)
        z["valid"] = valid[ids_b]
        for k in ("nf_median", "nf_p90", "fl_median", "fl_p90"):
            z["score_" + k] = out[k][ids_b]
        z["score_n_struct_px"] = n_nf[ids_b]
        np.savez_compressed(f, **z)
    info = {"frames": int(n), "scored_frames": int(len(sid)), "valid_frames": int(valid.sum()), "valid_share": float(valid.mean()),
            "decided_by_floor_share": float(used_floor.mean()), "no_score_share": float((~np.isfinite(out["fl_median"]) & (n_nf < cc["min_struct_px"])).mean()),
            "tier2_retained_share": float(t2_after / max(t2_before, 1)),
            "tier2_retained_by_band": {f"{b0}-{b1}": float(after[k] / max(before[k], 1)) for k, (b0, b1) in enumerate(zip(bands[:-1], bands[1:], strict=True))},
            "seconds": round(time.time() - t0, 1)}
    np.savez(d / "labels" / "validity.npz", valid=valid, n_struct_px=n_nf, used_floor=used_floor, **out)
    (d / "labels" / "validity.json").write_text(json.dumps(info, indent=1))
    print(f"[curate] {d.name}: {json.dumps(info)}")
    return info


def _heldout_chunk(ids: Arr) -> list[dict[str, Any]]:
    return [_heldout_frame(int(i)) for i in ids]


# -------------------------------------------------------------------------------------------------------------- label I/O
def iter_label_blocks(d: Path):
    """Yield the label blocks of a recording one at a time (a whole recording does not fit in memory)."""
    for f in sorted((d / "labels").glob("blk_*.npz")):
        z = np.load(f)
        yield {k: z[k] for k in z.files}


def load_label_frames(d: Path, ids: list[int]) -> dict[int, dict[str, Arr]]:
    """The label arrays of the frames ``ids`` (global frame indices)."""
    want = set(int(i) for i in ids)
    out: dict[int, dict[str, Arr]] = {}
    for blk in iter_label_blocks(d):
        for j, i in enumerate(blk["ids"]):
            if int(i) in want:
                out[int(i)] = {k: v[j] for k, v in blk.items() if k != "ids"}
    return out


# ----------------------------------------------------------------------------------------------------------------- gate
def _pct(x: Arr, q: float) -> float:
    return float(np.percentile(x, q)) if len(x) else float("nan")


def gate_rec(d: Path, cfg: dict[str, Any], pose_source: str) -> dict[str, Any]:
    gc = cfg["gate"]
    out: dict[str, Any] = {"rec": d.name}
    hp = d / f"heldout_{pose_source}.npz"
    if hp.exists():
        h = np.load(hp)
        rel = h["rel"]
        a = np.abs(rel)
        pf = []
        for i in np.unique(h["rel_frame"]):
            m = h["rel_frame"] == i
            if m.sum() >= 200:
                pf.append(np.median(np.abs(rel[m])))
        out["heldout"] = {
            "frames": int(len(h["i"])), "pixels": int(len(rel)), "absrel_median": _pct(a, 50), "absrel_p90": _pct(a, 90),
            "signed_bias_median": _pct(rel, 50), "per_frame_median_absrel_p50": _pct(np.array(pf), 50),
            "per_frame_median_absrel_p90": _pct(np.array(pf), 90), "cover_of_direct_2_6m_mean": float(h["cover"].mean()),
            "pass_median": bool(_pct(a, 50) <= gc["median_absrel"]), "pass_p90": bool(_pct(a, 90) <= gc["p90_absrel"]),
            "by_direct_depth": {f"{lo}-{hi}": {"median": _pct(a[(h["zdir"] >= lo) & (h["zdir"] < hi)], 50),
                                               "p90": _pct(a[(h["zdir"] >= lo) & (h["zdir"] < hi)], 90)}
                                for lo, hi in ((2, 3), (3, 4), (4, 6))},
        }
        st, stf = h["struct"], h["struct_far"]
        out["heldout_structure"] = {"min_height_m": cfg["accumulate"]["struct_min_h_m"],
                                    "exclude_0.5s": {"pixels": int(st.sum()), "share_of_compared": float(st.mean()),
                                                     "absrel_median": _pct(a[st], 50), "absrel_p90": _pct(a[st], 90),
                                                     "signed_median": _pct(rel[st], 50)},
                                    "exclude_far": {"pixels": int(stf.sum()), "share_of_compared": float(stf.mean()),
                                                    "absrel_median": _pct(np.abs(h["rel_far"])[stf], 50),
                                                    "absrel_p90": _pct(np.abs(h["rel_far"])[stf], 90), "signed_median": _pct(h["rel_far"][stf], 50)}}
        rl = np.abs(h["rel_long"])
        gl = cfg["gate"]
        out["heldout_long"] = {"exclude_s": cfg["accumulate"]["heldout_exclude_long_s"], "band_m": gl["long_band_m"], "pixels": int(len(rl)),
                               "frames_with_pixels": int(len(np.unique(h["rel_long_frame"]))), "frames_tested": int(len(h["i"])),
                               "absrel_median": _pct(rl, 50), "absrel_p90": _pct(rl, 90), "signed_median": _pct(h["rel_long"], 50),
                               "pass": bool(len(rl) > 2000 and _pct(rl, 50) <= gl["median_absrel"] and _pct(rl, 90) <= gl["p90_absrel"])}
        # the same check without the first ``skip_start_s`` of the recording (0018 starts in a glass-fronted doorway, whose LiDAR depth is
        # view dependent), reported next to the full one, never instead of it
        tt = np.load(d / ("pose.npz" if pose_source == "icp" else f"pose_{pose_source}.npz"))["t"]
        late = tt[h["rel_long_frame"]] >= gl["skip_start_s"]
        rl2 = rl[late]
        out["heldout_long_after_start"] = {"skip_start_s": gl["skip_start_s"], "pixels": int(len(rl2)), "absrel_median": _pct(rl2, 50),
                                           "absrel_p90": _pct(rl2, 90), "signed_median": _pct(h["rel_long"][late], 50),
                                           "pass": bool(len(rl2) > 2000 and _pct(rl2, 50) <= gl["median_absrel"] and _pct(rl2, 90) <= gl["p90_absrel"])}
        vp = d / "labels" / "validity.npz"
        if vp.exists():  # the same tests on the frames whose tier-2 labels were kept (``stage_curate``)
            valid = np.load(vp)["valid"]
            ro = a[valid[h["rel_frame"]]]
            rlv = rl[valid[h["rel_long_frame"]]]
            vi = valid[h["i"]]
            info = json.loads((d / "labels" / "validity.json").read_text())
            out["retained"] = {
                "frames_share": float(valid.mean()), "tested_frames_kept": int(vi.sum()), "tested_frames": int(len(vi)),
                "original": {"pixels": int(len(ro)), "median": _pct(ro, 50), "p90": _pct(ro, 90),
                             "pass": bool(_pct(ro, 50) <= gl["median_absrel"] and _pct(ro, 90) <= gl["p90_absrel"])},
                "long": {"pixels": int(len(rlv)), "median": _pct(rlv, 50), "p90": _pct(rlv, 90),
                         "pass": bool(len(rlv) > 2000 and _pct(rlv, 50) <= gl["median_absrel"] and _pct(rlv, 90) <= gl["p90_absrel"])},
                "tier2_retained_share": info["tier2_retained_share"], "tier2_retained_by_band": info["tier2_retained_by_band"],
                "decided_by_floor_share": info["decided_by_floor_share"]}
        rf = np.abs(h["rel_far"])
        out["heldout_far"] = {"exclude_s": cfg["accumulate"]["heldout_exclude_far_s"], "pixels": int(len(rf)),
                              "absrel_median": _pct(rf, 50), "absrel_p90": _pct(rf, 90), "signed_bias_median": _pct(h["rel_far"], 50),
                              "cover_of_direct_2_6m_mean": float(h["cover_far"].mean()),
                              "by_direct_depth": {f"{lo}-{hi}": {"pixels": int(((h["zdir_far"] >= lo) & (h["zdir_far"] < hi)).sum()),
                                                                 "median": _pct(rf[(h["zdir_far"] >= lo) & (h["zdir_far"] < hi)], 50),
                                                                 "signed_median": _pct(h["rel_far"][(h["zdir_far"] >= lo) & (h["zdir_far"] < hi)], 50)}
                                                  for lo, hi in ((2, 4), (4, 5), (5, 6))}}
        fa, fz = h["far_agree"], h["far_z"]
        out["far_agreement"] = {f"{lo}-{hi}": {"pixels": int(((fz >= lo) & (fz < hi)).sum()),
                                             "median_rel_diff": _pct(fa[(fz >= lo) & (fz < hi)], 50),
                                             "p90_rel_diff": _pct(fa[(fz >= lo) & (fz < hi)], 90)}
                                for lo, hi in ((2, 5), (5, 10), (10, 20), (20, 30))}
    if (d / "labels" / "index.json").exists():
        bands = gc["bands_m"]
        nb = len(bands) - 1
        n = 0
        frac = [[] for _ in range(nb)]
        frac2 = [[] for _ in range(nb)]
        tcount = np.zeros(3)
        views_hist = np.zeros(256)
        far_views_hist = np.zeros(256)
        sig_hist = np.zeros(256)
        npx = 360 * 640
        for blk in iter_label_blocks(d):
            dep = blk["depth_cm"].astype(np.float32) / 100.0
            tier = blk["tier"]
            m = len(tier)
            n += m
            for bi, (lo, hi) in enumerate(zip(bands[:-1], bands[1:], strict=True)):
                inb = (dep >= lo) & (dep < hi) & (tier > 0)
                frac[bi].append(inb.reshape(m, -1).sum(1) / npx)
                frac2[bi].append((inb & (tier == 2)).reshape(m, -1).sum(1) / npx)
            for tv in range(3):
                tcount[tv] += (tier == tv).sum()
            acc = tier == 2
            views_hist += np.bincount(blk["views"][acc], minlength=256)
            far_views_hist += np.bincount(blk["views"][acc & (dep > 10)], minlength=256)
            sig_hist += np.bincount(blk["sig"][acc], minlength=256)
        cov = {}
        for bi, (lo, hi) in enumerate(zip(bands[:-1], bands[1:], strict=True)):
            f1, f2 = np.concatenate(frac[bi]), np.concatenate(frac2[bi])
            cov[f"{lo}-{hi}"] = {"pixel_share_mean": float(f1.mean()), "pixel_share_tier2_mean": float(f2.mean()),
                                  "frames_with_>=0.5pct": float((f1 >= 0.005).mean()),
                                  "frames_with_>=0.5pct_tier2": float((f2 >= 0.005).mean())}
        out["coverage"] = cov
        out["tiers"] = {"frames": int(n), "none": float(tcount[0] / (n * npx)), "direct": float(tcount[1] / (n * npx)),
                        "accumulated": float(tcount[2] / (n * npx))}

        def hist_q(h: Arr, q: float) -> float | None:
            c = h.sum()
            return float(np.searchsorted(np.cumsum(h), q * c)) if c else None

        far_total = far_views_hist.sum()
        out["tier2_quality"] = {"views_median": hist_q(views_hist, 0.5), "views_p10": hist_q(views_hist, 0.1),
                                "far_gt10m_views_median": hist_q(far_views_hist, 0.5),
                                "far_gt10m_share_ge3_views": float(far_views_hist[3:].sum() / far_total) if far_total else None,
                                "sigma_cm_median": hist_q(sig_hist, 0.5), "sigma_cm_p90": hist_q(sig_hist, 0.9)}
    return out


def overlays(d: Path, cfg: dict[str, Any], out_dir: Path, count: int = 8) -> list[str]:
    n = int(json.loads((d / "labels" / "index.json").read_text())["frames"])
    pick = np.linspace(n * 0.03, n * 0.97, count).astype(int)
    labs = load_label_frames(d, pick.tolist())
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in pick:
        lab = labs[int(i)]
        img = cv2.imread(str(d / "rgb" / f"{i:06d}.jpg"))
        img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
        dep = lab["depth_cm"].astype(np.float32) / 100.0
        tier = lab["tier"]
        col = cv2.applyColorMap(np.clip(dep / 30.0 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        ov = img.copy()
        m = tier > 0
        ov[m] = (0.35 * img[m] + 0.65 * col[m]).astype(np.uint8)
        tc = np.zeros_like(img)
        tc[tier == 1] = (80, 200, 80)
        tc[tier == 2] = (40, 140, 230)
        tp = (0.45 * img + 0.55 * tc).astype(np.uint8)
        cv2.putText(ov, f"{d.name[-4:]} f{i} depth 0-30 m (turbo)", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(tp, "green = direct, orange = accumulated", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        p = out_dir / f"{d.name}_{i:06d}.png"
        cv2.imwrite(str(p), np.concatenate([img, ov, tp], axis=1))
        paths.append(str(p))
    return paths


def stage_gate(dirs: list[Path], cfg: dict[str, Any], pose_source: str = "icp") -> None:
    rep = {}
    from engine.egosignals import mobile

    for d in dirs:
        r = gate_rec(d, cfg, pose_source)
        tel = Path("/media") / d.name / (d.name + ".telemetry.jsonl")
        pz = np.load(d / ("pose.npz" if pose_source == "icp" else f"pose_{pose_source}.npz"))
        r["travel"] = pose_mod.travel_gate(pz["t"], pz["T"], mobile.extract(str(tel)), cfg, Path("/media/reference") / d.name / "reference" / "track.npz")
        r["overlays"] = overlays(d, cfg, d / "overlays") if (d / "labels" / "index.json").exists() else []
        rep[d.name] = r
        print(json.dumps(r, indent=1))
    pooled_rel = []
    for d in dirs:
        hp = d / f"heldout_{pose_source}.npz"
        if hp.exists() and "Chest-right-iphone-0021" not in d.name:
            pooled_rel.append(np.abs(np.load(hp)["rel"]))
    if pooled_rel:
        a = np.concatenate(pooled_rel)
        rep["pooled_train_val_0014_0018_0019"] = {"pixels": int(len(a)), "absrel_median": _pct(a, 50), "absrel_p90": _pct(a, 90)}
    (dirs[0].parent / f"gate_{pose_source}.json").write_text(json.dumps(rep, indent=1))
    (dirs[0].parent / f"gate_{pose_source}.md").write_text(gate_markdown(rep, cfg))


def gate_markdown(rep: dict[str, Any], cfg: dict[str, Any]) -> str:
    """The gate tables of ``stage_gate`` as markdown (what the results document quotes)."""
    recs = [k for k in rep if k.startswith("Chest")]
    gc = cfg["gate"]
    f = lambda x: "n/a" if x is None or x != x else f"{100 * x:.2f}"  # noqa: E731
    out = [f"### Held-out accumulated vs direct LiDAR, {gc['overlap_m'][0]}-{gc['overlap_m'][1]} m (AbsRel %, gate: median <= {100 * gc['median_absrel']:.0f}, p90 <= {100 * gc['p90_absrel']:.0f})", "",
           "| Recording | Exclusion | Frames | Pixels | Median | p90 | Signed bias | Coverage of direct px | Gate |", "|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        h, hf = rep[r].get("heldout"), rep[r].get("heldout_far")
        if h:
            ok = "pass" if h["pass_median"] and h["pass_p90"] else "FAIL"
            out.append(f"| {r[-4:]} | +-0.5 s | {h['frames']} | {h['pixels']} | {f(h['absrel_median'])} | {f(h['absrel_p90'])} | {f(h['signed_bias_median'])} | {f(h['cover_of_direct_2_6m_mean'])} | {ok} |")
        if hf:
            out.append(f"| {r[-4:]} | +-{hf['exclude_s']:.0f} s | {h['frames']} | {hf['pixels']} | {f(hf['absrel_median'])} | {f(hf['absrel_p90'])} | {f(hf['signed_bias_median'])} | {f(hf['cover_of_direct_2_6m_mean'])} | (extra) |")
    if "pooled_train_val_0014_0018_0019" in rep:
        p = rep["pooled_train_val_0014_0018_0019"]
        out.append(f"| pooled 0014+0018+0019 | +-0.5 s | | {p['pixels']} | {f(p['absrel_median'])} | {f(p['absrel_p90'])} | | | {'pass' if p['absrel_median'] <= gc['median_absrel'] and p['absrel_p90'] <= gc['p90_absrel'] else 'FAIL'} |")
    out += ["", "### Gate (a): pose displacement vs GPS over %.0f s windows (hAcc <= %.0f m, GPS travel > %.0f m); target median %s, p10-p90 within %s" % (gc["travel_window_s"], gc["travel_max_hacc_m"], gc["travel_min_gps_m"], gc["travel_median"], gc["travel_p10_p90"]), "",
            "| Recording | Windows | Median | p10 | p90 | DA3 path ratio raw / height-corrected | Gate |", "|---|---|---|---|---|---|---|"]
    for r in recs:
        tg = rep[r].get("travel")
        if tg:
            da = tg.get("da3")
            out.append(f"| {r[-4:]} | {tg['windows']} | {tg.get('ratio_median', float('nan')):.3f} | {tg.get('ratio_p10', float('nan')):.3f} | {tg.get('ratio_p90', float('nan')):.3f} | "
                       + (f"{da['path_ratio_raw']:.3f} / {da['path_ratio_height_corrected']:.3f}" if da else "") + f" | {'pass' if tg['passed'] else 'FAIL'} |")
    out += ["", "### Gate (b): non-floor pixels, %s m, sources at least %.0f s away (AbsRel %%; target median <= %.0f, p90 <= %.0f; needs > 2000 pixels)" % (gc["long_band_m"], cfg["accumulate"]["heldout_exclude_long_s"], 100 * gc["median_absrel"], 100 * gc["p90_absrel"]), "",
            "| Recording | Pixels | Frames with pixels / tested | Median | p90 | Signed median | Gate |", "|---|---|---|---|---|---|---|"]
    for r in recs:
        hl = rep[r].get("heldout_long")
        if hl:
            out.append(f"| {r[-4:]} | {hl['pixels']} | {hl['frames_with_pixels']} / {hl['frames_tested']} | {f(hl['absrel_median'])} | {f(hl['absrel_p90'])} | {f(hl['signed_median'])} | {'pass' if hl['pass'] else 'FAIL'} |")
        h2 = rep[r].get("heldout_long_after_start")
        if h2:
            out.append(f"| {r[-4:]} after {h2['skip_start_s']:.0f} s | {h2['pixels']} | | {f(h2['absrel_median'])} | {f(h2['absrel_p90'])} | {f(h2['signed_median'])} | {'pass' if h2['pass'] else 'FAIL'} (extra) |")
    out += ["", "### After per-frame curation (tier-2 labels kept only on valid frames; direct labels always kept)", "",
            "| Recording | Frames kept | Tier-2 kept (all / 10-20 m / 20-30 m) | Floor-decided frames | Original gate median / p90 (%) | Gate (b) median / p90 (%) [pixels] | Gate (a) median [95 % CI] (travel gate) |", "|---|---|---|---|---|---|---|"]
    for r in recs:
        rt = rep[r].get("retained")
        tg = rep[r].get("travel", {})
        if rt:
            bb = rt["tier2_retained_by_band"]
            out.append(f"| {r[-4:]} | {f(rt['frames_share'])} % | {f(rt['tier2_retained_share'])} / {f(bb.get('10-20'))} / {f(bb.get('20-30'))} % | {f(rt['decided_by_floor_share'])} % | "
                       f"{f(rt['original']['median'])} / {f(rt['original']['p90'])} ({'pass' if rt['original']['pass'] else 'FAIL'}) | "
                       f"{f(rt['long']['median'])} / {f(rt['long']['p90'])} [{rt['long']['pixels']}] ({'pass' if rt['long']['pass'] else 'FAIL'}) | "
                       f"{tg.get('ratio_median', float('nan')):.3f} [{tg.get('ci_lo', float('nan')):.3f}, {tg.get('ci_hi', float('nan')):.3f}] ({'pass' if tg.get('passed_relaxed') else 'FAIL'}); "
                       f"residual bias {tg.get('bias_m_at_10m', float('nan')):.2f} m at 10 m, {tg.get('bias_m_at_20m', float('nan')):.2f} m at 20 m |")
    out += ["", "### Held-out on vertical structure only (pixels more than %.1f m above the frame's ground; a floor does not move when the pose slips along it, these do)" % cfg["accumulate"]["struct_min_h_m"], "",
            "| Recording | Exclusion | Pixels | Share of compared | Median | p90 | Signed median |", "|---|---|---|---|---|---|---|"]
    for r in recs:
        hs = rep[r].get("heldout_structure")
        if hs:
            for key, lab in (("exclude_0.5s", "+-0.5 s"), ("exclude_far", "+-3 s")):
                c = hs[key]
                out.append(f"| {r[-4:]} | {lab} | {c['pixels']} | {f(c['share_of_compared'])} % | {f(c['absrel_median'])} | {f(c['absrel_p90'])} | {f(c['signed_median'])} |")
    out += ["", "### Coverage of labelled pixels (share of all 640x360 pixels, mean over frames) and frames with >= 0.5 % of the pixels in the band", "",
            "| Recording | Band | Pixels, all tiers | Pixels, tier 2 | Frames, all | Frames, tier 2 |", "|---|---|---|---|---|---|"]
    for r in recs:
        for band, c in rep[r].get("coverage", {}).items():
            out.append(f"| {r[-4:]} | {band} m | {f(c['pixel_share_mean'])} % | {f(c['pixel_share_tier2_mean'])} % | {f(c['frames_with_>=0.5pct'])} % | {f(c['frames_with_>=0.5pct_tier2'])} % |")
    out += ["", "### Far agreement of two maps from disjoint 2-s time bins (relative depth difference, %)", "", "| Recording | Band | Pixels | Median | p90 |", "|---|---|---|---|---|"]
    for r in recs:
        for band, c in rep[r].get("far_agreement", {}).items():
            out.append(f"| {r[-4:]} | {band} m | {c['pixels']} | {f(c['median_rel_diff'])} | {f(c['p90_rel_diff'])} |")
    out += ["", "### Tiers and tier-2 quality", "", "| Recording | none | direct | accumulated | views median | far (>10 m) views median | far share >= 3 views | pose sigma median / p90 (cm) |", "|---|---|---|---|---|---|---|---|"]
    for r in recs:
        t, q = rep[r].get("tiers"), rep[r].get("tier2_quality")
        if t and q:
            out.append(f"| {r[-4:]} | {f(t['none'])} % | {f(t['direct'])} % | {f(t['accumulated'])} % | {q['views_median']} | {q['far_gt10m_views_median']} | {f(q['far_gt10m_share_ge3_views'])} % | {q['sigma_cm_median']} / {q['sigma_cm_p90']} |")
    return "\n".join(out) + "\n"
