"""HKM26.1 D2: data of the teacher fine-tune: the iPhone label cache + loader, the SANPO index + loader, the validation sets.

iPhone (train 0014 + 0018): ``build_iphone_cache`` writes, for every ``stride``-th frame, a 640x360 depth (u16 cm, 0 = none) and a label
weight (u8, 255 = 1.0): tier 1 (direct LiDAR) weight 1 everywhere; tier 2 (accumulated) only where the D0 ``valid`` flag is set and the
depth is at least ``tier2_min_m`` (the D1 surprise: tier 2 under 3 m disagrees with every model), weighted by its quality
(observations, pose sigma). The validation recordings (0019 val, 0021 test) get the *D1 frames and labels* (every 3rd frame, all tiers, no
extra filter) so that the numbers are the benchmark's.

SANPO (read in place): real chest / real head / synthetic, depth u16 cm 640x360 (0 invalid; real is clamped at 80 m, so >= 79.5 m is
invalid), K from the session's meta.json. ~5 % of the sessions (hash of the session id) are held out.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import teacher_geom as tg

DEPTH_DIR = Path(os.environ.get("DEPTH_DIR", "/depth"))
TEACHER_DIR = DEPTH_DIR / "teacher"
SANPO_DIR = Path(os.environ.get("SANPO_DIR", "/sanpo"))
RECS = {
    "0014": "Chest-left-iphone-0014",
    "0018": "Chest-right-iphone-0018",
    "0019": "Chest-right-iphone-0019",
    "0021": "Chest-right-iphone-0021",
}
EVAL_STRIDE = 3  # the D1 sampling of 0019 / 0021 (bench.py STRIDE)


def load_config(path: str | os.PathLike | None = None, arm: str | None = None) -> dict[str, Any]:
    """teacher.json with the arm's overrides (a shallow recursive merge) applied."""
    p = Path(path) if path else Path(__file__).with_name("teacher.json")
    cfg = json.loads(p.read_text())
    if arm:
        deep_update(cfg, cfg["arms"][arm])
        cfg["arm"] = arm
    return cfg


def deep_update(a: dict, b: dict) -> dict:
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            deep_update(a[k], v)
        else:
            a[k] = v
    return a


# ------------------------------------------------------------------------------------------------------------------ iPhone cache
def label_weights(tier: np.ndarray, valid: bool, depth_cm: np.ndarray, views: np.ndarray, sig: np.ndarray, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """(depth_cm, weight u8) of one frame for training: tier 1 -> 1.0; tier 2 -> quality only on valid frames at >= tier2_min_m."""
    lc = cfg["labels"]
    d = depth_cm.copy()
    w = np.zeros(d.shape, np.float32)
    w[tier == 1] = 1.0
    if valid:
        m2 = (tier == 2) & (d >= lc["tier2_min_m"] * 100)
        w[m2] = tg.tier2_quality(views[m2], sig[m2], lc["tier2_quality"])
    d[w <= 0] = 0
    return d, np.clip(np.round(w * 255), 0, 255).astype(np.uint8)


def build_iphone_cache(cfg: dict, recs: list[str], log=print) -> None:
    """Training cache of the train recordings (``cache/<rec>/{depth_cm,wt}.npy`` + ``index.npz``) and the D1 eval frames of the others."""
    sys_path = str(Path(__file__).parent)
    import sys

    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    from accumulate import iter_label_blocks

    for rec in recs:
        d = DEPTH_DIR / RECS[rec]
        out = TEACHER_DIR / "cache" / rec
        if (out / "done").exists():
            log(f"[cache] {rec} done")
            continue
        out.mkdir(parents=True, exist_ok=True)
        meta = np.load(d / "meta.npz")
        n = len(meta["t"])
        train = rec in cfg["data"]["train_recs"]
        stride = cfg["data"]["iphone_stride"] if train else EVAL_STRIDE
        ids = np.arange(0, n, stride)
        pos = {int(i): j for j, i in enumerate(ids)}
        dep = np.lib.format.open_memmap(out / "depth_cm.npy", mode="w+", dtype=np.uint16, shape=(len(ids), tg.LABEL_H, tg.LABEL_W))
        wt = np.lib.format.open_memmap(out / "wt.npy", mode="w+", dtype=np.uint8, shape=(len(ids), tg.LABEL_H, tg.LABEL_W))
        tier_all = None if train else np.lib.format.open_memmap(out / "tier.npy", mode="w+", dtype=np.uint8, shape=(len(ids), tg.LABEL_H, tg.LABEL_W))
        valid = np.zeros(len(ids), bool)
        for blk in iter_label_blocks(d):
            for j, i in enumerate(blk["ids"]):
                p = pos.get(int(i))
                if p is None:
                    continue
                t = blk["tier"][j].copy()
                v = bool(blk["valid"][j])
                valid[p] = v
                if train:
                    dep[p], wt[p] = label_weights(t, v, blk["depth_cm"][j], blk["views"][j], blk["sig"][j], cfg)
                else:  # the D1 benchmark labels: tier 1 always, tier 2 only on valid frames, no depth filter
                    if not v:
                        t[t == 2] = 0
                    dd = blk["depth_cm"][j].copy()
                    dd[(t != 1) & (t != 2)] = 0
                    dep[p], tier_all[p] = dd, t
        dep.flush()
        wt.flush()
        if tier_all is not None:
            tier_all.flush()
        np.savez(out / "index.npz", ids=ids, k=meta["k_rgb"][ids], t=meta["t"][ids], valid=valid)
        (out / "done").write_text("1")
        log(f"[cache] {rec}: {len(ids)} frames, valid {valid.mean():.2f}, train={train}")


class IphoneFrames:
    """The cached frames of the training recordings: arrays + the JPEG paths."""

    def __init__(self, recs: list[str]) -> None:
        self.items: list[tuple[str, int]] = []  # (rec, row)
        self.depth, self.wt, self.ids, self.k = {}, {}, {}, {}
        for rec in recs:
            c = TEACHER_DIR / "cache" / rec
            ix = np.load(c / "index.npz")
            self.depth[rec] = np.load(c / "depth_cm.npy", mmap_mode="r")
            self.wt[rec] = np.load(c / "wt.npy", mmap_mode="r")
            self.ids[rec], self.k[rec] = ix["ids"], ix["k"]
            self.items += [(rec, j) for j in range(len(ix["ids"]))]

    def __len__(self) -> int:
        return len(self.items)

    def get(self, rec: str, row: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """(rgb 720x1280 uint8, depth m 360x640, weight 360x640 float, K)."""
        bgr = cv2.imread(str(DEPTH_DIR / RECS[rec] / "rgb" / f"{int(self.ids[rec][row]):06d}.jpg"))
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        return rgb, np.asarray(self.depth[rec][row], np.float32) / 100.0, np.asarray(self.wt[rec][row], np.float32) / 255.0, self.k[rec][row]


# ------------------------------------------------------------------------------------------------------------------------ SANPO
def session_is_val(session: str, frac: float, salt: str = "sanpo-val") -> bool:
    h = int(hashlib.md5((salt + session).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return h < frac


def build_sanpo_index(root: Path | None = None, out: Path | None = None, log=print) -> dict[str, Any]:
    """{unit key 'split/session/camera': {frames: [ints], k: [fx,fy,cx,cy], kind}} for every unit with both rgb and depth frames."""
    root = root or SANPO_DIR
    out = out or (TEACHER_DIR / "sanpo_index.json")
    if out.exists():
        return json.loads(out.read_text())
    idx: dict[str, Any] = {}
    for line in (root / "manifest.jsonl").read_text().splitlines():
        r = json.loads(line)
        if not r.get("frames"):
            continue
        sess, split, cam = r["session"], r["split"], r["camera"]
        base = root / split / sess
        try:
            meta = json.loads((base / "meta.json").read_text())
            ic = meta["cameras"][cam]["intrinsics_rgb_1280x720"]
        except Exception:
            continue
        dp = base / cam / "depth"
        rp = base / cam / "rgb"
        if not dp.is_dir() or not rp.is_dir():
            continue
        d_ids = {int(f[:-4]) for f in os.listdir(dp) if f.endswith(".png")}
        r_ids = {int(f[:-4]) for f in os.listdir(rp) if f.endswith(".jpg")}
        fr = sorted(d_ids & r_ids)
        if not fr:
            continue
        kind = "synthetic" if split == "synthetic" else ("real_chest" if cam == "camera_chest" else "real_head")
        idx[f"{split}/{sess}/{cam}"] = {"frames": fr, "k": [ic["fx"], ic["fy"], ic["cx"], ic["cy"]], "kind": kind}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(idx))
    log(f"[sanpo] index: {len(idx)} units, {sum(len(v['frames']) for v in idx.values())} frames")
    return idx


def split_sanpo(idx: dict[str, Any], frac: float) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Unit keys by kind, (train, val). The split is by session (both cameras of a session stay together)."""
    tr: dict[str, list[str]] = {"real_chest": [], "real_head": [], "synthetic": []}
    va: dict[str, list[str]] = {"real_chest": [], "real_head": [], "synthetic": []}
    for key, u in sorted(idx.items()):
        sess = key.split("/")[1]
        (va if session_is_val(sess, frac) else tr)[u["kind"]].append(key)
    return tr, va


def sanpo_depth(path: Path, cfg: dict) -> np.ndarray:
    """SANPO depth png (u16 cm, 0 invalid) -> metres float32 (360, 640), 0 = invalid (clamped real depth, out of range)."""
    d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if d is None:
        return np.zeros((tg.LABEL_H, tg.LABEL_W), np.float32)
    m = d.astype(np.float32) / 100.0
    lc = cfg["sanpo"]
    m[(m < lc["min_m"]) | (m >= lc["clamp_invalid_m"]) | (m > lc["max_m"])] = 0
    return m


def sanpo_frame(key: str, frame: int, u: dict[str, Any], cfg: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split, sess, cam = key.split("/")
    base = SANPO_DIR / split / sess / cam
    bgr = cv2.imread(str(base / "rgb" / f"{frame:06d}.jpg"))
    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
    return rgb, sanpo_depth(base / "depth" / f"{frame:06d}.png", cfg), np.asarray(u["k"], np.float64)


def sanpo_val_frames(idx: dict[str, Any], cfg: dict, per_kind: int) -> list[tuple[str, int]]:
    """A fixed, evenly spread list of held-out frames: ``per_kind`` per kind over the held-out sessions."""
    _, va = split_sanpo(idx, cfg["sanpo"]["val_frac"])
    out: list[tuple[str, int]] = []
    for kind, keys in va.items():
        pool = [(k, f) for k in keys for f in idx[k]["frames"]]
        if not pool:
            continue
        take = np.linspace(0, len(pool) - 1, min(per_kind, len(pool))).astype(int)
        out += [pool[i] for i in take]
    return out


# ------------------------------------------------------------------------------------------------------------------ train dataset
class TeacherDataset:
    """Infinite, deterministic stream: item i draws its domain, frame and augmentation from ``default_rng(seed * 1e6 + i)``.

    Domains and probabilities come from the config (``mix``). Returns uint8 image (3, H, W), depth m (H, W; 0 = none), weight (H, W),
    focal ``f`` of the network input (pixels), and the domain index. Depth and weight are warped with the image."""

    DOMAINS = ("iphone", "real_chest", "real_head", "synthetic")

    def __init__(self, cfg: dict, length: int, seed: int | None = None) -> None:
        self.cfg = cfg
        self.length = length
        self.seed = cfg["seed"] if seed is None else seed
        mix = cfg["data"]["mix"]
        self.p = np.array([mix.get(d, 0.0) for d in self.DOMAINS], np.float64)
        self.p /= self.p.sum()
        self.iphone = IphoneFrames(cfg["data"]["train_recs"]) if self.p[0] > 0 else None
        self.sanpo_idx = None
        if self.p[1:].sum() > 0:
            idx = build_sanpo_index()
            self.sanpo_train, _ = split_sanpo(idx, cfg["sanpo"]["val_frac"])
            self.sanpo_idx = idx

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int) -> dict[str, Any]:
        rng = np.random.default_rng(self.seed * 1_000_003 + int(i))
        dom = int(rng.choice(len(self.DOMAINS), p=self.p))
        if dom == 0:
            assert self.iphone is not None
            rec, row = self.iphone.items[int(rng.integers(len(self.iphone)))]
            rgb, depth, wt, k = self.iphone.get(rec, row)
        else:
            kind = self.DOMAINS[dom]
            keys = self.sanpo_train[kind]
            key = keys[int(rng.integers(len(keys)))]  # session-uniform
            u = self.sanpo_idx[key]
            frame = u["frames"][int(rng.integers(len(u["frames"])))]
            rgb, depth, k = sanpo_frame(key, frame, u, self.cfg)
            wt = (depth > 0).astype(np.float32) * float(self.cfg["sanpo"]["weight"][kind])
        g = tg.sample_geometry(rng, k, self.cfg["aug"])
        img = tg.color_jitter(tg.warp_image(rgb, g), rng, self.cfg["aug"])
        d = tg.warp_depth(depth, g)
        w = tg.warp_weight(wt, g) * (d > 0)
        return {"img": np.ascontiguousarray(img.transpose(2, 0, 1)), "depth": d, "wt": w.astype(np.float32), "f": np.float32(g.f), "dom": dom}
