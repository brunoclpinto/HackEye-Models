"""HKM26.1 D4: train a depth student candidate (``student.py``) on the D2 teacher's pseudo-labels (D3 corpus) plus LiDAR and SANPO labels.

    learned/depth/run.sh train_student.py selftest                                       # one synthetic step of every loss on the CPU (no data)
    learned/depth/run.sh train_student.py plan --cand zip15 --size 512x288               # what a run would use: sources, counts, steps
    DEPTH_NAME=d4-zip15 nohup learned/depth/run.sh train_student.py train --cand zip15 --size 512x288 > student/zip15.log 2>&1 &
    ... train --cand zip15 --size 512x288 --no-teacher                                    # the user-approved control run (no pseudo-labels)
    ... train --cand zip15 --size 512x288 --sanpo-labels gt|teacher|both                  # what labels SANPO frames carry
    learned/depth/run.sh train_student.py eval --ckpt /depth/student/zip15-512x288/best.pt --sets 0019 0021 sanpo

Run in D4 (pilots fastvit 640x352 and da3s 448x252, control runs): docs/plans/HKM26.1-D4-results.md. ``run_pilots.sh`` chains and resumes runs.

Data (all read in place, nothing copied):
  - ``lidar``: the D0 LiDAR frames of the train recordings (``teacher_data.IphoneFrames``, tier 1 / 2 weights as D2), with the D3 pseudo-label
    of the same frame where one exists; also supplies temporal pairs (the frame ``gap`` rows later, relative pose from D0 ``pose.npz``);
  - ``iphone_pseudo``, ``sanpo_*``, ``vistas``: rows of the D3 manifest (``pseudo_io.read_manifest``): ``rgb_root`` / ``rgb_path``, ``k`` at
    ``k_wh``, ``pitch_deg``, ``kind``, ``split`` (train only), the pseudo depth (metres, u16 cm at 640 wide) and its TTA uncertainty.
    SANPO frames additionally carry the real depth (``gt_path``) when ``--sanpo-labels`` is ``gt`` or ``both``.
Row fields used: id, source, split, kind, k, k_wh, pitch_deg, has_lidar_label, d0_rec, d0_id, rgb_root, rgb_path, gt_path, bin, d_off, d_len,
u_off, u_len, relative_only (+ optional ``cam_height_m``). Anything else in the manifest is ignored, so the D3 format can grow.

Losses (``student_losses.py``; weights in ``student.json``): LiDAR labels (L1 + SILog on log canonical depth, weight 3); Laplacian NLL to the
pseudo-labels with the flip-TTA disagreement as the scale (pixels without a LiDAR / SANPO label); SANPO real depth; multi-scale gradient / edge
matching to the dense target (pseudo-label, else SANPO depth); temporal gradient matching of the D0-pose-warped LiDAR points between two
frames; scale-and-shift-invariant loss to the teacher's relative depth on Vistas. ``--no-teacher`` drops every pseudo-label term and Vistas
(LiDAR + SANPO real depth only; SANPO frames still come from the manifest list so the images match the main run).

Augmentation (``teacher_geom`` homographies, generalised to any output size): FOV crops (0.5-1 of the frame), camera pitch +-20 deg (the
label depth is re-projected, z' = z r3.K^-1 p; the conditioning pitch moves with it), roll, flip, colour. Mount height cannot be simulated
from one image: the conditioning height is the per-kind constant of ``data.cam_height_m`` (unknown = zeros, also dropped at random).

Selection and stopping: the mean 0019 AbsRel over the bands 0-3 / 3-6 / 6-10 / 10-20 m, averaged with the SANPO real-chest val AbsRel when student.json select.sanpo is set (HKM26.1.6; both parts logged); the early-stop rule of learned/README.md is
``train_teacher.stop_reason`` (reused as is). Checkpoints ``/depth/student/<cand>-<W>x<H>[-noteacher]/{best,last}.pt``.
"""
from __future__ import annotations

import os

# One BLAS / OpenMP thread per process, set before numpy loads: the 10 loader workers each spin up a thread per core otherwise (measured: 0.35 CPU-s
# per sample against 0.03 at one thread, load average 60, GPU half idle). The GPU work is unaffected.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import bench_metrics as bm
import pseudo_io as pio
import teacher_data as td
import teacher_geom as tg
from train_teacher import EvalSet, cosine_lr, stop_reason  # the D2 rule and schedule, reused

CANON = tg.CANONICAL_FOCAL
HERE = Path(__file__).resolve().parent
DOMAINS = ("lidar", "iphone_pseudo", "sanpo_real_chest", "sanpo_real_head", "sanpo_synthetic", "vistas")


def log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def load_cfg(path: str | None = None) -> dict:
    return json.loads(Path(path or HERE / "student.json").read_text())


def run_dir(cfg: dict, cand: str, size: tuple[int, int], no_teacher: bool, tag: str = "") -> Path:
    return Path(cfg["paths"]["out"]) / f"{cand}-{size[0]}x{size[1]}{'-noteacher' if no_teacher else ''}{'-' + tag if tag else ''}"


class Ema:
    """Exponential moving average of a model's weights and buffers (floating point ones; integer buffers are copied). ``decay_n =
    min(decay, (1 + n) / (10 + n))`` so the first updates are not stuck at the starting weights. ``model`` = the averaged copy (eval mode)."""

    def __init__(self, model: Any, decay: float = 0.999) -> None:
        import copy

        self.decay, self.n = decay, 0
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def rate(self) -> float:
        return min(self.decay, (1.0 + self.n) / (10.0 + self.n))

    def update(self, model: Any) -> None:
        import torch

        d = self.rate()
        self.n += 1
        with torch.no_grad():
            src = model.state_dict()
            for k, v in self.model.state_dict().items():
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(src[k].detach(), alpha=1.0 - d)
                else:
                    v.copy_(src[k])


def split_batch(batch: dict[str, Any], micro: int) -> list[dict[str, Any]]:
    """Cut a collated batch into micro-batches of ``micro`` samples (the last one may be smaller) for gradient accumulation."""
    n = len(batch["img"])
    return [{k: v[i:i + micro] for k, v in batch.items()} for i in range(0, n, micro)]


# ------------------------------------------------------------------------------------------------------------------ geometry
def sample_geometry(rng: np.random.Generator, k: np.ndarray, src_wh: tuple[int, int], out_wh: tuple[int, int], aug: dict,
                    still: bool = False) -> tuple[tg.Geometry, float]:
    """Random homography of one sample and the pitch it adds (degrees, + = the camera looks further down). ``still`` = crop only (no
    rotation, no flip): the temporal pairs, whose relative pose is given in the unrotated camera."""
    sw, sh = src_wh
    crop = None
    if rng.random() < aug["p_crop"]:
        frac = rng.uniform(aug["crop_min"], 1.0)
        cw, ch = sw * frac, sh * frac
        crop = (rng.uniform(0, sw - cw), rng.uniform(0, sh - ch), cw, ch)
    roll = pitch = 0.0
    if not still:
        if rng.random() < aug["p_pitch"]:
            pitch = float(rng.uniform(-aug["pitch_max_deg"], aug["pitch_max_deg"]))
        if rng.random() < aug["p_roll"]:
            lim = aug["roll_max_deg"]
            roll = float(np.clip(rng.normal(0, aug["roll_sd_deg"]), -lim, lim))
    flip = (not still) and bool(rng.random() < aug["p_flip"])
    g = tg.build_geometry(k, crop, math.radians(roll), math.radians(pitch), flip, src_wh=src_wh, out_wh=out_wh)
    return g, pitch  # rotation(roll, pitch): X_t = R X_s with +pitch moving the scene up in the image = the camera pitched down


def height_pitch_cond(kind: str, row: dict, pitch_add: float, cfg: dict) -> np.ndarray:
    """Conditioning vector of a sample: height of the kind (or the row's ``cam_height_m``) and its pitch + the augmentation's. Unknown = zeros."""
    import student as S

    h = row.get("cam_height_m") or cfg["data"]["cam_height_m"].get(kind)
    p = row.get("pitch_deg")
    if h is None or p is None:
        return np.zeros(S.COND_DIM, np.float32)
    return S.cond_features(float(h), float(p) + pitch_add).numpy().astype(np.float32)


def canonical_log(depth_m: np.ndarray, f: float) -> np.ndarray:
    """ln(depth * 300 / f), 0 where there is no depth (use with a validity mask)."""
    return np.log(np.maximum(depth_m, 1e-3) * (CANON / f)).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------------ manifest
class Corpus:
    """The D3 manifest grouped by source: train rows only. ``pseudo`` rows are read with ``pio.read_sample``."""

    def __init__(self, root: Path, rows: list[dict] | None = None) -> None:
        self.root = Path(root)
        rows = rows if rows is not None else pio.read_manifest(self.root / "manifest.jsonl")
        self.rows = [r for r in rows if r.get("split") == "train"]
        self.by_dom: dict[str, list[dict]] = {d: [] for d in DOMAINS}
        self.by_d0: dict[tuple[str, int], dict] = {}
        for r in self.rows:
            if r["source"] == "iphone":
                if r.get("has_lidar_label"):
                    self.by_d0[(r["d0_rec"], int(r["d0_id"]))] = r
                else:
                    self.by_dom["iphone_pseudo"].append(r)
            elif r["source"] == "sanpo":
                self.by_dom[f"sanpo_{r['kind']}"].append(r)
            elif r["source"] == "vistas":
                self.by_dom["vistas"].append(r)

    def counts(self) -> dict[str, int]:
        return {**{d: len(v) for d, v in self.by_dom.items()}, "lidar_with_pseudo": len(self.by_d0)}

    def pseudo(self, row: dict) -> tuple[np.ndarray, np.ndarray]:
        """(depth metres (h, w) float32, 0 = none; unc log units (h, w))."""
        d, u = pio.read_sample(self.root, row)
        return pio.decode_depth(d), pio.decode_unc(u)


# ------------------------------------------------------------------------------------------------------------------ dataset
class StudentDataset:
    """Infinite deterministic stream (item i: ``default_rng(seed * 1e6 + i)``), as ``teacher_data.TeacherDataset``. Returns fixed-shape arrays:
    img (3, H, W) u8; lidar (H, W) m + lidar_w; pseudo (H, W) m + unc; gt (H, W) m (SANPO real depth); rel (1,) 1 for relative-only
    (Vistas); f; cond (4,); dom; pair arrays (img1, rot, trans, has_pair). Depths are in metres of the augmented camera (rotation applied)."""

    def __init__(self, cfg: dict, size: tuple[int, int], length: int, use_teacher: bool = True, sanpo_labels: str | None = None,
                 corpus: Corpus | None = None, seed: int | None = None) -> None:
        self.cfg, self.size, self.length = cfg, size, length
        self.use_teacher = use_teacher
        self.sanpo_labels = sanpo_labels or cfg["data"]["sanpo_labels"]
        assert self.sanpo_labels in ("gt", "teacher", "both")
        if not use_teacher:
            assert self.sanpo_labels != "teacher", "--no-teacher with SANPO teacher labels is not a control"
            self.sanpo_labels = "gt"
        self.seed = cfg["seed"] if seed is None else seed
        self.corpus = corpus if corpus is not None else Corpus(Path(cfg["paths"]["pseudo"]))
        self.tcfg = td.load_config(HERE / cfg["paths"]["teacher_cfg"])
        mix = {d: cfg["data"]["mix"].get(d, 0.0) for d in DOMAINS}
        if not use_teacher:
            mix["vistas"] = 0.0  # relative depth of the teacher only
            mix["iphone_pseudo"] = 0.0  # the iPhone frames without a LiDAR record have no label but the teacher's; the LiDAR : SANPO ratio stays as in the main run
        for d in DOMAINS:
            if d != "lidar" and not self.corpus.by_dom[d]:
                mix[d] = 0.0
        p = np.array([mix[d] for d in DOMAINS], np.float64)
        self.p = p / p.sum()
        self.iphone = td.IphoneFrames(cfg["data"]["train_recs"]) if self.p[0] > 0 else None
        self._poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self) -> int:
        return self.length

    # -- pieces -----------------------------------------------------------------------------------------------------------
    def _pose(self, rec: str) -> tuple[np.ndarray, np.ndarray]:
        if rec not in self._poses:
            z = np.load(td.DEPTH_DIR / td.RECS[rec] / "pose.npz")
            self._poses[rec] = (z["R"].astype(np.float64), z["T"].astype(np.float64))
        return self._poses[rec]

    def _times(self, rec: str) -> np.ndarray:
        if not hasattr(self, "_t"):
            self._t: dict[str, np.ndarray] = {}
        if rec not in self._t:
            self._t[rec] = np.load(td.TEACHER_DIR / "cache" / rec / "index.npz")["t"]
        return self._t[rec]

    def _read_rgb(self, row: dict) -> np.ndarray:
        root = {"depth": td.DEPTH_DIR, "sanpo": td.SANPO_DIR, "vistas": Path(self.cfg["paths"]["vistas"])}[row["rgb_root"]]
        flag = cv2.IMREAD_COLOR
        w, h = row["k_wh"]
        if row["rgb_root"] == "vistas":
            for n, fl in ((8, cv2.IMREAD_REDUCED_COLOR_8), (4, cv2.IMREAD_REDUCED_COLOR_4), (2, cv2.IMREAD_REDUCED_COLOR_2)):
                if max(w, h) // n >= 1280:
                    flag = fl
                    break
        bgr = cv2.imread(str(root / row["rgb_path"]), flag)
        if bgr is None:
            raise RuntimeError(f"cannot read {root / row['rgb_path']}")
        return np.ascontiguousarray(bgr[..., ::-1])

    def _empty(self) -> dict[str, Any]:
        W, H = self.size
        z = lambda: np.zeros((H, W), np.float32)  # noqa: E731
        return {"lidar": z(), "lidar_w": z(), "pseudo": z(), "unc": z(), "gt": z(), "rel": np.float32(0), "img1": np.zeros((3, H, W), np.uint8),
                "rot": np.eye(3, dtype=np.float32), "trans": np.zeros(3, np.float32), "has_pair": np.float32(0)}

    # -- item -------------------------------------------------------------------------------------------------------------
    def __getitem__(self, i: int) -> dict[str, Any]:
        rng = np.random.default_rng(self.seed * 1_000_003 + int(i))
        dom = int(rng.choice(len(DOMAINS), p=self.p))
        name = DOMAINS[dom]
        cfg, aug, (W, H) = self.cfg, self.cfg["aug"], self.size
        out = self._empty()
        want_pair = name == "lidar" and rng.random() < cfg["data"]["pair_prob"]
        row: dict = {}
        kind = "iphone_chest"
        lidar = lw = pseudo = unc = gt = None
        src_depth_wh = (640, 360)
        rgb1 = None
        if name == "lidar":
            rec, r = self.iphone.items[int(rng.integers(len(self.iphone)))]
            rgb, lidar, lw, k = self.iphone.get(rec, r)
            src_wh = (rgb.shape[1], rgb.shape[0])
            row = self.corpus.by_d0.get((td.RECS[rec], int(self.iphone.ids[rec][r]))) or {}
            if row and self.use_teacher:
                pseudo, unc = self.corpus.pseudo(row)
            if want_pair:
                gap = int(rng.choice(cfg["data"]["pair_gap_rows"]))
                r2 = r + gap
                ids = self.iphone.ids[rec]
                tt_rec = self._times(rec)
                if r2 < len(ids) and abs(float(tt_rec[r2]) - float(tt_rec[r])) <= cfg["data"]["pair_max_dt_s"]:
                    rgb1, _, _, _ = self.iphone.get(rec, r2)
                    rr, tt = self._pose(rec)
                    a, b = int(ids[r]), int(ids[r2])
                    out["rot"] = (rr[b].T @ rr[a]).astype(np.float32)
                    out["trans"] = (rr[b].T @ (tt[a] - tt[b])).astype(np.float32)
                else:
                    want_pair = False
            row = {**row, "pitch_deg": self._iphone_pitch(rec, r)}
        else:
            pool = self.corpus.by_dom[name]
            row = pool[int(rng.integers(len(pool)))]
            kind = row["kind"]
            rgb, k = self._read_rgb(row), np.asarray(row["k"] if row["k"] is not None else row["k_assumed"], np.float64)
            src_wh = (rgb.shape[1], rgb.shape[0])
            if row["rgb_root"] == "vistas":
                k = k * (src_wh[0] / float(row["k_wh"][0]))
            if name.startswith("sanpo"):
                if self.sanpo_labels in ("gt", "both"):
                    gt = td.sanpo_depth(td.SANPO_DIR / row["gt_path"], self.tcfg)
                if self.sanpo_labels in ("teacher", "both") and self.use_teacher:
                    pseudo, unc = self.corpus.pseudo(row)
            elif self.use_teacher:
                pseudo, unc = self.corpus.pseudo(row)
            if pseudo is not None:
                src_depth_wh = (pseudo.shape[1], pseudo.shape[0])
        g, pitch_add = sample_geometry(rng, k, src_wh, (W, H), aug, still=want_pair)
        img = tg.color_jitter(tg.warp_image(rgb, g), rng, aug)
        out["img"] = np.ascontiguousarray(img.transpose(2, 0, 1))
        if want_pair:
            assert rgb1 is not None
            out["img1"] = np.ascontiguousarray(tg.color_jitter(tg.warp_image(rgb1, g), rng, {**aug, "p_color": 0.0}).transpose(2, 0, 1))
            out["has_pair"] = np.float32(1)
        sc = lambda a, wh=(640, 360): src_wh[0] / float(wh[0])  # noqa: E731  source pixels per label pixel
        if lidar is not None:
            d = tg.warp_depth(lidar, g, sc(lidar))
            out["lidar"], out["lidar_w"] = d, tg.warp_weight(lw, g, sc(lidar)) * (d > 0)
        if gt is not None:
            out["gt"] = tg.warp_depth(gt, g, sc(gt, (gt.shape[1], gt.shape[0])))
        if pseudo is not None:
            ps = src_wh[0] / float(src_depth_wh[0])
            out["pseudo"] = tg.warp_depth(pseudo, g, ps)
            out["unc"] = tg.warp_weight(unc, g, ps)
            out["rel"] = np.float32(bool(row.get("relative_only")))
        out["f"] = np.float32(g.f)
        out["kt"] = g.kt.astype(np.float32)
        cond = height_pitch_cond(kind, row, pitch_add, cfg)
        if rng.random() < cfg["data"]["cond_dropout"]:
            cond = np.zeros_like(cond)
        out["cond"] = cond
        out["dom"] = dom
        return out

    def _iphone_pitch(self, rec: str, r: int) -> float | None:
        """Pitch below the horizon of a D0 frame from the IMU: ``up`` in the camera (meta.npz ``up_cam``), + = looking down."""
        if not hasattr(self, "_up"):
            self._up = {}
        if rec not in self._up:
            m = np.load(td.DEPTH_DIR / td.RECS[rec] / "meta.npz")
            self._up[rec] = m["up_cam"]
        up = self._up[rec][int(self.iphone.ids[rec][r])]
        return float(-np.degrees(np.arcsin(np.clip(up[2], -1, 1))))


# ------------------------------------------------------------------------------------------------------------------ losses on a batch
def batch_loss(model: Any, batch: dict[str, Any], cfg: dict, use_teacher: bool, dev: Any) -> tuple[Any, dict[str, float]]:
    """All terms of one batch -> (loss, parts). ``batch`` = collated ``StudentDataset`` items (tensors on the CPU)."""
    import torch
    import torch.nn.functional as F

    import student_losses as sl

    lc = cfg["loss"]
    t = {k: (v.to(dev, non_blocking=True) if hasattr(v, "to") else v) for k, v in batch.items()}
    x = t["img"].float() / 255.0
    H, W = x.shape[-2:]
    amp = cfg["train"]["amp"] and dev.type == "cuda"
    # the temporal-pair frames go through the same forward as the batch (one BatchNorm batch; the global-context BatchNorm of the ZipDepth
    # blocks sees a (B, C, 1, 1) tensor and fails for a lone pair sample)
    pair = t["has_pair"] > 0.5
    xin, cin = x, t["cond"]
    if pair.any():
        xin, cin = torch.cat([x, t["img1"][pair].float() / 255.0]), torch.cat([t["cond"], t["cond"][pair]])
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        lp_all = model(xin, cin)
    lp_all = F.interpolate(lp_all.float(), size=(H, W), mode="bilinear", align_corners=False)[:, 0]
    lp, lp1 = lp_all[: x.shape[0]], lp_all[x.shape[0]:]
    f = t["f"].view(-1, 1, 1)
    canon = lambda d: torch.log(d.clamp_min(1e-3) * CANON / f)  # noqa: E731
    parts: dict[str, float] = {}
    zero = lp.sum() * 0.0
    loss = zero

    # LiDAR (tier 1 / 2) and SANPO real depth: metric labels
    w_l = t["lidar_w"] * (t["lidar"] > lc["label_min_m"])
    l_lidar, p1 = sl.label_loss(lp, canon(t["lidar"]), w_l, lc["silog_weight"], lc["silog_lambda"], lc["min_px"])
    loss = loss + lc["lidar_weight"] * l_lidar
    parts["lidar"] = float(l_lidar)
    # SANPO real depth. Chest and synthetic: the GT is the truth (the teacher agrees with it to ~0 in ln). Head: teacher and GT disagree
    # (D3: p90 frame 57 % too far), so the head GT counts at a low weight and only on the pixels where the teacher agrees with it
    # (|ln teacher/GT| <= head_agree_ln); with --no-teacher there is no teacher to check against, the low weight alone remains.
    gt_valid = (t["gt"] > lc["label_min_m"]) & (t["gt"] < 79.5)
    is_head = (t["dom"] == DOMAINS.index("sanpo_real_head")).view(-1, 1, 1)
    gt_ok = gt_valid.float()
    if use_teacher:
        ps_valid = (t["pseudo"] > lc["pseudo_min_m"]) & (t["pseudo"] < lc["pseudo_max_m"])
        agree = ps_valid & ((canon(t["pseudo"]) - canon(t["gt"])).abs() <= lc["head_agree_ln"])
        gt_ok = (gt_valid & (~is_head | agree)).float()
    gt_main, gt_head = gt_ok * (~is_head), gt_ok * is_head
    l_gt, _ = sl.label_loss(lp, canon(t["gt"]), gt_main, lc["silog_weight"], lc["silog_lambda"], lc["min_px"])
    l_gth, _ = sl.label_loss(lp, canon(t["gt"]), gt_head, lc["silog_weight"], lc["silog_lambda"], lc["min_px"])
    loss = loss + lc["sanpo_gt_weight"] * l_gt + lc["sanpo_head_weight"] * l_gth
    parts["gt"], parts["gt_head"] = float(l_gt), float(l_gth)

    metric_label = (w_l > 0) | (gt_ok > 0)
    dense = None
    dense_mask = None
    if use_teacher:
        ps_ok = (t["pseudo"] > lc["pseudo_min_m"]) & (t["pseudo"] < lc["pseudo_max_m"]) & (t["rel"].view(-1, 1, 1) < 0.5)
        m_nll = ps_ok & ~metric_label & ~(is_head & gt_valid)  # the teacher fills where no real label exists (head: also not where GT exists but disagrees)
        l_nll, err = sl.laplacian_nll(lp, canon(t["pseudo"]), t["unc"], m_nll, lc["nll_b_min"], lc["nll_k"], lc["nll_b_max"])
        loss = loss + lc["pseudo_weight"] * l_nll
        parts["nll"], parts["pseudo_l1"] = float(l_nll), float(err)
        dense, dense_mask = canon(t["pseudo"]), (ps_ok & (t["unc"] < lc["grad_max_unc"])).float()
        rel = (t["rel"].view(-1, 1, 1) > 0.5) & (t["pseudo"] > 0)
        l_ssi = sl.ssi_loss(lp, canon(t["pseudo"]), rel.float()) if rel.any() else zero
        loss = loss + lc["ssi_weight"] * l_ssi
        parts["ssi"] = float(l_ssi)
    # the dense target of the edge loss: pseudo-label where there is one, SANPO real depth otherwise
    if dense is None or (gt_ok > 0).any():
        g_t = canon(t["gt"])
        if dense is None:
            dense, dense_mask = g_t, gt_ok
        else:
            use_gt = gt_ok > 0
            dense, dense_mask = torch.where(use_gt, g_t, dense), torch.where(use_gt, gt_ok, dense_mask)
    l_grad = sl.gradient_match_loss(lp, dense, dense_mask, tuple(lc["grad_scales"])) if dense_mask.sum() > 64 else zero
    loss = loss + lc["grad_weight"] * l_grad
    parts["grad"] = float(l_grad)

    # temporal gradient matching (pairs from the LiDAR source)
    if pair.any():
        l_tm, used = sl.temporal_gm_loss(lp[pair], lp1, t["lidar"][pair], w_l[pair], t["kt"][pair], t["rot"][pair], t["trans"][pair])
        loss = loss + lc["temporal_weight"] * l_tm
        parts["temporal"], parts["temporal_used"] = float(l_tm), float(used)
    parts["loss"] = float(loss)
    return loss, parts


# ------------------------------------------------------------------------------------------------------------------ evaluation
def student_eval_set(rec: str, size: tuple[int, int]) -> EvalSet:
    """The D1 frames of a recording (every 3rd frame, tiers 1 + 2) at the student's input size, with the IMU pitch as ``cond``."""
    c = td.TEACHER_DIR / "cache" / rec
    ix = np.load(c / "index.npz")
    dep = np.load(c / "depth_cm.npy", mmap_mode="r")
    tier = np.load(c / "tier.npy", mmap_mode="r")
    up = np.load(td.DEPTH_DIR / td.RECS[rec] / "meta.npz")["up_cam"]
    imgs, fs = [], []
    for j, i in enumerate(ix["ids"]):
        bgr = cv2.imread(str(td.DEPTH_DIR / td.RECS[rec] / "rgb" / f"{int(i):06d}.jpg"))
        imgs.append(tg.da3_resize(np.ascontiguousarray(bgr[..., ::-1]), size))
        fs.append(tg.build_geometry(np.asarray(ix["k"][j], np.float64), out_wh=size).f)
    es = EvalSet(rec, np.stack(imgs), np.array(fs, np.float32), dep, tier)
    es.pitch = np.array([-np.degrees(np.arcsin(np.clip(up[int(i)][2], -1, 1))) for i in ix["ids"]], np.float32)
    es.kind = "iphone_chest"
    return es


def sanpo_student_sets(cfg: dict, size: tuple[int, int]) -> dict[str, EvalSet]:
    """SANPO val frames per kind at the student size (cond zeros: the pitch of SANPO frames is not stored in the val index)."""
    tcfg = td.load_config(HERE / cfg["paths"]["teacher_cfg"])
    idx = td.build_sanpo_index()
    by: dict[str, list] = {"real_chest": [], "real_head": [], "synthetic": []}
    for key, fr in td.sanpo_val_frames(idx, tcfg, tcfg["sanpo"]["val_per_kind"]):
        by[idx[key]["kind"]].append((key, fr))
    out = {}
    for kind, items in by.items():
        if not items:
            continue
        imgs, fs, gts = [], [], []
        for key, fr in items:
            rgb, depth, k = td.sanpo_frame(key, fr, idx[key], tcfg)
            imgs.append(tg.da3_resize(rgb, size))
            fs.append(tg.build_geometry(np.asarray(k, np.float64), out_wh=size).f)
            gts.append(depth)
        gt = np.stack(gts).astype(np.float32)
        es = EvalSet(f"sanpo-{kind}", np.stack(imgs), np.array(fs, np.float32), gt, (gt > 0).astype(np.uint8))
        es.pitch = None
        es.kind = kind
        out[es.name] = es
    return out


def predict_frames(model: Any, es: EvalSet, dev: Any, cond_cfg: dict, use_cond: bool = True, batch: int = 8, height_only: bool = False):
    """Yield (i, depth (360, 640) float32 metres at the label grid) for every frame of ``es`` (the model's own input size, IMU pitch + mount height as
    conditioning, the focal of the input de-canonicalises)."""
    import torch

    import student as S

    n = len(es)
    h0 = cond_cfg["data"]["cam_height_m"].get(es.kind)
    model.eval()
    with torch.inference_mode():
        for s in range(0, n, batch):
            sel = range(s, min(n, s + batch))
            x = torch.from_numpy(es.imgs[list(sel)].transpose(0, 3, 1, 2).copy()).to(dev).float() / 255.0
            cond = torch.zeros(len(sel), S.COND_DIM, device=dev)
            if use_cond and h0 is not None and getattr(es, "pitch", None) is not None:
                cond = torch.stack([S.cond_features(h0, float(es.pitch[i])) for i in sel]).to(dev)
            elif use_cond and height_only and h0 is not None:  # SANPO val frames carry no pitch: the kind's mount height with a level camera
                cond = torch.stack([S.cond_features(h0, 0.0) for _ in sel]).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lp = model(x, cond)
            d = (torch.exp(lp.float())[:, 0] * torch.tensor([es.f[i] / CANON for i in sel], device=dev).view(-1, 1, 1)).cpu().numpy()
            for j, i in enumerate(sel):
                yield i, cv2.resize(d[j], (tg.LABEL_W, tg.LABEL_H), interpolation=cv2.INTER_LINEAR)
    model.train()


def evaluate_student(model: Any, es: EvalSet, dev: Any, cond_cfg: dict, use_cond: bool = True, batch: int = 8, height_only: bool = False) -> dict[str, Any]:
    """Per-band AbsRel / delta1 / failure rate of the student on one set (the metric code of D1 / D2, 640 x 360 labels)."""
    n = len(es)
    stats = np.zeros((n, 5, 2, bm.N_STAT))
    hist = np.zeros((5, 2, bm.HIST_N), np.int64)
    for i, p in predict_frames(model, es, dev, cond_cfg, use_cond, batch, height_only):
        gt, tier = es.frame(i)
        st, hi = bm.frame_stats(np.clip(p, bm.PRED_MIN_M, bm.PRED_MAX_M), gt, tier)
        stats[i], hist = st, hist + hi
    rows = bm.pooled_table(stats, hist[None], "all")
    fail, nf = bm.scale_failure_rate(stats)
    res = {"set": es.name, "frames": n, "bands": {nm: {k: float(v) for k, v in r.items()} for nm, r in zip(bm.BAND_NAMES, rows)}, "fail": fail, "fail_frames": nf}
    res["all"] = bm.summarize(bm.pool(stats, "all").sum((0, 1)))
    return res


def selection_score(res: dict, bands: list[str]) -> float:
    """Mean AbsRel of the listed bands (equal weight: the plan's gate looks at every band)."""
    return float(np.mean([res["bands"][b]["absrel"] for b in bands]))


def combined_score(res: dict[str, dict], val_rec: str, sel: dict) -> tuple[float, dict[str, float]]:
    """HKM26.1.6 steadier selection score: the mean of the 0019 band score and the SANPO real-chest val AbsRel (sel["sanpo"] = the eval key,
    weight sel["sanpo_weight"], default 0.5). Without sel["sanpo"] (or without that set) it is the band score alone (the old rule).
    Returns (score, parts) with parts = {"band": ..., "sanpo": ...} for the log."""
    band = selection_score(res[val_rec], sel["bands"])
    key = sel.get("sanpo")
    if not key or key not in res:
        return band, {"band": band}
    san = float(res[key]["all"]["absrel"])
    w = float(sel.get("sanpo_weight", 0.5))
    return (1 - w) * band + w * san, {"band": band, "sanpo": san}


# ------------------------------------------------------------------------------------------------------------------ model / optimiser
def make_model(cfg: dict, cand: str, size: tuple[int, int], pretrained: bool = True):
    import student as S

    kw: dict[str, Any] = {"use_cond": cfg["model"]["cond"]}
    if cand == "fastvit":
        kw["pretrained"] = pretrained
    m = S.build(cand, size[0], size[1], **kw)
    if cand == "da3s" and pretrained:
        info = S.load_da3_small(m)
        assert not [k for k in info["missing"] if not k.startswith(("head.trunk", "head.film"))]
    return m


def param_groups(model: Any, cand_cfg: dict) -> list[dict]:
    enc, dec = [], []
    for n, p in model.named_parameters():
        (enc if n.startswith(("encoder.", "backbone.", "stem", "stage", "down")) else dec).append(p)
    wd = cand_cfg["weight_decay"]
    return [{"params": enc, "lr": cand_cfg["lr_encoder"], "base_lr": cand_cfg["lr_encoder"], "weight_decay": wd},
            {"params": dec, "lr": cand_cfg["lr_decoder"], "base_lr": cand_cfg["lr_decoder"], "weight_decay": wd}]


def save(path: Path, model: Any, extra: dict, opt: Any = None) -> None:
    import torch

    blob = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, **extra}
    if opt is not None:
        blob["opt"] = opt.state_dict()
    tmp = path.with_suffix(".tmp")
    torch.save(blob, tmp)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------------------------ stages
def stage_train(a: argparse.Namespace) -> None:
    import torch
    from torch.utils.data import DataLoader

    # one OpenCV thread per process (the loader workers inherit it at fork):
    cv2.setNumThreads(1)
    cfg = load_cfg(a.config)
    size = tuple(int(v) for v in a.size.split("x"))
    tc, oc = cfg["train"], cfg["optim"]
    cc = {**cfg["cands"][a.cand]}
    if a.steps:
        tc["steps"] = a.steps
    if a.eval_every:
        tc["eval_every"] = a.eval_every
    cc["lr_encoder"] *= a.lr_scale  # fine-tune runs: a fraction of the pilot's peak LR
    cc["lr_decoder"] *= a.lr_scale
    if a.select_band_only:  # HKM26.1.6 rerun: select on the 0019 band score alone (the SANPO part is still logged by the eval lines)
        cfg["select"]["sanpo"] = None
    ema_decay = tc.get("ema", 0.0) if a.ema is None else a.ema
    micro = a.micro or cc["batch_size"]
    assert cc["batch_size"] % micro == 0, "--micro must divide the batch size"
    accum = cc["batch_size"] // micro
    use_teacher = not a.no_teacher
    out = run_dir(cfg, a.cand, size, not use_teacher, a.tag)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps({**cfg, "run": {"cand": a.cand, "size": size, "no_teacher": a.no_teacher, "sanpo_labels": a.sanpo_labels, "init": a.init,
                                                                                    "lr_scale": a.lr_scale, "stop_at": a.stop_at, "select_band_only": a.select_band_only, "ema": ema_decay, "micro": micro, "accum": accum, "tag": a.tag}}, indent=1))
    dev = torch.device("cuda")
    free = torch.cuda.mem_get_info()[0] / 2**30
    log(f"[train] {out.name}: free VRAM {free:.1f} GiB, teacher labels {'on' if use_teacher else 'OFF (control run)'}")
    if free < tc["min_free_vram_gib"]:
        raise SystemExit(f"only {free:.1f} GiB VRAM free")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    model = make_model(cfg, a.cand, size, pretrained=not a.init).to(dev).train()
    if a.init:  # fine-tune: the weights only (fresh optimiser and schedule); any input size for the conv nets
        model.load_state_dict(torch.load(a.init, map_location="cpu", weights_only=False)["model"])
        log(f"[train] weights from {a.init} (fresh optimiser / schedule, LR x{a.lr_scale})")
    ema = Ema(model, ema_decay) if ema_decay > 0 else None
    opt = torch.optim.AdamW(param_groups(model, cc), betas=tuple(oc["betas"]))
    log(f"[train] {a.cand} {size}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, batch {cc['batch_size']} (micro {micro} x {accum}), "
        f"steps {tc['steps']}, EMA {ema_decay or 'off'}")
    eval_model = (lambda: ema.model) if ema else (lambda: model)  # the evaluated / saved weights
    start, best, hist_path = 0, float("inf"), out / "log.jsonl"
    if a.resume and (out / "last.pt").exists():
        blob = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(blob.get("raw", blob["model"]))
        if ema is not None:
            ema.model.load_state_dict(blob["model"])
            ema.n = blob.get("ema_n", ema.n)
        if "opt" in blob:
            opt.load_state_dict(blob["opt"])
        start, best = blob["step"], blob.get("best", best)
        log(f"[train] resumed at step {start}")
    sets = {cfg["data"]["val_rec"]: student_eval_set(cfg["data"]["val_rec"], size)}
    sets.update(sanpo_student_sets(cfg, size))
    log("[train] eval sets: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()))

    def run_eval(step: int) -> dict:
        res = {k: evaluate_student(eval_model(), es, dev, cfg) for k, es in sets.items()}
        val = res[cfg["data"]["val_rec"]]
        sc, parts = combined_score(res, cfg["data"]["val_rec"], cfg["select"])
        log(f"[eval {step}] score parts " + " ".join(f"{k} {v:.4f}" for k, v in parts.items()))
        log(f"[eval {step}] {val['set']}: " + " ".join(f"{b} {val['bands'][b]['absrel']:.3f}" for b in bm.BAND_NAMES) + f" | fail {100 * val['fail']:.1f}% score {sc:.4f}; "
            + " ".join(f"{k} {r['all']['absrel']:.3f}" for k, r in res.items() if k != cfg["data"]["val_rec"]))
        with open(hist_path, "a") as f:
            f.write(json.dumps({"step": step, "score": sc, "parts": parts, "eval": res, "time": time.time()}) + "\n")
        return {"score": sc, "res": res}

    ds = StudentDataset(cfg, size, length=tc["steps"] * cc["batch_size"], use_teacher=use_teacher, sanpo_labels=a.sanpo_labels)
    log(f"[train] corpus {ds.corpus.counts()}, mix {dict(zip(DOMAINS, np.round(ds.p, 3)))}")
    sub = torch.utils.data.Subset(ds, range(start * cc["batch_size"], len(ds)))
    dl = DataLoader(sub, batch_size=cc["batch_size"], shuffle=False, num_workers=a.workers or tc["workers"], prefetch_factor=a.prefetch or 4, pin_memory=True, drop_last=True)
    evals: list[tuple[int, float]] = []
    if start == 0:
        ev = run_eval(0)  # the starting weights count as the baseline of the stop rule (as D2)
        if not a.init:
            best = ev["score"]
            evals.append((0, best))
        # --init: the step-0 eval (the starting weights, at the new size) is logged only. The run's deliverable is the best fine-tuned EMA, so
        # the baseline neither counts for the best checkpoint nor for the stop rule (a pilot best chosen among noisy evals would never be beaten)
    else:
        for line in hist_path.read_text().splitlines():
            r = json.loads(line)
            if "score" in r and r["step"] <= start and not (a.init and r["step"] == 0):
                evals.append((r["step"], r["score"]))
    meter: dict[str, float] = {}
    step, t_step, stop_note = start, time.time(), None
    for batch in dl:
        lr_mul = cosine_lr(step, tc["steps"], oc["warmup_steps"], oc["min_lr_frac"])
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_mul
        opt.zero_grad(set_to_none=True)
        parts: dict[str, float] = {}
        for mb in (split_batch(batch, micro) if accum > 1 else [batch]):
            loss, p_mb = batch_loss(model, mb, cfg, use_teacher, dev)
            (loss / accum).backward()
            for k, v in p_mb.items():
                parts[k] = parts.get(k, 0.0) + v / accum
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), oc["grad_clip"])
        opt.step()
        if ema is not None:
            ema.update(model)
        step += 1
        parts["gn"] = float(gn)
        for k, v in parts.items():
            meter[k] = meter.get(k, 0.0) + v
        if step % tc["log_every"] == 0:
            dt = (time.time() - t_step) / tc["log_every"]
            t_step = time.time()
            m = {k: v / tc["log_every"] for k, v in meter.items()}
            meter = {}
            log(f"[train] step {step}/{tc['steps']} " + " ".join(f"{k} {v:.4f}" for k, v in m.items()) + f" lr x{lr_mul:.3f} {dt:.2f} s/step "
                f"vram {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB doms {np.bincount(batch['dom'].numpy(), minlength=len(DOMAINS)).tolist()}")
            if not all(math.isfinite(v) for v in m.values()):
                raise SystemExit("non-finite loss")
        every = a.fine_eval_every if (a.fine_eval_every and step > a.fine_eval_from) else tc["eval_every"]
        if step % every == 0 or step == tc["steps"] or step == a.stop_at:
            ev = run_eval(step)
            extra = {"step": step, "score": ev["score"], "cand": a.cand, "size": list(size), "no_teacher": a.no_teacher, "use_cond": cfg["model"]["cond"],
                     "ema": ema_decay}
            if ev["score"] < best:
                best = ev["score"]
                save(out / "best.pt", eval_model(), extra)
                log(f"[train] new best {best:.4f} at step {step}")
            last_extra = {**extra, "best": best}
            if ema is not None:  # last.pt: the EMA as "model" (what was evaluated) + the raw weights and the optimiser to resume
                last_extra.update({"raw": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "ema_n": ema.n})
            save(out / "last.pt", eval_model(), last_extra, opt)
            if a.keep_from is not None and step >= a.keep_from:  # the EMA of this eval, model state only (ev_<step>.pt)
                save(out / f"ev_{step}.pt", eval_model(), extra)
            evals.append((step, ev["score"]))
            if step >= oc["warmup_steps"] and step < tc["steps"] and not a.no_early_stop:
                stop_note = stop_reason(evals, tc["steps"], tc["stop_patience"], tc["stop_frac"])  # learned/README.md training rule
                if stop_note:
                    log(f"[train] EARLY STOP at step {step}: {stop_note}")
                    with open(hist_path, "a") as f:
                        f.write(json.dumps({"step": step, "stop": stop_note}) + "\n")
                    break
        if step >= tc["steps"] or (a.stop_at and step >= a.stop_at):  # --stop-at ends the run early; the schedule (cosine over steps) is unchanged
            break
    blob = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    blob.pop("opt", None)
    blob.pop("raw", None)
    torch.save(blob, out / "last.tmp")
    os.replace(out / "last.tmp", out / "last.pt")
    log(f"[train] done, best score {best:.4f}" + (f", early stop: {stop_note}" if stop_note else ""))


def stage_eval(a: argparse.Namespace) -> None:
    import torch

    cfg = load_cfg(a.config)
    blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    size = tuple(int(v) for v in a.size.split("x")) if a.size else tuple(blob["size"])  # --size: zero-shot at another size (conv nets)
    cfg["model"]["cond"] = blob.get("use_cond", True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(cfg, blob["cand"], size, pretrained=False)
    model.load_state_dict(blob["model"])
    model.to(dev).eval()
    res = {}
    for s in a.sets:
        if s == "sanpo":
            for k, es in sanpo_student_sets(cfg, size).items():
                res[k] = evaluate_student(model, es, dev, cfg, use_cond=not a.no_cond, height_only=a.sanpo_height)
        else:
            res[s] = evaluate_student(model, student_eval_set(s, size), dev, cfg, use_cond=not a.no_cond)
    for k, r in res.items():
        log(f"[eval] {k}: " + " ".join(f"{b} {r['bands'][b]['absrel']:.3f}" for b in bm.BAND_NAMES) + f" | all {r['all']['absrel']:.3f} fail {100 * r['fail']:.1f}%")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


def stage_plan(a: argparse.Namespace) -> None:
    cfg = load_cfg(a.config)
    size = tuple(int(v) for v in a.size.split("x"))
    c = Corpus(Path(cfg["paths"]["pseudo"]))
    ds = StudentDataset(cfg, size, 1, use_teacher=not a.no_teacher, sanpo_labels=a.sanpo_labels, corpus=c)
    bs = cfg["cands"][a.cand]["batch_size"]
    log(f"[plan] {a.cand} {size} teacher {'on' if not a.no_teacher else 'off'}, SANPO labels {ds.sanpo_labels}")
    log(f"[plan] corpus {c.counts()}; mix {dict(zip(DOMAINS, np.round(ds.p, 3)))}")
    log(f"[plan] {cfg['train']['steps']} steps x batch {bs} = {cfg['train']['steps'] * bs} samples; eval every {cfg['train']['eval_every']}")


def stage_selftest(a: argparse.Namespace) -> None:
    """One optimiser step of every loss on a synthetic batch (CPU, no data): the code path of ``batch_loss`` end to end."""
    import torch

    import student as S

    cfg = load_cfg(a.config)
    size = (112, 84) if a.cand == "da3s" else (128, 96)
    model = make_model({**cfg, "model": {**cfg["model"], "cond": True}}, a.cand, size, pretrained=False).train()
    opt = torch.optim.AdamW(model.parameters(), 1e-3)
    batch = synthetic_batch(size, 4)
    loss, parts = batch_loss(model, batch, cfg, True, torch.device("cpu"))
    loss.backward()
    opt.step()
    log("[selftest] " + " ".join(f"{k} {v:.3f}" for k, v in parts.items()))
    assert math.isfinite(parts["loss"])
    assert S.COND_DIM == batch["cond"].shape[1]


def synthetic_batch(size: tuple[int, int], n: int, seed: int = 0) -> dict[str, Any]:
    """A fronto-parallel-floor scene batch with every label kind (for the self test and the unit tests)."""
    import torch

    W, H = size
    rng = np.random.default_rng(seed)
    v = (np.arange(H)[:, None] + 0.5) / H
    depth = (1.0 + 8.0 * (1.0 - v) ** 2 + np.zeros((H, W))).astype(np.float32)  # near at the bottom
    kt = np.array([0.8 * W, 0.8 * W, W / 2, H / 2], np.float32)
    f = float(0.5 * (kt[0] + kt[1]))
    b: dict[str, Any] = {
        "img": torch.from_numpy(rng.integers(0, 255, (n, 3, H, W), dtype=np.uint8)),
        "img1": torch.from_numpy(rng.integers(0, 255, (n, 3, H, W), dtype=np.uint8)),
        "lidar": torch.from_numpy(np.where(rng.random((n, H, W)) < 0.3, depth, 0).astype(np.float32)),
        "pseudo": torch.from_numpy(np.repeat(depth[None], n, 0).copy()), "unc": torch.from_numpy(np.full((n, H, W), 0.05, np.float32)),
        "gt": torch.from_numpy(np.zeros((n, H, W), np.float32)), "rel": torch.zeros(n),
        "f": torch.full((n,), f), "kt": torch.from_numpy(np.repeat(kt[None], n, 0)), "cond": torch.from_numpy(np.zeros((n, 4), np.float32)),
        "rot": torch.eye(3)[None].repeat(n, 1, 1), "trans": torch.tensor([[0.0, 0.0, -0.3]]).repeat(n, 1), "has_pair": torch.tensor([1.0, 1.0, 0.0, 0.0][:n]),
        "dom": torch.zeros(n, dtype=torch.long),
    }
    b["lidar_w"] = (b["lidar"] > 0).float()
    b["gt"][-1] = torch.from_numpy(depth)  # one SANPO-like sample
    b["rel"][-2] = 1.0  # one Vistas-like sample
    return b


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--cand", default="zip15")
        p.add_argument("--size", default="512x288")
        p.add_argument("--config")
        p.add_argument("--no-teacher", action="store_true", help="control run: no pseudo-label term, no Vistas (LiDAR + SANPO real depth only)")
        p.add_argument("--sanpo-labels", choices=("gt", "teacher", "both"), default=None)

    t = sp.add_parser("train")
    common(t)
    t.add_argument("--steps", type=int)
    t.add_argument("--resume", action="store_true")
    t.add_argument("--init", help="start from the weights of this checkpoint (fresh optimiser and schedule; the conv nets at any input size): a fine-tune")
    t.add_argument("--lr-scale", type=float, default=1.0, help="multiplies both peak learning rates (fine-tune: 0.3)")
    t.add_argument("--ema", type=float, default=None, help="EMA decay of the weights (evaluated and saved instead of the raw ones); default student.json train.ema (0 = off)")
    t.add_argument("--micro", type=int, help="micro-batch size: the batch is accumulated from batch_size / micro passes (same effective batch, less VRAM)")
    t.add_argument("--eval-every", type=int, help="eval interval in steps (default student.json)")
    t.add_argument("--workers", type=int, help="loader workers (default student.json; fewer at high resolution: host RAM)")
    t.add_argument("--prefetch", type=int, help="batches prefetched per worker (default 4; 960 / 1280 wide batches are 0.3 / 0.6 GB in shared memory: 4 x 10 workers OOM-killed the 30 GiB host)")
    t.add_argument("--stop-at", type=int, help="end the run at this step (eval + save first) without changing the schedule (cosine over --steps)")
    t.add_argument("--select-band-only", action="store_true", help="best.pt / the stop rule use the 0019 band score alone (no SANPO part)")
    t.add_argument("--no-early-stop", action="store_true", help="never stop on the plateau rule")
    t.add_argument("--fine-eval-every", type=int, help="eval every this many steps after --fine-eval-from (default 0)")
    t.add_argument("--fine-eval-from", type=int, default=0)
    t.add_argument("--keep-from", type=int, help="from this step on keep the EMA of every eval as ev_<step>.pt in the run directory")
    t.add_argument("--tag", default="", help="suffix of the run directory (e.g. ft)")
    p = sp.add_parser("plan")
    common(p)
    s = sp.add_parser("selftest")
    common(s)
    e = sp.add_parser("eval")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--sets", nargs="+", default=["0019"])
    e.add_argument("--no-cond", action="store_true", help="evaluate with the conditioning vector at zero")
    e.add_argument("--sanpo-height", action="store_true", help="SANPO val frames: condition on the kind's mount height with pitch 0 (default: zeros, no cue)")
    e.add_argument("--size", help="WxH override of the input size (the conv nets are size agnostic)")
    e.add_argument("--out")
    e.add_argument("--config")
    a = ap.parse_args()
    {"train": stage_train, "plan": stage_plan, "selftest": stage_selftest, "eval": stage_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
