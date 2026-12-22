"""HKM26.1 D1: score depth models against the D0 labels (0019 = validation, 0021 = test, 0014 / 0018 for information).

    learned/depth/run.sh bench.py prepare [--rec NAME ...]       # sample frames, cache labels, Lab segmentation grids (GPU)
    learned/depth/run.sh bench.py run MODEL [MODEL ...]          # model families (GPU); see MODELS
    learned/depth/run.sh bench.py time [MODEL ...]               # GPU ms / frame, run alone (the run stage can share the GPU)
    DEPTH_GPU=0 learned/depth/run.sh bench.py report             # tables -> /depth/bench/report.json + report.md
    learned/depth/run.sh bench.py clean                          # remove the label cache (results stay)

Results are per-frame sums (see bench_metrics.py), one npz per recording and model family in /depth/bench/results/.
Model variants (one npz key group each): ``raw`` (metric models, as the Lab would use them), ``scale`` (per-frame oracle scale),
``ss`` (per-frame oracle scale + shift; inverse depth for ZipDepth) and the runtime plane anchor (``plane_*``: the engine's
PlaneAnchor with the camera height prior of the Lab, a plane fitted into the walking region of the Lab's segmentation model;
``grav`` = the horizon row from the frame's gravity, ``lab`` = the Lab's fixed horizon 0.45).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import bench_metrics as bm

DEPTH_DIR = Path(os.environ.get("DEPTH_DIR", "/depth"))
BENCH = DEPTH_DIR / "bench"
RECS = {
    "0014": "Chest-left-iphone-0014",
    "0018": "Chest-right-iphone-0018",
    "0019": "Chest-right-iphone-0019",
    "0021": "Chest-right-iphone-0021",
}
STRIDE = {"0014": 12, "0018": 6, "0019": 3, "0021": 3}  # every k-th frame (all frames of the recording, tier 1 always scored)
LABEL_W, LABEL_H = 640, 360
SRC_W, SRC_H = 1280, 720
GRID_W = 240  # the Lab's class grid (lab.store.constants.GRID_W); depth maps are stored 120 x 68
DEPTH_W, DEPTH_H = 120, 68
SEG_MODEL = "/hackeye-models/Yolo26m-sem-HackEye26.1-48-1280.pt"
USER_HEIGHT_M = 1.78  # config body.defaultUserHeightM (the user)
ONESHOT_CHUNK_S = 10.0  # the Lab freezes its one-shot plane anchor once per run; here it is restarted every 10 s for statistics
MODELS = {  # family -> list of (variant tag, kind, description)
    "da2": [("native", "metric", "HF processor default (518 short side), as the Lab")],
    "da3s": [("504", "rel_depth", "process_res 504 (DA3 default, the Lab)"), ("924", "rel_depth", "process_res 924 (518 short side)")],
    "da3b": [("504", "rel_depth", "process_res 504 (DA3 default, the Lab)"), ("924", "rel_depth", "process_res 924 (518 short side)")],
    "da3m": [("504", "metric", "process_res 504, f/300"), ("924", "metric", "process_res 924 (518 short side), f/300")],
    "uni": [("K", "metric", "frame K, default pixel bounds"), ("noK", "metric", "no K (the Lab: model estimates its own)")],
    "sanpo": [("full", "rel_disp", "Project Guideline / SANPO depth.tflite, whole frame squashed to 192x192"), ("crop", "rel_disp", "same, centre square crop (the model card's way), scored on the crop only")],
    "zip": [("384", "rel_disp", "short side 384 (default), NPU checkpoint"), ("518", "rel_disp", "short side 518 -> 512 (x32), NPU checkpoint")],
}


def log(*a: Any) -> None:
    print(*a, file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------------------------- prepare
def rec_dir(rec: str) -> Path:
    return DEPTH_DIR / RECS[rec]


def sample_ids(rec: str, n: int) -> np.ndarray:
    return np.arange(0, n, STRIDE[rec])


def stage_prepare(recs: list[str], grids_on: bool = True) -> None:
    sys.path.insert(0, "/work")
    import torch
    from accumulate import iter_label_blocks
    from engine.core.classes import resolve_class_ids
    from engine.core.config import load_config
    from letterbox import letterbox_with_meta
    from models import SegmentationModel
    from profiles import resolve_input_spec
    import segmentation
    from segmentation import grid_from_semantic_mask

    BENCH.mkdir(exist_ok=True)
    config = load_config()
    model = SegmentationModel(SEG_MODEL, torch.device("cuda")) if grids_on else None  # no grids: no GPU (relative CPU-only models without the plane anchor)
    names = [segmentation.CLASSES[i]["name"] for i in sorted(segmentation.CLASSES)]
    ids_cls = resolve_class_ids(config, names)
    spec = resolve_input_spec(SRC_W, SRC_H, None, None, None)
    grid_h = round(GRID_W * SRC_H / SRC_W)
    log(f"[prepare] Lab segmentation input {spec.dst_w}x{spec.dst_h}, class grid {GRID_W}x{grid_h}")
    for rec in recs:
        d = rec_dir(rec)
        out = BENCH / rec
        if (out / "done").exists():
            log(f"[prepare] {rec} done")
            continue
        out.mkdir(parents=True, exist_ok=True)
        meta = np.load(d / "meta.npz")
        n = len(meta["t"])
        ids = sample_ids(rec, n)
        pos = {int(i): j for j, i in enumerate(ids)}
        gt = np.lib.format.open_memmap(out / "gt_cm.npy", mode="w+", dtype=np.uint16, shape=(len(ids), LABEL_H, LABEL_W))
        tier = np.lib.format.open_memmap(out / "tier.npy", mode="w+", dtype=np.uint8, shape=(len(ids), LABEL_H, LABEL_W))
        valid = np.zeros(len(ids), bool)
        for blk in iter_label_blocks(d):
            for j, i in enumerate(blk["ids"]):
                p = pos.get(int(i))
                if p is None:
                    continue
                t = blk["tier"][j].copy()
                v = bool(blk["valid"][j])
                if not v:
                    t[t == 2] = 0  # tier 2 only where the frame is valid (the labels are already zeroed there; make it certain)
                dep = blk["depth_cm"][j].copy()
                dep[(t != 1) & (t != 2)] = 0
                gt[p], tier[p], valid[p] = dep, t, v
        gt.flush()
        tier.flush()
        grids = np.zeros((len(ids), grid_h, GRID_W), np.uint8)
        t0 = time.time()
        for p, i in enumerate(ids):
            if model is None:
                break
            bgr = cv2.imread(str(d / "rgb" / f"{int(i):06d}.jpg"))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            lb, lmeta = letterbox_with_meta(rgb, spec.dst_w, spec.dst_h, cv2.INTER_AREA)
            cls = model.predict_class_grid(lb, spec.dst_w, spec.dst_h)
            grid = grid_from_semantic_mask(cls, lmeta).class_ids
            y0, y1 = round(lmeta.pad_y), round(lmeta.pad_y + lmeta.src_h * lmeta.scale)
            x0, x1 = round(lmeta.pad_x), round(lmeta.pad_x + lmeta.src_w * lmeta.scale)
            grids[p] = cv2.resize(grid[y0:y1, x0:x1].astype(np.uint8), (GRID_W, grid_h), interpolation=cv2.INTER_NEAREST)
            if p % 200 == 0:
                log(f"[prepare] {rec} {p}/{len(ids)} ({(p + 1) / (time.time() - t0):.1f} fps)")
        np.savez(out / "sample.npz", ids=ids, grids=grids, valid=valid, t=meta["t"][ids], k=meta["k_rgb"][ids], up=meta["up_cam"][ids],
                 class_names=np.array(names))
        (out / "done").write_text("1")
        log(f"[prepare] {rec}: {len(ids)} frames, valid {valid.mean():.2f}")
    del model, ids_cls


# ------------------------------------------------------------------------------------------------------------------- models
class Runner:
    """One model variant: ``predict(rgb, k) -> raw map`` (float32, any size), plus its kind and the input size actually used."""

    def __init__(self, family: str, tag: str, kind: str, dev: Any, shared: dict[str, Any]):
        self.family, self.tag, self.kind = family, tag, kind
        self.input_size = ""
        self.dev = dev
        self.shared = shared

    def predict(self, rgb: np.ndarray, k: np.ndarray) -> np.ndarray:
        raise NotImplementedError


def _note_size(r: Runner, out: np.ndarray) -> None:
    if not r.input_size:
        r.input_size = f"{out.shape[1]}x{out.shape[0]}"


class FnRunner(Runner):
    def __init__(self, family: str, tag: str, kind: str, fn: Any, input_size: str = ""):
        super().__init__(family, tag, kind, None, {})
        self.fn = fn
        self.input_size = input_size

    def predict(self, rgb: np.ndarray, k: np.ndarray) -> np.ndarray:
        d = self.fn(rgb, k)
        _note_size(self, d)
        return d


def make_family(family: str, dev: Any) -> list[Runner]:
    import torch

    runners: list[Runner] = []
    if family == "da2":
        from engine.infer.depth.model import DepthModel

        dm = DepthModel(dev, "da2-metric-outdoor-small")

        def f_da2(rgb: np.ndarray, k: np.ndarray) -> np.ndarray:
            d, units = dm.predict(rgb)
            assert units == "metric"
            return d

        runners.append(FnRunner(family, "native", "metric", f_da2, "924x518"))  # DPT processor: short side 518, multiple of 14
    elif family in ("da3s", "da3b"):
        from engine.infer.depth.model import DepthModel

        dm = DepthModel(dev, "da3-small" if family == "da3s" else "da3-base")

        def mk_da3(res: int) -> Any:
            def f(rgb: np.ndarray, k: np.ndarray) -> np.ndarray:
                return dm.model.inference([np.ascontiguousarray(rgb)], process_res=res).depth[0].astype(np.float32)

            return f

        for tag, _, _ in MODELS[family]:
            runners.append(FnRunner(family, tag, "rel_depth", mk_da3(int(tag))))
    elif family == "da3m":
        from da3metric import Da3Metric

        dm3 = Da3Metric(dev)

        def mk_da3m(res: int) -> Any:
            return lambda rgb, k: dm3.predict(rgb, k, res)

        for tag, _, _ in MODELS[family]:
            runners.append(FnRunner(family, tag, "metric", mk_da3m(int(tag))))
    elif family == "uni":
        from engine.infer.depth.model import DepthModel

        dmu = DepthModel(dev, "unidepth-v2-s")
        sc = dmu.model.shape_constraints
        log(f"[uni] pixel bounds {sc['pixels_min']}-{sc['pixels_max']}, ratio bounds {sc['ratio_bounds']}")

        def f_nok(rgb: np.ndarray, k: np.ndarray) -> np.ndarray:
            return dmu.predict(rgb)[0]

        def f_k(rgb: np.ndarray, k: np.ndarray) -> np.ndarray:
            t = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).contiguous().to(dev)
            kk = torch.tensor([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1]], dtype=torch.float32, device=dev)
            with torch.inference_mode():
                pred = dmu.model.infer(t, camera=kk)
            return pred["depth"][0, 0].float().cpu().numpy()

        from unidepth.models.unidepthv2.unidepthv2 import get_paddings, get_resize_factor

        _, (ph, pw) = get_paddings((SRC_H, SRC_W), sc["ratio_bounds"])
        _, (nh, nw) = get_resize_factor((ph, pw), [sc["pixels_min"], sc["pixels_max"]])
        runners.append(FnRunner(family, "K", "metric", f_k, f"{nw}x{nh}"))
        runners.append(FnRunner(family, "noK", "metric", f_nok, f"{nw}x{nh}"))
    elif family == "zip":
        sys.path.insert(0, "/base-models/zipdepth")
        from zipdepth.inference.predictor import DepthInference

        def mk_zip(zi: Any) -> Any:
            return lambda rgb, k: zi.infer_image(np.ascontiguousarray(rgb[:, :, ::-1]))

        for tag, _, _ in MODELS[family]:
            zi = DepthInference("/base-models/zipdepth/checkpoints/zipdepth_base_npu.pth", variant="base", device="cuda",
                                input_size=int(tag), upsample_unfold=False)
            h, w = zi._compute_target_size(SRC_H, SRC_W)
            runners.append(FnRunner(family, tag, "rel_disp", mk_zip(zi), f"{w}x{h}"))
    elif family == "sanpo":
        from ai_edge_litert.interpreter import Interpreter

        it = Interpreter("/base-models/sanpo/depth.tflite", num_threads=int(os.environ.get("SANPO_THREADS", "4")))
        it.allocate_tensors()
        i_in, i_out = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]

        def mk_sanpo(crop: bool) -> Any:
            def f(rgb: np.ndarray, k: np.ndarray) -> np.ndarray:
                if crop:
                    x0 = (rgb.shape[1] - rgb.shape[0]) // 2
                    rgb = rgb[:, x0 : x0 + rgb.shape[0]]
                x = cv2.resize(np.ascontiguousarray(rgb), (192, 192), interpolation=cv2.INTER_AREA)
                it.set_tensor(i_in, x[None].astype(np.uint8))
                it.invoke()
                d = it.get_tensor(i_out)[0, :, :, 0].astype(np.float32).copy()
                if not crop:
                    return d
                side = LABEL_H  # the crop covers the central 360 x 360 of the 640 x 360 label
                full = np.full((LABEL_H, LABEL_W), np.nan, np.float32)
                x1 = (LABEL_W - side) // 2
                full[:, x1 : x1 + side] = cv2.resize(d, (side, side), interpolation=cv2.INTER_LINEAR)
                return full

            return f

        for tag, _, _ in MODELS[family]:
            r = FnRunner(family, tag, "rel_disp", mk_sanpo(tag == "crop"), "192x192")
            r.crop = tag == "crop"
            runners.append(r)
    else:
        raise SystemExit(f"unknown family {family}")
    return runners


# ------------------------------------------------------------------------------------------------------------------- anchors
class PlaneEval:
    """The runtime plane anchor on a frame sequence: PlaneAnchor of the engine, the Lab's camera height prior and lens."""

    def __init__(self, config: dict[str, Any], grid_hw: tuple[int, int]):
        from engine.core import cells
        from engine.core.lens import Lens

        self.gh, self.gw = grid_hw
        self.config = config
        self.dist_cfg = config["distance"]
        loc = config["body"]["cameraLocations"][config["body"]["defaultCameraLocation"]]
        # mobile prior of a phone WITHOUT LiDAR (config.calibration.noLidar scale 1.0, offset 0.0)
        cal = config["calibration"]["noLidar"]
        self.height_m = float(loc["heightRatioMobile"]) * USER_HEIGHT_M * float(cal["heightScale"]) + float(cal["heightOffsetM"])
        self.lens_cls = Lens
        self.cells = cells
        self.hz_lab = float(loc["horizon"])  # anchorHorizon "fixed": the mount preset's horizon (chest 0.45)
        self._rows: dict[int, float] = {}
        self.track_cfg = self.dist_cfg["planeTrack"]
        self.reset_all()

    def reset_all(self) -> None:
        from engine.depthscale.anchors import PlaneAnchor

        self.PlaneAnchor = PlaneAnchor
        self.once = {h: PlaneAnchor(self.dist_cfg, self.height_m) for h in ("grav", "lab")}
        self.track = {h: PlaneAnchor(self.dist_cfg, self.height_m) for h in ("grav", "lab")}
        for a in self.track.values():
            a.set_track(self.track_cfg)
        self.chunk = None
        self.prev_t = None

    def lens_for_frame(self, k: np.ndarray) -> Any:
        lens = self.lens_cls.from_K(k[0], k[1], k[2], k[3], SRC_W, SRC_H).scaled_to(self.gw, self.gh)
        return lens

    def anchor_rows(self, lens: Any) -> float:
        key = int(round(lens.fx))
        if key in self._rows:
            return self._rows[key]
        scale = self.cells.scale_for(lens, (self.config.get("cells") or {}).get("mode", "mobile"), True)
        conv, _ = self.cells.converted_config(self.config, scale)
        self._rows[key] = float(conv["tracking"]["motionMinRowsBelowHorizon"])
        return self._rows[key]

    def step(self, t: float, grid: np.ndarray, ids: Any, dmap: np.ndarray, k: np.ndarray, up: np.ndarray) -> dict[str, Any]:
        """One frame: fits for both horizons, anchor values. dmap is a depth-like (relative or metric) map of any size
        (the Lab stores 120 x 68) and the result scales it to metres: ``{horizon: {"frame": s, "once": s, "track": s}}``."""
        from engine.depthscale.anchors import plane_fit
        from engine.surface.region import walking_region

        dt = 0.0 if self.prev_t is None else max(0.0, t - self.prev_t)
        self.prev_t = t
        chunk = int(t // ONESHOT_CHUNK_S)
        if chunk != self.chunk:
            for a in self.once.values():
                a.reset()
            self.chunk = chunk
        region = walking_region(grid, ids, self.config)
        lens = self.lens_for_frame(k)
        rows = self.anchor_rows(lens)
        hz_grav = bm.plane_horizon_row(up, np.array([lens.fx, lens.fy, lens.cx, lens.cy]), self.gh) / self.gh
        out: dict[str, Any] = {"has_region": region is not None, "grav_pitch": bm.gravity_pitch_deg(up), "hz_grav": hz_grav}
        for name, hz in (("grav", hz_grav), ("lab", self.hz_lab)):
            fit = None
            if region is not None and math.isfinite(hz):
                fit = plane_fit(region, dmap, hz, self.gh, self.gw, lens.fx, rows, 0.0, "rectilinear", self.dist_cfg, lens)
            r: dict[str, Any] = {"fit_h": None if fit is None else fit.height_units, "pitch": None if fit is None else fit.pitch_deg}
            r["frame"] = None if fit is None or not fit.height_units > 0 else self.height_m / fit.height_units
            self.once[name].update(fit, dt)
            v = self.once[name].value
            r["once"] = v if v is not None else r["frame"]  # the Lab seeds with the frame's own fit until three valid fits exist
            self.track[name].update(fit, dt)
            r["track"] = self.track[name].value
            if r["track"] is None:
                r["track"] = r["frame"]
            out[name] = r
        return out


# ------------------------------------------------------------------------------------------------------------------- run
def to_label_size(a: np.ndarray) -> np.ndarray:
    h, w = a.shape
    if (h, w) == (LABEL_H, LABEL_W):
        return a
    interp = cv2.INTER_AREA if w >= LABEL_W and h >= LABEL_H else cv2.INTER_LINEAR
    return cv2.resize(a, (LABEL_W, LABEL_H), interpolation=interp)


def to_depth_store(raw: np.ndarray, kind: str) -> np.ndarray:
    """The Lab's stored depth map (120 x 68, INTER_AREA): metric clipped to [0.1, 200] m, relative floored; a disparity -> 1 / disparity."""
    small = cv2.resize(raw, (DEPTH_W, DEPTH_H), interpolation=cv2.INTER_AREA)
    if kind == "rel_disp":
        small = bm.disparity_to_depth(small)
    small = small.astype(np.float32)
    small[~np.isfinite(small) | (small <= 0)] = np.nan
    if kind == "metric":
        return np.clip(small, bm.PRED_MIN_M, bm.PRED_MAX_M)
    return np.maximum(small, 1e-3)


def depth_like(p640: np.ndarray, kind: str) -> np.ndarray:
    """A depth-like map (metres for a metric model, relative depth for a relative one) from the 640 x 360 raw prediction."""
    if kind == "rel_disp":
        return np.nan_to_num(bm.disparity_to_depth(p640), nan=bm.PRED_MIN_M)
    return p640


def disparity_scale_only(pred: np.ndarray, gt: np.ndarray, tier: np.ndarray) -> float:
    m = bm._valid(pred, gt, tier)
    if m.sum() < 10:
        return float("nan")
    p, d = pred[m].astype(np.float64), 1.0 / gt[m].astype(np.float64)
    den = float((p * p).sum())
    return float((p * d).sum() / den) if den > 0 else float("nan")


def variants_of(kind: str, planes: dict[str, Any] | None) -> list[str]:
    v = ["raw"] if kind == "metric" else []
    v += ["scale", "ss"]
    for h in ("grav", "lab"):
        v += [f"plane_frame_{h}", f"plane_once_{h}"] + ([f"plane_track_{h}"] if kind == "metric" else [])
    return v


def stage_run(families: list[str], recs: list[str]) -> None:
    sys.path.insert(0, "/work")
    import torch
    from engine.core.classes import resolve_class_ids
    from engine.core.config import load_config

    out_dir = BENCH / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    config = load_config()
    cpu = os.environ.get("BENCH_CPU") == "1"  # CPU-only models (SANPO tflite): no CUDA context at all, no plane anchor (needs the class grids)
    dev = torch.device("cpu" if cpu else "cuda")
    sync = (lambda: None) if cpu else torch.cuda.synchronize
    for fam in families:
        if not cpu:
            free = torch.cuda.mem_get_info()[0] / 2**30
            log(f"[run] {fam}: free VRAM {free:.1f} GiB")
            if free < 3.0:
                raise SystemExit(f"only {free:.1f} GiB VRAM free, not starting {fam}")
        runners = make_family(fam, dev)
        for r in runners:
            res: dict[str, Any] = {}
            for rec in recs:
                sm = np.load(BENCH / rec / "sample.npz")
                gt_all = np.load(BENCH / rec / "gt_cm.npy", mmap_mode="r")
                tier_all = np.load(BENCH / rec / "tier.npy", mmap_mode="r")
                names = [str(x) for x in sm["class_names"]]
                ids_cls = resolve_class_ids(config, names)
                nf = len(sm["ids"])
                vnames = variants_of(r.kind, None)
                if cpu:
                    vnames = [v for v in vnames if not v.startswith("plane_")]
                stats = {v: np.zeros((nf, 5, 2, bm.N_STAT)) for v in vnames}
                hist = {v: np.zeros((5, 2, bm.HIST_N), np.int64) for v in vnames}
                have = {v: np.zeros(nf, bool) for v in vnames}
                ms = np.zeros(nf)
                diag = {k: np.full(nf, np.nan) for k in ("s_oracle", "s_oracle_dl", "gravity_pitch", "gravity_hz")}
                for hz in ("grav", "lab"):
                    for k2 in ("fit_h", "pitch", "s_frame", "s_once", "s_track"):
                        diag[f"{hz}_{k2}"] = np.full(nf, np.nan)
                pe = None if cpu else PlaneEval(config, (round(GRID_W * SRC_H / SRC_W), GRID_W))
                t0 = time.time()
                for p in range(nf):
                    i = int(sm["ids"][p])
                    bgr = cv2.imread(str(rec_dir(rec) / "rgb" / f"{i:06d}.jpg"))
                    rgb = np.ascontiguousarray(bgr[:, :, ::-1])
                    k = sm["k"][p]
                    gt = np.asarray(gt_all[p], np.float32) / 100.0
                    tier = np.asarray(tier_all[p])
                    if getattr(r, "crop", False):  # a centre-crop model sees only the central 360 x 360 of the label
                        tier = tier.copy()
                        tier[:, : (LABEL_W - LABEL_H) // 2] = 0
                        tier[:, (LABEL_W + LABEL_H) // 2 :] = 0
                    if p < 3 and rec == recs[0]:
                        r.predict(rgb, k)
                    sync()
                    tt = time.perf_counter()
                    raw = r.predict(rgb, k)
                    sync()
                    ms[p] = (time.perf_counter() - tt) * 1000
                    p640 = to_label_size(raw.astype(np.float32))

                    def add(v: str, pred: np.ndarray) -> None:
                        s, h = bm.frame_stats(pred, gt, tier)
                        stats[v][p] = s
                        hist[v] += h
                        have[v][p] = True

                    if r.kind == "metric":
                        add("raw", np.clip(p640, bm.PRED_MIN_M, bm.PRED_MAX_M))
                    if r.kind == "rel_disp":
                        s0 = disparity_scale_only(p640, gt, tier)
                        if math.isfinite(s0):
                            add("scale", bm.apply_disparity(p640, s0, 0.0))
                        s1, b1 = bm.oracle_disparity(p640, gt, tier)
                        if math.isfinite(s1):
                            add("ss", bm.apply_disparity(p640, s1, b1))
                        diag["s_oracle"][p] = s0
                    else:
                        s0 = bm.oracle_scale(p640, gt, tier)
                        if math.isfinite(s0):
                            add("scale", bm.apply_scale_shift(p640, s0))
                        s1, b1 = bm.oracle_scale_shift(p640, gt, tier)
                        if math.isfinite(s1):
                            add("ss", bm.apply_scale_shift(p640, s1, b1))
                        diag["s_oracle"][p] = s0
                    dl = depth_like(p640, r.kind)
                    diag["s_oracle_dl"][p] = s0 if r.kind != "rel_disp" else bm.oracle_scale(dl, gt, tier)  # oracle scale in the domain the plane scale acts on
                    if pe is None:
                        if p % 200 == 0:
                            log(f"[run] {fam}-{r.tag} {rec} {p}/{nf} ({(p + 1) / (time.time() - t0):.1f} fps, {np.median(ms[: p + 1]):.0f} ms)")
                        continue
                    pl = pe.step(float(sm["t"][p]), sm["grids"][p], ids_cls, to_depth_store(raw.astype(np.float32), r.kind), k, sm["up"][p])
                    diag["gravity_pitch"][p], diag["gravity_hz"][p] = pl["grav_pitch"], pl["hz_grav"]
                    for hz in ("grav", "lab"):
                        d = pl[hz]
                        diag[f"{hz}_fit_h"][p] = np.nan if d["fit_h"] is None else d["fit_h"]
                        diag[f"{hz}_pitch"][p] = np.nan if d["pitch"] is None else d["pitch"]
                        for mode in ("frame", "once", "track"):
                            sc = d[mode]
                            diag[f"{hz}_s_{mode}"][p] = np.nan if sc is None else sc
                            v = f"plane_{mode}_{hz}"
                            if v in stats and sc is not None and math.isfinite(sc) and sc > 0:
                                add(v, np.clip(dl * sc, bm.PRED_MIN_M, bm.PRED_MAX_M))
                    if p % 200 == 0:
                        log(f"[run] {fam}-{r.tag} {rec} {p}/{nf} ({(p + 1) / (time.time() - t0):.1f} fps, {np.median(ms[: p + 1]):.0f} ms)")
                res[rec] = dict(ids=sm["ids"], ms=ms, **{f"stats__{v}": stats[v] for v in vnames}, **{f"hist__{v}": hist[v] for v in vnames},
                                **{f"have__{v}": have[v] for v in vnames}, **{f"diag__{k2}": v2 for k2, v2 in diag.items()})
            for rec, d in res.items():
                np.savez_compressed(out_dir / f"{rec}__{fam}-{r.tag}.npz", kind=r.kind, input_size=r.input_size, **d)
            log(f"[run] saved {fam}-{r.tag} (input {r.input_size})")
        del runners
        import gc

        gc.collect()
        if not cpu:
            torch.cuda.empty_cache()


def stage_time(families: list[str], n: int = 80) -> None:
    """GPU ms per frame of each model variant, nothing else running from this tool (the model call only: pre/post inside the
    wrapper included, JPEG decode and the metrics not). Appends to results/time.json."""
    sys.path.insert(0, "/work")
    import torch

    f = BENCH / "results" / "time.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    dev = torch.device("cuda")
    sm = np.load(BENCH / "0019" / "sample.npz")
    frames = []
    for p in np.linspace(0, len(sm["ids"]) - 1, n).astype(int):
        bgr = cv2.imread(str(rec_dir("0019") / "rgb" / f"{int(sm['ids'][p]):06d}.jpg"))
        frames.append((np.ascontiguousarray(bgr[:, :, ::-1]), sm["k"][p]))
    for fam in families:
        torch.cuda.reset_peak_memory_stats()
        for r in make_family(fam, dev):
            for rgb, k in frames[:5]:
                r.predict(rgb, k)
            ms = []
            for rgb, k in frames:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                r.predict(rgb, k)
                torch.cuda.synchronize()
                ms.append((time.perf_counter() - t0) * 1000)
            out[f"{fam}-{r.tag}"] = {"ms_median": float(np.median(ms)), "ms_p90": float(np.percentile(ms, 90)), "input": r.input_size,
                                     "peak_vram_gib": torch.cuda.max_memory_allocated() / 2**30, "frames": len(ms)}
            log(f"[time] {fam}-{r.tag}: {np.median(ms):.1f} ms median, {np.percentile(ms, 90):.1f} p90")
        f.write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------------------------------- report
VARIANT_LABEL = {
    "raw": "raw metric",
    "scale": "oracle scale",
    "ss": "oracle scale+shift",
    "plane_frame_grav": "plane per-frame (gravity horizon)",
    "plane_once_grav": "plane one-shot/10 s (gravity horizon)",
    "plane_track_grav": "plane track (gravity horizon)",
    "plane_frame_lab": "plane per-frame (Lab horizon)",
    "plane_once_lab": "plane one-shot/10 s (Lab horizon)",
    "plane_track_lab": "plane track (Lab horizon)",
}
MODEL_LABEL = {
    "da2": "DA2-Metric-Outdoor-S", "da3s": "DA3-SMALL", "da3b": "DA3-BASE", "da3m": "DA3METRIC-LARGE", "uni": "UniDepth-v2-S", "zip": "ZipDepth (NPU)", "sanpo": "SANPO Guideline depth (MobileNetV2 U-Net, 192)",
}
REC_ROLE = {"0019": "validation", "0021": "test", "0014": "train (information)", "0018": "train (information)"}


def load_results() -> dict[str, dict[str, dict[str, Any]]]:
    """{model-variant name: {rec: {key: array}}}"""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for f in sorted((BENCH / "results").glob("*.npz")):
        rec, name = f.stem.split("__")
        z = np.load(f, allow_pickle=False)
        out.setdefault(name, {})[rec] = {k: z[k] for k in z.files}
    return out


def fmt(x: float, p: int = 3) -> str:
    return "-" if x is None or not math.isfinite(x) else f"{x:.{p}f}"


def stage_report() -> None:
    res = load_results()
    models = sorted(res, key=lambda n: (list(MODEL_LABEL).index(n.split("-")[0]), n))
    report: dict[str, Any] = {"models": {}}
    for name in models:
        fam, tag = name.split("-", 1)
        entry: dict[str, Any] = {"label": f"{MODEL_LABEL[fam]} @ {tag}", "recs": {}}
        for rec, d in res[name].items():
            kind = str(d["kind"])
            ms = d["ms"]
            e: dict[str, Any] = {"kind": kind, "input_size": str(d["input_size"]), "frames": int(len(ms)), "ms_median": float(np.median(ms)), "ms_p90": float(np.percentile(ms, 90)), "variants": {}}
            for key in [k for k in d if k.startswith("stats__")]:
                v = key[len("stats__"):]
                have = d[f"have__{v}"]
                st, hi = d[key][have], d[f"hist__{v}"]
                ve: dict[str, Any] = {"frames": int(have.sum()), "coverage": float(have.mean())}
                for tiers in ("all", "1", "2"):
                    rows = bm.pooled_table(st, hi[None], tiers)
                    cis = [bm.bootstrap_absrel(bm.pool(st, tiers)[:, b]) for b in range(5)]
                    for b, row in enumerate(rows):
                        row["ci_lo"], row["ci_hi"] = cis[b][1], cis[b][2]
                    ve[tiers] = rows
                    ve[f"{tiers}_total"] = bm.summarize(bm.pool(st, tiers).sum((0, 1)))
                fail, nfr = bm.scale_failure_rate(st)
                ve["scale_failure"], ve["scale_failure_frames"] = fail, nfr
                e["variants"][v] = ve
            e["diag"] = {k[len("diag__"):]: d[k] for k in d if k.startswith("diag__")}
            # the fitted plane's pitch against the pitch of the frame's gravity vector (degrees, + = looking down); the saved diag key of the
            # first run was overwritten (key clash), so the gravity pitch is recomputed from the cached sample when it is still there
            e["pitch_err"] = {}
            sf, gf = BENCH / rec / "sample.npz", BENCH / f"gravity_pitch_{rec}.npy"
            if sf.exists():  # kept next to the results, the label caches are removed by `clean`
                np.save(gf, np.array([bm.gravity_pitch_deg(u) for u in np.load(sf)["up"]]))
            if gf.exists():
                gp = np.load(gf)
                for hz in ("grav", "lab"):
                    pf = d[f"diag__{hz}_pitch"]
                    ok = np.isfinite(pf)
                    if ok.sum() > 1:
                        e["pitch_err"][hz] = {"median": float(np.median(pf[ok] - gp[ok])), "sd": float(np.std(pf[ok] - gp[ok])), "n": int(ok.sum()),
                                              "gravity_pitch_median": float(np.median(gp))}
            # the plane variants only exist on frames with a valid plane fit: the oracle scale on the SAME frames, for a fair comparison
            e["same_frames"] = {}
            for pv in [k[len("have__"):] for k in d if k.startswith("have__plane_")]:
                m = d[f"have__{pv}"] & d["have__scale"]
                e["same_frames"][pv] = {
                    "frames": int(m.sum()),
                    "scale": float(bm.summarize(bm.pool(d["stats__scale"][m], "all").sum((0, 1)))["absrel"]),
                    "ss": float(bm.summarize(bm.pool(d["stats__ss"][m], "all").sum((0, 1)))["absrel"]) if "stats__ss" in d else float("nan"),
                    "plane": float(bm.summarize(bm.pool(d[f"stats__{pv}"][m], "all").sum((0, 1)))["absrel"]),
                }
            entry["recs"][rec] = e
        report["models"][name] = entry
    # drop arrays from the json
    slim = json.loads(json.dumps(report, default=lambda o: None if isinstance(o, np.ndarray) else o))
    for m in slim["models"].values():
        for e in m["recs"].values():
            e.pop("diag", None)
    slim = json.loads(json.dumps(slim, default=str).replace("NaN", "null")) if False else slim
    (BENCH / "report.json").write_text(json.dumps(slim, indent=1))
    (BENCH / "report.md").write_text(render_md(report, res))
    (BENCH / "summary.md").write_text(render_summary(report))
    (BENCH / "doc_tables.md").write_text(render_doc_tables(report))
    log(f"[report] {len(models)} model variants -> {BENCH / 'report.md'}")


def _cell(row: dict[str, float], what: str) -> str:
    if what == "absrel_ci":
        return f"{fmt(row['absrel'], 3)} [{fmt(row['ci_lo'], 3)}, {fmt(row['ci_hi'], 3)}]" if row["n"] > 0 else "-"
    if what == "absrel":
        return fmt(row["absrel"], 3) if row["n"] > 0 else "-"
    if what == "d1":
        return fmt(row["d1"], 3) if row["n"] > 0 else "-"
    if what == "bias":
        return f"{row['bias']:+.3f}" if row["n"] > 0 and math.isfinite(row["bias"]) else "-"
    if what == "mae":
        return fmt(row["mae"], 2) if row["n"] > 0 else "-"
    raise ValueError(what)


def _table(report: dict[str, Any], rec: str, what: str, tiers: str, variants: list[str], models: list[str] | None = None) -> str:
    head = "| model @ input | variant | " + " | ".join(f"{b} m" for b in bm.BAND_NAMES) + " | all |\n|---|---|" + "---|" * 6 + "\n"
    lines = []
    for name, m in report["models"].items():
        if models is not None and name not in models:
            continue
        e = m["recs"].get(rec)
        if e is None:
            continue
        for v in variants:
            ve = e["variants"].get(v)
            if ve is None or (v.startswith("plane_track") and not name.startswith("da2")):  # the track gains are tuned on DA2 only
                continue
            rows = ve[tiers]
            tot = dict(ve[f"{tiers}_total"])
            tot.update(bias=float("nan"), ci_lo=float("nan"), ci_hi=float("nan"))
            cells = [_cell(r, what) for r in rows] + [_cell(tot, what if what != "absrel_ci" else "absrel")]
            lines.append(f"| {m['label']} ({e['input_size']}) | {VARIANT_LABEL[v]} | " + " | ".join(cells) + " |")
    return head + "\n".join(lines) + "\n"


ALL_VARIANTS = list(VARIANT_LABEL)


def render_md(report: dict[str, Any], res: Any) -> str:
    o: list[str] = []
    recs = ["0019", "0021", "0014", "0018"]
    for rec in recs:
        any_e = next((m["recs"][rec] for m in report["models"].values() if rec in m["recs"]), None)
        if any_e is None:
            continue
        o.append(f"## {rec} ({REC_ROLE[rec]})\n")
        o.append("Labelled pixels per band and tier (of the sampled frames): " + _counts(report, rec) + "\n")
        for tiers, tn in (("all", "tier 1 + tier 2"), ("1", "tier 1 only (direct LiDAR)"), ("2", "tier 2 only (accumulated)")):
            o.append(f"### {rec} AbsRel with 95 % frame-bootstrap CI, {tn}\n")
            o.append(_table(report, rec, "absrel_ci", tiers, ALL_VARIANTS))
        for what, wn in (("d1", "delta1 (< 1.25)"), ("bias", "signed bias (median ln pred/gt; + = too far)"), ("mae", "MAE (m)")):
            o.append(f"### {rec} {wn}, tier 1 + tier 2\n")
            o.append(_table(report, rec, what, "all", ALL_VARIANTS))
    return "\n".join(o)


def _pct(x: float) -> str:
    return "-" if x is None or not math.isfinite(x) else f"{100 * x:.0f} %"


def _lnstats(x: np.ndarray) -> tuple[float, float, int]:
    x = x[np.isfinite(x)]
    return (float(np.median(x)), float(np.std(x)), int(len(x))) if len(x) > 1 else (float("nan"), float("nan"), len(x))


def render_summary(report: dict[str, Any]) -> str:
    o: list[str] = []
    vs = ["raw", "scale", "ss", "plane_frame_grav", "plane_once_grav", "plane_frame_lab", "plane_once_lab", "plane_track_lab"]
    for rec in ["0019", "0021", "0014", "0018"]:
        names = [n for n, m in report["models"].items() if rec in m["recs"]]
        if not names:
            continue
        o.append(f"### {rec} ({REC_ROLE[rec]}): AbsRel over all bands, tier 1 + tier 2 / scale-failure rate (frame delta1 < 0.5)\n")
        o.append("| model @ input | " + " | ".join(VARIANT_LABEL[v] for v in vs) + " |\n|---|" + "---|" * len(vs))
        for n in names:
            e = report["models"][n]["recs"][rec]
            cells = []
            for v in vs:
                ve = e["variants"].get(v)
                if v.startswith("plane_track") and not n.startswith("da2"):
                    ve = None  # the track gains are tuned on DA2 only
                cells.append("-" if ve is None else f"{fmt(ve['all_total']['absrel'], 3)} / {_pct(ve['scale_failure'])}")
            o.append(f"| {report['models'][n]['label']} ({e['input_size']}) | " + " | ".join(cells) + " |")
        o.append("")
        o.append(f"### {rec}: plane anchor against the oracle scale on the SAME frames (frames with a valid plane fit only), AbsRel over all bands, tier 1 + tier 2\n")
        o.append("| model @ input | variant | frames | plane | oracle scale | oracle scale+shift |\n|---|---|---|---|---|---|")
        for n in names:
            e = report["models"][n]["recs"][rec]
            for pv, d in e["same_frames"].items():
                if pv.startswith("plane_track") and not n.startswith("da2"):
                    continue
                o.append(f"| {report['models'][n]['label']} | {VARIANT_LABEL[pv]} | {d['frames']} / {e['frames']} | {fmt(d['plane'], 3)} | {fmt(d['scale'], 3)} | {fmt(d['ss'], 3)} |")
        o.append("")
        o.append(f"### {rec}: scale of the frames. Median and sd of ln(oracle scale) per frame (sd = how much one constant scale would miss); plane anchor: median and sd of ln(plane scale / oracle scale), frames with an anchor\n")
        o.append("| model @ input | oracle median | oracle sd | " + " | ".join(f"{VARIANT_LABEL[v]} median / sd (cover)" for v in vs[3:]) + " |\n|---|---|---|" + "---|" * len(vs[3:]))
        for n in names:
            e = report["models"][n]["recs"][rec]
            d = e["diag"]
            so = d.get("s_oracle_dl", d["s_oracle"])
            so = np.where(np.isfinite(so), so, np.nan)
            med, sd, _ = _lnstats(np.log(so))
            cells = []
            for v in vs[3:]:
                _, mode, hz = v.split("_")
                sc = d[f"{hz}_s_{mode}"]
                ratio = np.log(sc / so)
                m2, s2, k2 = _lnstats(ratio)
                cells.append(f"{m2:+.2f} / {s2:.2f} ({_pct(k2 / len(sc))})")
            o.append(f"| {report['models'][n]['label']} | {med:+.2f} | {sd:.2f} | " + " | ".join(cells) + " |")
        o.append("")
    o.append("### Fitted plane pitch minus the gravity pitch (degrees; median / sd over frames with a valid fit), and the camera pitch below the horizon\n")
    o.append("| model @ input | " + " | ".join(f"{r}: gravity horizon / Lab horizon" for r in ("0019", "0021", "0014", "0018")) + " |\n|---|---|---|---|---|")
    for n, m in report["models"].items():
        cells = []
        for rec in ("0019", "0021", "0014", "0018"):
            pe_ = m["recs"].get(rec, {}).get("pitch_err", {})
            cells.append(" / ".join(f"{pe_[h]['median']:+.1f} / {pe_[h]['sd']:.1f}" if h in pe_ else "-" for h in ("grav", "lab")) + (f" (pitch {pe_['grav']['gravity_pitch_median']:.0f})" if "grav" in pe_ else ""))
        o.append(f"| {m['label']} | " + " | ".join(cells) + " |")
    o.append("")
    tf = BENCH / "results" / "time.json"
    if tf.exists():
        t = json.loads(tf.read_text())
        o.append("### GPU time per frame (this card, the model call alone incl. its own pre/post-processing, 80 frames)\n")
        o.append("| model variant | input | median ms | p90 ms | peak VRAM GiB |\n|---|---|---|---|---|")
        for k, v in t.items():
            fam, tag = k.split("-", 1)
            o.append(f"| {MODEL_LABEL[fam]} @ {tag} | {v['input']} | {v['ms_median']:.1f} | {v['ms_p90']:.1f} | {v['peak_vram_gib']:.2f} |")
        o.append("")
    return "\n".join(o)


SELECTED = [  # (model-variant, variant) rows of the headline tables of the D1 document
    ("da2-native", "raw"), ("da2-native", "plane_track_lab"), ("da2-native", "scale"),
    ("da3s-504", "ss"), ("da3s-504", "plane_frame_grav"),
    ("da3b-504", "scale"), ("da3b-504", "ss"), ("da3b-504", "plane_frame_grav"), ("da3b-504", "plane_once_grav"), ("da3b-924", "ss"),
    ("da3m-504", "raw"), ("da3m-504", "scale"), ("da3m-504", "ss"), ("da3m-504", "plane_frame_grav"), ("da3m-924", "raw"),
    ("uni-K", "raw"), ("uni-noK", "raw"), ("uni-K", "scale"), ("uni-K", "ss"),
    ("zip-384", "scale"), ("zip-384", "ss"), ("zip-518", "ss"),
]


def _table_sel(report: dict[str, Any], rec: str, what: str, tiers: str) -> str:
    head = "| model @ input | variant | " + " | ".join(f"{b} m" for b in bm.BAND_NAMES) + " | all |\n|---|---|" + "---|" * 6 + "\n"
    lines = []
    for name, v in SELECTED:
        m = report["models"].get(name)
        e = None if m is None else m["recs"].get(rec)
        ve = None if e is None else e["variants"].get(v)
        if ve is None:
            continue
        tot = dict(ve[f"{tiers}_total"])
        tot.update(bias=float("nan"), ci_lo=float("nan"), ci_hi=float("nan"))
        cells = [_cell(r, what) for r in ve[tiers]] + [_cell(tot, what if what != "absrel_ci" else "absrel")]
        cov = "" if ve["coverage"] > 0.995 else f" ({100 * ve['coverage']:.0f} % of frames)"
        lines.append(f"| {m['label']} ({e['input_size']}) | {VARIANT_LABEL[v]}{cov} | " + " | ".join(cells) + " |")
    return head + "\n".join(lines) + "\n"


def render_doc_tables(report: dict[str, Any]) -> str:
    o = []
    for rec in ("0019", "0021"):
        o.append(f"#### {rec} ({REC_ROLE[rec]}), pixels per band\n\n" + _counts(report, rec) + "\n")
        for tiers, tn in (("all", "tier 1 + tier 2"), ("1", "tier 1 only"), ("2", "tier 2 only")):
            o.append(f"#### {rec} AbsRel [95 % CI], {tn}\n\n" + _table_sel(report, rec, "absrel_ci", tiers))
        for what, wn in (("d1", "delta1"), ("bias", "signed bias (median ln pred/gt, + = too far)"), ("mae", "MAE in m")):
            o.append(f"#### {rec} {wn}, tier 1 + tier 2\n\n" + _table_sel(report, rec, what, "all"))
    for rec in ("0014", "0018"):
        o.append(f"#### {rec} ({REC_ROLE[rec]}) AbsRel [95 % CI], tier 1 + tier 2\n\n" + _table_sel(report, rec, "absrel_ci", "all"))
    return "\n".join(o)


def _counts(report: dict[str, Any], rec: str) -> str:
    for m in report["models"].values():
        e = m["recs"].get(rec)
        if e:
            v = next(iter(e["variants"].values()))
            t1 = [int(r["n"]) for r in v["1"]]
            t2 = [int(r["n"]) for r in v["2"]]
            return "tier 1 " + ", ".join(f"{b} m: {n:,}" for b, n in zip(bm.BAND_NAMES, t1)) + "; tier 2 " + ", ".join(f"{b} m: {n:,}" for b, n in zip(bm.BAND_NAMES, t2))
    return ""


def stage_clean() -> None:
    import shutil

    for rec in RECS:
        shutil.rmtree(BENCH / rec, ignore_errors=True)
    log("[clean] label caches removed")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["prepare", "run", "time", "report", "clean"])
    ap.add_argument("models", nargs="*", help="run: model families " + ", ".join(MODELS))
    ap.add_argument("--rec", nargs="*", default=list(RECS))
    ap.add_argument("--no-grids", action="store_true", help="prepare: skip the segmentation class grids (no GPU)")
    a = ap.parse_args()
    if a.stage == "prepare":
        stage_prepare(a.rec, not a.no_grids)
    elif a.stage == "run":
        stage_run(a.models or list(MODELS), a.rec)
    elif a.stage == "time":
        stage_time(a.models or list(MODELS))
    elif a.stage == "report":
        stage_report()
    else:
        stage_clean()


if __name__ == "__main__":
    main()
