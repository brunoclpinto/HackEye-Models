"""Evaluate the perception student against the teacher and DA2-small (v26.4.2 gates 1, 2 and the gate-3 proxy).

    learned/student/run.sh evaluate.py --data /student/ds1 --weights /student/runs/s1/weights.pt --out /student/runs/s1/eval.json

(a) seg mIoU (48 classes, curated HackEye26.1-124 val masks of the test recordings): student vs the teacher (M-1280), same
    1280x736 letterboxed input, logits bilinearly upsampled to the input before the argmax.
(b) depth abs-rel per range band 0-5 / 5-10 / 10-15 / 15-20 m against the reference on the held-out recordings, for the student
    and DA2-small (``da2-metric-outdoor-small`` on the same letterboxed frame; its depth is read as optical-axis depth and
    converted to ray range with the lens secant of the pixel). Mean, median and p90 per band (the Lab's reference scores report
    the median and p90 of its own DA2 times the collision pass's per-frame ground-plane ``depthScale``; raw DA2 here has no
    such scale, so the production comparison is against those Lab numbers, see DECISIONS v26.4.2). ``da2Aligned`` is DA2 with the per-frame median ratio to the
    reference applied (an oracle scale: DA2's own scale is uncalibrated). Evaluated on the 1/4 grid (the student's output grid).
(c) params, GFLOPs (torch FlopCounterMode, bf16-free count) and ms on this GPU (AMP, batch 1, 1280x736) of the student, the
    teacher (seg only) and teacher + DA2-small.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))
sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd"))))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as functional  # noqa: E402

from engine.reference import BANDS_M  # noqa: E402
from engine.student import data, labels, model  # noqa: E402


DEPTH_STRIDE = 4
HIST_EDGES = np.arange(0.0, 5.0 + 1e-9, 0.002)



def parse_size(spec: str) -> tuple[int, int] | None:
    """``"1024x576"`` -> ``(1024, 576)``; ``""`` = the dataset's own size. Same as ``learned/student/train.py``'s (kept local: a
    bare ``import train`` can resolve to ``learned/decision/train.py`` when both tool dirs are on the path)."""
    if not spec:
        return None
    w, h = (int(v) for v in spec.lower().split("x"))
    return w, h

def fit(img: torch.Tensor, size: tuple[int, int] | None) -> torch.Tensor:
    """The student's input from a native batch: area-resampled to the landscape ``size`` (transposed for portrait)."""
    if size is None:
        return img
    w, h = size if img.shape[-1] >= img.shape[-2] else (size[1], size[0])
    return functional.interpolate(img, size=(h, w), mode="area")


def evenly(items: list[Any], n: int | None) -> list[Any]:
    if n is None or len(items) <= n:
        return items
    return [items[int(j * len(items) / n)] for j in range(n)]


def confusion(pred: np.ndarray, gt: np.ndarray, nc: int, conf: np.ndarray) -> None:
    ok = gt != labels.IGNORE
    conf += np.bincount(gt[ok].astype(np.int64) * nc + pred[ok].astype(np.int64), minlength=nc * nc).reshape(nc, nc)


def miou(conf: np.ndarray) -> tuple[float, np.ndarray]:
    tp = np.diag(conf).astype(np.float64)
    union = conf.sum(0) + conf.sum(1) - tp
    present = conf.sum(1) > 0
    iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
    return float(np.nanmean(iou[present])), iou


@torch.no_grad()
def seg_eval(
    student: Any, teacher: Any, ds: data.StudentDataset, dev: torch.device, nc: int, n: int | None, size: tuple[int, int] | None = None
) -> dict[str, Any]:
    items = [i for i, it in enumerate(ds.items) if it["kind"] == "gt"]
    items = evenly(items, n)
    cs, ct = np.zeros((nc, nc), np.int64), np.zeros((nc, nc), np.int64)
    agree = 0
    total = 0
    for i in items:
        s = ds[(i, "landscape")]
        img = s["image"][None].to(dev).float() / 255.0
        # the full-resolution curated mask (the dataset hands out the 1/4 grid)
        gt = cv2.imread(str(ds.root / ds.items[i]["gt"]), cv2.IMREAD_GRAYSCALE)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            seg_s, _ = student(fit(img, size))
            seg_t = teacher(img)
        ps = functional.interpolate(seg_s.float(), size=img.shape[-2:], mode="bilinear").argmax(1)[0].cpu().numpy()
        pt = functional.interpolate(seg_t.float(), size=img.shape[-2:], mode="bilinear").argmax(1)[0].cpu().numpy()
        confusion(ps, gt, nc, cs)
        confusion(pt, gt, nc, ct)
        m = gt != labels.IGNORE
        agree += int((ps[m] == pt[m]).sum())
        total += int(m.sum())
    ms, ious = miou(cs)
    mt, iout = miou(ct)
    names = ds.meta["names"]
    return {
        "frames": len(items),
        "studentMIoU": round(ms, 4),
        "teacherMIoU": round(mt, 4),
        "delta": round(ms - mt, 4),
        "pixelAgreementWithTeacher": round(agree / max(total, 1), 4),
        "perClass": {names[str(c)]: [None if np.isnan(ious[c]) else round(float(ious[c]), 3),
                                      None if np.isnan(iout[c]) else round(float(iout[c]), 3)] for c in range(nc) if cs[c].sum()},
    }


@torch.no_grad()
def depth_eval(
    student: Any, ds: data.StudentDataset, dev: torch.device, n: int | None, da2: bool, view: str = "landscape",
    size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    items = evenly([i for i, it in enumerate(ds.items) if it["kind"] == "ref"], n)
    bands = list(zip(BANDS_M[:-1], BANDS_M[1:], strict=True)) if BANDS_M else []
    acc = {k: {b: [0.0, 0] for b in bands} for k in ("student", "da2", "da2Aligned")}
    # abs-rel histograms per band for the median / p90 (the statistic the Lab's own reference scores report)
    hist = {k: {b: np.zeros(len(HIST_EDGES) - 1, dtype=np.int64) for b in bands} for k in acc}
    dm = None
    if da2:
        from engine.infer.depth.model import DepthModel

        dm = DepthModel(dev, "da2-metric-outdoor-small")
    land = ds.views[view]
    for i in items:
        s = ds[(i, view)]
        img = s["image"][None].to(dev).float() / 255.0
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            _, d = student(fit(img, size))
        gt = s["range"][0].numpy()
        if d.shape[-2:] != gt.shape:  # a lower-resolution student: scored on the native 1/4 grid
            d = functional.interpolate(d.float(), size=gt.shape, mode="bilinear", align_corners=False)
        pred = {"student": d[0, 0].float().cpu().numpy()}
        if dm is not None:
            rgb = np.ascontiguousarray(s["image"].permute(1, 2, 0).numpy())
            z, _ = dm.predict(rgb)
            zq = cv2.resize(z, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_AREA)
            pred["da2"] = zq * secant_grid(ds.items[i]["lens"], land, gt.shape)
            ok = gt > 0
            # an oracle: DA2's own scale is uncalibrated, so also score it with the per-frame median ratio to the reference
            pred["da2Aligned"] = pred["da2"] * (float(np.median(gt[ok] / np.maximum(pred["da2"][ok], 1e-3))) if ok.any() else 1.0)
        for k, p in pred.items():
            for lo, hi in bands:
                m = (gt > 0) & (gt >= lo) & (gt < hi)
                if m.any():
                    rel = np.abs(p[m] - gt[m]) / gt[m]
                    acc[k][(lo, hi)][0] += float(rel.sum())
                    acc[k][(lo, hi)][1] += int(m.sum())
                    hist[k][(lo, hi)] += np.histogram(np.minimum(rel, HIST_EDGES[-1] - 1e-9), HIST_EDGES)[0]
    return {
        "frames": len(items),
        "view": view,
        "absRel": {k: {f"{lo:g}-{hi:g}": (round(v[0] / v[1], 4) if v[1] else None) for (lo, hi), v in a.items()} for k, a in acc.items()},
        "absRelMedian": {k: {f"{lo:g}-{hi:g}": hist_quantile(h[(lo, hi)], 0.5) for lo, hi in bands} for k, h in hist.items()},
        "absRelP90": {k: {f"{lo:g}-{hi:g}": hist_quantile(h[(lo, hi)], 0.9) for lo, hi in bands} for k, h in hist.items()},
        "pixels": {f"{lo:g}-{hi:g}": acc["student"][(lo, hi)][1] for lo, hi in bands},
    }


def hist_quantile(h: np.ndarray, q: float) -> float | None:
    """The ``q`` quantile of the values binned in ``h`` (edges ``HIST_EDGES``; left bin edge, 0.002 resolution)."""
    n = int(h.sum())
    if not n:
        return None
    return round(float(HIST_EDGES[int(np.searchsorted(np.cumsum(h), q * n))]), 4)


_SEC: dict[tuple[Any, ...], np.ndarray] = {}


def secant_grid(lens: list[float], view: labels.View, shape: tuple[int, int]) -> np.ndarray:
    """``1 / cos(theta)`` at the pixel centres of the 1/4 grid for a lens ``[srcW, srcH, hfovDeg]``: optical-axis depth ->
    ray range."""
    key = (*lens, *shape)
    if key not in _SEC:
        src_w, src_h, hfov = int(lens[0]), int(lens[1]), float(lens[2])
        sx, sy, pad_x, pad_y, _ = labels.letterbox_geometry(src_w, src_h, view.width, view.height)
        ex = (np.arange(shape[1]) + 0.5) * DEPTH_STRIDE
        ey = (np.arange(shape[0]) + 0.5) * DEPTH_STRIDE
        px = np.broadcast_to(((ex - pad_x) / sx - 0.5)[None, :], shape)
        py = np.broadcast_to(((ey - pad_y) / sy - 0.5)[:, None], shape)
        x, y, _ = labels.source_plane(px, py, src_w, src_h, hfov)
        _SEC[key] = np.sqrt(1.0 + x * x + y * y).astype(np.float32)
    return _SEC[key]


def gflops(fn: Any, *inputs: Any) -> float:
    from torch.utils.flop_counter import FlopCounterMode

    with FlopCounterMode(display=False) as fc, torch.no_grad():
        fn(*inputs)
    return float(fc.get_total_flops()) / 1e9


def timed(fn: Any, x: Any, dev: torch.device, n: int = 20) -> float:
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        for _ in range(3):
            fn(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000.0


def cost_eval(
    student: Any, teacher: Any, dev: torch.device, da2: bool, h: int, w: int, size: tuple[int, int] | None = None
) -> dict[str, Any]:
    x = torch.rand(1, 3, h, w, device=dev)
    xs = fit(x, size)
    nparams = lambda m: sum(p.numel() for p in m.parameters()) / 1e6  # noqa: E731
    out: dict[str, Any] = {
        "student": {"paramsM": round(nparams(student), 2), "gflops": round(gflops(student, xs), 1), "ms": round(timed(student, xs, dev), 2)},
        "teacher": {"paramsM": round(nparams(teacher), 2), "gflops": round(gflops(teacher, x), 1), "ms": round(timed(teacher, x, dev), 2)},
    }
    if da2:
        from engine.infer.depth.model import DepthModel

        dm = DepthModel(dev, "da2-metric-outdoor-small")
        rgb = (np.random.rand(h, w, 3) * 255).astype(np.uint8)
        inputs = dm.processor(images=rgb, return_tensors="pt").to(dev)
        pv = inputs["pixel_values"]
        net = dm.model.eval()
        fwd = lambda t: net(pixel_values=t)  # noqa: E731
        out["da2"] = {"paramsM": round(nparams(net), 2), "gflops": round(gflops(fwd, pv), 1), "ms": round(timed(fwd, pv, dev), 2),
                      "inputShape": list(pv.shape)}
        out["teacherPlusDa2"] = {k: round(out["teacher"][k] + out["da2"][k], 2) for k in ("paramsM", "gflops", "ms")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--teacher", default="/hackeye-models/Yolo26m-sem-HackEye26.1-48-1280.pt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-seg-frames", type=int, default=None)
    ap.add_argument("--max-depth-frames", type=int, default=None)
    ap.add_argument("--no-da2", action="store_true")
    ap.add_argument("--view", default="landscape", help="depth view: landscape or portrait-left / -center / -right")
    ap.add_argument("--size", default="", help="the student's landscape input WxH when not the dataset's (e.g. 1024x576)")
    ap.add_argument("--skip", default="", help="comma list of parts to skip: seg, depth, cost")
    args = ap.parse_args()
    dev = torch.device(args.device)
    size = parse_size(args.size)
    skip = set(args.skip.split(","))
    ds = data.StudentDataset(Path(args.data), "test")
    student = model.load_student(args.weights, model.load_base(args.teacher), args.device).to(dev).eval()
    teacher = model.load_base(args.teacher).to(dev).eval()
    nc = student.nc
    res: dict[str, Any] = {"weights": args.weights, "data": args.data}
    if "seg" not in skip:
        res["seg"] = seg_eval(student, teacher, ds, dev, nc, args.max_seg_frames, size)
        print("seg", {k: v for k, v in res["seg"].items() if k != "perClass"}, flush=True)
    if "depth" not in skip:
        res["depth"] = depth_eval(student, ds, dev, args.max_depth_frames, not args.no_da2, args.view, size)
        print("depth", json.dumps(res["depth"]), flush=True)
    if "cost" not in skip:
        res["cost"] = cost_eval(student, teacher, dev, not args.no_da2, ds.meta["inH"], ds.meta["inW"], size)
        print("cost", json.dumps(res["cost"]), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
