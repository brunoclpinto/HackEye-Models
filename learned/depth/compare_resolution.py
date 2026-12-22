"""HKM26.1.5: compare the resolution fine-tunes on the validation recording (0019, never 0021).

    learned/depth/run.sh compare_resolution.py --models control=/depth/student/Depth-HKM26.1.5-fastvit-640x352.pt r960=/depth/student/...-960x544.pt \\
        r1280=... [--zeroshot name=ckpt@WxH ...] --out /depth/student/d45/compare

The first model is the control; every model is scored at its own input size on the D1 frames (tiers 1 + 2) of 0019. Per model and subset the per-frame
sums of ``bench_metrics.frame_stats`` (bands x tiers) are kept, so everything pools and bootstraps afterwards:

  - ``all``: every labelled pixel; AbsRel per band (0-3 / 3-6 / 6-10 / 10-20 / 20-30 m), pooled, frame-failure rate (delta1 < 0.5);
  - ``edge``: label pixels within ``EDGE_PX`` of a depth discontinuity (a 4-neighbour pair of labelled pixels differing by more than 10 %);
    ``EDGE_PX`` = 2 px of the 640x360 label grid = 4 px at 1280 width; ``flat`` is the rest;
  - ``thin``: label pixels whose Lab-YOLO class (``yolo_classes.py``; ``/depth/yolo_classes_0019.npz``) is one of the thin vertical classes
    (pole, traffic-light, traffic-light pedestrians, traffic-sign) with the per-class rows and pixel counts; the taxonomy has no bollard class
    (``sidewalk-obstacle`` and ``sign`` are reported as extra rows, not in ``thin``);
  - paired block bootstrap (blocks of ``BLOCK`` consecutive evaluated frames: neighbouring frames are one walk, not independent) of the difference of every
    model vs the control on the same resampled frames, 95 % CI;
  - SANPO val (all-band AbsRel per kind) as a side column.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import bench_metrics as bm

EDGE_PX = 2
EDGE_RATIO = 1.10
BLOCK = 10
THIN = ("pole", "traffic-light", "traffic-light pedestrians", "traffic-sign")
EXTRA = ("sidewalk-obstacle", "sign")
SUBSETS = ("all", "edge", "flat", "thin") + THIN + EXTRA


def edge_band(gt: np.ndarray, tier: np.ndarray, ratio: float = EDGE_RATIO, px: int = EDGE_PX) -> np.ndarray:
    """Label pixels (bool mask) within ``px`` pixels of a depth discontinuity: 4-neighbour labelled pixels whose depths differ by more than ``ratio``."""
    ok = ((tier == 1) | (tier == 2)) & np.isfinite(gt) & (gt > 0)
    g = np.where(ok, gt, 1.0).astype(np.float64)
    disc = np.zeros(gt.shape, bool)
    for a, b, oa, ob in ((g[:, :-1], g[:, 1:], ok[:, :-1], ok[:, 1:]), (g[:-1], g[1:], ok[:-1], ok[1:])):
        j = oa & ob & (np.maximum(a, b) / np.minimum(a, b) > ratio)
        if a.shape[1] != gt.shape[1]:  # horizontal pairs: shape (h, w-1)
            disc[:, :-1] |= j
            disc[:, 1:] |= j
        else:
            disc[:-1] |= j
            disc[1:] |= j
    k = np.ones((2 * px + 1, 2 * px + 1), np.uint8)
    return (cv2.dilate(disc.astype(np.uint8), k) > 0) & ok


def subset_masks(gt: np.ndarray, tier: np.ndarray, cls: np.ndarray, names: list[str]) -> dict[str, np.ndarray | None]:
    """Boolean pixel mask per subset (None = every pixel)."""
    edge = edge_band(gt, tier)
    out: dict[str, np.ndarray | None] = {"all": None, "edge": edge, "flat": ~edge}
    idx = {n: i for i, n in enumerate(names)}
    thin = np.zeros(gt.shape, bool)
    for n in THIN:
        m = cls == idx[n]
        out[n] = m
        thin |= m
    out["thin"] = thin
    for n in EXTRA:
        out[n] = cls == idx[n]
    return out


def paired_block_bootstrap(a: np.ndarray, b: np.ndarray, block: int = BLOCK, n_boot: int = 2000, seed: int = 0) -> dict[str, float]:
    """``a`` / ``b`` = per-frame (n, 2) [pixel count, sum AbsRel] of two models on the same frames (a = the model, b = the control). Resamples blocks of consecutive
    frames with replacement; returns the pooled AbsRel of both, the difference a - b and its 95 % CI, and the share of resamples with a < b."""
    n = len(a)
    nb = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, nb, size=(n_boot, nb)) * block
    idx = np.clip((starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1), 0, n - 1)[:, :n]

    def pooled(x: np.ndarray, ix: np.ndarray | None = None) -> np.ndarray | float:
        if ix is None:
            return float(x[:, 1].sum() / x[:, 0].sum()) if x[:, 0].sum() > 0 else float("nan")
        num, den = x[:, 1][ix].sum(1), x[:, 0][ix].sum(1)
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)

    d = pooled(a, idx) - pooled(b, idx)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return {"a": pooled(a), "b": pooled(b), "diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_better": float("nan"), "n_a": float(a[:, 0].sum())}
    return {"a": pooled(a), "b": pooled(b), "diff": pooled(a) - pooled(b), "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
            "p_better": float((d < 0).mean()), "n_a": float(a[:, 0].sum())}


def fail_flags(stats: np.ndarray, min_px: int = 200, thr: float = 0.5) -> np.ndarray:
    """Per frame: 1 = frame delta1 < thr, 0 = ok, nan = fewer than ``min_px`` scored pixels."""
    out = np.full(len(stats), np.nan)
    for i, s in enumerate(stats):
        d1, n = bm.frame_delta1(s)
        if n >= min_px:
            out[i] = float(d1 < thr)
    return out


def score_model(model: Any, es: Any, dev: Any, cfg: dict, cls: np.ndarray, names: list[str]) -> dict[str, np.ndarray]:
    """Per-frame stats (n, bands, 2, N_STAT) of every subset for one model at its own input size."""
    import train_student as ts

    n = len(es)
    st = {k: np.zeros((n, len(bm.BAND_NAMES), 2, bm.N_STAT)) for k in SUBSETS}
    for i, p in ts.predict_frames(model, es, dev, cfg):
        gt, tier = es.frame(i)
        p = np.clip(p, bm.PRED_MIN_M, bm.PRED_MAX_M)
        for k, m in subset_masks(gt, tier, cls[i], names).items():
            st[k][i] = bm.frame_stats(p, gt, tier if m is None else np.where(m, tier, 0))[0]
    return st


def band_pool(stats: np.ndarray, bands: list[int]) -> np.ndarray:
    """(n, bands, 2, N_STAT) -> (n, 2) [count, sum AbsRel] of the listed bands, both tiers."""
    s = bm.pool(stats, "all")[:, bands]
    return s.sum(1)[:, :2]


def table(res: dict[str, dict[str, np.ndarray]], control: str) -> dict[str, Any]:
    """The comparison numbers: per model/subset/band AbsRel + counts, and bootstrap differences vs the control."""
    out: dict[str, Any] = {"control": control, "models": {}, "diff": {}}
    groups = {**{b: [i] for i, b in enumerate(bm.BAND_NAMES)}, "0-30": list(range(5)), "6-30": [2, 3, 4]}
    for m, st in res.items():
        out["models"][m] = {"fail": float(np.nanmean(fail_flags(st["all"]))), "subsets": {}}
        for k, a in st.items():
            out["models"][m]["subsets"][k] = {g: {"n": float(band_pool(a, ix)[:, 0].sum()),
                                                 "absrel": (float(band_pool(a, ix)[:, 1].sum() / band_pool(a, ix)[:, 0].sum()) if band_pool(a, ix)[:, 0].sum() > 0 else None)}
                                              for g, ix in groups.items()}
    for m, st in res.items():
        if m == control:
            continue
        out["diff"][m] = {}
        for k in st:
            out["diff"][m][k] = {g: paired_block_bootstrap(band_pool(st[k], ix), band_pool(res[control][k], ix)) for g, ix in groups.items()}
        f_a, f_b = fail_flags(st["all"]), fail_flags(res[control]["all"])
        ok = np.isfinite(f_a) & np.isfinite(f_b)
        out["diff"][m]["fail"] = paired_block_bootstrap(np.stack([ok.astype(float), np.where(ok, f_a, 0)], 1), np.stack([ok.astype(float), np.where(ok, f_b, 0)], 1))
    return out


def main() -> None:
    import torch

    import train_student as ts

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--retable", help="DIR of an earlier run: re-use its frame_stats.npz and recompute compare.json with --control as the reference (no model is run)")
    ap.add_argument("--control", help="--retable: the reference model name")
    ap.add_argument("--models", nargs="+", default=[], help="name=ckpt (the first one is the control); the model runs at the size stored in its checkpoint")
    ap.add_argument("--zeroshot", nargs="*", default=[], help="name=ckpt@WxH: a checkpoint evaluated at another size (extra rows, not bootstrapped)")
    ap.add_argument("--rec", default="0019")
    ap.add_argument("--classes", default="/depth/yolo_classes_0019.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-sanpo", action="store_true")
    a = ap.parse_args()
    assert a.rec != "0021", "0021 is the test set"
    if a.retable:
        z = np.load(Path(a.retable) / "frame_stats.npz")
        res: dict[str, dict[str, np.ndarray]] = {}
        for k in z.files:
            m, sub = k.split("/")
            res.setdefault(m, {})[sub] = z[k]
        tab = table(res, a.control)
        old = json.loads((Path(a.retable) / "compare.json").read_text())
        tab.update({k: old[k] for k in ("sizes", "sanpo", "edge_px", "block")})
        out_dir = Path(a.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "compare.json").write_text(json.dumps(tab, indent=1))
        return
    cfg = ts.load_cfg()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    z = np.load(a.classes)
    cls, names = z["cls"], [str(x) for x in z["names"]]
    res = {}
    sanpo: dict[str, Any] = {}
    sizes: dict[str, list[int]] = {}
    for spec in [(s, None) for s in a.models] + [(s.split("@")[0], s.split("@")[1]) for s in a.zeroshot]:
        name, ck = spec[0].split("=", 1)
        blob = torch.load(ck, map_location="cpu", weights_only=False)
        size = tuple(int(v) for v in spec[1].split("x")) if spec[1] else tuple(blob["size"])
        cfg["model"]["cond"] = blob.get("use_cond", True)
        model = ts.make_model(cfg, blob["cand"], size, pretrained=False)
        model.load_state_dict(blob["model"])
        model.to(dev).eval()
        sizes[name] = list(size)
        ts.log(f"[compare] {name}: {ck} at {size[0]}x{size[1]} (checkpoint step {blob.get('step')}, EMA {blob.get('ema')})")
        res[name] = score_model(model, ts.student_eval_set(a.rec, size), dev, cfg, cls, names)
        if not a.no_sanpo:
            sanpo[name] = {k: ts.evaluate_student(model, es, dev, cfg)["all"]["absrel"] for k, es in ts.sanpo_student_sets(cfg, size).items()}
        del model
        torch.cuda.empty_cache()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    control = a.models[0].split("=")[0]
    tab = table(res, control)
    tab["sizes"], tab["sanpo"], tab["edge_px"], tab["block"] = sizes, sanpo, EDGE_PX, BLOCK
    (out_dir / "compare.json").write_text(json.dumps(tab, indent=1))
    np.savez_compressed(out_dir / "frame_stats.npz", **{f"{m}/{k}": v for m, st in res.items() for k, v in st.items()})
    ts.log(f"[compare] wrote {out_dir}/compare.json")


if __name__ == "__main__":
    main()
