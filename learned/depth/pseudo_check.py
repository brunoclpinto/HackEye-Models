"""HKM26.1 D3 verification of the pseudo-label corpus (``pseudo_label.py check``): counts, disk, throughput, TTA stats, the 0019 sanity
check against the D0 labels (must match the D2 numbers), pseudo vs SANPO depth, 12 overlays. Output: ``/depth/pseudo/check/``."""
from __future__ import annotations

import collections
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import bench_metrics as bm
import pseudo_io as pio
import teacher_data as td
import teacher_geom as tg

ROOT = td.DEPTH_DIR / "pseudo"
OUT = ROOT / "check"
ROOTS = {"depth": td.DEPTH_DIR, "sanpo": td.SANPO_DIR, "vistas": Path("/vistas")}


def du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def band_table(stats: np.ndarray, hist: np.ndarray) -> dict[str, Any]:
    """Pooled per band, tiers 1 + 2 (the D2 evaluation) and tier 1 only (direct LiDAR)."""
    fail, nf = bm.scale_failure_rate(stats)
    out: dict[str, Any] = {"fail": fail, "frames": len(stats)}
    for key, tiers in (("bands", "all"), ("bands_tier1", "1")):
        rows = bm.pooled_table(stats, hist[None], tiers)
        out[key] = {nm: {k: float(v) for k, v in r.items()} for nm, r in zip(bm.BAND_NAMES, rows)}
    return out


def counts(rows: list[dict]) -> dict[str, Any]:
    c: dict[str, Any] = collections.defaultdict(int)
    for r in rows:
        c[f"{r['source']}/{r['split']}/{r['kind']}/{r['session'] if r['source'] == 'iphone' else '-'}"] += 1
    return dict(sorted(c.items()))


def tta_stats(rows: list[dict], rng: np.random.Generator) -> dict[str, Any]:
    out: dict[str, Any] = {}
    by = collections.defaultdict(list)
    for r in rows:
        by[f"{r['source']}/{r['kind']}"].append(r)
    for k, rs in sorted(by.items()):
        m = np.array([r["unc_mean"] for r in rs])
        p90 = np.array([r["unc_p90"] for r in rs])
        take = rng.choice(len(rs), min(60, len(rs)), replace=False)
        px = np.concatenate([pio.decode_unc(pio.read_sample(ROOT, rs[i])[1]).ravel()[::7] for i in take])
        out[k] = {"samples": len(rs), "frame_mean_median": float(np.median(m)), "frame_mean_p90": float(np.percentile(m, 90)),
                  "frame_p90_median": float(np.median(p90)), "pixel_p50": float(np.percentile(px, 50)), "pixel_p90": float(np.percentile(px, 90)),
                  "pixel_p99": float(np.percentile(px, 99)), "saturated_frac": float((px >= 255.0 / pio.UNC_PER_UNIT - 1e-6).mean())}
    return out


def sanity_0019(rows: list[dict], dev: Any, cfg: dict) -> dict[str, Any]:
    """Stored pseudo-labels (TTA) and a fresh plain pass vs the D0 labels the D2 evaluation used (cache of 0019), same frames."""
    import pseudo_label as pl

    ix = np.load(td.TEACHER_DIR / "cache" / "0019" / "index.npz")
    pos = {int(i): j for j, i in enumerate(ix["ids"])}
    dep = np.load(td.TEACHER_DIR / "cache" / "0019" / "depth_cm.npy", mmap_mode="r")
    tier = np.load(td.TEACHER_DIR / "cache" / "0019" / "tier.npy", mmap_mode="r")
    sel = [r for r in rows if r["session"] == "0019" and r["d0_id"] in pos]
    teacher = pl.Teacher(cfg, dev) if dev is not None else None
    st = {"tta": np.zeros((len(sel), 5, 2, bm.N_STAT)), "plain": np.zeros((len(sel), 5, 2, bm.N_STAT))}
    hi = {k: np.zeros((5, 2, bm.HIST_N), np.int64) for k in st}
    unc_bins = np.zeros((8, 3))  # per unc bin: pixels, sum absrel, sum |ln ratio|
    edges = np.array([0.0, 0.01, 0.02, 0.03, 0.045, 0.07, 0.11, 0.2, 9.9])
    for j, r in enumerate(sel):
        gt = dep[pos[r["d0_id"]]].astype(np.float32) / 100.0
        tr = np.asarray(tier[pos[r["d0_id"]]])
        d, u = pio.read_sample(ROOT, r)
        p = pio.decode_depth(d)
        s, h = bm.frame_stats(np.clip(p, bm.PRED_MIN_M, bm.PRED_MAX_M), gt, tr)
        st["tta"][j], hi["tta"] = s, hi["tta"] + h
        ok = (tr == 1) & (gt > 0.3) & (gt < 30) & (p > 0)
        uu = pio.decode_unc(u)[ok]
        rel = np.abs(p[ok] - gt[ok]) / gt[ok]
        b = np.clip(np.searchsorted(edges, uu, side="right") - 1, 0, 7)
        np.add.at(unc_bins[:, 0], b, 1)
        np.add.at(unc_bins[:, 1], b, rel)
        np.add.at(unc_bins[:, 2], b, np.abs(np.log(np.clip(p[ok], 0.01, None) / gt[ok])))
        if teacher is not None:
            rgb = cv2.imread(str(td.DEPTH_DIR / r["rgb_path"]))[:, :, ::-1]
            img = tg.da3_resize(np.ascontiguousarray(rgb))
            f = tg.build_geometry(np.array(r["k"])).f
            pp, _ = teacher.predict([img], [f], both=False)
            pp = cv2.resize(pp[0], (tg.LABEL_W, tg.LABEL_H), interpolation=cv2.INTER_LINEAR)
            s, h = bm.frame_stats(np.clip(pp, bm.PRED_MIN_M, bm.PRED_MAX_M), gt, tr)
            st["plain"][j], hi["plain"] = s, hi["plain"] + h
    res = {k: band_table(st[k], hi[k]) for k in st if k == "tta" or teacher is not None}
    res["frames"] = len(sel)
    d2 = np.load(td.TEACHER_DIR / "eval" / "test-B__0019.npz")["stats"]  # the D2 per-frame stats of the same 0019 frames (cache row order)
    res["d2_same_frames"] = band_table(d2[[pos[r["d0_id"]] for r in sel]], np.zeros((5, 2, bm.HIST_N), np.int64))
    res["d2_full_0019"] = json.loads((td.TEACHER_DIR / "eval" / "test-B.json").read_text())["0019"]["bands"]
    res["unc_bins"] = [{"lo": float(edges[i]), "hi": float(edges[i + 1]), "pixels": int(unc_bins[i, 0]),
                        "absrel": float(unc_bins[i, 1] / max(unc_bins[i, 0], 1)), "mean_abs_ln": float(unc_bins[i, 2] / max(unc_bins[i, 0], 1))} for i in range(8)]
    return res


def sanpo_vs_gt(rows: list[dict], cfg: dict, rng: np.random.Generator, per_kind: int = 150) -> dict[str, Any]:
    tcfg = td.load_config(Path(__file__).resolve().parent / "teacher.json")
    out = {}
    for kind in ("real_chest", "real_head", "synthetic"):
        rs = [r for r in rows if r["source"] == "sanpo" and r["kind"] == kind]
        if not rs:
            continue
        lr, ar = [], []
        for i in rng.choice(len(rs), min(per_kind, len(rs)), replace=False):
            r = rs[i]
            gt = td.sanpo_depth(td.SANPO_DIR / r["gt_path"], tcfg)
            p = pio.decode_depth(pio.read_sample(ROOT, r)[0])
            ok = (gt > 0.3) & (gt < 30) & (p > 0)
            if ok.sum() < 500:
                continue
            lr.append(np.median(np.log(p[ok] / gt[ok])))
            ar.append(np.mean(np.abs(p[ok] - gt[ok]) / gt[ok]))
        lr = np.array(lr)
        out[kind] = {"frames": len(lr), "median_ln_ratio": float(np.median(lr)), "ln_ratio_p10": float(np.percentile(lr, 10)),
                     "ln_ratio_p90": float(np.percentile(lr, 90)), "mean_absrel": float(np.mean(ar))}
    return out


def panel(img: np.ndarray, w: int = 480, h: int = 270) -> np.ndarray:
    s = min(w / img.shape[1], h / img.shape[0])
    im = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
    c = np.zeros((h, w, 3), np.uint8)
    c[: im.shape[0], : im.shape[1]] = im
    return c


def colour_depth(d_m: np.ndarray) -> np.ndarray:
    v = np.clip((np.log(np.clip(d_m, 0.3, 80)) - np.log(0.3)) / (np.log(80) - np.log(0.3)), 0, 1)
    c = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    c[d_m <= 0] = 0
    return c


def overlays(rows: list[dict], rng: np.random.Generator) -> list[str]:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "overlays").mkdir(exist_ok=True)
    picks: list[dict] = []

    def take(flt, n):
        rs = [r for r in rows if flt(r)]
        picks.extend(rs[i] for i in np.linspace(0, len(rs) - 1, n + 2).astype(int)[1:-1]) if rs else None

    take(lambda r: r["source"] == "iphone" and r["session"] == "0014" and not r["has_lidar_label"], 1)
    take(lambda r: r["source"] == "iphone" and r["session"] == "0018", 1)
    take(lambda r: r["source"] == "iphone" and r["session"] == "0019" and r["d0_id"] >= 0 and r["d0_id"] % 3 == 0, 2)  # in the D1 / D2 label cache
    take(lambda r: r["kind"] == "real_chest", 2)
    take(lambda r: r["kind"] == "real_head", 1)
    take(lambda r: r["kind"] == "synthetic", 1)
    take(lambda r: r["kind"] == "vistas", 4)
    names = []
    tcfg = td.load_config(Path(__file__).resolve().parent / "teacher.json")
    caches: dict[str, Any] = {}
    for n, r in enumerate(picks):
        rgb = cv2.imread(str(ROOTS[r["rgb_root"]] / r["rgb_path"]))
        d, u = pio.read_sample(ROOT, r)
        dm = pio.decode_depth(d)
        rgb = cv2.resize(rgb, (dm.shape[1], dm.shape[0]), interpolation=cv2.INTER_AREA)
        gt = None
        if r["source"] == "sanpo":
            gt = td.sanpo_depth(td.SANPO_DIR / r["gt_path"], tcfg)
        elif r["has_lidar_label"]:
            rec = r["session"]
            c = caches.get(rec)
            if c is None and (td.TEACHER_DIR / "cache" / rec / "index.npz").exists():
                ix = np.load(td.TEACHER_DIR / "cache" / rec / "index.npz")
                c = caches[rec] = ({int(i): j for j, i in enumerate(ix["ids"])}, np.load(td.TEACHER_DIR / "cache" / rec / "depth_cm.npy", mmap_mode="r"))
            if c and r["d0_id"] in c[0]:
                gt = c[1][c[0][r["d0_id"]]].astype(np.float32) / 100.0
        un = cv2.applyColorMap(np.clip(pio.decode_unc(u) / 0.15 * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        panels = [panel(rgb), panel(colour_depth(dm)), panel(un)]
        if gt is not None:
            panels.append(panel(colour_depth(gt)))
        else:
            panels.append(np.zeros_like(panels[0]))
        img = np.concatenate(panels, 1)
        txt = f"{r['id']}  {r['kind']}  median {r['depth_med_m']:.1f} m  unc {r['unc_mean']:.3f}  lidar={r['has_lidar_label']}  relative_only={r['relative_only']}"
        cv2.putText(img, txt, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        for k, t in enumerate(("RGB", "teacher depth (turbo, log 0.3-80 m)", "TTA uncertainty (0-0.15 ln)", "GT / D0 label")):
            cv2.putText(img, t, (6 + 480 * k, 262), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        p = OUT / "overlays" / f"{n:02d}_{r['source']}_{r['kind']}.png"
        cv2.imwrite(str(p), img)
        names.append(p.name)
    return names


def main(cfg: dict) -> None:
    import torch

    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = pio.build_manifest(ROOT)
    rep: dict[str, Any] = {"rows": len(rows), "counts": counts(rows)}
    rep["disk_bytes"] = {"total": du(ROOT), "chunks": du(ROOT / "chunks"), "iphone_jpg": du(ROOT / "iphone") if (ROOT / "iphone").exists() else 0}
    by = collections.defaultdict(list)
    for js in sorted((ROOT / "chunks").glob("*.json")):
        m = json.loads(js.read_text())["meta"]
        by[js.name.rsplit("-", 1)[0].rsplit("-", 0)[0]].append(m)
    rep["throughput"] = {k: {"chunks": len(v), "samples_per_s_median": float(np.median([m["fps"] for m in v])), "seconds_total": float(sum(m["seconds"] for m in v))} for k, v in by.items()}
    rep["tta"] = tta_stats(rows, rng)
    dev = torch.device("cuda") if torch.cuda.is_available() else None
    rep["sanity_0019"] = sanity_0019(rows, dev, cfg)
    rep["sanpo_vs_gt"] = sanpo_vs_gt(rows, cfg, rng)
    rep["overlays"] = overlays(rows, rng)
    (OUT / "report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("rows", "disk_bytes", "throughput")}, indent=1))
    print(time.strftime("%H:%M:%S"), "check done ->", OUT)
