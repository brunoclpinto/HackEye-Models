"""HKM26.1 D2: why is the SANPO head camera so much worse than the chest camera? Per-frame diagnosis on real SANPO sessions.

    learned/depth/run.sh diag_sanpo.py run [--sessions 80] [--frames 6] [--models raw A B]    # GPU; /depth/teacher/diag/frames.npz
    DEPTH_GPU=0 learned/depth/run.sh diag_sanpo.py report                                     # tables -> /depth/teacher/diag/report.md

Per frame (sessions with both cameras, evenly spread over the corpus; train and held-out sessions alike, flagged): label valid fraction,
ground plane fitted into the labels (camera height, pitch, residual = label noise on a flat floor), focal / FOV, and for every model the
AbsRel (0.3-30 m), the AbsRel after the per-frame oracle scale and ln of that scale. Models: raw teacher, arm A / arm B best checkpoints.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import bench_metrics as bm
import teacher_data as td
import teacher_geom as tg

OUT = td.TEACHER_DIR / "diag"


def log(*a: Any) -> None:
    print(*a, file=sys.stderr, flush=True)


def ground_plane(depth: np.ndarray, k640: np.ndarray, rng: np.random.Generator) -> dict[str, float] | None:
    """RANSAC plane through the labelled pixels of the lower middle of the frame (camera frame x right, y down, z forward).
    Returns height (m), pitch (deg, + = looking down), the relative RMS residual of the inliers and the inlier count."""
    h, w = depth.shape
    v, u = np.mgrid[int(0.62 * h): int(0.97 * h), int(0.2 * w): int(0.8 * w)]
    z = depth[v, u]
    ok = (z > 0.4) & (z < 12.0)
    if ok.sum() < 400:
        return None
    z, uu, vv = z[ok], u[ok].astype(np.float64) + 0.5, v[ok].astype(np.float64) + 0.5
    p = np.stack([(uu - k640[2]) / k640[0] * z, (vv - k640[3]) / k640[1] * z, z], 1)
    best, best_n = None, 0
    for _ in range(150):
        i = rng.choice(len(p), 3, replace=False)
        n = np.cross(p[i[1]] - p[i[0]], p[i[2]] - p[i[0]])
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        d = -n @ p[i[0]]
        r = np.abs(p @ n + d)
        inl = r < 0.04 + 0.015 * z
        if inl.sum() > best_n:
            best, best_n = (n, d, inl), int(inl.sum())
    if best is None or best_n < 300:
        return None
    n, d, inl = best
    q = p[inl]
    c = q.mean(0)
    u_, s_, vt = np.linalg.svd(q - c, full_matrices=False)
    n = vt[2]
    d = -n @ c
    if n[1] > 0:  # orient to the camera side: up in the camera frame has y < 0
        n, d = -n, -d
    height = abs(d)
    pitch = float(np.degrees(np.arcsin(np.clip(-n[2], -1, 1))))
    res = np.abs(q @ n + d) / q[:, 2]
    return {"height": float(height), "pitch": pitch, "res_rel": float(np.sqrt((res**2).mean())), "n_inl": best_n}


def stage_run(n_sessions: int, n_frames: int, models: list[str]) -> None:
    import torch

    import train_teacher as tt

    cfg = td.load_config()
    idx = td.build_sanpo_index()
    sessions: dict[str, dict[str, str]] = {}
    for key, u in idx.items():
        split, sess, cam = key.split("/")
        if split == "real":
            sessions.setdefault(sess, {})[cam] = key
    both = sorted(s for s, c in sessions.items() if len(c) == 2)
    pick = [both[i] for i in np.linspace(0, len(both) - 1, n_sessions).astype(int)]
    dev = torch.device("cuda")
    nets = {}
    for m in models:
        ck = "raw" if m == "raw" else str(td.TEACHER_DIR / m / "best.pt")
        nets[m] = tt.load_net(cfg, dev, ck)
    rng = np.random.default_rng(0)
    rows: list[dict[str, Any]] = []
    for si, sess in enumerate(pick):
        val = td.session_is_val(sess, cfg["sanpo"]["val_frac"])
        for cam, key in sessions[sess].items():
            u = idx[key]
            fr = u["frames"]
            for fi in np.linspace(0, len(fr) - 1, n_frames + 2).astype(int)[1:-1]:
                rgb, depth, k = td.sanpo_frame(key, fr[fi], u, cfg)
                row: dict[str, Any] = {"session": sess, "cam": cam, "frame": int(fr[fi]), "val_session": bool(val), "fx": float(k[0]),
                                       "hfov": float(np.degrees(2 * np.arctan(640 / k[0]))), "valid": float((depth > 0).mean())}
                gp = ground_plane(depth, np.array([k[0] / 2, k[1] / 2, k[2] / 2, k[3] / 2]), rng)
                row.update({f"gp_{a}": b for a, b in (gp or {}).items()})
                img = tg.da3_resize(rgb)
                f = tg.build_geometry(k).f
                tier = (depth > 0).astype(np.uint8)
                m30 = (depth > 0.3) & (depth < 30)
                for m, net in nets.items():
                    p = tt.predict_metric(net, img, float(f), dev)
                    p = cv2.resize(p, (tg.LABEL_W, tg.LABEL_H), interpolation=cv2.INTER_LINEAR)
                    pc = np.clip(p, bm.PRED_MIN_M, bm.PRED_MAX_M)
                    if m30.sum() < 500:
                        continue
                    row[f"{m}_absrel"] = float(np.mean(np.abs(pc[m30] - depth[m30]) / depth[m30]))
                    s = bm.oracle_scale(pc, depth, tier)
                    row[f"{m}_ln_scale"] = float(np.log(s))
                    ps = bm.apply_scale_shift(pc, s)
                    row[f"{m}_absrel_scale"] = float(np.mean(np.abs(ps[m30] - depth[m30]) / depth[m30]))
                    row[f"{m}_d1"] = float(np.mean(np.maximum(pc[m30] / depth[m30], depth[m30] / pc[m30]) < 1.25))
                rows.append(row)
        if si % 10 == 0:
            log(f"[diag] session {si}/{len(pick)}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "frames.json").write_text(json.dumps(rows))
    log(f"[diag] {len(rows)} frames -> {OUT / 'frames.json'}")


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a[ok])), np.argsort(np.argsort(b[ok]))
    return float(np.corrcoef(ra, rb)[0, 1])


def stage_report() -> None:
    rows = json.loads((OUT / "frames.json").read_text())
    models = sorted({k[: -len("_absrel")] for r in rows for k in r if k.endswith("_absrel") and "scale" not in k}, key=lambda m: (m != "raw", m))

    def col(cam: str, key: str, sel=None) -> np.ndarray:
        return np.array([r.get(key, np.nan) for r in rows if r["cam"] == cam and (sel is None or sel(r))], float)

    L = ["# SANPO head vs chest diagnosis (generated by `diag_sanpo.py report`)", ""]
    n_s = len({r["session"] for r in rows})
    L += [f"{len(rows)} frames of {n_s} real sessions with both cameras; held-out sessions are included and flagged. Per-frame AbsRel over labels in 0.3-30 m.", ""]
    L += ["## Cameras and labels", "", "| camera | frames | fx (1280 px) | HFOV deg | label valid frac | ground plane found | height m (median, p10-p90) | pitch deg (median, p10-p90) | floor residual % (RMS, median) |", "|---|---|---|---|---|---|---|---|---|"]
    for cam in ("camera_chest", "camera_head"):
        hh, pp, rr = col(cam, "gp_height"), col(cam, "gp_pitch"), col(cam, "gp_res_rel")
        okp = np.isfinite(hh)
        L.append(f"| {cam} | {len(col(cam, 'fx'))} | {np.nanmedian(col(cam, 'fx')):.0f} | {np.nanmedian(col(cam, 'hfov')):.1f} | {np.nanmedian(col(cam, 'valid')):.2f} | {100 * okp.mean():.0f} % | "
                 f"{np.nanmedian(hh):.2f} ({np.nanpercentile(hh, 10):.2f}-{np.nanpercentile(hh, 90):.2f}) | {np.nanmedian(pp):.1f} ({np.nanpercentile(pp, 10):.1f}-{np.nanpercentile(pp, 90):.1f}) | {100 * np.nanmedian(rr):.1f} |")
    L += ["", "## Error: raw, after the per-frame oracle scale, scale bias", "",
          "| model | camera | mean AbsRel raw | median AbsRel raw | mean AbsRel after oracle scale | frames delta1 < 0.5 | median ln(oracle scale) | sd ln(oracle scale) |", "|---|---|---|---|---|---|---|---|"]
    for m in models:
        for cam in ("camera_chest", "camera_head"):
            a, s, ls, d1 = col(cam, f"{m}_absrel"), col(cam, f"{m}_absrel_scale"), col(cam, f"{m}_ln_scale"), col(cam, f"{m}_d1")
            L.append(f"| {m} | {cam} | {np.nanmean(a):.3f} | {np.nanmedian(a):.3f} | {np.nanmean(s):.3f} | {100 * np.nanmean(d1 < 0.5):.0f} % | {np.nanmedian(ls):+.2f} | {np.nanstd(ls):.2f} |")
    L += ["", "## Concentration: share of the summed per-frame AbsRel carried by the worst 10 % of sessions (raw model)", "", "| camera | sessions | worst 10 % share | sessions with mean AbsRel > 0.3 |", "|---|---|---|---|"]
    for cam in ("camera_chest", "camera_head"):
        by: dict[str, list[float]] = {}
        for r in rows:
            if r["cam"] == cam and "raw_absrel" in r:
                by.setdefault(r["session"], []).append(r["raw_absrel"])
        m_ = np.array(sorted((np.mean(v) for v in by.values()), reverse=True))
        top = max(1, int(round(0.1 * len(m_))))
        L.append(f"| {cam} | {len(m_)} | {100 * m_[:top].sum() / m_.sum():.0f} % | {int((m_ > 0.3).sum())} |")
    L += ["", "## Correlation of the raw model's ln(oracle scale) and AbsRel with the ground-plane height and pitch (Spearman, within camera)", "",
          "| camera | ln scale vs height | ln scale vs pitch | AbsRel vs height | AbsRel vs pitch |", "|---|---|---|---|---|"]
    for cam in ("camera_chest", "camera_head"):
        ls, ab, hh, pp = col(cam, "raw_ln_scale"), col(cam, "raw_absrel"), col(cam, "gp_height"), col(cam, "gp_pitch")
        L.append(f"| {cam} | {_spearman(ls, hh):+.2f} | {_spearman(ls, pp):+.2f} | {_spearman(ab, hh):+.2f} | {_spearman(ab, pp):+.2f} |")
    L += ["", "Raw model, both cameras pooled, by ground-plane height tercile:", "", "| height tercile (m) | frames | cameras (chest / head) | mean AbsRel | median ln(oracle scale) |", "|---|---|---|---|---|"]
    rr = [r for r in rows if "gp_height" in r and "raw_absrel" in r]
    hs = np.array([r["gp_height"] for r in rr])
    q = np.percentile(hs, [0, 33.3, 66.7, 100])
    for i in range(3):
        sel = [r for r, h in zip(rr, hs) if q[i] <= h <= q[i + 1]]
        nc = sum(r["cam"] == "camera_chest" for r in sel)
        L.append(f"| {q[i]:.2f}-{q[i + 1]:.2f} | {len(sel)} | {nc} / {len(sel) - nc} | {np.mean([r['raw_absrel'] for r in sel]):.3f} | {np.median([r['raw_ln_scale'] for r in sel]):+.2f} |")
    L += ["", "Raw model, by ground-plane pitch tercile (pitch of the labelled floor; + = looking down):", "", "| pitch tercile (deg) | frames | cameras (chest / head) | mean AbsRel | median ln(oracle scale) |", "|---|---|---|---|---|"]
    ps = np.array([r["gp_pitch"] for r in rr])
    q = np.percentile(ps, [0, 33.3, 66.7, 100])
    for i in range(3):
        sel = [r for r, p in zip(rr, ps) if q[i] <= p <= q[i + 1]]
        nc = sum(r["cam"] == "camera_chest" for r in sel)
        L.append(f"| {q[i]:.1f} to {q[i + 1]:.1f} | {len(sel)} | {nc} / {len(sel) - nc} | {np.mean([r['raw_absrel'] for r in sel]):.3f} | {np.median([r['raw_ln_scale'] for r in sel]):+.2f} |")
    # implied effective focal
    L += ["", "## Implied focal (is the canonical focal right for both cameras?)", "",
          "metres = canonical x f / 300 with f of the network input. The oracle scale s multiplies the metres, so the focal the model's canonical depth would match is f x s. Median over frames:", "",
          "| camera | f used (input px) | median oracle scale (raw) | implied f | implied fx at 1280 | metadata fx |", "|---|---|---|---|---|---|"]
    for cam in ("camera_chest", "camera_head"):
        fx = np.nanmedian(col(cam, "fx"))
        s = np.exp(np.nanmedian(col(cam, "raw_ln_scale")))
        L.append(f"| {cam} | {fx * 504 / 1280:.0f} | {s:.2f} | {fx * 504 / 1280 * s:.0f} | {fx * s:.0f} | {fx:.0f} |")
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    log(f"[diag] {OUT / 'report.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--sessions", type=int, default=80)
    r.add_argument("--frames", type=int, default=6)
    r.add_argument("--models", nargs="+", default=["raw", "A", "B"])
    sp.add_parser("report")
    a = ap.parse_args()
    if a.cmd == "run":
        stage_run(a.sessions, a.frames, a.models)
    else:
        stage_report()


if __name__ == "__main__":
    main()
