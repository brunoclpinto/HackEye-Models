"""HKM26.1 D2: fine-tune DA3METRIC-LARGE (504 px) on the D0 iPhone LiDAR labels (+ SANPO), validated on 0019, tested once on 0021.

    learned/depth/run.sh train_teacher.py cache                       # iPhone label cache (CPU), SANPO index
    learned/depth/run.sh train_teacher.py eval --ckpt raw --sets 0019 sanpo     # the raw teacher (D1 numbers) / a checkpoint
    learned/depth/run.sh train_teacher.py train --arm B               # arm A = iPhone only, B = iPhone + SANPO (teacher.json)
    learned/depth/run.sh train_teacher.py test --arm B                # 0021, once, with the best checkpoint of the arm

Recipe (teacher.json, plan D2): encoder 5e-6 / decoder + head 5e-5, AdamW, warmup + cosine, bf16 autocast, gradient checkpointing;
L1 + SILog on log canonical depth against the labels, gradient matching and a sky term against the frozen original model; canonical focal
handling exactly as ``da3metric.py`` (metres = canonical * f / 300, f of the network input). The head runs in fp32 as in the package.
Checkpoints: ``/depth/teacher/<arm>/{best,last}.pt`` (fp32 state dicts), 0019 AbsRel decides ``best``.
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
import teacher_data as td
import teacher_geom as tg

CANON = tg.CANONICAL_FOCAL
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
NAME = "Depth-Teacher-HKM26.1.2-504"


def log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


# ------------------------------------------------------------------------------------------------------------------------ model
def load_net(cfg: dict, device: Any, ckpt: str | None = None):
    """The DepthAnything3Net of DA3METRIC-LARGE (fp32); ``ckpt`` = a state dict file of ``save`` (None / 'raw' = original weights)."""
    import torch

    os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
    from depth_anything_3.api import DepthAnything3

    m = cfg["model"]
    path = Path(m["root"]) / m["dir"]
    net = DepthAnything3.from_pretrained(str(path)).model
    if ckpt and ckpt != "raw":
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        net.load_state_dict(sd["model"] if "model" in sd else sd)
    return net.to(device).eval()


def enable_checkpointing(net) -> None:
    """Gradient checkpointing of the DINOv2 blocks (monkeypatched forward: the state-dict keys stay)."""
    import torch.utils.checkpoint as ckpt

    for blk in net.backbone.pretrained.blocks:
        if getattr(blk, "_ckpt", False):
            continue
        orig = blk.forward

        def fwd(*a, _orig=orig, **k):
            return ckpt.checkpoint(_orig, *a, use_reentrant=False, **k)

        blk.forward = fwd
        blk._ckpt = True


_LORA_CLS: Any = None


def make_lora_class():
    global _LORA_CLS
    if _LORA_CLS is not None:
        return _LORA_CLS
    import torch
    import torch.nn as nn

    class _LoRALinear(nn.Module):
        """y = W x + (alpha / r) B A x, W frozen. ``merged()`` returns the plain weight (for a plain state dict)."""

        def __init__(self, base: nn.Linear, rank: int, alpha: float | None = None) -> None:
            super().__init__()
            self.base = base
            self.rank = rank
            self.scale = (alpha or rank) / rank
            self.a = nn.Parameter(torch.randn(rank, base.in_features) / math.sqrt(base.in_features))
            self.b = nn.Parameter(torch.zeros(base.out_features, rank))
            base.requires_grad_(False)

        def forward(self, x):
            return self.base(x) + (x @ self.a.t().to(x.dtype)) @ self.b.t().to(x.dtype) * self.scale

        def merged(self) -> torch.Tensor:
            return self.base.weight + self.scale * (self.b @ self.a)

    _LORA_CLS = _LoRALinear
    return _LORA_CLS


def apply_lora(net, rank: int) -> list:
    """LoRA on the attention qkv / proj of the encoder; everything else of the encoder frozen. Returns the LoRA parameters."""
    cls = make_lora_class()
    params = []
    for p in net.backbone.parameters():
        p.requires_grad_(False)
    for blk in net.backbone.pretrained.blocks:
        for nm in ("qkv", "proj"):
            lin = getattr(blk.attn, nm)
            w = cls(lin, rank)
            setattr(blk.attn, nm, w)
            params += [w.a, w.b]
    return params


def merged_state_dict(net) -> dict:
    """A plain state dict (LoRA folded into the weights) of the net."""
    sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    out = {}
    cls = make_lora_class()
    mods = {n: m for n, m in net.named_modules() if isinstance(m, cls)}
    for k, v in sd.items():
        parts = k.split(".")
        # base weights of a LoRA module live at <name>.base.weight
        owner = ".".join(parts[:-2]) if len(parts) > 2 and parts[-2] == "base" else None
        if owner in mods:
            plain = owner + "." + parts[-1]
            out[plain] = (mods[owner].merged().detach().cpu().clone() if parts[-1] == "weight" else v)
        elif any(k.startswith(n + ".a") or k.startswith(n + ".b") for n in mods) and (k.endswith(".a") or k.endswith(".b")):
            continue
        else:
            out[k] = v
    return out


def normalize(img_u8, device):
    import torch

    x = img_u8.to(device, non_blocking=True).float() / 255.0
    m = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    s = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (x - m) / s


def forward_logdepth(net, x):
    """Training forward of the network (no sky post-processing): (log canonical depth (B, H, W) fp32, sky (B, H, W))."""
    import torch

    b, _, h, w = x.shape
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        feats, _ = net.backbone(x[:, None], cam_token=None, export_feat_layers=[], ref_view_strategy="saddle_balanced")
    with torch.autocast("cuda", enabled=False):
        feats = [(a.float(), c.float()) for a, c in feats]
        out = net.head(feats, h, w, patch_start_idx=0)
    depth = out["depth"][:, 0].float().clamp_min(1e-4)
    sky = out["sky"][:, 0].float() if "sky" in out else torch.zeros_like(depth)
    return torch.log(depth), sky


# ------------------------------------------------------------------------------------------------------------------- evaluation
class EvalSet:
    """Frames, labels and focals of one validation set. imgs (n, 280, 504, 3) uint8 (the DA3 resize of each frame), gt metres (n, 360, 640)."""

    def __init__(self, name: str, imgs: np.ndarray, f: np.ndarray, gt: Any, tier: Any) -> None:
        self.name, self.imgs, self.f, self.gt, self.tier = name, imgs, f, gt, tier

    def __len__(self) -> int:
        return len(self.imgs)

    def frame(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.gt[i], np.float32) / (100.0 if self.gt.dtype == np.uint16 else 1.0), np.asarray(self.tier[i])


def _focal(k: np.ndarray) -> float:
    return tg.build_geometry(np.asarray(k, np.float64)).f


def _read_rgb(path: Path) -> np.ndarray:
    return np.ascontiguousarray(cv2.imread(str(path))[:, :, ::-1])


def iphone_eval_set(rec: str, limit: int | None = None, from_train_cache: bool = False) -> EvalSet:
    """The D1 frames of a recording (every 3rd frame, all tiers) or, for the overfit probe, an even sample of a train recording."""
    c = td.TEACHER_DIR / "cache" / rec
    ix = np.load(c / "index.npz")
    dep = np.load(c / "depth_cm.npy", mmap_mode="r")
    if from_train_cache:
        sel = np.linspace(0, len(ix["ids"]) - 1, limit).astype(int)
        gt = np.asarray(dep[sel])
        tier = (gt > 0).astype(np.uint8)
    else:
        sel = np.arange(len(ix["ids"]))
        gt, tier = dep, np.load(c / "tier.npy", mmap_mode="r")
    imgs = np.stack([tg.da3_resize(_read_rgb(td.DEPTH_DIR / td.RECS[rec] / "rgb" / f"{int(ix['ids'][i]):06d}.jpg")) for i in sel])
    return EvalSet(rec if not from_train_cache else f"{rec}-train", imgs, np.array([_focal(ix["k"][i]) for i in sel], np.float32), gt, tier)


def sanpo_eval_sets(cfg: dict) -> dict[str, EvalSet]:
    idx = td.build_sanpo_index()
    frames = td.sanpo_val_frames(idx, cfg, cfg["sanpo"]["val_per_kind"])
    by: dict[str, list] = {"real_chest": [], "real_head": [], "synthetic": []}
    for key, fr in frames:
        by[idx[key]["kind"]].append((key, fr))
    out = {}
    for kind, items in by.items():
        if not items:
            continue
        imgs, fs, gts = [], [], []
        for key, fr in items:
            rgb, depth, k = td.sanpo_frame(key, fr, idx[key], cfg)
            imgs.append(tg.da3_resize(rgb))
            fs.append(_focal(k))
            gts.append(depth)
        gt = np.stack(gts).astype(np.float32)
        out[f"sanpo-{kind}"] = EvalSet(f"sanpo-{kind}", np.stack(imgs), np.array(fs, np.float32), gt, (gt > 0).astype(np.uint8))
    return out


def predict_metric(net, img_u8: np.ndarray, f: float, device: Any):
    """Metres (280, 504) of one DA3-resized frame by the package's own forward (bf16 autocast, sky handling) and f / 300."""
    import torch

    x = normalize(torch.from_numpy(img_u8.transpose(2, 0, 1).copy())[None], device)[None]
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = net(x)
    return (out["depth"][0, 0].float() * (f / CANON)).cpu().numpy()


def evaluate(net, es: EvalSet, device: Any, keep_stats: bool = False) -> dict[str, Any]:
    """Per-band AbsRel / delta1 / bias (pooled, tiers 1 + 2) and the scale-failure rate of one set."""
    n = len(es)
    stats = np.zeros((n, 5, 2, bm.N_STAT))
    hist = np.zeros((5, 2, bm.HIST_N), np.int64)
    for i in range(n):
        p = predict_metric(net, es.imgs[i], float(es.f[i]), device)
        p = cv2.resize(p, (tg.LABEL_W, tg.LABEL_H), interpolation=cv2.INTER_LINEAR)
        gt, tier = es.frame(i)
        s, h = bm.frame_stats(np.clip(p, bm.PRED_MIN_M, bm.PRED_MAX_M), gt, tier)
        stats[i], hist = s, hist + h
    rows = bm.pooled_table(stats, hist[None], "all")
    fail, nf = bm.scale_failure_rate(stats)
    res = {"set": es.name, "frames": n, "bands": {nm: {k: float(v) for k, v in r.items()} for nm, r in zip(bm.BAND_NAMES, rows)},
           "fail": fail, "fail_frames": nf}
    tot = bm.pool(stats, "all").sum((0, 1))
    res["all"] = bm.summarize(tot)
    if keep_stats:
        res["_stats"], res["_hist"] = stats, hist
    return res


def pooled_absrel(res: dict, names: list[str]) -> float:
    n = sum(res["bands"][b]["n"] for b in names)
    return sum(res["bands"][b]["absrel"] * res["bands"][b]["n"] for b in names) / n if n else float("nan")


def selection_score(res: dict, sel: dict) -> float:
    """0019 AbsRel pooled over 6-20 m, plus a penalty for every near band (0-3, 3-6 m) above its raw-teacher reference."""
    far = pooled_absrel(res, [b for b in bm.BAND_NAMES if b in ("6-10", "10-20")])
    pen = sum(max(0.0, res["bands"][b]["absrel"] - sel["near_ref"][b] - sel["near_slack"]) for b in sel["near_bands"])
    return far + sel["near_penalty"] * pen


def fmt_res(res: dict) -> str:
    b = res["bands"]
    return (f"{res['set']}: " + " ".join(f"{nm} {b[nm]['absrel']:.3f}" for nm in bm.BAND_NAMES) + f" | all {res['all']['absrel']:.3f} "
            f"fail {100 * res['fail']:.1f}%")


# --------------------------------------------------------------------------------------------------------------------- training
def cosine_lr(step: int, total: int, warm: int, min_frac: float) -> float:
    if step < warm:
        return (step + 1) / warm
    t = (step - warm) / max(1, total - warm)
    return min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


def stop_reason(evals: list[tuple[int, float]], total_steps: int, patience: int = 3, frac: float = 0.2, consecutive_worse: int = 3) -> str | None:
    """Training rule (learned/README.md): stop on a stalled or worsening validation score. ``evals`` = [(step, score)] in order, lower is
    better, the step-0 evaluation of the starting weights included. Stops when
      - ``patience`` evals in a row brought no new best, or the best is older than ``frac`` of the planned steps, whichever comes first; or
      - the last ``consecutive_worse`` evals each scored worse than the one before.
    Returns the reason text, or None to go on."""
    if len(evals) < 2:
        return None
    scores = [sc for _, sc in evals]
    best_i = int(np.argmin(scores))
    since = len(evals) - 1 - best_i
    if since >= patience:
        return f"no new best for {since} evals (best {scores[best_i]:.4f} at step {evals[best_i][0]})"
    age = evals[-1][0] - evals[best_i][0]
    if best_i < len(evals) - 1 and age >= frac * total_steps:
        return f"best is {age} steps old (>= {frac:.0%} of {total_steps} planned steps; best {scores[best_i]:.4f} at step {evals[best_i][0]})"
    if len(evals) > consecutive_worse and all(scores[-i] > scores[-i - 1] for i in range(1, consecutive_worse + 1)):
        return f"{consecutive_worse} consecutive worse evals ({scores[-consecutive_worse - 1]:.4f} -> {scores[-1]:.4f})"
    return None


def param_groups(net, cfg: dict) -> list[dict]:
    o = cfg["optim"]
    enc, head, lora = [], [], []
    for n, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("backbone.") and (n.endswith(".a") or n.endswith(".b")) and cfg["model"]["lora_rank"] > 0:
            lora.append(p)
        elif n.startswith("backbone."):
            enc.append(p)
        else:
            head.append(p)
    g = []
    if enc:
        g.append({"params": enc, "lr": o["lr_encoder"], "base_lr": o["lr_encoder"], "weight_decay": o["weight_decay"]})
    if lora:
        g.append({"params": lora, "lr": cfg["model"]["lora_lr"], "base_lr": cfg["model"]["lora_lr"], "weight_decay": 0.0})
    g.append({"params": head, "lr": o["lr_head"], "base_lr": o["lr_head"], "weight_decay": o["weight_decay"]})
    return g


def save(path: Path, net, extra: dict, opt: Any = None, lora: bool = False) -> None:
    import torch

    sd = merged_state_dict(net) if lora else {k: v.detach().cpu() for k, v in net.state_dict().items()}
    blob = {"model": sd, **extra}
    if opt is not None:
        blob["opt"] = opt.state_dict()
    tmp = path.with_suffix(".tmp")
    torch.save(blob, tmp)
    os.replace(tmp, path)


def stage_train(arm: str, cfg_path: str | None, steps: int | None, resume: bool) -> None:
    import torch
    from torch.utils.data import DataLoader

    import teacher_losses as tl

    cfg = td.load_config(cfg_path, arm)
    if steps:
        cfg["train"]["steps"] = steps
    tc = cfg["train"]
    out = td.TEACHER_DIR / arm
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    dev = torch.device("cuda")
    free = torch.cuda.mem_get_info()[0] / 2**30
    log(f"[train] arm {arm}: free VRAM {free:.1f} GiB")
    if free < tc["min_free_vram_gib"]:
        raise SystemExit(f"only {free:.1f} GiB VRAM free")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])

    net = load_net(cfg, dev)
    teacher = load_net(cfg, dev)
    teacher.requires_grad_(False)
    lora_rank = cfg["model"]["lora_rank"]
    if lora_rank > 0:
        apply_lora(net, lora_rank)
        net.to(dev)
    if cfg["model"]["grad_checkpoint"]:
        enable_checkpointing(net)
    net.train()
    opt = torch.optim.AdamW(param_groups(net, cfg), betas=tuple(cfg["optim"]["betas"]))
    n_train = sum(p.numel() for g in opt.param_groups for p in g["params"])
    log(f"[train] trainable parameters {n_train / 1e6:.1f} M, batch {tc['batch_size']}, steps {tc['steps']}")

    start, best, hist_path = 0, float("inf"), out / "log.jsonl"
    if resume and (out / "last.pt").exists():
        blob = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        if "opt" in blob:
            net.load_state_dict(blob["model"]) if lora_rank == 0 else None
            opt.load_state_dict(blob["opt"])
            start, best = blob["step"], blob.get("best", best)
            log(f"[train] resumed at step {start}")
        del blob

    # validation sets: loaded once (0021 is not touched here)
    t0 = time.time()
    sets = {"0019": iphone_eval_set(cfg["data"]["val_rec"])}
    sets["train-probe"] = iphone_eval_set(cfg["data"]["train_recs"][0], tc["train_probe_frames"], True)
    sets.update(sanpo_eval_sets(cfg))
    log(f"[train] eval sets loaded in {time.time() - t0:.0f} s: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()))

    def run_eval(step: int) -> dict:
        net.eval()
        t1 = time.time()
        res = {k: evaluate(net, es, dev) for k, es in sets.items()}
        net.train()
        for r in res.values():
            log(f"[eval {step}] {fmt_res(r)}")
        score = selection_score(res["0019"], cfg["select"])
        log(f"[eval {step}] selection score {score:.4f} ({time.time() - t1:.0f} s)")
        with open(hist_path, "a") as f:
            f.write(json.dumps({"step": step, "score": score, "eval": res, "time": time.time()}) + "\n")
        return {"score": score, "res": res}

    ds = td.TeacherDataset(cfg, length=tc["steps"] * tc["batch_size"])
    sub = torch.utils.data.Subset(ds, range(start * tc["batch_size"], len(ds)))
    dl = DataLoader(sub, batch_size=tc["batch_size"], shuffle=False, num_workers=tc["workers"], prefetch_factor=4, pin_memory=True,
                    persistent_workers=False, drop_last=True)

    evals: list[tuple[int, float]] = []
    if start == 0:
        ev = run_eval(0)  # the raw teacher: must reproduce D1
        best = ev["score"]
        evals.append((0, best))
    else:
        for line in hist_path.read_text().splitlines():
            r = json.loads(line)
            if "score" in r and r["step"] <= start:
                evals.append((r["step"], r["score"]))
    stop_note = None
    lc, o = cfg["loss"], cfg["optim"]
    meter: dict[str, float] = {}
    t_step = time.time()
    step = start
    for batch in dl:
        lr_mul = cosine_lr(step, tc["steps"], o["warmup_steps"], o["min_lr_frac"])
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_mul
        x = normalize(batch["img"], dev)
        depth = batch["depth"].to(dev)
        wt = batch["wt"].to(dev)
        f = batch["f"].to(dev).view(-1, 1, 1)
        with torch.no_grad():
            lt, sky_t = forward_logdepth(teacher, x)
        lp, sky = forward_logdepth(net, x)
        valid = (depth > lc["label_min_m"]) & (wt > 0)
        lg = torch.log((depth.clamp_min(1e-3) * CANON / f))
        w = wt * valid
        l_lab, parts = tl.label_loss(lp, lg, w, lc["silog_weight"], lc["silog_lambda"], lc["min_px"])
        non_sky = (sky_t < 0.3).float()  # the package's own rule (alignment.compute_sky_mask)
        l_gm = tl.gradient_match_loss(lp, lt, non_sky, tuple(lc["gm_scales"]))
        l_sky = tl.sky_loss(sky, sky_t)
        loss = l_lab + lc["gm_weight"] * l_gm + lc["sky_weight"] * l_sky
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], o["grad_clip"])
        opt.step()
        step += 1
        for k, v in {"loss": loss, "label": l_lab, "gm": l_gm, "sky": l_sky, "l1": parts["l1"], "gn": gn}.items():
            meter[k] = meter.get(k, 0.0) + float(v)
        if step % tc["log_every"] == 0:
            dt = (time.time() - t_step) / tc["log_every"]
            t_step = time.time()
            m = {k: v / tc["log_every"] for k, v in meter.items()}
            meter = {}
            doms = np.bincount(batch["dom"].numpy(), minlength=4)
            log(f"[train] step {step}/{tc['steps']} " + " ".join(f"{k} {v:.4f}" for k, v in m.items())
                + f" lr x{lr_mul:.3f} {dt:.2f} s/step vram {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB doms {doms.tolist()}")
            if not all(math.isfinite(v) for v in m.values()):
                raise SystemExit("non-finite loss")
        if step % tc["eval_every"] == 0 or step == tc["steps"]:
            ev = run_eval(step)
            extra = {"step": step, "score": ev["score"], "arm": arm, "res": {k: {kk: vv for kk, vv in r.items() if not kk.startswith("_")} for k, r in ev["res"].items()}}
            if ev["score"] < best:
                best = ev["score"]
                save(out / "best.pt", net, extra, lora=lora_rank > 0)
                log(f"[train] new best {best:.4f} at step {step}")
            save(out / "last.pt", net, {**extra, "best": best}, opt, lora=False)
            evals.append((step, ev["score"]))
            if step >= o["warmup_steps"] and step < tc["steps"]:
                stop_note = stop_reason(evals, tc["steps"], tc.get("stop_patience", 4), tc.get("stop_frac", 0.25))
                if stop_note:
                    log(f"[train] EARLY STOP at step {step}: {stop_note}")
                    with open(hist_path, "a") as f:
                        f.write(json.dumps({"step": step, "stop": stop_note}) + "\n")
                    break
        if step >= tc["steps"]:
            break
    # last.pt: weights only (the optimizer state is 2x the model)
    blob = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    blob.pop("opt", None)
    torch.save(blob, out / "last.tmp")
    os.replace(out / "last.tmp", out / "last.pt")
    log(f"[train] done, best selection score {best:.4f}" + (f", early stop: {stop_note}" if stop_note else ""))


def stage_eval(arm: str | None, ckpt: str, sets_: list[str], cfg_path: str | None, tag: str) -> None:
    import torch

    cfg = td.load_config(cfg_path, arm)
    dev = torch.device("cuda")
    net = load_net(cfg, dev, ckpt)
    res = {}
    for s in sets_:
        if s == "sanpo":
            for name, es in sanpo_eval_sets(cfg).items():
                res[name] = evaluate(net, es, dev, keep_stats=True)
        elif s == "train":
            res["train-probe"] = evaluate(net, iphone_eval_set(cfg["data"]["train_recs"][0], cfg["train"]["train_probe_frames"], True), dev, keep_stats=True)
        else:
            res[s] = evaluate(net, iphone_eval_set(s), dev, keep_stats=True)
    outd = td.TEACHER_DIR / "eval"
    outd.mkdir(parents=True, exist_ok=True)
    for k, r in res.items():
        log(f"[eval {tag}] {fmt_res(r)}")
        np.savez_compressed(outd / f"{tag}__{k}.npz", stats=r["_stats"], hist=r["_hist"])
    (outd / f"{tag}.json").write_text(json.dumps({k: {kk: vv for kk, vv in r.items() if not kk.startswith("_")} for k, r in res.items()}, indent=1))


def stage_report() -> None:
    """Curves of every arm (teacher/<arm>/log.jsonl) and the test tables -> teacher/report.md (+ curves.png when matplotlib is there)."""
    lines = ["# D2 teacher fine-tune: curves (generated by `train_teacher.py report`)", ""]
    curves: dict[str, list] = {}
    for arm in ("A", "B"):
        lp = td.TEACHER_DIR / arm / "log.jsonl"
        if not lp.exists():
            continue
        all_rows = [json.loads(x) for x in lp.read_text().splitlines()]
        rows = [r for r in all_rows if "eval" in r]
        curves[arm] = rows
        stops = [r["stop"] for r in all_rows if "stop" in r]
        lines += [f"## Arm {arm}: 0019 AbsRel per band, failure rate, other sets (all-band AbsRel), selection score", "",
                  "| step | 0-3 | 3-6 | 6-10 | 10-20 | 20-30 | fail % | train probe | SANPO chest | SANPO head | SANPO synth | score |", "|" + "---|" * 12]
        for r in rows:
            e = r["eval"]
            b = e["0019"]["bands"]
            lines.append(f"| {r['step']} | " + " | ".join(f"{b[nm]['absrel']:.3f}" for nm in bm.BAND_NAMES) + f" | {100 * e['0019']['fail']:.1f} | "
                         f"{e['train-probe']['all']['absrel']:.3f} | " + " | ".join(f"{e[k]['all']['absrel']:.3f}" for k in ("sanpo-real_chest", "sanpo-real_head", "sanpo-synthetic"))
                         + f" | {r['score']:.4f} |")
        lines.append(f"Early stop: {stops[-1]}" if stops else "Early stop: none logged.")
        lines.append("")
    (td.TEACHER_DIR / "report.md").write_text("\n".join(lines))
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 4, figsize=(18, 4))
        for arm, rows in curves.items():
            st = [r["step"] for r in rows]
            for a, (title, fn) in zip(ax, [("0019 AbsRel 6-10 m", lambda e: e["0019"]["bands"]["6-10"]["absrel"]), ("0019 AbsRel 10-20 m", lambda e: e["0019"]["bands"]["10-20"]["absrel"]),
                                          ("0019 AbsRel 0-3 / 3-6 m (solid / dashed)", None), ("SANPO real chest AbsRel (all bands)", lambda e: e["sanpo-real_chest"]["all"]["absrel"])]):
                if fn is None:
                    a.plot(st, [r["eval"]["0019"]["bands"]["0-3"]["absrel"] for r in rows], label=f"{arm} 0-3")
                    a.plot(st, [r["eval"]["0019"]["bands"]["3-6"]["absrel"] for r in rows], "--", label=f"{arm} 3-6")
                else:
                    a.plot(st, [fn(r["eval"]) for r in rows], label=arm)
                a.set_title(title)
                a.set_xlabel("step")
                a.legend()
        fig.tight_layout()
        fig.savefig(td.TEACHER_DIR / "curves.png", dpi=110)
    except Exception as ex:  # noqa: BLE001
        log(f"[report] no plot: {ex}")
    log(f"[report] {td.TEACHER_DIR / 'report.md'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("cache")
    c.add_argument("--rec", nargs="*", default=["0014", "0018", "0019", "0021"])
    t = sp.add_parser("train")
    t.add_argument("--arm", required=True)
    t.add_argument("--steps", type=int)
    t.add_argument("--resume", action="store_true")
    e = sp.add_parser("eval")
    e.add_argument("--ckpt", default="raw")
    e.add_argument("--arm")
    e.add_argument("--sets", nargs="+", default=["0019"])
    e.add_argument("--tag", default="raw")
    sp.add_parser("report")
    te = sp.add_parser("test")
    te.add_argument("--arm", required=True)
    for p in (c, t, e, te):
        p.add_argument("--config")
    a = ap.parse_args()
    if a.cmd == "cache":
        cfg = td.load_config(a.config)
        td.build_iphone_cache(cfg, a.rec, log)
        td.build_sanpo_index(log=log)
    elif a.cmd == "report":
        stage_report()
    elif a.cmd == "train":
        stage_train(a.arm, a.config, a.steps, a.resume)
    elif a.cmd == "eval":
        stage_eval(a.arm, a.ckpt, a.sets, a.config, a.tag)
    elif a.cmd == "test":
        ck = str(td.TEACHER_DIR / a.arm / "best.pt")
        stage_eval(a.arm, ck, ["0021", "0019"], a.config, f"test-{a.arm}")


if __name__ == "__main__":
    main()
