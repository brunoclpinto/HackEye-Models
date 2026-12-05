"""Train the perception student (v26.4.2): seg distillation + curated masks + reference depth.

    learned/student/run.sh train.py --data /student/ds1 --name s1 [--epochs 3] [--batch 4]

Both heads on 1280x736 landscape (70 %) and 736x1280 portrait windows (30 %, one orientation per batch). Seg: KL + CE
against the frozen teacher on every frame and CE on the curated masks (backbone / seg head LR 1e-5; the backbone and seg head
are frozen for the first ``--freeze-epochs`` epochs while the depth head warms up). Depth: scale-invariant log loss + L1
on the log range with the dataset's range-band weights, LR 1e-3. AMP bf16, cosine LR with warm-up, resumable
(``<out>/<name>/last.pt``). Writes ``log.jsonl`` and ``weights.pt`` next to it.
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

sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from engine.student import data, labels, losses, model  # noqa: E402


def lr_scale(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def band_weight_map(rng: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Per-pixel weight of a range tensor from the per-band weights ``w``."""
    edges = torch.tensor(labels.BAND_EDGES_M[1:-1], device=rng.device)
    idx = torch.bucketize(rng, edges).clamp(max=len(w) - 1)
    return w[idx]


def parse_size(spec: str) -> tuple[int, int] | None:
    """``"1024x576"`` -> ``(1024, 576)`` (the landscape input of a lower-resolution student; ``""`` = the dataset's own)."""
    if not spec:
        return None
    w, h = (int(v) for v in spec.lower().split("x"))
    return w, h


def to_student_size(
    img: torch.Tensor, rng: torch.Tensor, seg_gt: torch.Tensor, size: tuple[int, int] | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resample a native batch to the student's input: the image with area interpolation, the 1/4-grid targets (range, curated
    mask) nearest onto the new 1/4 grid. ``size`` is the landscape ``(w, h)``; a portrait batch is transposed. No-op for None."""
    if size is None:
        return img, rng, seg_gt
    w, h = size if img.shape[-1] >= img.shape[-2] else (size[1], size[0])
    img = functional.interpolate(img, size=(h, w), mode="area")
    grid = (h // 4, w // 4)
    rng = functional.interpolate(rng, size=grid, mode="nearest")
    seg_gt = functional.interpolate(seg_gt[:, None].float(), size=grid, mode="nearest")[:, 0].long()
    return img, rng, seg_gt


def train(args: argparse.Namespace, base_factory: Any = None) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    root = Path(args.data)
    ds = data.StudentDataset(root, "train")
    if len(ds) == 0:
        raise SystemExit("no training items")
    meta = ds.meta
    bw = torch.tensor(meta["bandWeights"], dtype=torch.float32, device=dev)
    make = base_factory or (lambda: model.load_base(args.teacher))
    base = make()
    if args.base_width != 1.0:  # a narrowed student (v26.4.9): same architecture, another width multiplier
        base = model.make_narrow_base(base, args.base_width)
    student = model.Student(base, args.depth_width).to(dev)
    if args.init:
        ck0 = torch.load(args.init, map_location="cpu", weights_only=False)
        got, tot = model.slice_init(student, ck0["state"])
        print(f"init from {args.init}: {got}/{tot} tensors", flush=True)
    size = parse_size(args.size)
    teacher = make().to(dev).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    groups = student.param_groups(args.lr_backbone, args.lr_seg, args.lr_depth)
    base_lrs = [g["lr"] for g in groups]
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    sampler = data.OrientedBatchSampler(len(ds), args.batch, args.p_portrait, args.seed)
    loader = DataLoader(
        ds, batch_sampler=sampler, num_workers=args.workers, persistent_workers=args.workers > 0, pin_memory=dev.type == "cuda"
    )
    steps_per_epoch = len(sampler)
    total = args.max_steps if args.max_steps else steps_per_epoch * args.epochs
    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    step = 0
    last = out / "last.pt"
    if args.resume and last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        student.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        step = int(ck["step"])
        sampler.epoch = int(ck["epoch"])
        print(f"resumed {last} at step {step}", flush=True)
    log = (out / "log.jsonl").open("a")
    amp = torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=args.amp)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"train items {len(ds)}, batch {args.batch}, {steps_per_epoch} steps/epoch, {total} steps", flush=True)
    t_prev = time.perf_counter()
    step_times: list[float] = []
    ema = {"loss": 0.0}
    done = False
    while not done:
        epoch = sampler.epoch
        frozen = epoch < args.freeze_epochs
        student.freeze_base(frozen)
        student.train()
        if frozen:
            student.base.eval()
        for batch in loader:
            if step >= total:
                done = True
                break
            for g, b in zip(opt.param_groups, base_lrs, strict=True):
                g["lr"] = b * lr_scale(step, total, args.warmup)
            img = batch["image"].to(dev, non_blocking=True).float() / 255.0
            if args.jitter > 0:  # photometric: brightness / contrast per image
                k = torch.empty(img.shape[0], 1, 1, 1, device=dev)
                img = (img - 0.5) * (1 + (k.uniform_(-1, 1) * args.jitter)) + 0.5
                img = (img + torch.empty_like(k).uniform_(-1, 1) * args.jitter * 0.5).clamp(0, 1)
            rng = batch["range"].to(dev)
            seg_gt = batch["seg"].to(dev)
            img_s, rng, seg_gt = to_student_size(img, rng, seg_gt, size)
            with amp:
                seg, depth = student(img_s)
                parts: dict[str, torch.Tensor] = {}
                valid = rng > 0
                parts["depth"] = args.depth_weight * losses.depth_loss(
                    depth[:, 0], rng[:, 0], valid[:, 0], band_weight_map(rng[:, 0], bw), args.lam
                )
                if not frozen:
                    with torch.no_grad():
                        t_seg = teacher(img)  # the teacher sees the native frame; its logits go onto the student's grid
                    if t_seg.shape[-2:] != seg.shape[-2:]:
                        t_seg = functional.interpolate(t_seg.float(), size=seg.shape[-2:], mode="bilinear", align_corners=False)
                    parts["distill"] = args.seg_weight * losses.seg_distill_loss(seg, t_seg)
                    parts["gt"] = args.gt_weight * losses.seg_gt_loss(seg, seg_gt)
                loss = sum(parts.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), args.clip)
            opt.step()
            step += 1
            if dev.type == "cuda":
                torch.cuda.synchronize()
            now = time.perf_counter()
            step_times.append(now - t_prev)
            t_prev = now
            ema["loss"] = float(loss) if step == 1 else 0.98 * ema["loss"] + 0.02 * float(loss)
            rec = {
                "step": step,
                "epoch": epoch,
                "orient": batch["image"].shape[-1] < batch["image"].shape[-2],
                "loss": round(float(loss), 4),
                "ema": round(ema["loss"], 4),
                **{k: round(float(v), 4) for k, v in parts.items()},
                "sec": round(step_times[-1], 3),
                "lr": [round(g["lr"], 8) for g in opt.param_groups],
            }
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if step % args.log_every == 0 or step == total:
                print(json.dumps(rec), flush=True)
            if step % args.save_every == 0:
                save_last(last, student, opt, step, sampler.epoch, args.base_width)
        else:
            if step >= total:
                done = True
    save_last(last, student, opt, step, sampler.epoch, args.base_width)
    model.save_weights(student, str(out / "weights.pt"), {
        "teacher": args.teacher, "step": step, "baseWidth": args.base_width if args.base_width != 1.0 else None,
        "inputSize": list(size) if size else None})
    peak = torch.cuda.max_memory_allocated() / 2**30 if dev.type == "cuda" else 0.0
    steady = step_times[2:] or step_times
    summary = {"steps": step, "secPerStep": round(float(np.mean(steady)), 3), "peakVramGiB": round(peak, 2), "out": str(out)}
    print(json.dumps(summary), flush=True)
    return summary


def save_last(
    path: Path, student: model.Student, opt: torch.optim.Optimizer, step: int, epoch: int, args_width: float = 1.0
) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"state": student.state_dict(), "opt": opt.state_dict(), "step": step, "epoch": epoch,
                "depthWidth": student.depth_head.width,
                "baseWidth": args_width if args_width != 1.0 else None}, tmp)
    tmp.replace(path)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="/student/runs")
    ap.add_argument("--teacher", default="/hackeye-models/Yolo26m-sem-HackEye26.1-48-1280.pt")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke runs)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", dest="amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--lr-backbone", type=float, default=1e-5)
    ap.add_argument("--lr-seg", type=float, default=1e-5)
    ap.add_argument("--lr-depth", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--freeze-epochs", type=int, default=1)
    ap.add_argument("--p-portrait", type=float, default=0.3)
    ap.add_argument("--base-width", type=float, default=1.0, help="width multiplier of the backbone / neck (1.0 = the release's)")
    ap.add_argument("--init", default=None, help="student weights to slice-initialise from (leading channels)")
    ap.add_argument("--size", default="", help="student input WxH (landscape), e.g. 1024x576; data and teacher stay native")
    ap.add_argument("--depth-width", type=int, default=64)
    ap.add_argument("--depth-weight", type=float, default=1.0)
    ap.add_argument("--seg-weight", type=float, default=1.0)
    ap.add_argument("--gt-weight", type=float, default=1.0)
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--jitter", type=float, default=0.15)
    ap.add_argument("--clip", type=float, default=5.0)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main() -> None:
    train(parser().parse_args())


if __name__ == "__main__":
    main()
