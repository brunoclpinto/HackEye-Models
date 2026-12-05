"""Train the bird's-eye refiner (v26.4.5): a small U-Net over the online map, labelled by the hindsight map.

    learned/birdseye/run.sh train.py --data /birdseye/ds-v1 --name b1 [--epochs 20] [--batch 32]

Loss: cross-entropy of the kind head (surface vs object) on the cells the reference knows, with a per-band class weight of
1 / sqrt(frequency) (mean 1 per band), plus BCE of the ``known`` head on all cells. AdamW, cosine LR with warm-up, bf16,
left-right flip. Shards are streamed in groups of ``--group`` recordings (shuffled within the group) so the dataset never
has to fit in memory. Writes ``<out>/<name>/{log.jsonl, last.pt, best.pt}`` (``best`` = lowest validation loss) and, at the
end, ``weights.pt`` (the best state + the thresholds chosen on val per band) and ``report.json``. Resumable (``--resume``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402, N812

import evaluate as ev  # noqa: E402
from engine.birdseye import net as bm  # noqa: E402


SURFACE_SLACK = 0.01  # the gate allows the refined surface agreement to be at most 0.01 below the online map's


def lr_scale(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def class_weights(root: Path, names: list[str], n_bands: int = len(bm.BANDS_M) - 1) -> np.ndarray[Any, Any]:
    """``(n_bands, 2)`` weights (surface, object) = 1 / sqrt(frequency among the reference-known cells of the band), normalised
    to mean 1 over the band's cells."""
    fwd, _ = bm.ego_axes()
    band = bm.band_index(fwd)
    counts = np.zeros((n_bands, 2))
    for name in names:
        _, y = ev.load_shard(root, name)
        for b in range(n_bands):
            yb = y[:, band == b]
            counts[b] += [(yb == bm.SURFACE).sum(), (yb == bm.OBJECT).sum()]
    freq = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    w = 1.0 / np.sqrt(np.maximum(freq, 1e-4))
    out: np.ndarray[Any, Any] = w / np.maximum((w * freq).sum(axis=1, keepdims=True), 1e-9)
    return out


def batches(
    root: Path, names: list[str], batch: int, group: int, rng: np.random.Generator, flip: bool
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """One epoch: shards in random order, ``group`` at a time, shuffled within the group; the last short batch of a group
    is dropped."""
    order = list(rng.permutation(len(names)))
    for g in range(0, len(order), group):
        xs, ys = [], []
        for j in order[g : g + group]:
            x, y = ev.load_shard(root, names[j])
            xs.append(x[:, : bm.STACK_CH])
            ys.append(y)
        x_all, y_all = np.concatenate(xs), np.concatenate(ys)
        del xs, ys
        perm = rng.permutation(len(x_all))
        for i in range(0, len(perm) - batch + 1, batch):
            idx = np.sort(perm[i : i + batch])
            xb, yb = torch.from_numpy(x_all[idx]), torch.from_numpy(y_all[idx])
            if flip:
                f = torch.from_numpy(rng.random(len(idx)) < 0.5)
                xb = torch.where(f[:, None, None, None], xb.flip(-1), xb)
                yb = torch.where(f[:, None, None], yb.flip(-1), yb)
            yield xb, yb


def loss_fn(logits: torch.Tensor, y: torch.Tensor, band: torch.Tensor, w: torch.Tensor, known_weight: float) -> dict[str, torch.Tensor]:
    """``{"loss", "kind", "known"}``. ``y`` uint8 (B, H, W) 255 / 1 / 2; ``band`` (H, W) long (-1 outside); ``w`` (bands, 2)."""
    known = y != bm.UNKNOWN
    target = (y == bm.OBJECT).long()
    ce = F.cross_entropy(logits[:, :2].float(), target, reduction="none")
    wb = w[band.clamp(min=0)]  # (H, W, 2)
    wpix = torch.where(target.bool(), wb[..., 1], wb[..., 0]) * (band >= 0)
    kind = (ce * wpix * known).sum() / known.sum().clamp(min=1)
    bce = F.binary_cross_entropy_with_logits(logits[:, 2].float(), known.float())
    return {"loss": kind + known_weight * bce, "kind": kind.detach(), "known": bce.detach()}


@torch.no_grad()
def val_loss(net: bm.BirdsEyeNet, root: Path, names: list[str], dev: torch.device, band: torch.Tensor, w: torch.Tensor, kw: float) -> float:
    tot, n = 0.0, 0
    net.eval()
    for name in names:
        x, y = ev.load_shard(root, name)
        for i in range(0, len(x), 32):
            xb = bm.to_input(torch.from_numpy(x[i : i + 32]).to(dev))
            yb = torch.from_numpy(y[i : i + 32]).to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lg = net(xb)
            tot += float(loss_fn(lg, yb, band, w, kw)["loss"]) * len(xb)
            n += len(xb)
    return tot / max(n, 1)


def select_thresholds(net: bm.BirdsEyeNet, root: Path, va: list[str], dev: torch.device) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Per-band thresholds on the validation recordings: every recording must keep the online map's surface agreement
    (within ``SURFACE_SLACK``, the gate's tolerance) and reference-known object IoU; the object IoU of all of them is maximised."""
    online, hists = ev.collect(net, root, va, dev)
    return bm.choose_thresholds(
        [hists[n] for n in va],
        [[bm.scores_from_confusion(online[n][b]) for b in range(online[n].shape[0])] for n in va],
        slack=SURFACE_SLACK,
    )


def train(args: argparse.Namespace) -> dict[str, Any]:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = torch.device(args.device)
    root = Path(args.data)
    splits = ev.manifest_splits(root)
    tr, va = splits.get("train", []), splits.get("val", [])
    if not tr:
        raise SystemExit("no training shards")
    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    fwd, _ = bm.ego_axes()
    band = torch.from_numpy(bm.band_index(fwd)).to(dev)
    w = torch.from_numpy(class_weights(root, tr)).float().to(dev)
    net = bm.BirdsEyeNet(widths=args.widths).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n_train = sum(ev.shard_len(root, n) for n in tr)
    steps_per_epoch = max(1, n_train // args.batch)
    total = args.max_steps or steps_per_epoch * args.epochs
    step, epoch, best = 0, 0, float("inf")
    last = out / "last.pt"
    if args.resume and last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        step, epoch, best = int(ck["step"]), int(ck["epoch"]), float(ck["best"])
        print(f"resumed {last} at epoch {epoch} step {step}", flush=True)
    log = (out / "log.jsonl").open("a")
    print(f"params {net.n_params()}  train {len(tr)} shards  val {len(va)}  steps/epoch {steps_per_epoch}  total {total}", flush=True)
    t0 = time.time()
    while step < total and epoch < args.epochs:
        net.train()
        agg = {"loss": 0.0, "kind": 0.0, "known": 0.0}
        n = 0
        for xb, yb in batches(root, tr, args.batch, args.group, rng, flip=True):
            for g in opt.param_groups:
                g["lr"] = args.lr * lr_scale(step, total, args.warmup)
            xb, yb = xb.to(dev, non_blocking=True), yb.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = net(bm.to_input(xb))
            ls = loss_fn(logits, yb, band, w, args.known_weight)
            opt.zero_grad(set_to_none=True)
            ls["loss"].backward()  # type: ignore[no-untyped-call]
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            for k in agg:
                agg[k] += float(ls[k])
            n += 1
            step += 1
            if step >= total:
                break
        epoch += 1
        vl = val_loss(net, root, va, dev, band, w, args.known_weight) if va else float("nan")
        rec = {"epoch": epoch, "step": step, **{k: round(v / max(n, 1), 5) for k, v in agg.items()}, "valLoss": round(vl, 5),
               "seconds": round(time.time() - t0)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)
        if not va or vl < best:
            best = vl if va else best
            torch.save({"state": net.state_dict(), "config": net.config()}, out / "best.pt")
        torch.save({"state": net.state_dict(), "opt": opt.state_dict(), "step": step, "epoch": epoch, "best": best}, last)
    # release: the best state + thresholds chosen on val
    ck = torch.load(out / "best.pt", map_location=dev, weights_only=False)
    net.load_state_dict(ck["state"])
    thr = bm.default_thresholds()
    info: list[dict[str, Any]] = []
    if va:
        thr, info = select_thresholds(net, root, va, dev)
    sha = bm.save_checkpoint(out / "weights.pt", net, thr, {"epochs": epoch, "bestValLoss": best, "thresholdInfo": info})
    report = {"thresholds": thr, "thresholdInfo": info, "bestValLoss": best, "epochs": epoch, "sha256": sha, "params": net.n_params()}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report), flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="/birdseye/runs")
    ap.add_argument("--name", default="b1")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--widths", type=int, nargs="+", default=list(bm.WIDTHS))
    ap.add_argument("--group", type=int, default=3, help="shards held in memory at once")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--known-weight", type=float, default=0.5)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--thresholds-only", default=None, help="weights.pt: re-choose the thresholds on val and rewrite it")
    args = ap.parse_args()
    if args.thresholds_only:
        path, dev = Path(args.thresholds_only), torch.device(args.device)
        net, _ = bm.load_checkpoint(path, dev)
        thr, info = select_thresholds(net, Path(args.data), ev.manifest_splits(Path(args.data)).get("val", []), dev)
        sha = bm.save_checkpoint(path, net, thr, {"thresholdInfo": info})
        print(json.dumps({"thresholds": thr, "thresholdInfo": info, "sha256": sha}))
        return 0
    train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
