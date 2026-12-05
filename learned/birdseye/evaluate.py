"""Evaluate the bird's-eye refiner against the online map on dataset shards (v26.4.5).

    learned/birdseye/run.sh evaluate.py --data /birdseye/ds-v1 --weights /hackeye-models/BirdsEye-HackEye26.4.5-736.pt [--splits val test]

Per split and per recording, per distance band and for both maps: object precision / recall / IoU, surface agreement,
``labUnknownShare`` (the semantics of ``engine.reference.map_band_scores``, from counts), and the reference-known object IoU
(over every cell the reference knows; a lab-unknown cell counts as "not object"). The online map is the current-frame kind
channels of the input. Also the cost: parameters, GFLOPs per map, ms per map on the GPU and on the CPU.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from engine.birdseye import net as bm  # noqa: E402

Arr = np.ndarray[Any, Any]
BATCH = 32


def manifest_splits(root: Path) -> dict[str, list[str]]:
    """``{split: [recording, ...]}`` of a dataset directory: its manifest's ``splits`` when it has one, else every shard
    in ``train``."""
    path = root / "manifest.json"
    if path.exists():
        doc = json.loads(path.read_text())
        sp = doc.get("splits") or doc.get("split") or {}
        return {k: [str(r) for r in v] for k, v in sp.items()}
    return {"train": sorted(p.stem for p in root.glob("*.npz"))}


def load_shard(root: Path, name: str) -> tuple[Arr, Arr]:
    """``(x uint8 (N, C, H, W), y uint8 (N, H, W))`` of one recording's shard."""
    with np.load(root / f"{name}.npz", allow_pickle=False) as z:
        return z["x"], z["y"]


def shard_len(root: Path, name: str) -> int:
    with np.load(root / f"{name}.npz", allow_pickle=False) as z:
        return int(len(z["t"]))


def online_kind(x: Arr) -> Arr:
    """The online map's kind (255 / 1 / 2) of the current frame from the one-hot kind channels (unknown, surface, object)."""
    k = np.argmax(x[:, :3], axis=1)
    out: Arr = np.array([bm.UNKNOWN, bm.SURFACE, bm.OBJECT], dtype=np.uint8)[k]
    return out


@torch.no_grad()
def predict(net: bm.BirdsEyeNet, x: Arr, device: torch.device, batch: int = BATCH) -> Iterator[tuple[Arr, Arr]]:
    """``(p_known, p_obj)`` float32 ``(b, H, W)`` per batch of a shard's inputs."""
    net.eval()
    for i in range(0, len(x), batch):
        xb = bm.to_input(torch.from_numpy(x[i : i + batch]).to(device))
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = net(xb)
        pk, po = bm.probabilities(logits.float())
        yield pk.cpu().numpy(), po.cpu().numpy()


def collect(
    net: bm.BirdsEyeNet, root: Path, names: Iterable[str], device: torch.device, bands: Sequence[float] = bm.BANDS_M
) -> tuple[dict[str, Arr], dict[str, Arr]]:
    """Per recording: the online confusion ``(bands, 3, 3)`` and the probability histograms ``(bands, 3, bins, bins)``."""
    fwd, _ = bm.ego_axes()
    band = bm.band_index(fwd, bands)
    nb = len(bands) - 1
    online: dict[str, Arr] = {}
    hists: dict[str, Arr] = {}
    for name in names:
        x, y = load_shard(root, name)
        conf = np.zeros((nb, 3, 3), dtype=np.int64)
        hist = np.zeros((nb, 3, bm.BINS, bm.BINS), dtype=np.int64)
        for k, (pk, po) in enumerate(predict(net, x, device)):
            sl = slice(k * BATCH, k * BATCH + len(pk))
            conf += bm.confusion_by_band(online_kind(x[sl]), y[sl], band, nb)
            hist += bm.count_histograms(pk, po, y[sl], band, nb)
        online[name], hists[name] = conf, hist
    return online, hists


def refined_confusion(hist: Arr, thresholds: dict[str, Any]) -> Arr:
    return np.stack(
        [bm.confusion_at(hist[b], thresholds["tauKnown"][b], thresholds["tauObj"][b]) for b in range(hist.shape[0])]
    )


def table(
    online: Arr, refined: Arr, bands: Sequence[float] = bm.BANDS_M
) -> list[dict[str, Any]]:
    rows = []
    for b in range(online.shape[0]):
        rows.append(
            {
                "band": f"{bands[b]:g}-{bands[b + 1]:g}",
                "online": bm.scores_from_confusion(online[b]),
                "refined": bm.scores_from_confusion(refined[b]),
            }
        )
    return rows


def _f(v: float | None) -> str:
    return "  -  " if v is None else f"{v:5.3f}"


def format_table(title: str, rows: list[dict[str, Any]]) -> str:
    keys = ("objPrecision", "objRecall", "objIoU", "surfaceAgree", "labUnknownShare", "refKnownObjIoU")
    out = [title, f"{'band':>6} {'map':>8} " + " ".join(f"{k:>15}" for k in keys)]
    for r in rows:
        for which in ("online", "refined"):
            out.append(f"{r['band']:>6} {which:>8} " + " ".join(f"{_f(r[which][k]):>15}" for k in keys))
    return "\n".join(out)


def cost(net: bm.BirdsEyeNet, gpu: bool = True, runs: int = 30) -> dict[str, Any]:
    """Parameters, GFLOPs per map (2 x MACs of the convolutions) and ms per map (batch 1) on the GPU and on the CPU."""
    from torch.utils.flop_counter import FlopCounterMode

    net = net.eval().cpu()
    x = torch.zeros(1, bm.IN_CH, bm.SIZE, bm.SIZE)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        net(x)
    out: dict[str, Any] = {"params": net.n_params(), "gflops": round(fc.get_total_flops() / 1e9, 3)}

    def timed(dev: torch.device, n: int) -> float:
        m, xx = net.to(dev), x.to(dev)
        with torch.no_grad():
            for _ in range(3):
                m(xx)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                m(xx)
            if dev.type == "cuda":
                torch.cuda.synchronize()
        return round((time.perf_counter() - t0) / n * 1000, 2)

    out["msCpu"] = timed(torch.device("cpu"), max(3, runs // 3))
    out["cpuThreads"] = torch.get_num_threads()
    if gpu and torch.cuda.is_available():
        out["msGpu"] = timed(torch.device("cuda"), runs)
    net.cpu()
    return out


def evaluate(
    net: bm.BirdsEyeNet, thresholds: dict[str, Any], root: Path, splits: dict[str, list[str]], which: Sequence[str],
    device: torch.device,
) -> dict[str, Any]:
    doc: dict[str, Any] = {}
    for split in which:
        names = splits.get(split, [])
        if not names:
            continue
        online, hists = collect(net, root, names, device)
        per: dict[str, Any] = {}
        for name in names:
            per[name] = table(online[name], refined_confusion(hists[name], thresholds))
        all_online = np.sum(list(online.values()), axis=0)
        all_ref = np.sum([refined_confusion(h, thresholds) for h in hists.values()], axis=0)
        doc[split] = {"all": table(all_online, all_ref), "recordings": per}
    return doc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--out", default=None, help="write the JSON document here")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    net, thr = bm.load_checkpoint(Path(args.weights), dev)
    root = Path(args.data)
    doc = evaluate(net, thr, root, manifest_splits(root), args.splits, dev)
    doc["thresholds"] = thr
    doc["cost"] = cost(net)
    for split in args.splits:
        if split not in doc:
            continue
        print(format_table(f"== {split} (all recordings)", doc[split]["all"]))
        for name, rows in doc[split]["recordings"].items():
            print(format_table(f"-- {split} {name}", rows))
    print(json.dumps({"thresholds": thr, "cost": doc["cost"]}))
    if args.out:
        Path(args.out).write_text(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
