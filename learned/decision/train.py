"""v26.4.8 S2: train the decision head (GPU one-off container, ``learned/decision/run.sh --gpu train.py``).

1. **Distil** on the danger rows of the train recordings (``rows-v1/lab``): the rules' beep (``yCollision``) and speak (``ySpeak``)
   are the targets, the course label (``cCourse``) an auxiliary output. torch, best epoch by validation loss.
2. **Fine-tune on the reviews, leave one fixture out** (``rows-v1/reviews.npz``): one model per held-out fixture, trained on the
   other fixtures' review rows (+ a rehearsal sample of the distillation rows), plus a final model on all of them.
   The thresholds of every model come from the validation recordings and the review rows it trained on, never its held-out fixture.
3. Save: ``<out>/{distilled,final,fold-<fixture>}.pt``, ``report.json``; the release ``final`` to ``--release`` (default ``<out>/Decision.pt``; an explicit ``--release`` refuses to overwrite), and next to it the
   distilled weights, the rehearsal sample and the report (fold scores) the Lab's Retrain and ``GET /api/decision`` read.

    learned/decision/run.sh --gpu train.py [--rows /decision/rows-v1] [--out /decision/runs/d1] [--release /hackeye-models/Decision-HackEye<version>.pt]
"""

from __future__ import annotations

import argparse
import shutil
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))
sys.path.insert(0, str(HERE))
from engine.decision import fit  # noqa: E402
from engine.decision import tuning as tu  # noqa: E402
from engine.decision.features import N_INPUT, model_input  # noqa: E402

VERSION = "v26.4.8"


def load_lab(rows: Path) -> dict[str, dict[str, np.ndarray]]:
    """The danger rows of the Lab recordings by split (``train`` / ``val`` / ``test``)."""
    by: dict[str, list[dict[str, np.ndarray]]] = {}
    for p in sorted((rows / "lab").glob("*.npz")):
        a = tu.load_npz(p)
        if len(a["X"]) == 0:
            continue
        split = str(a["split"][0])
        by.setdefault(split, []).append(tu.danger(a))
    return {k: tu.stack(v) for k, v in by.items()}


def distill(
    tr: dict[str, np.ndarray],
    va: dict[str, np.ndarray],
    mu: np.ndarray,
    sd: np.ndarray,
    *,
    epochs: int,
    device: str,
    seed: int,
    batch: int = 2048,
    lr: float = 2e-3,
    hidden: tuple[int, ...] = fit.HIDDEN,
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    """Train the MLP with torch on ``device`` and return numpy params (the best epoch by validation loss) and the log."""
    import torch

    torch.manual_seed(seed)
    dims = (N_INPUT, *hidden, 3)
    layers: list[Any] = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:], strict=True)):
        layers.append(torch.nn.Linear(a, b))
        if i < len(dims) - 2:
            layers.append(torch.nn.ReLU())
    net = torch.nn.Sequential(*layers).to(device)

    def tensors(d: dict[str, np.ndarray]) -> tuple[Any, Any, Any]:
        y, m = tu.lab_targets(d)
        x = model_input(d["X"], mu, sd)
        return (torch.from_numpy(t).to(device) for t in (x, y, m))  # type: ignore[return-value]

    xt, yt, mt = tensors(tr)
    xv, yv, mv = tensors(va)

    def loss_of(logit: Any, y: Any, m: Any) -> Any:
        bce = torch.nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none")
        return ((bce * m).sum(0) / m.sum(0).clamp(min=1.0)).mean()

    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, log = float("inf"), None, []
    n = len(xt)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=g).to(device)
        tot = 0.0
        for s in range(0, n, batch):
            idx = perm[s : s + batch]
            opt.zero_grad()
            loss = loss_of(net(xt[idx]), yt[idx], mt[idx])
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        net.eval()
        with torch.no_grad():
            vl = float(loss_of(net(xv), yv, mv))
        log.append({"epoch": ep + 1, "train": tot / n, "val": vl})
        print(f"  epoch {ep + 1:3d} train {tot / n:.4f} val {vl:.4f}", flush=True)
        if vl < best:
            best, best_state = vl, [p.detach().cpu().numpy().copy() for p in net.parameters()]
    assert best_state is not None
    ws = [best_state[i].T.astype(np.float32) for i in range(0, len(best_state), 2)]
    bs = [best_state[i].astype(np.float32) for i in range(1, len(best_state), 2)]
    return {"w": ws, "b": bs}, log


def val_report(head: Any, va: dict[str, np.ndarray]) -> dict[str, float]:
    """Agreement of the head with the rules (and the course label) on the validation recordings' danger rows."""
    p = head.probs(va["X"])
    beep, speak = p[:, 0] >= head.thresholds["beep"], p[:, 1] >= head.thresholds["speak"]
    out = {
        "rows": float(len(va["X"])),
        "beepF1VsRule": tu.f1(beep, va["yCollision"] == 1),
        "beepRuleRate": float((va["yCollision"] == 1).mean()),
        "beepLearnedRate": float(beep.mean()),
        "speakF1VsRule": tu.f1(speak, va["ySpeak"] == 1),
        "speakRuleRate": float((va["ySpeak"] == 1).mean()),
        "speakLearnedRate": float(speak.mean()),
    }
    known = va["cCourse"] >= 0
    if known.sum() and (va["cCourse"][known] == 1).any():
        out["courseKnown"] = float(known.sum())
        out["beepF1VsCourse"] = tu.f1(beep[known], va["cCourse"][known] == 1)
        out["ruleF1VsCourse"] = tu.f1(va["yCollision"][known] == 1, va["cCourse"][known] == 1)
    return out


def held_out(a: dict[str, np.ndarray], head: Any) -> dict[str, int]:
    """The rule's and the head's row-level tally on a fixture's review rows (``rule*`` from the rows' own rule targets)."""
    beep, speak = tu.decisions(head, a["X"])
    out = tu.review_counts(a, beep, speak)
    rule = tu.review_counts(a, a["yCollision"] == 1, a["ySpeak"] == 1)
    out.update({f"rule{k[0].upper()}{k[1:]}": v for k, v in rule.items() if "Kept" in k or "WrongSaid" in k})
    return out


def run(a: argparse.Namespace) -> int:
    t0 = time.time()
    rows, out = Path(a.rows), Path(a.out)
    release_path = Path(a.release) if a.release else out / "Decision.pt"
    if a.release:  # an explicit release never overwrites an existing (versioned) file
        clash = [p for p in (release_path, *(release_path.with_name(release_path.stem + s) for s in ("-distilled.pt", "-replay.npz", "-report.json"))) if p.exists()]
        if clash:
            raise SystemExit(f"refusing to overwrite an existing release file: {clash[0]} (pick the HackEye version this release ships in, e.g. Decision-HackEye26.4.11.pt)")
    out.mkdir(parents=True, exist_ok=True)
    lab = load_lab(rows)
    tr, va = lab["train"], lab["val"]
    print(f"distil: train {len(tr['X'])} val {len(va['X'])} danger rows", flush=True)
    mu, sd = tu.column_stats(tr["X"])
    params, log = distill(tr, va, mu, sd, epochs=a.epochs, device=a.device, seed=a.seed)
    stamp = {"version": VERSION, "kind": "distilled", "trainRows": int(len(tr["X"])), "valRows": int(len(va["X"]))}
    va_t = dict(zip(("X", "y", "m"), (va["X"], *tu.lab_targets(va)), strict=True))
    head0 = tu.build_head(params, mu, sd, stamp)
    thr0 = tu.choose_thresholds(head0, va_t, None)
    stamp["thresholds"] = thr0
    head0 = tu.build_head(params, mu, sd, stamp)
    tu.save(out / "distilled.pt", params, mu, sd, stamp)
    report: dict[str, Any] = {"version": VERSION, "distill": {"log": log[-1], "val": val_report(head0, va), "thresholds": thr0}}
    print("distilled:", report["distill"]["val"], flush=True)

    replay = tu.make_replay(tr, a.replay_n, a.seed)
    np.savez_compressed(out / "replay.npz", **replay)
    rev_all = tu.danger(tu.load_npz(rows / "reviews.npz"))
    folds = sorted({str(f) for f in rev_all["fold"]})
    ry, rm = tu.review_targets(rev_all)
    rev_t = {"X": rev_all["X"], "y": ry, "m": rm}
    fold_ids = rev_all["fold"]
    report["reviewRows"] = {"danger": int(len(rev_all["X"])), "beepLabels": int((rm[:, 0] > 0).sum()), "speakLabels": int((rm[:, 1] > 0).sum())}
    pooled: dict[str, int] = {}
    report["folds"] = {}
    for fold in [*folds, None]:
        train_sel = np.ones(len(fold_ids), bool) if fold is None else fold_ids != fold
        rt = {k: v[train_sel] for k, v in rev_t.items()}
        p = tu.finetune(params, mu, sd, rt, replay)
        meta = {**stamp, "kind": "final" if fold is None else "fold", "heldOutFold": fold, "reviewRows": int(train_sel.sum()), "ft": tu.FT}
        h = tu.build_head(p, mu, sd, meta)
        thr = tu.choose_thresholds(h, va_t, rt)
        meta["thresholds"] = thr
        h = tu.build_head(p, mu, sd, meta)
        name = "final.pt" if fold is None else f"fold-{fold}.pt"
        tu.save(out / name, p, mu, sd, meta)
        if fold is None:
            report["final"] = {"thresholds": thr, "val": val_report(h, va), "trainedOnReviewRows": held_out(rev_all, h)}
            print("final:", report["final"], flush=True)
        else:
            sel = ~train_sel
            r = held_out({k: v[sel] for k, v in rev_all.items()}, h)
            report["folds"][fold] = {"thresholds": thr, **r}
            for k, v in r.items():
                pooled[k] = pooled.get(k, 0) + v
            print(f"fold {fold}: {r}", flush=True)
    report["pooledHeldOut"] = pooled
    print("pooled held-out (review rows):", pooled, flush=True)
    report["seconds"] = round(time.time() - t0, 1)
    tu.dump_json(out / "report.json", report)
    rel = release_path
    rel.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out / "final.pt", rel)
    base = rel.with_name(rel.stem + "-distilled.pt")
    shutil.copyfile(out / "distilled.pt", base)
    shutil.copyfile(out / "replay.npz", rel.with_name(rel.stem + "-replay.npz"))
    shutil.copyfile(out / "report.json", rel.with_name(rel.stem + "-report.json"))
    print(f"release {rel} ({rel.stat().st_size} bytes), base {base}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", default="/decision/rows-v1")
    ap.add_argument("--out", default="/decision/runs/d1")
    ap.add_argument("--release", default="",
                    help="write the release files (Decision-HackEye<version>.pt + -distilled.pt, -replay.npz, -report.json) to this path, e.g. "
                    "/hackeye-models/Decision-HackEye26.4.11.pt: pick the HackEye version it ships in. Refuses if the file exists. "
                    "Default: <out>/Decision.pt (+ the same suffixes) next to the run's other outputs")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--replay-n", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
