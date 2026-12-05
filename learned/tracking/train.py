"""Train the learned tracking head (v26.4.6 S2): association MLP + path predictor -> ``<runs-dir>/<run>/Tracks.pt`` (a release is copied with ``--release``).

    learned/tracking/run.sh dataset.py                          (CPU, once: ds-v1 from obs + labels + kinds)
    learned/tracking/run.sh --gpu train.py --run t1             (GPU: check nvidia-smi first, the GPU is shared)

Train split only for the weights; the validation recordings (Chest-center-0003, Head-center-0005) give the early stopping and
``assocMinP`` (the replayed tracker is scored by ``track_eval`` for each threshold of ``--p-grid``); the test clips
(Chest-center-0004, Head-center-0001) and the excluded Head-center-0002 are never read. Output: the weights file (a numpy
``.npz`` archive under the ``.pt`` name, see ``engine.worldtracks.learned``), ``<runs>/<run>/report.json`` and ``train.log``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(os.environ.get("HACKEYE_RND", "/rnd")) / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import assoc as assoc_mod  # noqa: E402
import predict as pred_mod  # noqa: E402
import replay as rp  # noqa: E402
import track_eval as te  # noqa: E402

from engine.worldtracks import learned  # noqa: E402

DS_DIR = "/tracking/ds-v1"
RUNS_DIR = "/tracking/runs"
LABELS_DIR = Path("/tracking/labels-v1")


def load_ds(ds: Path, split: str) -> dict[str, np.ndarray[Any, Any]]:
    parts: dict[str, list[Any]] = {}
    for p in sorted(ds.glob("*.npz")):
        if rp.split_of(p.stem) != split:
            continue
        for k, v in rp.load_npz(p).items():
            if k != "meta":
                parts.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in parts.items()}


def gpu_state() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True, check=False).stdout.strip()
    except OSError:
        return "n/a"


def score_replay(recs: list[str], over: dict[str, Any], weights: str, kinds_dir: str) -> dict[str, Any]:
    """Replay the tracker over ``recs`` with ``over`` and score it by ``track_eval`` (pooled)."""
    acc = te.Acc(3)
    for rec in recs:
        obs = rp.load_npz(Path(rp.OBS_DIR) / f"{rec}.npz")
        wt = rp.make_tracker(obs, {"learnedWeights": weights, **over})
        rows = rp.replay(obs, wt, rp.kinds_provider(rec, kinds_dir))
        acc.add(rp.to_obs_like(obs, rows, over.get("model", "rule")), te.load_labels(LABELS_DIR / f"{rec}.npz"))
    return acc.summary()


def brief(s: dict[str, Any]) -> dict[str, Any]:
    p = s["prediction"]

    def fde(k: str) -> Any:
        return (p.get(f"{k}/all") or {}).get("2s", {}).get("fdeMeanM")

    return {
        "reidMedianM": s["reid"]["errMedianM"],
        "reidN": s["reid"]["n"],
        "correctShare": s["reid"]["correctShare"],
        "fragmentation": s["identity"]["worldTracksPerObject"]["mean"],
        "mergedShare": s["identity"]["objectsPerWorldTrack"]["mergedShare"],
        "idSwitchesPerMin": s["identity"]["idSwitches"]["perMin"],
        "staticSpeedMps": s["staticSpeed"]["medianMps"],
        "fde2sMeanMovers": fde("movers"),
        "fde2sMeanStatics": fde("statics"),
        "predictionKeys": [k for k in p if k != "model"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="t1")
    ap.add_argument("--ds", default=DS_DIR)
    ap.add_argument("--runs-dir", default=RUNS_DIR)
    ap.add_argument("--weights-out", default=None, help="the weights file (default: <runs-dir>/<run>/Tracks.pt)")
    ap.add_argument("--release", default=None,
                    help="also copy the weights to this release path, e.g. /hackeye-models/Tracks-HackEye26.4.11.pt: pick the HackEye version it "
                    "ships in. Refuses if the file exists")
    ap.add_argument("--assoc-epochs", type=int, default=30)
    ap.add_argument("--pred-epochs", type=int, default=60)
    ap.add_argument("--p-grid", type=float, nargs="*", default=[0.35, 0.5, 0.65, 0.8])
    ap.add_argument("--pre-gates", type=float, nargs="*", default=[9.21, 16.0, 25.0, 40.0])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-threshold", action="store_true")
    ap.add_argument("--static-weight", type=float, default=pred_mod.STATIC_WEIGHT)
    ap.add_argument("--mover-weight", type=float, default=pred_mod.MOVER_WEIGHT)
    ap.add_argument("--huber-m", type=float, default=pred_mod.HUBER_M)
    a = ap.parse_args()
    pred_mod.STATIC_WEIGHT, pred_mod.MOVER_WEIGHT, pred_mod.HUBER_M = a.static_weight, a.mover_weight, a.huber_m
    if a.release and Path(a.release).exists():
        raise SystemExit(f"refusing to overwrite an existing release file: {a.release} (pick the HackEye version this release ships in, e.g. Tracks-HackEye26.4.11.pt)")
    out = Path(a.runs_dir) / a.run
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / "train.log").open("a")

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log(f"gpu before: {gpu_state()}  device {a.device}")
    ds = Path(a.ds)
    tr, va = load_ds(ds, "train"), load_ds(ds, "val")
    log(f"assoc pairs train {len(tr['ay'])} (pos {int(tr['ay'].sum())}) val {len(va['ay'])} (pos {int(va['ay'].sum())}); pred samples train {len(tr['pBase'])} val {len(va['pBase'])}")
    report: dict[str, Any] = {
        "run": a.run,
        "version": "v26.4.6",
        "device": a.device,
        "seed": a.seed,
        "predLoss": {"staticWeight": a.static_weight, "moverWeight": a.mover_weight, "huberM": a.huber_m},
        "samples": {"assocTrain": len(tr["ay"]), "assocVal": len(va["ay"]), "predTrain": len(tr["pBase"]), "predVal": len(va["pBase"])},
    }
    t0 = time.perf_counter()
    anet, a_mu, a_sd, a_hist = assoc_mod.fit(tr["aX"], tr["ay"], va["aX"], va["ay"], a.device, a.assoc_epochs, log, a.seed)
    pnet, p_mu, p_sd, p_hist = pred_mod.fit(
        {"x": tr["pX"], "base": tr["pBase"], "y": tr["pY"], "ok": tr["pOk"], "static": tr["pStatic"]},
        {"x": va["pX"], "base": va["pBase"], "y": va["pY"], "ok": va["pOk"], "static": va["pStatic"]},
        a.device,
        a.pred_epochs,
        log,
        a.seed,
    )
    report["trainSeconds"] = round(time.perf_counter() - t0, 1)
    report["assocHistory"], report["predHistory"] = a_hist, p_hist
    val_d = {"x": va["pX"], "base": va["pBase"], "y": va["pY"], "ok": va["pOk"], "static": va["pStatic"]}
    report["predValErrors"] = pred_mod.errors(pnet, p_mu, p_sd, val_d)
    log(f"pred val errors {json.dumps(report['predValErrors'])}")
    aw, ab = assoc_mod.export(anet)
    pw, pb = pred_mod.export(pnet)
    meta = {"version": "v26.4.6", "run": a.run, "assocMinP": 0.5, "assocPreGateChi2": 40.0, "horizonsS": list(learned.HORIZONS_S), "lagsS": list(learned.LAGS_S)}
    wpath = Path(a.weights_out) if a.weights_out else Path(a.runs_dir) / a.run / "Tracks.pt"
    wpath.parent.mkdir(parents=True, exist_ok=True)
    learned.write_weights(wpath, (aw, ab, a_mu, a_sd), (pw, pb, p_mu, p_sd), meta)
    if not a.skip_threshold:
        manifest = json.loads((LABELS_DIR / "manifest.json").read_text())
        val_recs = list(manifest["split"]["val"])
        kd = rp.KINDS_DIR
        rule = brief(score_replay(val_recs, {"model": "rule"}, str(wpath), kd))
        table = []
        for g in a.pre_gates:
            for p in a.p_grid:
                over = {"model": "learned", "assocMinP": p, "assocPreGateChi2": g}
                row = {"assocPreGateChi2": g, "assocMinP": p, **brief(score_replay(val_recs, over, str(wpath), kd))}
                table.append(row)
                log(f"val replay gate={g} p={p}: {row}")
        # the operating point: static speed not above the rule's, re-id median within 10 % of the rule's, then the lowest
        # identity error J = (world tracks per object - 1) + merged share (fragmentation alone rewards merging distinct items)
        ok = [
            r
            for r in table
            if r["staticSpeedMps"] <= rule["staticSpeedMps"] + 1e-9 and r["reidMedianM"] <= 1.1 * rule["reidMedianM"]
        ]
        best = min(ok or table, key=lambda r: (r["fragmentation"] - 1.0) + r["mergedShare"])
        meta["assocMinP"], meta["assocPreGateChi2"] = best["assocMinP"], best["assocPreGateChi2"]
        learned.write_weights(wpath, (aw, ab, a_mu, a_sd), (pw, pb, p_mu, p_sd), meta)
        report["valRule"], report["valThresholdTable"] = rule, table
        report["assocMinP"], report["assocPreGateChi2"] = best["assocMinP"], best["assocPreGateChi2"]
        log(f"operating point gate {best['assocPreGateChi2']} p {best['assocMinP']}: {best}; rule val {rule}")
    report["weights"] = {"path": str(wpath), "bytes": wpath.stat().st_size, "params": {"assoc": int(sum(w.size for w in aw) + sum(b.size for b in ab)), "pred": int(sum(w.size for w in pw) + sum(b.size for b in pb))}}
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    if a.release:
        Path(a.release).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(wpath, a.release)
        log(f"release {a.release}")
    log(f"done; gpu after: {gpu_state()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
