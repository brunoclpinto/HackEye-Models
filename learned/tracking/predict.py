"""The path predictor of the learned world tracks (v26.4.6 S2): training side. Inference is ``engine.worldtracks.learned``.

``PredNet`` is an MLP ``PRED_DIM -> 128 -> 64 -> 9``: per horizon (1 / 2 / 3 s) the residual of the item's displacement (ego
frame of now) over the constant-velocity displacement of the world track (6 numbers), and a log-variance per horizon (3). The
residual is trained with a Huber loss on the displacement error (statics weigh ``STATIC_WEIGHT`` x the movers: the net cannot tell
every still item from a slow mover and hedges, the weight sets where it hedges); the log-variance is trained against the detached squared error (a Gaussian likelihood that cannot pull the
mean towards the easy samples). Targets: the label object's displacement (``labels-v1``), masked where the object does not span
the horizon.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from engine.worldtracks import learned

HIDDEN = (128, 64)
# Weights on the validation sweep (movers 1): statics 2 / 4 / 8 / 16 gave a 2 s static mean error of 0.37 / 0.34 / 0.30 / 0.25 m against
# 0.45 for constant velocity (a first run with movers 3x and statics 1 was worse than constant velocity on statics) at a 2 s mover
# error of 1.95 / 1.98 / 2.00 / 2.07 m against 2.86: 8 keeps the movers' gain and takes most of the statics'.
MOVER_WEIGHT = 1.0
STATIC_WEIGHT = 8.0
HUBER_M = 0.1


class PredNet(nn.Module):
    def __init__(self, dim: int = learned.PRED_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, HIDDEN[0]), nn.ReLU(), nn.Linear(HIDDEN[0], HIDDEN[1]), nn.ReLU(), nn.Linear(HIDDEN[1], 9))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # type: ignore[no-any-return]


def _loss(out: torch.Tensor, base: torch.Tensor, y: torch.Tensor, ok: torch.Tensor, static: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(training loss, mean displacement error m over ok horizons)``."""
    pred = base.reshape(-1, 3, 2) + out[:, :6].reshape(-1, 3, 2)
    err = torch.linalg.norm(pred - y, dim=2)  # (B, 3)
    w = ok.float() * torch.where(static, STATIC_WEIGHT, MOVER_WEIGHT)[:, None]
    hub = torch.where(err < HUBER_M, 0.5 * err**2 / HUBER_M, err - 0.5 * HUBER_M)
    lv = out[:, 6:9].clamp(-8.0, 6.0)
    nll = 0.5 * (torch.exp(-lv) * (err.detach() ** 2 / 2.0) + lv)
    loss = ((hub + 0.1 * nll) * w).sum() / w.sum().clamp(min=1.0)
    mean_err = (err * ok.float()).sum() / ok.float().sum().clamp(min=1.0)
    return loss, mean_err


def fit(
    tr: dict[str, np.ndarray[Any, Any]],
    va: dict[str, np.ndarray[Any, Any]],
    device: str,
    epochs: int,
    log: Any,
    seed: int = 0,
    batch: int = 2048,
    lr: float = 2e-3,
) -> tuple[PredNet, np.ndarray[Any, Any], np.ndarray[Any, Any], list[dict[str, float]]]:
    """``tr`` / ``va``: ``x, base, y, ok, static`` arrays. Returns ``(net on cpu at the best validation loss, mean, std, history)``."""
    torch.manual_seed(seed)
    mu = tr["x"].mean(axis=0)
    sd = np.maximum(tr["x"].std(axis=0), 0.05)

    def put(d: dict[str, np.ndarray[Any, Any]]) -> tuple[torch.Tensor, ...]:
        return (
            torch.from_numpy((d["x"] - mu) / sd).float().to(device),
            torch.from_numpy(d["base"]).float().to(device),
            torch.from_numpy(d["y"]).float().to(device),
            torch.from_numpy(d["ok"]).to(device),
            torch.from_numpy(d["static"]).to(device),
        )

    xt, bt, yt, okt, st = put(tr)
    xv, bv, yv, okv, sv = put(va)
    net = PredNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(xt) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, hist = float("inf"), None, []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt), generator=g).to(device)
        tot = 0.0
        for i in range(0, len(xt), batch):
            idx = perm[i : i + batch]
            loss, _ = _loss(net(xt[idx]), bt[idx], yt[idx], okt[idx], st[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(idx)
        net.eval()
        with torch.no_grad():
            vl, ve = _loss(net(xv), bv, yv, okv, sv)
            cv = _loss(torch.zeros(len(xv), 9, device=device), bv, yv, okv, sv)[1]
        row = {"epoch": ep + 1, "trainLoss": tot / len(xt), "valLoss": float(vl), "valMeanErrM": float(ve), "valCvMeanErrM": float(cv)}
        hist.append(row)
        log(f"pred {row}")
        if float(vl) < best:
            best, best_state = float(vl), {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    assert best_state is not None
    net = PredNet()
    net.load_state_dict(best_state)
    return net.eval(), mu.astype(np.float32), sd.astype(np.float32), hist


def export(net: PredNet) -> tuple[list[np.ndarray[Any, Any]], list[np.ndarray[Any, Any]]]:
    lin = [m for m in net.net if isinstance(m, nn.Linear)]
    return [m.weight.detach().numpy().T.copy() for m in lin], [m.bias.detach().numpy().copy() for m in lin]


def errors(net: PredNet, mu: np.ndarray[Any, Any], sd: np.ndarray[Any, Any], d: dict[str, np.ndarray[Any, Any]]) -> dict[str, Any]:
    """Displacement error (m) of the net and of constant velocity per horizon, movers and statics apart (the samples of ``d``)."""
    with torch.no_grad():
        out = net(torch.from_numpy((d["x"] - mu) / sd).float()).numpy()
    pred = d["base"].reshape(-1, 3, 2) + out[:, :6].reshape(-1, 3, 2)
    res: dict[str, Any] = {}
    for name, sel in (("movers", ~d["static"]), ("statics", d["static"])):
        for j, h in enumerate(learned.HORIZONS_S):
            m = sel & d["ok"][:, j]
            if not m.any():
                continue
            e_net = np.linalg.norm(pred[m, j] - d["y"][m, j], axis=1)
            e_cv = np.linalg.norm(d["base"].reshape(-1, 3, 2)[m, j] - d["y"][m, j], axis=1)
            res.setdefault(name, {})[f"{h:g}s"] = {
                "n": int(m.sum()),
                "netMeanM": round(float(e_net.mean()), 4),
                "cvMeanM": round(float(e_cv.mean()), 4),
                "netMedianM": round(float(np.median(e_net)), 4),
                "cvMedianM": round(float(np.median(e_cv)), 4),
            }
    return res
