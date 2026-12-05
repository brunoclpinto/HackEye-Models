"""The association network of the learned world tracks (v26.4.6 S2): training side. Inference is ``engine.worldtracks.learned``.

``AssocNet`` is an MLP ``ASSOC_DIM -> 64 -> 32 -> 1`` (ReLU, one logit): the probability that a new image observation is the
item a world track already follows, from the pair features of ``learned.pair_features``. The samples are the candidate pairs of
the replayed ``rule`` tracker (``dataset.py``), labelled by the offline objects. ``assocMinP`` is chosen on the validation
recordings by ``train.py`` (the tracker is replayed with each threshold and scored by ``track_eval``), never on the test clips.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from engine.worldtracks import learned

HIDDEN = (64, 32)


class AssocNet(nn.Module):
    def __init__(self, dim: int = learned.ASSOC_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, HIDDEN[0]), nn.ReLU(), nn.Linear(HIDDEN[0], HIDDEN[1]), nn.ReLU(), nn.Linear(HIDDEN[1], 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)[:, 0]  # type: ignore[no-any-return]


def auc(p: np.ndarray[Any, Any], y: np.ndarray[Any, Any]) -> float:
    """Area under the ROC curve (rank statistic)."""
    pos, neg = int(y.sum()), int((1 - y).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(p, kind="stable")
    ranks = np.empty(len(p))
    ranks[order] = np.arange(1, len(p) + 1)
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def fit(
    xtr: np.ndarray[Any, Any],
    ytr: np.ndarray[Any, Any],
    xva: np.ndarray[Any, Any],
    yva: np.ndarray[Any, Any],
    device: str,
    epochs: int,
    log: Any,
    seed: int = 0,
    batch: int = 4096,
    lr: float = 2e-3,
) -> tuple[AssocNet, np.ndarray[Any, Any], np.ndarray[Any, Any], list[dict[str, float]]]:
    """Train; returns ``(net on cpu with the best validation loss, input mean, input std, history)``."""
    torch.manual_seed(seed)
    mu = xtr.mean(axis=0)
    sd = np.maximum(xtr.std(axis=0), 0.05)
    xt = torch.from_numpy((xtr - mu) / sd).float().to(device)
    yt = torch.from_numpy(ytr).float().to(device)
    xv = torch.from_numpy((xva - mu) / sd).float().to(device)
    yv = torch.from_numpy(yva).float().to(device)
    net = AssocNet().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * ((len(xt) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    bce = nn.BCEWithLogitsLoss()
    best, best_state, hist = float("inf"), None, []
    g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt), generator=g).to(device)
        tot = 0.0
        for i in range(0, len(xt), batch):
            idx = perm[i : i + batch]
            loss = bce(net(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss) * len(idx)
        net.eval()
        with torch.no_grad():
            lv = net(xv)
            vloss = float(bce(lv, yv))
            pv = torch.sigmoid(lv).cpu().numpy()
        row = {"epoch": ep + 1, "trainLoss": tot / len(xt), "valLoss": vloss, "valAuc": auc(pv, yva.astype(np.int64))}
        hist.append(row)
        log(f"assoc {row}")
        if vloss < best:
            best, best_state = vloss, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    assert best_state is not None
    net = AssocNet()
    net.load_state_dict(best_state)
    return net.eval(), mu.astype(np.float32), sd.astype(np.float32), hist


def export(net: AssocNet) -> tuple[list[np.ndarray[Any, Any]], list[np.ndarray[Any, Any]]]:
    """Weights as ``(in, out)`` matrices and biases, the layout of ``learned.write_weights``."""
    lin = [m for m in net.net if isinstance(m, nn.Linear)]
    return [m.weight.detach().numpy().T.copy() for m in lin], [m.bias.detach().numpy().copy() for m in lin]
