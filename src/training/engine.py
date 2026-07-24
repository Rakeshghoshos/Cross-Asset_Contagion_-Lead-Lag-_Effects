"""Training loop and walk-forward (expanding-window) cross-validation.

Walk-forward validation respects the arrow of time: for each fold ``k`` the
model trains on all data up to the fold boundary and is evaluated purely
out-of-sample on the next block. Reported performance is the average
out-of-sample Rank IC across folds — a realistic proxy for live behavior.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from ..config import CONFIG, Config
from ..data.dataset import CrossAssetDataset
from ..models.st_gnn import SpatioTemporalGNN
from .metrics import pearson_ic, rank_ic


@dataclass
class FoldResult:
    """Out-of-sample metrics for a single walk-forward fold."""

    fold: int
    train_size: int
    val_size: int
    rank_ic: float
    pearson_ic: float


def _train(model: SpatioTemporalGNN, subset: Subset, cfg: Config) -> None:
    """Train ``model`` in place on ``subset`` for ``cfg.epochs`` epochs."""
    loader = DataLoader(subset, batch_size=cfg.batch_size, shuffle=True)
    optim = torch.optim.Adam(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    loss_fn = torch.nn.MSELoss()
    model.train()
    for _ in range(cfg.epochs):
        for batch in loader:
            batch = batch.to(cfg.device)
            optim.zero_grad()
            pred = model(batch)
            loss = loss_fn(pred, batch.y)
            loss.backward()
            optim.step()


@torch.no_grad()
def _evaluate(model: SpatioTemporalGNN, subset: Subset, cfg: Config) -> tuple[float, float]:
    """Average per-day Rank IC and Pearson IC over an out-of-sample block."""
    model.eval()
    ric, pic = [], []
    for sample in subset:
        sample = sample.to(cfg.device)
        pred = model(sample).cpu().numpy()
        target = sample.y.cpu().numpy()
        ric.append(rank_ic(pred, target))
        pic.append(pearson_ic(pred, target))
    return float(np.mean(ric)), float(np.mean(pic))


def walk_forward_validate(
    dataset: CrossAssetDataset, cfg: Config = CONFIG
) -> list[FoldResult]:
    """Run expanding-window walk-forward CV and return per-fold results.

    The timeline is cut into ``n_splits + 1`` equal blocks. Fold ``k`` trains on
    blocks ``0..k-1`` and validates on block ``k`` for ``k = 1..n_splits``.
    """
    torch.manual_seed(cfg.seed)
    n = len(dataset)
    block = n // (cfg.n_splits + 1)
    if block == 0:
        raise ValueError("Not enough samples for the requested number of splits.")

    results: list[FoldResult] = []
    for k in range(1, cfg.n_splits + 1):
        train_idx = list(range(0, k * block))
        val_stop = n if k == cfg.n_splits else (k + 1) * block
        val_idx = list(range(k * block, val_stop))

        model = SpatioTemporalGNN(cfg).to(cfg.device)
        _train(model, Subset(dataset, train_idx), cfg)
        r_ic, p_ic = _evaluate(model, Subset(dataset, val_idx), cfg)

        results.append(
            FoldResult(k, len(train_idx), len(val_idx), r_ic, p_ic)
        )
    return results
