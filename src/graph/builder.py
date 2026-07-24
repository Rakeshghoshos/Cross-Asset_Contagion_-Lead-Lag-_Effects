"""Dynamic adjacency construction via rolling correlations.

The graph is *dynamic*: at every time step ``T`` we recompute a Pearson
correlation matrix over the trailing ``corr_window`` days and keep only the
strongest edges, yielding a sparse, time-varying view of cross-asset structure.
Edges are returned in PyTorch Geometric ``edge_index`` / ``edge_weight`` form.
"""

from __future__ import annotations

import numpy as np
import torch

from ..config import CONFIG, Config


def rolling_correlation(returns: np.ndarray, end: int, window: int) -> np.ndarray:
    """Pearson correlation matrix over ``returns[end - window : end]``.

    Args:
        returns: ``(num_days, num_assets)`` array of daily returns.
        end: Exclusive end index of the trailing window (the "current" day).
        window: Number of trailing days to correlate over.

    Returns:
        ``(num_assets, num_assets)`` correlation matrix; NaNs (from a flat
        series) are coerced to 0.
    """
    block = returns[end - window : end]                 # (window, num_assets)
    corr = np.corrcoef(block, rowvar=False)             # asset-by-asset
    return np.nan_to_num(corr, nan=0.0)


def build_edges(
    corr: np.ndarray, cfg: Config = CONFIG
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a correlation matrix into a sparse, symmetric PyG edge set.

    Keeps the strongest ``edge_top_pct`` of edges by absolute correlation
    (undirected: each retained pair contributes both directions). The signed
    correlation is used as the edge weight.

    Returns:
        ``edge_index`` of shape ``(2, E)`` (long) and ``edge_weight`` of shape
        ``(E,)`` (float).
    """
    n = corr.shape[0]
    tri_i, tri_j = np.triu_indices(n, k=1)              # unique pairs (upper tri)
    strengths = np.abs(corr[tri_i, tri_j])

    n_keep = max(1, int(round(cfg.edge_top_pct * strengths.size)))
    top = np.argsort(strengths)[-n_keep:]               # strongest pairs
    src, dst = tri_i[top], tri_j[top]
    weight = corr[src, dst]

    # Symmetrize: add the reverse of every kept edge.
    edge_index = np.vstack(
        [np.concatenate([src, dst]), np.concatenate([dst, src])]
    )
    edge_weight = np.concatenate([weight, weight])

    return (
        torch.as_tensor(edge_index, dtype=torch.long),
        torch.as_tensor(edge_weight, dtype=torch.float32),
    )
