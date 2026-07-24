"""Spatio-Temporal Graph Neural Network (GAT + GRU).

Architecture, per sample (one trading day ``T``):

1. **Spatial** – a shared ``GATConv`` is applied independently to each day in
   the lookback window, letting every asset attend to its correlated peers on
   the *same* graph. This is where cross-asset lead-lag information mixes.
2. **Temporal** – the resulting sequence of spatial embeddings per node is fed
   through a ``GRU`` to capture the trajectory over the lookback window.
3. **Head** – an MLP maps the final hidden state to a single predicted forward
   return per node (asset).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.nn import GATConv

from ..config import CONFIG, Config


class SpatioTemporalGNN(nn.Module):
    """GAT (spatial) + GRU (temporal) cross-sectional return forecaster."""

    def __init__(self, cfg: Config = CONFIG) -> None:
        super().__init__()
        self.cfg = cfg
        # Multi-head attention; heads are averaged (concat=False) so the output
        # width stays ``hidden_dim``. ``edge_dim=1`` injects the correlation
        # weight into the attention mechanism.
        self.gat = GATConv(
            cfg.in_channels,
            cfg.hidden_dim,
            heads=cfg.gat_heads,
            concat=False,
            edge_dim=1,
            dropout=cfg.dropout,
        )
        self.gru = nn.GRU(cfg.hidden_dim, cfg.hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, 1),
        )

    def forward(self, data: Data) -> Tensor:
        """Predict one forward return per node.

        Args:
            data: A (possibly batched) PyG ``Data`` with ``x`` of shape
                ``(num_nodes, lookback, in_channels)``, ``edge_index`` and
                ``edge_attr``.

        Returns:
            Tensor of shape ``(num_nodes,)`` with per-asset return forecasts.
        """
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        # Apply the spatial GAT to every timestep on the same (dynamic) graph.
        spatial = [
            F.elu(self.gat(x[:, t, :], edge_index, edge_attr=edge_attr))
            for t in range(x.size(1))
        ]
        seq = torch.stack(spatial, dim=1)          # (num_nodes, lookback, hidden)

        temporal, _ = self.gru(seq)                # (num_nodes, lookback, hidden)
        last = temporal[:, -1, :]                  # final-step hidden state
        return self.head(last).squeeze(-1)         # (num_nodes,)
