"""PyTorch Geometric dataset for the cross-asset lead-lag task.

Each sample corresponds to one trading day ``T`` and is a ``Data`` object with:

* ``x``          – node features, shape ``(num_assets, lookback, in_channels)``
                   (per-day return and trailing volatility for every asset);
* ``edge_index`` / ``edge_attr`` – the dynamic correlation graph as of day ``T``;
* ``y``          – the cumulative forward return over the forecast horizon,
                   shape ``(num_assets,)`` — the cross-sectional target.

Samples are precomputed once so that walk-forward validation can slice them by
time index and epochs do not rebuild the correlation graphs.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data

from ..config import CONFIG, Config
from ..data.generator import asset_columns
from ..graph.builder import build_edges, rolling_correlation


def _log_returns(prices: np.ndarray) -> np.ndarray:
    """Log returns with a leading zero row so length matches ``prices``."""
    rets = np.zeros_like(prices, dtype=np.float64)
    rets[1:] = np.diff(np.log(prices), axis=0)
    return rets


def _rolling_std(x: np.ndarray, window: int) -> np.ndarray:
    """Trailing rolling std (expanding until ``window`` observations exist)."""
    out = np.zeros_like(x)
    for t in range(x.shape[0]):
        out[t] = x[max(0, t - window + 1) : t + 1].std(axis=0)
    return out


class CrossAssetDataset(Dataset):
    """Materializes per-day spatio-temporal graph samples from a price frame."""

    def __init__(self, prices: pl.DataFrame, cfg: Config = CONFIG) -> None:
        self.cfg = cfg
        px = prices.select(asset_columns(prices)).to_numpy()
        self._returns = _log_returns(px)
        self._vol = _rolling_std(self._returns, cfg.vol_window)
        self._samples: list[Data] = self._build_samples()

    # -- sample construction ------------------------------------------------
    def _valid_times(self) -> range:
        """Days that have enough history *and* a full forward horizon."""
        start = max(self.cfg.lookback_window, self.cfg.corr_window)
        stop = self._returns.shape[0] - self.cfg.forecast_horizon
        return range(start, stop)

    def _build_samples(self) -> list[Data]:
        cfg, samples = self.cfg, []
        for t in self._valid_times():
            # Node features: (return, vol) for each day in the lookback window,
            # transposed to (num_assets, lookback, in_channels).
            window = np.stack(
                [
                    self._returns[t - cfg.lookback_window : t],
                    self._vol[t - cfg.lookback_window : t],
                ],
                axis=-1,
            )  # (lookback, num_assets, in_channels)
            x = torch.as_tensor(window.transpose(1, 0, 2), dtype=torch.float32)

            corr = rolling_correlation(self._returns, t, cfg.corr_window)
            edge_index, edge_weight = build_edges(corr, cfg)

            fwd = self._returns[t : t + cfg.forecast_horizon].sum(axis=0)
            y = torch.as_tensor(fwd, dtype=torch.float32)

            samples.append(
                Data(
                    x=x,
                    edge_index=edge_index,
                    edge_attr=edge_weight.unsqueeze(-1),
                    y=y,
                    time=t,
                )
            )
        return samples

    # -- Dataset protocol ---------------------------------------------------
    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Data:
        return self._samples[idx]
