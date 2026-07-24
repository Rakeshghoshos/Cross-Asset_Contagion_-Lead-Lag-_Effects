"""Centralized configuration for the cross-asset GNN pipeline.

All hyperparameters, data-generation settings, and paths live here so that
experiments are reproducible and every module reads from a single source of
truth.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Project root = the directory that contains this ``src`` package's parent.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "artifacts"


@dataclass(frozen=True)
class Config:
    """Immutable bundle of hyperparameters shared across the pipeline."""

    # --- Data generation -------------------------------------------------
    num_assets: int = 50
    num_sectors: int = 5
    num_days: int = 750             # kept modest so `python main.py` runs in minutes on CPU
    intra_sector_corr: float = 0.60  # within-sector return correlation
    inter_sector_corr: float = 0.05  # cross-sector return correlation
    daily_vol: float = 0.02          # ~2% daily volatility
    lead_lag_beta: float = 0.30      # strength of leader -> follower spillover
    seed: int = 42

    # --- Windows ---------------------------------------------------------
    lookback_window: int = 20        # days of history used as node features
    forecast_horizon: int = 5        # days ahead we predict (cumulative return)
    corr_window: int = 20            # rolling window for the correlation graph
    vol_window: int = 5              # trailing window for the volatility feature

    # --- Graph -----------------------------------------------------------
    edge_top_pct: float = 0.20       # keep the strongest 20% of edges

    # --- Model -----------------------------------------------------------
    in_channels: int = 2             # per-timestep node features (return, vol)
    hidden_dim: int = 32
    gat_heads: int = 4
    dropout: float = 0.10

    # --- Training --------------------------------------------------------
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 6
    batch_size: int = 32
    n_splits: int = 3                # walk-forward expanding-window folds
    device: str = "cpu"

    # --- Paths -----------------------------------------------------------
    data_dir: Path = field(default=DATA_DIR)

    @property
    def assets_per_sector(self) -> int:
        """Number of assets in each (equally sized) sector."""
        return self.num_assets // self.num_sectors


# A ready-to-use default instance importable across the project.
CONFIG = Config()
