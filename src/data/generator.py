"""Synthetic cross-asset data generator.

Produces daily returns for a universe of assets drawn from a *block-diagonal*
covariance matrix (each block is a sector), then injects an explicit
**lead-lag** spillover so that a sector's "leader" partially drives its
followers one day later. This gives the GNN a genuine relational signal to
learn. Everything downstream flows from the ``polars`` price frame produced by
``generate_prices``.

Swap this module for a real loader by returning a ``polars.DataFrame`` with the
same schema: a ``day`` column plus one float column per asset (``asset_000``…).
"""

from __future__ import annotations

import numpy as np
import polars as pl

from ..config import CONFIG, Config


def _block_covariance(cfg: Config) -> np.ndarray:
    """Build a block-diagonal covariance matrix simulating sector structure."""
    n, per = cfg.num_assets, cfg.assets_per_sector
    var = cfg.daily_vol**2
    # Start from the cross-sector baseline correlation everywhere.
    corr = np.full((n, n), cfg.inter_sector_corr, dtype=np.float64)
    for s in range(cfg.num_sectors):
        lo, hi = s * per, (s + 1) * per
        corr[lo:hi, lo:hi] = cfg.intra_sector_corr  # denser within a sector
    np.fill_diagonal(corr, 1.0)
    return corr * var  # correlation -> covariance (equal variances)


def generate_returns(cfg: Config = CONFIG) -> np.ndarray:
    """Generate a ``(num_days, num_assets)`` array of synthetic daily returns.

    Sector co-movement comes from the block covariance; the lead-lag effect is
    added afterwards as a one-day spillover from each sector's first asset.
    """
    rng = np.random.default_rng(cfg.seed)
    cov = _block_covariance(cfg)
    base = rng.multivariate_normal(np.zeros(cfg.num_assets), cov, size=cfg.num_days)

    # Inject lead-lag: follower_t += beta * leader_{t-1}. The leader of sector s
    # is its first asset; this creates a predictable, graph-aware structure.
    per = cfg.assets_per_sector
    returns = base.copy()
    for s in range(cfg.num_sectors):
        lo = s * per
        leader_lagged = base[:-1, lo]                      # leader at t-1
        returns[1:, lo + 1 : lo + per] += cfg.lead_lag_beta * leader_lagged[:, None]
    return returns


def generate_prices(cfg: Config = CONFIG) -> pl.DataFrame:
    """Generate synthetic cumulative prices as a ``polars.DataFrame``.

    Returns a frame with an integer ``day`` column and one price column per
    asset (``asset_000`` … ``asset_{N-1}``), each starting at 100.0.
    """
    returns = generate_returns(cfg)
    prices = 100.0 * np.exp(np.cumsum(returns, axis=0))
    columns = {f"asset_{i:03d}": prices[:, i] for i in range(cfg.num_assets)}
    return pl.DataFrame({"day": np.arange(cfg.num_days), **columns})


def asset_columns(frame: pl.DataFrame) -> list[str]:
    """Return the ordered list of asset price columns in ``frame``."""
    return [c for c in frame.columns if c.startswith("asset_")]
