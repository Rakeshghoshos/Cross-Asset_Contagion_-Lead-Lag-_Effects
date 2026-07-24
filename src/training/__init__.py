"""Training engine, walk-forward validation, and quant metrics."""

from .metrics import pearson_ic, rank_ic
from .engine import walk_forward_validate

__all__ = ["pearson_ic", "rank_ic", "walk_forward_validate"]
