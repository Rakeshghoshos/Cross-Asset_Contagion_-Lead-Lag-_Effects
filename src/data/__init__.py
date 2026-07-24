"""Data generation and PyG dataset wrappers."""

from .generator import generate_prices, generate_returns
from .dataset import CrossAssetDataset

__all__ = ["generate_prices", "generate_returns", "CrossAssetDataset"]
