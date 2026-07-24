"""Cross-sectional quant metrics: Information Coefficient (IC) and Rank IC.

The IC measures how well a model's predicted cross-section of returns lines up
with the realized cross-section on a given day. Pearson IC uses raw values;
Rank IC (Spearman) uses ranks and is the more robust, industry-standard measure
because it is insensitive to outliers and monotone rescalings.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import spearmanr


def pearson_ic(pred: ArrayLike, target: ArrayLike) -> float:
    """Pearson correlation between predicted and realized returns.

    Returns 0.0 when either series is constant (correlation undefined).
    """
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(target, dtype=np.float64).ravel()
    if p.std() == 0.0 or t.std() == 0.0:
        return 0.0
    return float(np.corrcoef(p, t)[0, 1])


def rank_ic(pred: ArrayLike, target: ArrayLike) -> float:
    """Spearman rank correlation (Rank IC) between predictions and targets."""
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(target, dtype=np.float64).ravel()
    if p.std() == 0.0 or t.std() == 0.0:
        return 0.0
    coef = spearmanr(p, t)[0]
    return 0.0 if np.isnan(coef) else float(coef)
