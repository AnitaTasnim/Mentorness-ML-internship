"""Population stability index: has the customer base changed since training?"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

DRIFT_LIMIT = 0.25  # a common rule of thumb, not a statistical test


def bin_shares(values: pd.Series, edges: list[float]) -> NDArray[np.float64]:
    clean = values.dropna().to_numpy()
    counts = np.bincount(np.searchsorted(edges, clean, side="right"), minlength=len(edges) + 1)
    return np.asarray((counts + 0.5) / (len(clean) + 0.5 * len(counts)), dtype=np.float64)


def psi(values: pd.Series, reference: dict[str, Any]) -> float:
    expected = np.asarray(reference["shares"])
    actual = bin_shares(values, reference["edges"])
    return float(((actual - expected) * np.log(actual / expected)).sum())


def drifted(features: pd.DataFrame, reference: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Features whose index is over the limit, largest first."""
    scores = {name: psi(features[name], ref) for name, ref in reference.items()}
    over = {name: value for name, value in scores.items() if value > DRIFT_LIMIT}
    return dict(sorted(over.items(), key=lambda item: -item[1]))
