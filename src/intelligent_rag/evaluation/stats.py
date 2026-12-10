"""Paired bootstrap test for comparing two systems on the same queries.

Question: is system B really better than system A, or could the difference
come from which queries happened to be in the test set?

We resample queries with replacement many times and recompute the mean
difference each time. The spread of those differences gives a 95% confidence
interval, and the share of resamples where B fails to beat A gives a
one-sided p-value. (Efron and Tibshirani, 1993; common in IR evaluation.)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BootstrapResult:
    mean_a: float
    mean_b: float
    difference: float  # mean_b - mean_a
    ci_low: float
    ci_high: float
    p_value: float  # one-sided: chance that B is not better than A

    @property
    def significant(self) -> bool:
        return self.p_value < 0.05


def paired_bootstrap(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    num_samples: int = 10_000,
    seed: int = 42,
) -> BootstrapResult:
    """Compare per-query scores of two systems. Both lists must be in the same query order."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or a.size == 0:
        raise ValueError("Need two non-empty score lists of equal length")

    rng = np.random.default_rng(seed)
    differences = b - a
    samples = rng.integers(0, differences.size, size=(num_samples, differences.size))
    resampled_means = differences[samples].mean(axis=1)

    return BootstrapResult(
        mean_a=float(a.mean()),
        mean_b=float(b.mean()),
        difference=float(differences.mean()),
        ci_low=float(np.percentile(resampled_means, 2.5)),
        ci_high=float(np.percentile(resampled_means, 97.5)),
        p_value=float(np.mean(resampled_means <= 0.0)),
    )
