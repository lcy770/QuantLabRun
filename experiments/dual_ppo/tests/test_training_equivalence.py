"""Compare fast replacement scores with direct recomputation on a fixed panel."""
from types import SimpleNamespace

import numpy as np
import pytest

from single_factor.hierarchical.selection.swap_training import ExactSwapScores


def test_exact_swap_matches_exhaustive_replacement():
    # Build a tiny deterministic panel to verify the precomputed Gram-matrix
    # replacement credits against direct recomputation.
    rng = np.random.default_rng(42)
    x = rng.normal(size=(8, 10, 4))
    x -= x.mean(axis=1, keepdims=True)
    y = rng.normal(size=(8, 10))
    y = (y - y.mean(axis=1, keepdims=True)) / y.std(axis=1, keepdims=True)
    panel = SimpleNamespace(y=y, count=np.full(8, 10), mask=np.ones_like(y, dtype=bool),
                            active=np.ones(8, dtype=bool))
    evaluator = SimpleNamespace(
        panels={"feedback": panel}, thresholds=np.ones(4),
        segment=lambda i, segment: (None, x[..., i]),
        directed_metrics=lambda *args: dict(ic=1., rank_ic=1., icir=1., coverage=1.),
        config={"reward": dict(member_segment="feedback", alpha=50., beta=0.25, gamma=1., block_days=4)},
    )
    candidates = [SimpleNamespace(tree=i, direction=1) for i in range(4)]
    score, credits = ExactSwapScores(evaluator, candidates).credits((0, 1))

    def direct(i, j):
        # Reference implementation: compute the equal-weight group's daily IC directly.
        signal = x[..., i] + x[..., j]
        daily = (signal * y).mean(axis=1) / signal.std(axis=1)
        return 50 * daily.mean() - 0.25 * daily.reshape(2, 4).mean(axis=1).std()

    assert score == pytest.approx(direct(0, 1))
    for i in (0, 1):
        # A member's swap credit is the mean gain over replacing it with each outsider.
        assert credits[i] == pytest.approx(score - np.mean([direct(1 - i, j) for j in (2, 3)]))
