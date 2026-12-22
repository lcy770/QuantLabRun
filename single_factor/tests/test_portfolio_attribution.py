from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "dual_ppo"))
from experiments.dual_ppo.evaluation.portfolio_attribution_trial import factor_sleeves, ranked_weights


def test_sleeves_aggregate_holdings_and_keep_the_cash_of_an_unavailable_member():
    one = np.array([[10., 9., 1., 0.], [10., 9., 1., 0.]])
    two = np.array([[0., 15., 16., 1.], [np.nan, np.nan, np.nan, np.nan]])
    weights = factor_sleeves([one, two], (3, 4), k=2)
    np.testing.assert_allclose(weights, [[.25, .50, .25, 0.], [.25, .25, 0., 0.], [0., 0., 0., 0.]])


def test_vote_and_score_portfolios_can_use_the_same_breadth():
    signal = np.array([[10., 9., 8., 25.]])
    votes = np.array([[.25, .50, .25, 0.]])
    score_weights = ranked_weights(signal, [2])
    vote_weights = ranked_weights(signal, [2], sleeves=votes)
    np.testing.assert_allclose(score_weights, [[.5, 0., 0., .5]])
    np.testing.assert_allclose(vote_weights, [[.5, .5, 0., 0.]])
    assert vote_weights.sum() == pytest.approx(score_weights.sum())
