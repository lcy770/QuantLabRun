from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from single_factor.hierarchical.expressions.ast import Grammar

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "dual_ppo"))
from experiments.dual_ppo.lower.factor_search_policy import PORTFOLIO_DRAWS, SearchEditor, persistent_portfolio_ranking, portfolio_menu


def test_discovery_masks_only_the_first_stop_and_replays_it(monkeypatch):
    grammar = Grammar(["close", "volume"], operators=["sub", "delay"], windows=[1, 5],
                      constants=[1., 2.], max_nodes=9)
    editor = SearchEditor(grammar, 8, 4, use_task=True, representation="rpn", edit_backend="rpn",
                          learned_stop=True)
    source = grammar.parse("delay(close,5)")
    monkeypatch.setattr(torch.distributions.Categorical, "sample",
                        lambda self: self.logits.new_tensor(self.logits.shape[-1] - 1, dtype=torch.long))
    original, legacy, _ = editor.discover(source, (), first_edit=False, record=True)
    assert original == source and len(legacy) == 1 and legacy[0]["action"] is None
    final, rows, edits = editor.discover(source, (), first_edit=True, record=True)
    assert edits == 1 and final != source
    assert [row["step"] for row in rows] == [0, 1]
    assert rows[0]["action"] is not None and rows[1]["action"] is None
    with torch.no_grad():
        assert [float(editor.replay_logp(row)) for row in rows] == pytest.approx(
            [row["logp"] for row in rows], abs=1e-6)


def test_portfolio_comparison_uses_fixed_count_and_only_precheck_data():
    from single_factor.hierarchical.selection.models import SelectionObservation

    def trade(members, weights, window):
        assert window == "validation"
        return {"portfolio_reward": sum(row.direction for row in members)}

    def metrics(tree, window, direction):
        assert window == "validation"
        return dict(ic=.03, rank_ic=.03, icir=.2, coverage=.9)

    class Selector:
        def sample(self, observation, deterministic):
            choices = [i for i in range(4) if i not in observation.selected]
            return {"index": choices[0] if deterministic else choices[int(torch.randint(len(choices), (1,)))]}

    observation = SelectionObservation(tuple(range(4)), ((0.,) * 6,) * 4, ((0.,) * 4,) * 4,
                                       (), 2, "fixed", fixed_count=True)
    candidates = [SimpleNamespace(tree=i, direction=1 if i > 1 else -1) for i in range(4)]
    evaluator = SimpleNamespace(observation=lambda *args: observation, trade_feedback=trade, directed_metrics=metrics,
                                thresholds=(.03, .02, .15, .85), config={"upper": {"max_members": 2}})
    choices, effort = portfolio_menu(evaluator, candidates, Selector(), 17)
    assert len(choices["random"]) == PORTFOLIO_DRAWS
    assert effort["members"] == 2
    assert all(len(set(pair)) == 2 for pairs in choices.values() for pair in pairs)
    assert choices["ppo_greedy"] == [(0, 1)]
    assert choices["random_rerank"] == [(2, 3)]


def test_persistent_portfolio_score_penalizes_weak_windows_and_redundancy():
    def utility(candidates, indices, window):
        assert window in ("search", "validation")
        return {"ic": .04 if indices == (0, 1) and window == "search" else .02}

    evaluator = SimpleNamespace(utility=utility)
    observed = SimpleNamespace(correlations=((1., .95, .10), (.95, 1., .20), (.10, .20, 1.)))
    assert persistent_portfolio_ranking(evaluator, observed, (), (0, 2)) > persistent_portfolio_ranking(
        evaluator, observed, (), (0, 1))
