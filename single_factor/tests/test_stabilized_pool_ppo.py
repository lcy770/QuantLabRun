from types import SimpleNamespace
import sys
from pathlib import Path

import pytest
import torch

from single_factor.hierarchical.expressions.ast import Grammar
from single_factor.hierarchical.generation.models import LowerTask

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "dual_ppo"))
from experiments.dual_ppo.joint.stabilized_per_pool_study import BoundedEditor, bounded_targets, measure_gradients, normalize_rewards


@pytest.fixture
def editor():
    grammar = Grammar(["close", "volume"], operators=["sub", "div", "delay"], windows=[1, 5],
                      constants=[1., 2.], max_nodes=9)
    return BoundedEditor(grammar, width=8, noise_steps=4, use_task=True,
                         representation="rpn", edit_backend="rpn", learned_stop=True)


def test_editor_records_only_real_decisions_when_budget_expires(editor, monkeypatch):
    monkeypatch.setattr(torch.distributions.Categorical, "sample", lambda self: self.logits.new_tensor(0, dtype=torch.long))
    source = editor.grammar.parse("delay(close,5)")
    final, rows = editor.sample(source, task=LowerTask(source, (), (), 0.), pack_actions=True)
    assert [row["step"] for row in rows] == [4, 3, 2, 1]
    assert all(row["action"] is not None for row in rows)
    assert final == editor.as_node(rows[-1]["after"])
    with torch.no_grad():
        assert [float(editor.replay_logp(row)) for row in rows] == pytest.approx(
            [row["logp"] for row in rows], abs=1e-6)
    _, unrecorded = editor.sample(source, record=False)
    assert unrecorded == []


def test_early_stop_is_retained(editor, monkeypatch):
    monkeypatch.setattr(torch.distributions.Categorical, "sample",
                        lambda self: self.logits.new_tensor(self.logits.shape[-1] - 1, dtype=torch.long))
    source = editor.grammar.parse("delay(close,5)")
    final, rows = editor.sample(source, task=LowerTask(source, (), (), 0.))
    assert final == source
    assert len(rows) == 1 and rows[0]["action"] is None and rows[0]["step"] == 4


def test_fifty_edits_fit_the_original_time_embedding_and_replay(editor, monkeypatch):
    policy = BoundedEditor(editor.grammar, width=8, noise_steps=4, edit_budget=50, use_task=True,
                           representation="rpn", edit_backend="rpn", learned_stop=True)
    monkeypatch.setattr(torch.distributions.Categorical, "sample", lambda self: self.logits.new_tensor(0, dtype=torch.long))
    source = policy.grammar.parse("delay(close,5)")
    final, rows = policy.sample(source, task=LowerTask(source, (), (), 0.), pack_actions=True)
    assert [row["edits_left"] for row in rows] == list(range(50, 0, -1))
    assert {row["step"] for row in rows} == {1, 2, 3, 4}
    assert final == policy.as_node(rows[-1]["after"])
    with torch.no_grad():
        assert [float(policy.replay_logp(row)) for row in rows] == pytest.approx(
            [row["logp"] for row in rows], abs=1e-6)


def test_budget_boundary_charges_edits_and_allocates_credit_once(editor, monkeypatch):
    monkeypatch.setattr(torch.distributions.Categorical, "sample", lambda self: self.logits.new_tensor(0, dtype=torch.long))
    source = editor.grammar.parse("delay(close,5)")
    final, edits = editor.sample(source, task=LowerTask(source, (), (), 0.))
    for row in edits:
        row["prefix_seconds"] = 0.
    proposal = dict(rows=[{"value": 0., "prefix_seconds": 0.}, *edits], preparation_seconds=0., seconds=0.,
                    proposal_id="first", base_reward=.6, candidate=SimpleNamespace(tree=final, quality=.6))
    rows, feedback = bounded_targets(editor, [proposal], lambda tree: (.3, 0.),
                                     {"first": {"value": .2}}, 1., .01, 1.)
    assert feedback[0]["budget_exhausted"]
    assert feedback[0]["distinct_formulas"] + feedback[0]["revisits"] == 5
    assert feedback[0]["reward"] == pytest.approx(.6 - .04 + .2)
    assert sum(row["reward"] for row in rows) == pytest.approx(feedback[0]["reward"])
    assert rows[-1]["value_target"] == pytest.approx(rows[-1]["reward"])


def test_upper_rewards_telescope_and_constant_window_is_finite():
    rollouts = [[{"value": 0.}, {"value": 0.}] for _ in range(2)]
    center, scale = normalize_rewards(rollouts, [[1., 2.], [2., 4.]], 1.)
    assert (center, scale) == (3., 1.)
    assert [rows[0]["return"] for rows in rollouts] == [-1., 1.]
    assert rollouts[0][1]["reward"] == 1.
    center, scale = normalize_rewards(rollouts, [[4., 4.], [4., 4.]], 1.)
    assert center == 4. and scale > 0.
    assert all(row["reward"] == 0. for rows in rollouts for row in rows)


def test_gradient_diagnostics_capture_norm_before_clipping():
    parameter = torch.nn.Parameter(torch.ones(1))
    (10 * parameter.sum()).backward()
    with measure_gradients() as values:
        torch.nn.utils.clip_grad_norm_([parameter], 1.)
    assert values == [(10., 1.)]
    assert parameter.grad.item() == pytest.approx(1., abs=1e-6)
