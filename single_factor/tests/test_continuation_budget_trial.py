from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "dual_ppo"))
import experiments.dual_ppo.joint.train_continuation_budget_trial as trial


def test_uncertain_advantage_requests_more_independent_draws():
    assert trial.adaptive_draws([-.2, .2] * 4, .1, 0., 0.) == 128
    assert trial.adaptive_draws([-.2, .2] * 4, .1, 0., 1.) == 32
    assert trial.adaptive_draws([.2] * 8, .1, 0., 0.) == 32


def test_dense_rewards_preserve_total_and_do_not_extend_past_the_cap(monkeypatch):
    class Editor:
        def as_node(self, item):
            return item

    rows = [dict(tree=0, after=1, action="edit", value=0.), dict(tree=1, after=2, action="edit", value=0.)]
    inspected = []

    def estimate(editor, row, stop_value, mode, seed):
        inspected.append((row["after"], stop_value))
        return .12, 32, 8

    monkeypatch.setattr(trial, "estimate_next", estimate)
    change, draws, pilot = trial.targets(Editor(), rows, {0: .20, 1: .30, 2: .35}.__getitem__, "adaptive", 11)
    assert change == pytest.approx(.15)
    assert [row["reward"] for row in rows] == pytest.approx([.098, .048])
    assert rows[0]["return"] == pytest.approx(.146)
    assert rows[1]["value_target"] == pytest.approx(.148)
    assert rows[0]["advantage"] == pytest.approx(.118)
    assert inspected == [(1, pytest.approx(.10))] and draws == [32] and pilot == 8


class BranchEditor:
    actor_encoder = actor_task = None
    edit_kernel = SimpleNamespace(apply=lambda state, action: action)
    as_node = staticmethod(lambda state: state)

    def task_embedding(self, *args):
        return None

    def _sampling_distributions(self, state, step, query):
        edit, stop = {"A": (.75, .25), "B": (1., 0.), "C": (0., 1.)}[state]
        weights = [edit] if step == 0 else [edit, stop]
        logits = SimpleNamespace(logits=torch.tensor(weights, dtype=torch.float64).log())
        replacement = {"A": "B", "B": "C", "C": "C"}[state]
        return ((),), logits, lambda index: ([replacement], SimpleNamespace(logits=torch.zeros(1))), None

    def state_values(self, states):
        assert states == [("B", 1, "market")]
        return torch.tensor([.2], dtype=torch.float64)


@pytest.mark.parametrize("mode", ["calibrated", "one_hundred"])
def test_next_step_uses_fixed_draws_with_exact_stop(mode):
    estimate, draws, pilot = trial.estimate_next(
        BranchEditor(), {"after": "A", "task": "market"}, .1, mode, 19)
    assert (draws, pilot) == (100, 0)
    assert estimate == pytest.approx(.25 * .1 + .75 * (.2 - trial.EDIT_COST))


def test_calibration_scores_completed_paths_with_stop_and_cap():
    editor = BranchEditor()
    scores = {"A": .15, "B": .4, "C": .7}
    row = dict(tree="A", task="market", step=1)
    stopped = trial.endpoint_target(editor, row, scores.__getitem__, .1, 3, 8, 19)
    capped = trial.endpoint_target(editor, row, scores.__getitem__, .1, 1, 8, 19)
    assert stopped["target"] == pytest.approx(.25 * .05 + .75 * (.6 - 2 * trial.EDIT_COST))
    assert (stopped["samples"], stopped["cap_hits"]) == (8, 0)
    assert capped["target"] == pytest.approx(.25 * .05 + .75 * (.3 - trial.EDIT_COST))
    assert (capped["samples"], capped["cap_hits"]) == (8, 8)


def test_endpoint_calibration_changes_only_the_selected_critic_target(monkeypatch):
    monkeypatch.setattr(trial, "estimate_next", lambda *args: (.25, 100, 0))
    rows = [dict(tree="A", after="B", step=0, task="market", action="B", value=0.),
            dict(tree="B", after="B", step=1, task="market", action=None, value=0.)]
    trial.targets(BranchEditor(), rows, {"A": .1, "B": .2, "C": .4}.__getitem__,
                  "calibrated", 12, calibrate_rows=(0,))
    assert rows[0]["value_target"] == pytest.approx(.3 - 2 * trial.EDIT_COST)
    assert rows[0]["critic_calibration"]["single_path_target"] == pytest.approx(.1 - trial.EDIT_COST)
    assert rows[0]["advantage"] == pytest.approx(.25 - trial.EDIT_COST)
    assert rows[1]["value_target"] == pytest.approx(.1)
    assert "critic_calibration" not in rows[1]
