from pathlib import Path
import sys

import pytest
import torch

from single_factor.hierarchical.expressions.ast import Grammar
from single_factor.hierarchical.generation.models import LowerTask

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "dual_ppo"))
from experiments.dual_ppo.diagnostics.check_ic_objective import RealFirstEdit


def test_first_edit_masks_explicit_hold_and_replays_the_same_law(monkeypatch):
    grammar = Grammar(["close", "volume"], operators=["sub", "delay"], windows=[1, 5],
                      constants=[1., 2.], max_nodes=9)
    editor = RealFirstEdit(grammar, 8, 4, use_task=True, representation="rpn", edit_backend="rpn", learned_stop=True)
    source = grammar.parse("delay(close,5)")
    tree = editor.edit_kernel.from_node(source)
    task = LowerTask(source, (), (), 0.)
    query = editor.task_embedding(task, editor.actor_encoder, editor.actor_task)
    head = editor._sampling_distributions(tree, 0, query)[2](0)[0]
    later = editor._sampling_distributions(tree, 1, query)[2](0)[0]
    assert all(a.replacement != tree for a in head)
    assert any(a.replacement == tree for a in later)
    choices = iter((0, 0))

    def pick(distribution):
        return distribution.logits.new_tensor(next(choices, len(distribution.logits) - 1), dtype=torch.long)

    monkeypatch.setattr(torch.distributions.Categorical, "sample", pick)
    final, rows, edits = editor.discover(source, (), first_edit=True, record=True)
    assert edits == 1 and final.id != source.id and rows[1]["action"] is None
    with torch.no_grad():
        assert [float(editor.replay_logp(row)) for row in rows] == pytest.approx([row["logp"] for row in rows], abs=1e-6)
