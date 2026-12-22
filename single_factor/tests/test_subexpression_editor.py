from collections import Counter
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments" / "dual_ppo"))
from experiments.dual_ppo.joint.count_aware_study import CountAwareSelector
from experiments.dual_ppo.lower.subexpression_editor import SubexpressionKernel, attach_menu
from experiments.dual_ppo.joint.train_continuation_budget_trial import create_editor
from single_factor.hierarchical.expressions.ast import Grammar
from single_factor.hierarchical.comparison.selectors import create_selector
from single_factor.hierarchical.selection.models import SelectionObservation
from single_factor.hierarchical.selection.search import proposal_rng


def fixture_grammar():
    return Grammar(fields=["daily_return", "TurnoverRate", "close", "volume"],
        operators=["add", "sub", "mul", "div", "ts_mean", "ts_rank", "ts_std"],
        windows=[5, 10, 20], max_nodes=24)


def test_independent_subexpression_and_context_actions_are_legal_and_repeatable():
    grammar = fixture_grammar()
    templates = [grammar.parse(text) for text in ("ts_rank(TurnoverRate,20)",
        "mul(daily_return,ts_rank(TurnoverRate,20))", "sub(ts_mean(daily_return,5),ts_mean(daily_return,20))")]
    first, second = [SubexpressionKernel(grammar, templates, menu_size=32) for _ in range(2)]
    source = grammar.parse("daily_return")
    program = first.from_node(source)
    lazy_paths = first.edit_paths(program)
    actions = first.edits(program)
    assert lazy_paths == tuple(sorted({action.path for action in actions}))
    assert actions == second.edits(second.from_node(source))
    assert len(actions) <= 33
    origins = Counter(first.action_origin(program, a) for a in actions)
    assert origins["independent"] and origins["context"] and origins["native"]
    independent = [a for a in actions if first.action_origin(program, a) == "independent"]
    assert any(first.text(a.replacement) == "ts_rank(TurnoverRate,20)" for a in independent)
    for action in actions:
        grammar.validate(first.to_node(first.apply(program, action)))


def test_bounded_edit_policy_replays_the_same_old_probabilities():
    grammar = fixture_grammar()
    config = dict(width=8, corpus={"noise_steps":4}, market_width=9)
    editor = create_editor(grammar, config, "cpu")
    template = grammar.parse("mul(daily_return,ts_rank(TurnoverRate,20))")
    attach_menu(editor, [template], 16)
    market = (0.,)*7 + (1., 0.)
    with proposal_rng(torch.device("cpu"), 83):
        final, trace, _ = editor.discover(template, market, first_edit=True, record=True)
    grammar.validate(final)
    assert trace[0]["action"] is not None
    assert max(abs(float(editor.replay_logp(row)) - row["logp"]) for row in trace) <= 2e-5


def test_targeted_llm_rewrite_is_an_actor_choice_for_its_source():
    grammar = fixture_grammar()
    source = grammar.parse("daily_return")
    target = grammar.parse("ts_rank(TurnoverRate,20)")
    kernel = SubexpressionKernel(grammar, [target], menu_size=16,
                                 targeted=[dict(source=source.text(), ast=target.to_dict())])
    program = kernel.from_node(source)
    matches = [a for a in kernel.edits_at(program, ()) if a.replacement == kernel.from_node(target)]
    assert len(matches) == 1
    assert kernel.action_origin(program, matches[0]) == "llm_targeted"


def test_count_context_warm_start_preserves_policy_and_adds_count_input():
    grammar = fixture_grammar()
    config = dict(width=8, market_width=9, device="cpu", upper={"learning_rate":.0003})
    parent = create_selector("upper_ppo", grammar, config)
    aware = CountAwareSelector(grammar, config)
    aware.warm_start(parent.policy.state_dict())
    trees = tuple(grammar.parse(expr) for expr in ("daily_return", "TurnoverRate", "ts_mean(daily_return,5)"))
    obs = SelectionObservation(trees, ((0.,)*6,)*3, ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.)),
                               (), 2, "test", market=(0.,)*7+(1.,0.), fixed_count=True)
    base, value = parent.policy.distribution(obs)
    actual, actual_value = aware.policy.distribution(obs)
    assert torch.allclose(base.probs, actual.probs)
    assert torch.allclose(value, actual_value)
    from dataclasses import replace
    with torch.no_grad():
        aware.policy.actor.count_context.weight.fill_(1.)
    _, ctx_2, _ = aware.policy.actor(obs)
    _, ctx_3, _ = aware.policy.actor(replace(obs, maximum=3))
    assert not torch.equal(ctx_2, ctx_3)
