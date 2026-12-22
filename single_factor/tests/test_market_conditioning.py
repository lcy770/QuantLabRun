from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from experiments.dual_ppo.market_study import market_features
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.generation.models import LowerPolicy, LowerTask
from single_factor.hierarchical.selection.models import FullBankStarter, SelectionObservation, SelectorPolicy
from single_factor.hierarchical.selection.search import StartBank


def test_market_transforms_only_use_prices_available_by_asof_date():
    dates = pd.date_range("2024-01-01", periods=130, freq="B")
    t = np.arange(len(dates))
    prices = pd.DataFrame({"csi300": 100 * np.exp(t / 1000 + .02 * np.sin(t / 9)),
                           "csi500": 100 * np.exp(t / 2000 + .03 * np.cos(t / 8))}, index=dates)
    changed = prices.copy()
    changed.loc[dates[96]:, "csi500"] *= 2
    original = market_features(prices)
    new = market_features(changed)
    pd.testing.assert_frame_equal(original.iloc[:96], new.iloc[:96])
    assert not original.iloc[96:].equals(new.iloc[96:])


def test_fixed_start_bank_all_3000_have_probability_and_replay():
    trees = [Node(f"f{i}") for i in range(3000)]
    bank = StartBank(trees)
    observation = bank.observe(SimpleNamespace(lower_market=(0.4, 0.1)), None)
    starter = FullBankStarter(8, 3000, 2, 0.1)
    distribution, value = starter.distribution(observation)
    assert observation.ids == tuple(tree.id for tree in trees)
    assert len(distribution.probs) == 3000
    assert distribution.probs.min().item() >= 0.1 / 3000 - 1e-8
    assert torch.isclose(distribution.probs.sum(), torch.tensor(1.0))
    a = starter.sample(observation)
    logp, value, _ = starter.replay_row(a)
    assert abs(a["logp"] - logp.item()) <= 2e-5
    (logp + value).backward()
    assert starter.actor_context[0].weight.grad.abs().sum() > 0
    assert starter.critic[0].weight.grad.abs().sum() > 0
    candidate = SimpleNamespace(tree=Node("outside"), signal_hash="x")
    bank.commit([dict(source_id=trees[0].id, base_reward=.5, eligible=True, candidate=candidate)])
    assert len(bank.entries) == 3000 and bank.entries[trees[0].id]["attempts"] == 1


def test_market_inputs_reach_actor_and_critic_in_both_levels():
    torch.manual_seed(19)
    grammar = Grammar(("open", "close"), operators=("sub", "div", "abs"), max_nodes=5)
    t = grammar.parse("div(close,open)")
    upper = SelectorPolicy(grammar, 8, market_width=2)
    obs = SelectionObservation((t,), ((.05, .02, .1, .99, .02, 0.),), ((1.,),), (),
                               1, "case", True, (.3, -.5))
    p, v = upper.distribution(obs)
    p2, v2 = upper.distribution(replace(obs, market=(-.3, .5)))
    assert not torch.allclose(p.probs, p2.probs) and not torch.allclose(v, v2)
    (p.logits[0] + v).backward()
    for tower in (upper.actor, upper.critic):
        assert tower.market[0].weight.grad.abs().sum() > 0
    lower = LowerPolicy(grammar, width=8, use_task=True, representation="rpn",
                        edit_backend="rpn", learned_stop=True, market_width=2)
    task = LowerTask(t, (), (), 0.0, market=obs.market)
    alternative = replace(task, market=(-.3, .5))
    native = lower.edit_kernel.from_node(t)
    actor = lower.task_embedding(task, lower.actor_encoder, lower.actor_task)
    actor_alt = lower.task_embedding(alternative, lower.actor_encoder, lower.actor_task)
    assert not torch.allclose(actor, actor_alt)
    values = lower.state_values([(native, 1, task), (native, 1, alternative)])
    assert not torch.allclose(values[0], values[1])
    (actor.square().sum() + values.sum()).backward()
    assert lower.actor_market[0].weight.grad.abs().sum() > 0
    assert lower.critic_market[0].weight.grad.abs().sum() > 0
