"""Regression checks for the incentives and separate critic update."""
from datetime import date
from random import Random
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from experiments.dual_ppo.joint.redesign_objective import DiscoveryBank, SplitPPO, terminal_correction, terminal_utility
from experiments.dual_ppo.redesign_experiment import common_tasks
from single_factor.hierarchical.expressions.ast import Node


def test_absolute_start_reward_and_dense_telescope():
    first=terminal_utility(.4,False)
    second=terminal_utility(.8,False)
    assert second>first
    before=-.8; intermediate=.1; end=.4; cost=.002
    for duplicate in (False,True):
        terminal=terminal_utility(end,duplicate,.2)
        rewards=(intermediate-before-cost,end-intermediate-cost,terminal_correction(end,terminal))
        assert np.isclose(sum(rewards)+before,terminal-2*cost)
    assert terminal_utility(.9,True)<=-1.


def test_formula_and_signal_duplicate():
    seed=Node("open")
    bank=DiscoveryBank([seed],"csi300",date(2020,1,1),date(2020,3,1))
    a=SimpleNamespace(tree=Node("close"),signal_hash="first")
    assert not bank.duplicate(a)
    bank.add_seen(a)
    assert bank.duplicate(a)
    assert bank.duplicate(SimpleNamespace(tree=Node("high"),signal_hash="first"))
    assert bank.duplicate(SimpleNamespace(tree=seed,signal_hash="other"))


def test_capacity_and_usage_threshold_require_mature_evidence():
    initial=[Node("open"),Node("close"),Node("low")]
    previous=DiscoveryBank(initial,"csi300",date(2020,1,1),date(2020,2,1))
    previous.total_draws=4999
    previous.drawn.update({initial[0].id:4997,initial[1].id:1,initial[2].id:1})
    previous.produced_qualified.add(initial[0].id)
    previous.discoveries=tuple(SimpleNamespace(tree=Node(name),signal_hash=name,quality=.5) for name in ("high","volume"))
    early=DiscoveryBank(initial,"csi300",date(2020,3,1),date(2020,4,1))
    early.refresh([previous],730,5000,4,.0002)
    assert not early.retired_ids and len(early.active)==1 and early.pending_count==1
    previous.total_draws=5000;previous.drawn[initial[0].id]+=1
    mature=DiscoveryBank(initial,"csi300",date(2020,3,1),date(2020,4,1))
    mature.refresh([previous],730,5000,4,.0002)
    assert len(mature.retired_ids)==1 and initial[0].id not in mature.retired_ids
    assert len(initial)-len(mature.retired_ids)+len(mature.active)==4
    assert np.isclose(mature.last_pruned[0]["usage_rate"],.0002)


def test_persistence_windows_respect_final_holdout(tmp_path):
    dates=np.arange(np.datetime64("2015-01-01"),np.datetime64("2016-01-01"))
    np.save(tmp_path/"dates.npy",dates)
    def task(start):
        return dict(fit={"cache":str(tmp_path)},feedback={"start":str(dates[start]),"end":str(dates[start+19])})
    protocol=dict(config=dict(target_horizon=20,tasks=[task(100),task(210)]),annual_task=dict(feedback=dict(start=str(dates[270]))))
    short=common_tasks(protocol,False);long=common_tasks(protocol,True)
    assert len(short)==len(long)==1
    assert long[0]["feedback"]["end"]==str(dates[159])
    assert short[0]["feedback"]["end"]==str(dates[119])


def test_actor_kl_stop_does_not_stop_critic():
    class Toy(nn.Module):
        def __init__(self):
            super().__init__()
            self.actor=nn.Linear(1,2,bias=False)
            self.critic=nn.Linear(1,1,bias=False)
            self.value_head=nn.Identity()
            nn.init.zeros_(self.actor.weight);nn.init.zeros_(self.critic.weight)

        def rows(self,rows):
            result=[]
            for row in rows:
                dist=torch.distributions.Categorical(logits=self.actor(torch.ones(1)))
                result.append((dist.logits[row["index"]],self.critic(torch.ones(1)).squeeze(),dist.entropy()))
            return result

    model=Toy()
    cfg=dict(learning_rate=.1,ppo=dict(batch_size=2,epochs=4,target_kl=.00001,clip=.2,entropy_weight=0.,max_grad_norm=1.))
    ppo=SplitPPO(model,cfg,upper=True)
    rows=[dict(index=0,logp=-np.log(2.),advantage=1.,value=0.,value_target=1.) for _ in range(8)]
    # Mixed advantages keep a nonzero gradient in the first actor mini-batch.
    for row in rows[4:]:row.update(index=1,advantage=-1.)
    result=ppo.learn(rows,Random(0),lambda b:model.critic(torch.ones(len(b),1)).flatten())
    assert result["kl_early_stop"] and result["actor_steps"]<result["critic_steps"]
    assert result["critic_steps"]==16 and result["value_mae_after"]<result["value_mae_before"]
