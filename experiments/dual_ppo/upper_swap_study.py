"""Compare terminal PPO against exact same-count member replacement advantages."""
from __future__ import annotations

import argparse
from random import Random
from time import perf_counter

import numpy as np
import torch

from check_ppo_design import evaluator_for
from count_aware_study import CountAwareSelector, OUTPUT as COUNT_AWARE, TEST_DRAWS, draw, encode, roster
from count_rule_validation import OUTPUT as COUNT_RULE, mean_scores
from history_run import ROOT
from progressive_lower_study import independent_tasks
from strict_coverage_study import POOLS, read_json
from train_continuation_budget_trial import study_inputs
from upper_scale_study import OUTPUT as SCALE, roster_for
from single_factor.hierarchical.comparison_training import seed_all, seed_number
from single_factor.hierarchical.io import run_lock, save_json, save_torch
from single_factor.hierarchical.ppo import complete_returns, gae_targets
from single_factor.hierarchical.selection_evaluation import member_deficiency


OUTPUT = ROOT / "var/experiments/market_dual_csi_upper_swap_20261218"
EPISODES = 16


class ExactSwapScores:
    """Compute all equal-weight replacement utilities from daily cross-sectional Gram matrices."""
    def __init__(self, evaluator, candidates):
        scoring = evaluator.panels["feedback"]
        signals = np.stack([evaluator.segment(c.tree,"feedback")[1]*c.direction for c in candidates], axis=-1)
        centered = np.where(scoring.mask[...,None], signals, 0.)
        centered = np.where(scoring.mask[...,None], centered-centered.sum(axis=1)[:,None,:]/scoring.count[:,None,None],0.)
        self.gram = np.einsum("dni,dnj->dij",centered,centered,optimize=True)/scoring.count[:,None,None]
        self.cross = np.einsum("dni,dn->di",centered,scoring.y,optimize=True)/scoring.count[:,None]
        self.active = scoring.active
        self.deficiency = np.array([member_deficiency(evaluator.directed_metrics(c.tree,"feedback",c.direction),
                                                       evaluator.thresholds) for c in candidates])
        self.settings = evaluator.config["reward"]
        if self.settings.get("portfolio_weight") or self.settings["member_segment"] != "feedback":
            raise ValueError("Exact swap rewards require the existing statistical objective")

    def utility(self, variance, cross, deficiency):
        daily = np.divide(cross,np.sqrt(np.maximum(variance,0.)),out=np.zeros_like(cross),
                          where=(variance>1e-20)&self.active)
        daily = np.clip(daily,-1.,1.)
        blocks = np.stack([daily[...,start:start+self.settings["block_days"]].mean(-1)
                           for start in range(0,len(self.active),self.settings["block_days"])],axis=-1)
        return self.settings["alpha"]*daily.mean(-1)-self.settings["beta"]*blocks.std(-1)-self.settings["gamma"]*deficiency

    def credits(self, selected):
        group = np.array(selected,dtype=int)
        rest = np.array([i for i in range(len(self.deficiency)) if i not in selected],dtype=int)
        row_sums = self.gram[:,:,group].sum(-1)
        base_variance = row_sums[:,group].sum(-1)
        base_cross = self.cross[:,group].sum(-1)
        base_deficiency_sum = self.deficiency[group].sum()
        base = float(self.utility(base_variance,base_cross,base_deficiency_sum/len(group)))
        if not len(rest):
            return base,{int(i):0. for i in group}
        diagonal=np.diagonal(self.gram,axis1=1,axis2=2)
        variance = (base_variance[:,None,None] - 2.*row_sums[:,group,None]
                    + diagonal[:,group,None] + 2.*row_sums[:,None,rest]
                    - 2.*self.gram[:,group[:,None],rest] + diagonal[:,None,rest])
        cross = base_cross[:,None,None] - self.cross[:,group,None] + self.cross[:,None,rest]
        deficit = (base_deficiency_sum-self.deficiency[group,None]+self.deficiency[None,rest])/len(group)
        utilities = self.utility(variance.transpose(1,2,0),cross.transpose(1,2,0),deficit)
        return base,dict(zip(map(int,group),map(float,base-utilities.mean(axis=1)),strict=True))


def train_window(selector, evaluator, candidates, name, mode, *, return_rollouts=False):
    observation = evaluator.observation(candidates,evaluator.config["upper"]["max_members"])
    count = observation.maximum
    if not candidates:
        raise ValueError("Missing candidate pool")
    encodings=encode(selector.policy,observation)
    device=next(selector.policy.parameters()).device
    swaps=ExactSwapScores(evaluator,candidates) if mode=="swap" else None
    histories, values, differences, ics = [], [], [], []
    combinations = set()
    for i in range(EPISODES):
        group, trace = draw(selector.policy,observation,count,encodings,device,
                           seed_number("upper_swap_train",name,i),record=True)
        score=evaluator.utility(candidates,group,"feedback")
        value=score["utility"]
        ics.append(score["ic"])
        combinations.add(group)
        trace[-1]["reward"]=value
        complete_returns(trace)
        gae_targets(trace,1.)
        if swaps is not None:
            exact, credits=swaps.credits(group)
            differences.append(abs(exact-value))
            if differences[-1]>2e-7:
                raise ValueError("Exact swap score does not match the production reward")
            for row in trace:
                row["advantage"]=credits[row["index"]]
        histories.append(trace)
        values.append(value)
    result=selector.learn(histories,Random(seed_number("upper_swap_update",name)))
    metrics = dict(count=count,episodes=EPISODES,mean_reward=float(np.mean(values)),
                   mean_ic=float(np.mean(ics)),unique_combinations=len(combinations),
                   alternatives_per_member=len(candidates)-count,max_reward_error=max(differences,default=0.),**result)
    return (metrics, histories) if return_rollouts else metrics


def evaluate(selector, evaluator, candidates, task):
    observation=evaluator.observation(candidates,evaluator.config["upper"]["max_members"])
    count=observation.maximum
    encodings=encode(selector.policy,observation)
    device=next(selector.policy.parameters()).device
    groups=[draw(selector.policy,observation,count,encodings,device,seed_number("upper_swap_eval",task,i))[0]
            for i in range(TEST_DRAWS)]
    return mean_scores(evaluator,candidates,groups)


def run(pool,device):
    torch.set_num_threads(2)
    seed_all(71)
    if device=="cuda":
        torch.cuda.set_per_process_memory_fraction(.2)
    config,grammar,_,bank,later,_,_=study_inputs(pool)
    config={**config,"device":device,"signal_cache_size":192}
    config["upper"]["dynamic_fixed_counts"]=read_json(COUNT_RULE/pool/"validated_counts.json")["regime_counts"]
    tasks={task["name"]:task for task in [*config["tasks"],*later,*independent_tasks(pool)]}
    by_id={tree.id:tree for tree in bank}
    scale=read_json(SCALE/pool/"comparison.json")
    source=torch.load(COUNT_AWARE/pool/"selector.pt",map_location="cpu",weights_only=True)
    root=OUTPUT/pool
    with run_lock(root):
        path=root/"comparison.json"
        report=read_json(path) if path.exists() else dict(pool=pool,device=device,counts=config["upper"]["dynamic_fixed_counts"],
            episodes=EPISODES,eval_draws=TEST_DRAWS,training={},verification={})
        models={}
        for mode in ("absolute","swap"):
            selector=CountAwareSelector(grammar,config)
            selector.restore(source)
            if mode not in report["training"]:
                logs=[]
                for item in scale["training"]:
                    task=tasks[item["task"]]
                    evaluator=evaluator_for(task,config,grammar)
                    candidates=roster(evaluator,by_id,item)
                    began=perf_counter()
                    metrics=train_window(selector,evaluator,candidates,task["name"],mode)
                    logs.append(dict(task=task["name"],seconds=perf_counter()-began,**metrics))
                    print(pool,mode,task["name"],"trained",flush=True)
                save_torch(root/f"{mode}.pt",selector.checkpoint())
                report["training"][mode]=logs
                save_json(path,report)
            else:
                selector.restore(torch.load(root/f"{mode}.pt",map_location=device,weights_only=True))
            selector.policy.eval()
            models[mode]=selector
        for task in [*later,*independent_tasks(pool)]:
            name=task["name"]
            if name in report["verification"]:
                continue
            evaluator=evaluator_for(task,config,grammar)
            candidates,attempts=roster_for(evaluator,bank,task)
            count=evaluator.observation(candidates,None).maximum
            rng=Random(seed_number("upper_swap_random",name))
            groups=[tuple(sorted(rng.sample(range(len(candidates)),count))) for _ in range(TEST_DRAWS)]
            result={mode:evaluate(selector,evaluator,candidates,name) for mode,selector in models.items()}
            result["random"]=mean_scores(evaluator,candidates,groups)
            report["verification"][name]=dict(count=count,candidates=len(candidates),screened=attempts,results=result)
            save_json(path,report)
            print(pool,name,{m:round(v["utility"],3) for m,v in result.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool",choices=POOLS,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=p.parse_args()
    run(args.pool,args.device)
