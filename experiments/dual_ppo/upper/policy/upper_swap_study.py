"""Compare terminal PPO against exact same-count member replacement advantages."""
from __future__ import annotations

import argparse
from random import Random
from time import perf_counter

import numpy as np
import torch

from experiments.dual_ppo.diagnostics.check_ppo_design import evaluator_for
from experiments.dual_ppo.joint.count_aware_study import CountAwareSelector, OUTPUT as COUNT_AWARE, TEST_DRAWS, draw, encode, roster
from experiments.dual_ppo.diagnostics.count_rule_validation import OUTPUT as COUNT_RULE, mean_scores
from experiments.dual_ppo.history_run import ROOT
from experiments.dual_ppo.lower.progressive_lower_study import independent_tasks
from experiments.dual_ppo.common import POOLS, read_json
from experiments.dual_ppo.joint.train_continuation_budget_trial import study_inputs
from experiments.dual_ppo.upper.count.upper_scale_study import OUTPUT as SCALE, roster_for
from single_factor.hierarchical.comparison.training import seed_all, seed_number
from single_factor.hierarchical.runtime.io import run_lock, save_json, save_torch
from single_factor.hierarchical.selection.swap_training import EPISODES, ExactSwapScores, train_window as train_swap


OUTPUT = ROOT / "var/experiments/market_dual_csi_upper_swap_20261218"


def train_window(selector, evaluator, candidates, name, mode, *, return_rollouts=False, score_factory=ExactSwapScores):
    """Bind experiment-specific encode/draw implementations to the shared swap trainer."""
    return train_swap(selector, evaluator, candidates, name, mode, encode=encode, draw=draw,
                      score_factory=score_factory, return_rollouts=return_rollouts)


def evaluate(selector, evaluator, candidates, task):
    """Average deterministic-sampling policy outcomes over repeated held-out draws."""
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
            # Both arms start from the same frozen count-aware upper policy; only the
            # credit assigned to each selected member differs during training.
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
            # Verification uses a random same-size portfolio as an additional baseline.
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
