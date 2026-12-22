"""Paired ablations and parallel 48-hour training for the repaired dual PPO."""
from __future__ import annotations

# Allow direct script execution from any working directory by adding the repo root.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.dual_ppo.protocol import source_manifest
import argparse
from copy import deepcopy
from datetime import date, datetime
import gc
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint

from experiments.dual_ppo.annual_long_train import OUTPUT as PREVIOUS, LongGenerator, monthly_ic, selector_for
from experiments.dual_ppo.diagnostics.check_factor_search import CHECK_THRESHOLDS, check_marks
from experiments.dual_ppo.history_run import ROOT, compact_task, keep_computer_awake
from experiments.dual_ppo.joint.redesign_objective import ARMS, DiscoveryBank, RedesignedGenerator, PersistentEvaluator, PersistentSwapScores, collect_novel, redesigned_selector
import experiments.dual_ppo.upper.policy.upper_swap_study as upper
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.comparison.training import seed_all, seed_number
from single_factor.hierarchical.evaluation.metrics import prediction_for, prediction_rank_ic
from single_factor.hierarchical.runtime.io import digest, save_json, save_torch, run_lock
from single_factor.hierarchical.selection.config import file_hash
from single_factor.hierarchical.selection.evaluation import SelectionEvaluator
from single_factor.hierarchical.selection.search import CandidatePool, StartBank, build_candidate_pool, select_members


OUTPUT=ROOT/"var/experiments/market_dual_csi_reward_critic_20261220"
POOLS=("csi300","csi500")
BASE_BATCHES=12
PILOT_ATTEMPTS=256
ANNUAL_ATTEMPTS=2048
HOURS=48.


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def common_tasks(protocol, persistent):
    """Match F/G/A across all arms, with 60-day R only for the persistence arm."""
    config=protocol["config"]
    horizon=config["target_horizon"]
    cache=Path(config["tasks"][0]["fit"]["cache"])
    dates=np.load(cache/"dates.npy").astype("datetime64[D]")
    cutoff=dates.searchsorted(np.datetime64(protocol["annual_task"]["feedback"]["start"]))
    tasks=[]
    for original in config["tasks"]:
        start=dates.searchsorted(np.datetime64(original["feedback"]["start"]))
        end=start+59
        if end+horizon>=cutoff:continue
        task=deepcopy(original)
        if persistent:task["feedback"]["end"]=str(dates[end])
        tasks.append(task)
    return tasks


def prepare(pool,arm,stage,batches,hours,attempts):
    protocol=read(PREVIOUS/pool/"hours_48/protocol/protocol.json")
    config=deepcopy(protocol["config"])
    config.update(device="cuda",torch_threads=1,signal_cache_size=32)
    tasks=common_tasks(protocol,arm=="persistence")
    if stage!="main":
        # Same six disjoint-in-calendar fixtures per arm. The pilot tests the implementation and direction of change.
        indices=np.linspace(0,len(tasks)-1,6,dtype=int)
        tasks=[tasks[i] for i in indices]
    if stage=="smoke":
        tasks=tasks[:1]
        config["lower"]["batch_formulas"]=2
        config["upper"].update(seed_target=32,pool_attempts=4)
    if arm=="persistence":config["reward"]["gamma"]=1.
    parent=Path(protocol["annual_long_train"]["parent_checkpoint"])
    if file_hash(parent)!=protocol["annual_long_train"]["parent_sha256"]:
        raise ValueError("Original parent checkpoint checksum changed")
    spec=dict(pool=pool,arm=arm,stage=stage,batches=batches,hours=hours,annual_attempts=attempts,
              parent_checkpoint=str(parent),parent_sha256=file_hash(parent),tasks=tasks,
              annual_task=protocol["annual_task"],dates=protocol["dates"],
              reward=config["reward"],data_fields=config["grammar"]["fields"],
              feedback_days=60 if arm=="persistence" else 20,
              # Version 2 hashes full repo-relative paths, avoiding basename collisions
              # between modules such as generation/models.py and selection/models.py.
              protocol_version=2, source_code_sha256=source_manifest(),
              warm_start="same frozen pre-long-training policy weights; fresh optimizers for all ablations",
              annual_is_development=True)
    return config,spec


def initial_library(config,grammar):
    initial=[grammar.validate(Node.from_dict(json.loads(line)["ast"]))
             for line in Path(config["initial_library"]).read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(initial)!=3000 or len({t.id for t in initial})!=3000:raise ValueError("Expected 3000 unique original seeds")
    return initial


def models(grammar,config,initial,arm):
    generator=LongGenerator(grammar,config) if arm=="current" else RedesignedGenerator(grammar,config,initial,arm)
    selector=redesigned_selector(grammar,config,arm in ("critic","persistence"))
    return generator,selector


def evaluator_for(grammar,task,config,feedback=True,persistent=False):
    panes=compact_task(task,config,with_feedback=feedback)
    expected=int(task["pool"][-3:])
    gaps=[]
    for name,panel in panes.items():
        counts=panel.membership.sum(1)
        if (counts>expected).any() or (counts<=0).any():raise ValueError("Invalid historical stock-pool membership")
        gaps.extend(dict(segment=name,date=str(day),available=int(count),expected=expected)
                    for day,count in zip(panel.dates,counts,strict=True) if count<expected)
    evaluator=(PersistentEvaluator if persistent else SelectionEvaluator)(grammar,panes,config)
    evaluator.membership_shortfalls=gaps
    return evaluator


def bank_for(task,evaluator,initial,banks,arm):
    name=task["name"]
    if name not in banks:
        if arm=="current":banks[name]=StartBank(initial)
        else:
            search=date.fromisoformat(str(evaluator.panels["search"].dates[0]))
            maturity=date.fromisoformat(str(evaluator.panels["feedback"].ends[-1] if "feedback" in evaluator.panels else evaluator.panels["validation"].ends[-1]))
            banks[name]=DiscoveryBank(initial,task["pool"],search,maturity)
    bank=banks[name]
    if arm!="current":bank.refresh_from(banks.values())
    return bank


def merge_candidates(candidates,capacity):
    pool=CandidatePool(capacity)
    for c in sorted(candidates,key=lambda x:(-x.quality,x.tree.id)):
        pool.add(dict(candidate=c,eligible=True))
    return pool.candidates


def seed_candidates(evaluator,initial,config,task):
    pool=CandidatePool(config["search"]["candidate_capacity"])
    rng=Random(seed_number(task["name"],"upper_initial_candidates"))
    for i,tree in enumerate(rng.sample(initial,min(len(initial),config["upper"]["seed_screen_limit"]))):
        candidate,eligible=evaluator.assess(tree,f"initial_{i}")
        pool.add(dict(candidate=candidate,eligible=eligible))
        if len(pool.candidates)>=config["upper"]["seed_target"]:break
    return pool.candidates


def generate(generator,evaluator,bank,config,task,count,tag,arm,background=(),record=False):
    rng=Random(seed_number(task["name"],tag,0))
    if arm=="current":
        return build_candidate_pool(generator,evaluator,bank,config,rng,1.,task,count,tag,None,record=record,background=background)
    return collect_novel(generator,evaluator,bank,config,rng,task,count,tag,background,record)


def attempt_rows(proposals):
    return [dict(proposal_id=p["proposal_id"],source_id=p["source_id"],formula=p["candidate"].tree.text() if p["candidate"] else None,
                 quality=p["candidate"].quality if p["candidate"] else -1.,eligible=bool(p["eligible"]),
                 duplicate=bool(p["duplicate"]),accepted=bool(p["accepted"])) for p in proposals]


def report_progress(home,state,spec,bank=None):
    history=state["history"]
    progress=dict(phase=state["phase"],joint_batches=state["batches"],training_hours=state["seconds"]/3600.,
                  requested_hours=spec["hours"],requested_batches=spec["batches"],latest=history[-1] if history else {},
                  active_library=(len(bank.entries)-len(bank.retired_ids)+len(bank.active)) if isinstance(bank,DiscoveryBank) else 3000,
                  latest_update=datetime.now().astimezone().isoformat())
    if isinstance(bank,DiscoveryBank):
        progress.update(active_additions=len(bank.active),pruned_this_window=list(bank.last_pruned),waiting_for_space=bank.pending_count)
    save_json(home/"progress.json",progress)


def train(home,config,spec,grammar,initial):
    seed_all(0)
    generator,selector=models(grammar,config,initial,spec["arm"])
    checkpoint=home/"checkpoint.pt"
    if checkpoint.exists():
        saved=load_checkpoint(checkpoint,map_location="cpu")
        if saved["identity"]!=digest(spec):raise ValueError("Incompatible checkpoint protocol")
        if saved["state"]["phase"]=="complete":return
        generator.restore(saved["generator"]);selector.restore(saved["selector"])
        state,banks,rosters=saved["state"],saved["banks"],saved["rosters"]
        initial_rosters=saved["initial_rosters"]
        del saved
    else:
        parent=load_checkpoint(spec["parent_checkpoint"],map_location="cpu")
        if spec["arm"]=="current":generator.policy.load_state_dict(parent["generator"]["policy"])
        else:generator.warm_start(parent["generator"])
        selector.policy.load_state_dict(parent["selector"]["policy"])
        del parent
        state=dict(phase="training",batches=0,seconds=0.,history=[]);banks={};rosters={};initial_rosters={}
    persistent=spec["arm"]=="persistence"
    while (spec["hours"] is None or state["seconds"]<spec["hours"]*3600) and (spec["batches"] is None or state["batches"]<spec["batches"]):
        iteration=state["batches"]
        tasks=spec["tasks"].copy()
        cycle,offset=divmod(iteration,len(tasks))
        Random(seed_number("redesign_tasks",cycle)).shuffle(tasks)
        task=tasks[offset];name=task["name"]
        seed_all(seed_number("redesign",iteration))
        started=perf_counter()
        evaluator=evaluator_for(grammar,task,config,persistent=persistent)
        bank=bank_for(task,evaluator,initial,banks,spec["arm"])
        if name not in initial_rosters:initial_rosters[name]=seed_candidates(evaluator,initial,config,task)
        base=rosters.get(name,() if spec["arm"]=="current" else initial_rosters[name])
        pool,proposals,lower_generation=generate(generator,evaluator,bank,config,task,config["lower"]["batch_formulas"],
                                                f"lower_{iteration}",spec["arm"],base,True)
        contributions={}
        if pool.candidates:
            obs=evaluator.observation(pool.candidates,config["upper"]["max_members"])
            _,_,_,contributions=select_members(selector,obs,evaluator,pool.candidates,contribution_ids={p["proposal_id"] for p in proposals})
        lower=generator.learn(proposals,Random(seed_number("lower_update",iteration)),contributions,evaluator=evaluator,reference_seconds=1.)
        # Maintain a persistent, unique G-qualified roster instead of discarding earlier useful discoveries.
        background=(initial_rosters[name] if spec["arm"]=="current" else
                    merge_candidates([*base,*pool.candidates],config["search"]["candidate_capacity"]))
        fresh,new_proposals,upper_generation=generate(generator,evaluator,bank,config,task,config["upper"]["pool_attempts"],
                                                      f"upper_pool_{iteration}",spec["arm"],background,False)
        rosters[name]=fresh.candidates
        if fresh.candidates:
            # Inject the persistence-aware score class explicitly instead of patching
            # the module global, so nested or concurrent calls keep their own factory.
            upper_metrics = upper.train_window(
                selector, evaluator, fresh.candidates, f"{name}:{iteration}", "swap",
                score_factory=PersistentSwapScores if persistent else upper.ExactSwapScores,
            )
        else:upper_metrics={"episodes":0,"mean_ic":0.,"mean_reward":0.}
        elapsed=perf_counter()-started
        state["seconds"]+=elapsed;state["batches"]+=1
        entry=dict(batch=state["batches"],task=name,seconds=elapsed,lower=lower,upper=upper_metrics,
                   lower_generation=lower_generation,upper_generation=upper_generation,
                   eligible=sum(p["eligible"] for p in proposals),duplicate=sum(p["duplicate"] for p in proposals),
                   new=sum(p["accepted"] for p in proposals),membership_shortfalls=evaluator.membership_shortfalls)
        state["history"].append(entry)
        save_torch(checkpoint,dict(identity=digest(spec),state=state,generator=generator.checkpoint(),selector=selector.checkpoint(),banks=banks,rosters=rosters,initial_rosters=initial_rosters))
        save_json(home/"attempts"/f"batch_{state['batches']:06d}.json",dict(lower=attempt_rows(proposals),upper=attempt_rows(new_proposals)))
        save_json(home/"training_history.json",state["history"]);report_progress(home,state,spec,bank)
        print(spec["pool"],spec["stage"],spec["arm"],"joint",state["batches"],"seconds",round(elapsed,1),
              "new",entry["new"],"dups",entry["duplicate"],"upper IC",round(upper_metrics["mean_ic"],4),flush=True)
        del evaluator,proposals,new_proposals,pool,fresh,base,background,contributions
        gc.collect()
    state["phase"]="complete"
    save_torch(checkpoint,dict(identity=digest(spec),state=state,generator=generator.checkpoint(),selector=selector.checkpoint(),banks=banks,rosters=rosters,initial_rosters=initial_rosters))
    report_progress(home,state,spec)


def annual_verify(home,config,spec,grammar,initial):
    target=home/"annual_validation";target.mkdir(exist_ok=True)
    if (target/"report.json").exists():return
    checkpoint=home/"checkpoint.pt"
    lock_path=target/"locked_candidates.pt"
    identity=file_hash(checkpoint)
    if lock_path.exists():
        locked=load_checkpoint(lock_path,map_location="cpu")
        if locked["model_sha256"]!=identity:raise ValueError("Frozen annual model changed")
    else:
        saved=load_checkpoint(checkpoint,map_location="cpu")
        if saved["state"]["phase"]!="complete":raise ValueError("Annual verification requires completed training")
        generator,selector=models(grammar,config,initial,spec["arm"])
        generator.restore(saved["generator"]);selector.restore(saved["selector"])
        generator.policy.eval();selector.policy.eval()
        task=spec["annual_task"]
        evaluator=evaluator_for(grammar,task,config,feedback=False)
        banks=saved["banks"];bank=bank_for(task,evaluator,initial,banks,spec["arm"])
        del saved,banks
        known={t.id for t in initial};ids=set();hashes=set();discoveries=[];eligibles=dups=0
        attempt_ids=set(known);attempt_signals=set();common_duplicates=0
        start=perf_counter()
        for offset in range(0,spec["annual_attempts"],32):
            count=min(32,spec["annual_attempts"]-offset)
            pool,proposals,_=generate(generator,evaluator,bank,config,task,count,f"annual_{offset}",spec["arm"],record=False)
            eligibles+=sum(p["eligible"] for p in proposals);dups+=sum(p["duplicate"] for p in proposals)
            for proposal in proposals:
                c=proposal["candidate"]
                if c is not None:
                    common_duplicates+=int(c.tree.id in attempt_ids or c.signal_hash in attempt_signals)
                    attempt_ids.add(c.tree.id);attempt_signals.add(c.signal_hash)
            for c in pool.discoveries:
                if c.tree.id not in known and c.tree.id not in ids and c.signal_hash not in hashes:
                    ids.add(c.tree.id);hashes.add(c.signal_hash);discoveries.append(c)
            save_json(target/"progress.json",dict(phase="mining",attempts=offset+count,budget=spec["annual_attempts"],g_qualified=len(discoveries)))
            save_json(target/f"attempts_{offset:05d}.json",attempt_rows(proposals))
        candidates=sorted(discoveries,key=lambda c:(-c.quality,c.tree.id))[:64]
        if candidates:
            observation=evaluator.observation(candidates,config["upper"]["max_members"])
            with torch.no_grad():_,chosen,_,_=select_members(selector,observation,evaluator,candidates,segment="validation",deterministic=True,contribution_ids=())
        else:chosen=[]
        locked=dict(model_sha256=identity,discoveries=discoveries,candidates=candidates,chosen=chosen,
                    attempts=spec["annual_attempts"],eligible_attempts=eligibles,duplicate_attempts=common_duplicates,
                    algorithm_duplicate_attempts=dups,mining_seconds=perf_counter()-start)
        save_torch(lock_path,locked)
        save_json(target/"selection_lock.json",dict(model_sha256=identity,formulas=[dict(id=c.tree.id,expression=c.tree.text(),direction=c.direction) for c in discoveries],
                                                   selected_ids=[candidates[i].tree.id for i in chosen]))
        del generator,selector,evaluator,bank
        torch.cuda.empty_cache();gc.collect()
    annual=evaluator_for(grammar,spec["annual_task"],config,feedback=True)
    expected_days=spec["dates"]["validation_signal_days"]
    if len(annual.panels["feedback"].dates)!=expected_days or any(x["segment"]=="feedback" for x in annual.membership_shortfalls):
        raise ValueError("Annual feedback differs from the frozen validation calendar or membership")
    candidates=locked["candidates"];chosen=locked["chosen"]
    scores={}
    for index,c in enumerate(locked["discoveries"]):
        passed,metrics=check_marks(annual,c)
        scores[c.tree.id]=dict(formula=c.tree.text(),direction=c.direction,passed=passed,metrics=metrics,monthly_ic=monthly_ic(annual,c))
        if index%16==0:save_json(target/"progress.json",dict(phase="annual_scoring",scored=index+1,to_score=len(locked["discoveries"]),passed=sum(x["passed"] for x in scores.values())))
    combo=annual.utility(candidates,chosen,"feedback")
    panel=annual.panels["feedback"]
    prediction=prediction_for(annual,candidates,chosen,"feedback")
    daily=np.asarray(combo["daily_ic"])
    observed=np.zeros(panel.target.shape,dtype=bool)
    for i in chosen:observed|=np.isfinite(annual.segment(candidates[i].tree,"feedback")[0])
    result=dict(pool=spec["pool"],arm=spec["arm"],model_sha256=identity,attempts=locked["attempts"],
                g_qualified=len(scores),annual_passed=sum(x["passed"] for x in scores.values()),
                duplicate_attempts=locked["duplicate_attempts"],eligible_attempts=locked["eligible_attempts"],
                annual_signal_days=len(panel.dates),thresholds=CHECK_THRESHOLDS,all_factors=scores,
                selected_ids=[candidates[i].tree.id for i in chosen],selected_annual_passed=sum(scores[candidates[i].tree.id]["passed"] for i in chosen),
                combination=dict(ic=combo["ic"],rank_ic=prediction_rank_ic(prediction,panel.target) if chosen else 0.,
                                 icir=float(daily.mean()/daily.std()) if daily.size and daily.std()>0 else 0.,
                                 coverage=float((observed&panel.mask).sum()/max(1,panel.mask.sum()))),
                selection_locked_before_feedback=True,annual_is_development=True)
    save_json(target/"report.json",result);save_json(target/"progress.json",dict(phase="complete",attempts=result["attempts"],annual_passed=result["annual_passed"]))
    print(spec["pool"],spec["arm"],"annual passed",result["annual_passed"],"from",result["attempts"],flush=True)


def run(args):
    keep_computer_awake();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.15)
    home=OUTPUT/args.stage/args.pool/args.arm
    home.mkdir(parents=True,exist_ok=True)
    config,spec=prepare(args.pool,args.arm,args.stage,args.batches,args.hours,args.attempts)
    with run_lock(home/"launch"):
        path=home/"protocol.json"
        if path.exists() and read(path)!=spec:raise ValueError("Existing experiment uses another protocol")
        save_json(path,spec)
        grammar=Grammar(**config["grammar"]);initial=initial_library(config,grammar)
        train(home,config,spec,grammar,initial)
        gc.collect();torch.cuda.empty_cache()
        annual_verify(home,config,spec,grammar,initial)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool",choices=POOLS,required=True);p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--stage",choices=("smoke","ablation","main"),required=True)
    p.add_argument("--batches",type=int);p.add_argument("--hours",type=float);p.add_argument("--attempts",type=int)
    args=p.parse_args()
    if args.stage=="main":args.hours=args.hours or HOURS;args.attempts=args.attempts or ANNUAL_ATTEMPTS
    elif args.stage=="smoke":args.batches=args.batches or 1;args.attempts=args.attempts or 16
    else:args.batches=args.batches or BASE_BATCHES;args.attempts=args.attempts or PILOT_ATTEMPTS
    if (args.hours is not None and args.hours<=0) or (args.batches is not None and args.batches<1) or args.attempts<1:p.error("Positive budgets required")
    run(args)
