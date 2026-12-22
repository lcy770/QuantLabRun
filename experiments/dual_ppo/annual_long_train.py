"""Resume the selected dual PPO, reserve a full year of mature labels, then verify it."""
from __future__ import annotations

# Allow direct script execution from any working directory by adding the repo root.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.dual_ppo.paths import experiment_source
import argparse
from copy import deepcopy
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint

from experiments.dual_ppo.diagnostics.check_factor_search import CHECK_THRESHOLDS, check_marks
from experiments.dual_ppo.history_run import CHECKPOINT, NODE, ROOT, compact_task, keep_computer_awake
from experiments.dual_ppo.joint.ic_only_per_pool_study import verify_trade_unused
from experiments.dual_ppo.joint.improved_dual_per_pool_study import ImprovedGenerator, ImprovedRunner, OUTPUT as SELECTED, selector_for
from experiments.dual_ppo.joint.per_pool_research_study import OUTPUT as DATA
from experiments.dual_ppo.joint.stabilized_per_pool_study import StabilizedRunner
from experiments.dual_ppo.common import POOLS, read_json
from single_factor.hierarchical.comparison import training
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.comparison_cli import run_study
from single_factor.hierarchical.evaluation.metrics import prediction_for, prediction_rank_ic
from single_factor.hierarchical.runtime.io import digest, run_lock, save_json, save_torch
from single_factor.hierarchical.selection.config import file_hash, load_selection_config
from single_factor.hierarchical.selection.evaluation import SelectionEvaluator
from single_factor.hierarchical.selection.search import StartBank, build_candidate_pool, select_members


OUTPUT = ROOT / "var/experiments/market_dual_csi_long_annual_20261218"
HOURS = 48
ANNUAL_ATTEMPTS = 2048
STRIDE = 20
SPAN = 20
MINING_BATCH = 64


def home_for(pool, hours, smoke=False):
    return OUTPUT / pool / ("smoke" if smoke else f"hours_{hours:g}")


def periods(pool, cache, horizon):
    """Cover all feasible twenty-day training blocks and one full, later signal year."""
    dates = np.load(cache/"dates.npy").astype("datetime64[D]")
    if len(np.unique(dates)) != len(dates) or np.any(dates[1:] <= dates[:-1]):
        raise ValueError("The shared trading calendar is not strictly increasing")
    last = len(dates)-horizon-1
    anniversary = pd.Timestamp(dates[last])-pd.DateOffset(years=1)+pd.Timedelta(days=1)
    start = int(dates.searchsorted(np.datetime64(anniversary.date())))
    first = int(dates.searchsorted(np.datetime64("2015-01-01")))
    length = 4*SPAN+3*horizon
    last_start = start-length-horizon
    starts = list(range(first,last_start+1,STRIDE))
    if not starts:
        raise ValueError("Insufficient earlier history for the annual holdout")
    if starts[-1] != last_start:
        starts.append(last_start)

    def part(begin, end):
        return dict(cache=str(cache),start=str(dates[begin]),end=str(dates[end]))

    def task(i, begin):
        return dict(name=f"{pool}_annual_train_{i:03d}",role="train",pool=pool,
                    **{key:part(begin+j*(SPAN+horizon),begin+j*(SPAN+horizon)+SPAN-1)
                       for j,key in enumerate(("fit","search","validation","feedback"))})

    tasks = [task(i,begin) for i,begin in enumerate(starts)]
    a_end = start-horizon-1
    a_start = a_end-SPAN+1
    g_end = a_start-horizon-1
    g_start = g_end-SPAN+1
    f_end = g_start-horizon-1
    annual = dict(name=f"{pool}_annual_holdout",role="development",pool=pool,
                  fit=part(f_end-SPAN+1,f_end),search=part(g_start,g_end),
                  validation=part(a_start,a_end),feedback=part(start,last))
    latest_training_label = dates[starts[-1]+length-1+horizon]
    if not latest_training_label < dates[start] or dates[a_end+horizon] >= dates[start]:
        raise AssertionError("An annual verification label crossed the frozen training/mining boundary")
    summary = dict(training_start=str(dates[first]),training_label_cutoff=str(latest_training_label),
                   training_windows=len(tasks),training_stride=STRIDE,signal_block_days=SPAN,
                   validation_start=str(dates[start]),validation_end=str(dates[last]),
                   validation_signal_days=last-start+1,validation_last_label=str(dates[last+horizon]),
                   data_cutoff=str(dates[-1]),horizon=horizon)
    return tasks, annual, summary


def prepare(pool, home, hours, attempts, smoke):
    chosen = read_json(SELECTED/"selected_algorithm.json")[pool]
    parent = Path(chosen["checkpoint"])
    if file_hash(parent) != chosen["checkpoint_sha256"]:
        raise ValueError("The selected model checksum changed")
    original = read_json(Path(chosen["protocol"]))
    source = read_json(DATA/pool/"train_trade_protocol/config.json")
    cache = Path(source["tasks"][0]["fit"]["cache"])
    config = deepcopy(original["config"])
    tasks, annual, dates = periods(pool,cache,config["target_horizon"])
    config.update(device="cuda",torch_threads=3,signal_cache_size=96,tasks=tasks)
    config["lower"]["ppo"]["target_kl"] = original["config"]["lower"]["ppo"]["target_kl"]
    proposal_file = Path(config["lower"]["proposal_library"])
    spec = dict(parent_checkpoint=str(parent),parent_sha256=file_hash(parent),proposal_sha256=file_hash(proposal_file),
                hours=hours,annual_attempts=attempts,smoke=smoke,
                code={name:file_hash(experiment_source(name)) for name in (
                    Path(__file__).name,"improved_dual_per_pool_study.py","subexpression_editor.py",
                    "calibrated_dual_per_pool_study.py","count_aware_study.py","upper_swap_study.py",
                    "train_continuation_budget_trial.py","history_run.py","stabilized_per_pool_study.py")})
    path = home/"protocol/protocol.json"
    if path.exists():
        saved=read_json(path)
        if saved["annual_long_train"]!=spec or saved["annual_task"]!=annual or saved["dates"]["training_label_cutoff"]!=dates["training_label_cutoff"]:
            raise ValueError("The annual long-run protocol or initial checkpoint changed")
        return path
    protocol=deepcopy(original)
    protocol["profile"]="annual_long_continuation"
    protocol["annual_long_train"]=spec
    protocol["annual_task"]=annual
    protocol["heldout_tasks"]=[annual]
    protocol["dates"].update(dates,mode="chronological_annual_holdout",training_tasks=len(tasks),
        training_information_start=dates["training_start"],comparison_tasks=1,
        comparison_information_cutoff=dates["data_cutoff"],latest_signal_date=dates["validation_end"],
        comparison_uses_training_data=False,independent_test_available=False,
        previous_design_used_some_holdout_windows=True)
    protocol["coverage"]["phase_wall_end_epoch"]={}
    protocol["settings"].update(lower_iterations=0,upper_iterations=0,continuation_iterations=1 if smoke else 1_000_000,
                                continuation_seconds=600. if smoke else hours*3600.,rollout_every=50)
    save_json(path.with_name("config.json"),config)
    protocol["config"]=load_selection_config(path.with_name("config.json"))
    protocol.pop("fingerprint",None)
    protocol["fingerprint"]=digest(protocol)
    save_json(path,protocol)
    save_json(home/"time_split.json",dict(**dates,mining={name:annual[name] for name in ("fit","search","validation")},
                                          annual=annual["feedback"],
                                          development_history="Some earlier algorithm-selection experiments used windows within this annual period."))
    return path


class LongGenerator(ImprovedGenerator):
    """Persist the actual per-trajectory rewards needed for long-run diagnostics."""
    def learn(self,proposals,rng,contributions=None,*,evaluator=None,reference_seconds=None):
        result=super().learn(proposals,rng,contributions,evaluator=evaluator,reference_seconds=reference_seconds)
        edits=[p["rows"][1:] for p in proposals]
        counts=[sum(row["action"] is not None for row in trace) for trace in edits]
        result.update(mean_edit_reward=float(np.mean([sum(row["reward"] for row in trace) for trace in edits])),
                      mean_starter_reward=float(np.mean([p["rows"][0]["reward"] for p in proposals])),
                      mean_edit_count=float(np.mean(counts)),max_edit_count=max(counts,default=0))
        return result


def generator_for(method,grammar,config):
    if method!="diffusion_ppo":
        raise ValueError("The annual study requires the selected lower editor")
    return LongGenerator(grammar,config)


class LongRunner(ImprovedRunner):
    def __init__(self,study,name,seed):
        resumed=(study.node_path(name,seed)/"checkpoint.pt").is_file()
        StabilizedRunner.__init__(self,study,name,seed)
        if resumed:
            return
        spec=study.protocol["annual_long_train"]
        parent=load_checkpoint(spec["parent_checkpoint"],map_location="cpu")
        if parent["state"]["phase"]!="complete":
            raise ValueError("Long training requires the fully validated starting checkpoint")
        self.generator.restore(parent["generator"])
        self.selector.restore(parent["selector"])
        self.state["generator_version"]=parent["state"]["generator_version"]
        self.state["selector_version"]=parent["state"]["selector_version"]
        save_json(self.root/"initialization.json",dict(parent_checkpoint=spec["parent_checkpoint"],
            parent_sha256=spec["parent_sha256"],warm_start_optimizers=True,
            generator_version=self.state["generator_version"],selector_version=self.state["selector_version"],
            generator_parameter_hash=training.policy_hash(self.generator.policy.state_dict()),
            selector_parameter_hash=training.policy_hash(self.selector.policy.state_dict())))


def archive_uncommitted(home):
    """Keep partially generated attempts separate from the resumed complete-batch record."""
    checkpoint=home/"results"/CHECKPOINT
    log=checkpoint.with_name("generation_attempts.jsonl")
    if not checkpoint.exists() or not log.exists():
        return
    state=load_checkpoint(checkpoint,map_location="cpu")["state"]
    if state["phase"]!="continuation":
        return
    import re
    from datetime import datetime
    import json
    keep,extra=[],[]
    pattern=re.compile(r"^(?:frozen_)?continuation_(?:lower|upper|fresh)_(\d+)(?:_|$)")
    for line in log.read_bytes().splitlines(keepends=True):
        try:
            m=pattern.match(json.loads(line).get("tag",""))
            (extra if m and int(m[1])>=state["continuation_iteration"] else keep).append(line)
        except (ValueError,UnicodeError):
            extra.append(line)
    if extra:
        archived=log.with_name(f"uncommitted_attempts_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl")
        archived.write_bytes(b"".join(extra))
        temporary=log.with_suffix(".resume.tmp")
        temporary.write_bytes(b"".join(keep))
        temporary.replace(log)


def monthly_ic(evaluator,candidate):
    dates=evaluator.panels["feedback"].dates.astype("datetime64[M]")
    values=evaluator.segment(candidate.tree,"feedback")[2]*candidate.direction
    result={}
    for month in np.unique(dates):
        finite=values[(dates==month)&np.isfinite(values)]
        result[str(month)]=dict(days=int((dates==month).sum()),valid_days=len(finite),
                                ic=float(np.mean(finite)) if len(finite) else None)
    return result


def annual_verify(home,protocol):
    """Mine once, lock formulas and members, and only then read the annual scores."""
    import json
    config=deepcopy(protocol["config"])
    config["signal_cache_size"]=32
    grammar=Grammar(**config["grammar"])
    task=protocol["annual_task"]
    attempt_budget=protocol["annual_long_train"]["annual_attempts"]
    initial=[grammar.validate(Node.from_dict(json.loads(line)["ast"])) for line in Path(config["initial_library"]).read_text(encoding="utf-8").splitlines()]
    known={tree.id for tree in initial}
    result_dir=home/"annual_validation"
    with run_lock(result_dir):
        if (result_dir/"report.json").exists():
            return
        checkpoint=home/"results"/CHECKPOINT
        identity=file_hash(checkpoint)
        state=load_checkpoint(checkpoint,map_location="cpu")
        if state["state"]["phase"]!="complete":
            raise ValueError("Annual validation needs a completed training checkpoint")
        generator=LongGenerator(grammar,config)
        selector=selector_for("upper_ppo",grammar,config)
        generator.restore(state["generator"])
        selector.restore(state["selector"])
        generator.policy.eval()
        selector.policy.eval()
        lock_path=result_dir/"selection_lock.pt"
        if lock_path.exists():
            lock=load_checkpoint(lock_path,map_location="cpu")
            if lock["model_sha256"]!=identity:
                raise ValueError("Annual selection belongs to a different model")
        else:
            observable=SelectionEvaluator(grammar,compact_task(task,config,with_feedback=False),config)
            mine_path=result_dir/"mining_checkpoint.pt"
            if mine_path.exists():
                mine=load_checkpoint(mine_path,map_location="cpu")
                if mine["model_sha256"]!=identity:
                    raise ValueError("Annual mining belongs to a different model")
            else:
                mine=dict(model_sha256=identity,attempts=0,bank=StartBank(initial),discoveries=[])
            ids={c.tree.id for c in mine["discoveries"]}
            hashes={c.signal_hash for c in mine["discoveries"]}
            while mine["attempts"]<attempt_budget:
                start=mine["attempts"]
                count=min(MINING_BATCH,attempt_budget-start)
                # Each committed chunk keeps the same fixed start library and globally deduplicates G signals.
                chunk,_,report=build_candidate_pool(generator,observable,mine["bank"],config,
                    Random(training.seed_number(task["name"],start)),1.,task,count,
                    f"annual_{start}",None,record=False,generator_version=state["state"]["generator_version"])
                if report["attempts"]!=count:
                    raise ValueError("Annual mining did not finish its fixed-budget chunk")
                for candidate in chunk.discoveries:
                    if candidate.tree.id in known or candidate.tree.id in ids or candidate.signal_hash in hashes:
                        continue
                    ids.add(candidate.tree.id)
                    hashes.add(candidate.signal_hash)
                    mine["discoveries"].append(candidate)
                mine["attempts"]+=count
                save_torch(mine_path,mine)
                save_json(result_dir/"progress.json",dict(phase="mining",completed_attempts=mine["attempts"],
                    attempts=attempt_budget,qualified_discoveries=len(mine["discoveries"])))
                print(task["pool"],"annual mining",mine["attempts"],"/",attempt_budget,
                      "qualified discoveries",len(mine["discoveries"]),flush=True)
            candidates=sorted(mine["discoveries"],key=lambda row:(-row.quality,row.tree.id))[:64]
            obs=observable.observation(candidates,config["upper"]["max_members"])
            with torch.no_grad():
                _,chosen,_,_=select_members(selector,obs,observable,candidates,segment="validation",
                                             deterministic=True,contribution_ids=())
            lock=dict(model_sha256=identity,attempts=mine["attempts"],discoveries=mine["discoveries"],
                      candidates=candidates,chosen=chosen)
            save_torch(lock_path,lock)
            save_json(result_dir/"selection_lock.json",dict(model_sha256=identity,attempts=mine["attempts"],
                eligible=len(mine["discoveries"]),selected=[dict(id=candidates[i].tree.id,formula=candidates[i].tree.text(),
                                                               direction=candidates[i].direction) for i in chosen]))
            del observable,mine
        annual=SelectionEvaluator(grammar,compact_task(task,config,with_feedback=True),config)
        feedback=annual.panels["feedback"]
        if len(feedback.dates)!=protocol["dates"]["validation_signal_days"] or not (
                feedback.membership.sum(1)==int(task["pool"][-3:])).all():
            raise ValueError("Annual feedback membership or trading-day coverage differs from the frozen protocol")
        score_path=result_dir/"partial_scores.json"
        scores=read_json(score_path) if score_path.exists() else {}
        for candidate in lock["discoveries"]:
            key=candidate.tree.id
            if key in scores:
                continue
            passed,metrics=check_marks(annual,candidate)
            scores[key]=dict(formula=candidate.tree.text(),direction=candidate.direction,passed=passed,
                             metrics=metrics,monthly_ic=monthly_ic(annual,candidate))
            if len(scores)%16==0:
                save_json(score_path,scores)
                save_json(result_dir/"progress.json",dict(phase="annual_scoring",scored=len(scores),
                    to_score=len(lock["discoveries"]),passed=sum(row["passed"] for row in scores.values())))
        save_json(score_path,scores)
        chosen=lock["chosen"]
        candidates=lock["candidates"]
        combination=annual.utility(candidates,chosen,"feedback")
        prediction=prediction_for(annual,candidates,chosen,"feedback")
        ranks=prediction_rank_ic(prediction,feedback.target) if chosen else 0.
        daily=np.asarray(combination["daily_ic"])
        coverage=np.zeros(feedback.target.shape,dtype=bool)
        for i in chosen:
            coverage|=np.isfinite(annual.segment(candidates[i].tree,"feedback")[0])
        result=dict(model_sha256=identity,signal_dates=task["feedback"],days=len(feedback.dates),
                    last_label=str(feedback.ends[-1]),attempts=lock["attempts"],g_qualified=len(scores),
                    thresholds=CHECK_THRESHOLDS,annual_passed=sum(row["passed"] for row in scores.values()),
                    all_factors=scores,selected_ids=[candidates[i].tree.id for i in chosen],
                    selected_annual_passed=sum(scores[candidates[i].tree.id]["passed"] for i in chosen),
                    combination=dict(ic=combination["ic"],rank_ic=ranks,icir=float(daily.mean()/daily.std()) if daily.size and daily.std()>0 else 0.,
                                     coverage=float((coverage&feedback.mask).sum()/max(feedback.mask.sum(),1)),utility=combination["utility"]),
                    selection_locked_before_feedback=True)
        save_json(result_dir/"report.json",result)
        save_json(result_dir/"progress.json",dict(phase="complete",attempts=lock["attempts"],annual_passed=result["annual_passed"]))
        print(task["pool"],"annual verification complete",result["annual_passed"],flush=True)


def worker(pool,hours,attempts,smoke=False):
    keep_computer_awake()
    home=home_for(pool,hours,smoke)
    torch.set_num_threads(3)
    torch.cuda.set_per_process_memory_fraction(.34)
    with run_lock(home/"launch"):
        path=prepare(pool,home,hours,attempts,smoke)
        archive_uncommitted(home)
        with (patch.object(training,"NodeRunner",LongRunner),
              patch.object(training,"create_generator",generator_for),
              patch.object(training,"create_selector",selector_for),
              patch.object(training,"load_selection_task",compact_task),
              patch.object(SelectionEvaluator,"trade_feedback",verify_trade_unused)):
            run_study(path,home/"results",[0],[NODE],train_only=True)
        torch.cuda.empty_cache()
        annual_verify(home,read_json(path))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool",choices=POOLS,required=True)
    p.add_argument("--hours",type=float,default=HOURS)
    p.add_argument("--annual-attempts",type=int,default=ANNUAL_ATTEMPTS)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--prepare-only",action="store_true")
    args=p.parse_args()
    if args.hours<=0 or args.annual_attempts<1:
        p.error("Positive training time and mining attempts required")
    if args.prepare_only:
        print(prepare(args.pool,home_for(args.pool,args.hours,args.smoke),args.hours,args.annual_attempts,args.smoke))
    else:
        worker(args.pool,args.hours,args.annual_attempts,args.smoke)
