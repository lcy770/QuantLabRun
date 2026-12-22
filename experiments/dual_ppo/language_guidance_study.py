"""Evaluate language grounding, bounded decoding, denoising and matched historical search."""
from __future__ import annotations

# Allow direct script execution from any working directory by adding the repo root.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.dual_ppo.paths import LANGUAGE_ASSETS
import argparse
from collections import Counter, defaultdict
import gc
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiments.dual_ppo.annual_long_train import OUTPUT as ANNUAL
from experiments.dual_ppo.diagnostics.check_factor_search import CHECK_THRESHOLDS, check_marks, search_schedule
from experiments.dual_ppo.diagnostics.check_ppo_design import evaluator_for
from experiments.dual_ppo.language.generate_language_guidance import cases
from experiments.dual_ppo.history_run import ROOT
from experiments.dual_ppo.language.language_guidance import FAMILIES, Guide, GuideCompiler, LanguageGuidedKernel, OPERATORS, attach_language_menu, read_guides
from experiments.dual_ppo.lower.progressive_lower_study import independent_tasks, inverse_pairs
from experiments.dual_ppo.lower.subexpression_editor import attach_menu
from experiments.dual_ppo.lower.subexpression_study import OUTPUT as ORIGINAL_SHORT
from experiments.dual_ppo.joint.train_continuation_budget_trial import create_editor
from single_factor.data import PanelData
from single_factor.hierarchical.expressions.ast import Grammar, Node, walk
from single_factor.hierarchical.comparison.training import seed_all, seed_number
from single_factor.hierarchical.runtime.io import run_lock, save_json, save_torch
from single_factor.hierarchical.generation.models import LowerPolicy, LowerTask
from single_factor.hierarchical.expressions.rpn import RPNKernel
from single_factor.hierarchical.selection.config import file_hash
from single_factor.hierarchical.selection.search import CandidatePool, proposal_rng


OUTPUT = ROOT / "var/experiments/market_dual_csi_language_guidance_20261221"
ASSETS = LANGUAGE_ASSETS
POOLS = ("csi300", "csi500")
MENU_SIZE = 48


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def translation_audit(raw, challenge=False):
    """Measure exact structure and execution semantics on controlled paraphrases."""
    refs = cases(challenge)
    prefix = 'translation_challenge' if challenge else 'translation'
    grammar = Grammar(["x", "y", "z", "anchor"], OPERATORS, max_nodes=24)
    rng = np.random.default_rng(761)
    arrays = {name: rng.normal(.8, 1.2, (120, 9)).astype("float32") for name in grammar.fields}
    panel = PanelData(arrays, pd.bdate_range("2020-01-01", periods=120),
                      [str(i) for i in range(9)], max_backtrack_days=60)
    result = {}
    for mode in ("direct", "guided"):
        path = raw / f"{prefix}_{mode}.json"
        if not path.exists():
            continue
        payload = read(path)
        predictions = {row.get("case_id"):row for row in payload["result"]["programs"]}
        records = []
        for ref in refs:
            row = predictions.get(ref["case_id"])
            record = dict(case_id=ref["case_id"], mode=mode, intent=ref["intent"], reference=ref["reference"],
                          valid=False, exact=False, execution=False, role_match=False)
            if row is None:
                records.append(record)
                continue
            try:
                if mode == "guided":
                    guide = Guide.from_record(row)
                    record["role_match"] = (dict(guide.roles) == ref["slots"] and
                                            guide.kind == ref["kind"] and guide.family == ref["family"])
                else:
                    record["role_match"] = None
                candidate = grammar.parse(row["template"])
                gold = grammar.parse(ref["reference"])
                record.update(valid=True, predicted=candidate.text(), canonical_id=candidate.id,
                              exact=candidate.id == gold.id)
                with torch.no_grad():
                    a, b = grammar.compile(candidate).evaluate(panel), grammar.compile(gold).evaluate(panel)
                    af, bf = torch.isfinite(a), torch.isfinite(b)
                    record["execution"] = bool(af.any() and torch.equal(af,bf) and
                                               torch.allclose(a[af],b[bf],atol=1e-6,rtol=1e-5))
            except (ValueError, SyntaxError, TypeError, KeyError, RuntimeError, AttributeError) as error:
                record["error"] = type(error).__name__
            records.append(record)
        paired = defaultdict(list)
        for row in records:
            paired[row["case_id"][:2]].append(row)
        result[mode] = dict(model=payload["model"], cases=len(refs),
                            valid=sum(r["valid"] for r in records), exact=sum(r["exact"] for r in records),
                            execution=sum(r["execution"] for r in records),
                            roles_correct=sum(r["role_match"] is True for r in records) if mode=="guided" else None,
                            joint_grounded=sum(r["execution"] and r["role_match"] is True for r in records) if mode=="guided" else None,
                            paraphrase_pairs=len(paired),
                            paraphrase_consistent=sum(len(pair)==2 and all(r["valid"] for r in pair) and
                                                      pair[0]["canonical_id"]==pair[1]["canonical_id"] for pair in paired.values()),
                            both_execute_correctly=sum(all(r["execution"] for r in pair) for pair in paired.values()),
                            records=records, source_sha256=file_hash(path))
    return result


def prepare_bank(pool, guides, home):
    protocol = read(ANNUAL / pool / "hours_48/protocol/protocol.json")
    config = protocol["config"]
    grammar = Grammar(**config["grammar"])
    compiler = GuideCompiler(grammar, guides)
    archive, deficits = compiler.archive()
    if deficits or len(archive) != 3000:
        raise ValueError(f"Insufficient language-grounded seeds for {pool}: {deficits}")
    bank_file = home / "language_seeds.jsonl"
    with bank_file.open("w", encoding="utf-8", newline="\n") as out:
        for row in archive:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    seeds = [grammar.validate(Node.from_dict(row["ast"])) for row in archive]
    assert len({t.id for t in seeds}) == 3000
    old_path = Path(config["initial_library"])
    old = [grammar.validate(Node.from_dict(json.loads(line)["ast"])) for line in old_path.read_text(encoding="utf-8").splitlines()]
    structural = Counter(r["guide_id"] for r in archive)
    def skeleton(node):
        if node.symbol in grammar.fields:
            return "field"
        if node.symbol in ("constant", "window"):
            return node.symbol
        return (node.symbol, tuple(skeleton(child) for child in node.children))
    info = dict(pool=pool, size=len(seeds), family_counts=dict(Counter(row["family"] for row in archive)),
                distinct_guide_templates=len(structural), compiled_plans=dict(Counter(g.kind for g in compiler.guides)),
                distinct_structures=len({skeleton(tree) for tree in seeds}),
                fields_used=len({node.symbol for tree in seeds for _,node in walk(tree) if node.symbol in grammar.fields}),
                overlaps_original=len({t.id for t in old}&{t.id for t in seeds}), seed_sha256=file_hash(bank_file),
                grammar=grammar.config(), original_seed_sha256=file_hash(old_path))
    save_json(home / "archive_report.json", info)
    return config, grammar, archive, seeds, old, info


def menu_audit(grammar, guides, bank, count=24):
    """Count actual legal actions at matched roots and field positions."""
    native = RPNKernel(grammar)
    kernels = {"random":LanguageGuidedKernel(grammar, guides, menu_size=MENU_SIZE, conditioned=False),
               "guided":LanguageGuidedKernel(grammar, guides, menu_size=MENU_SIZE, conditioned=True)}
    records = []
    rng = Random(961)
    for tree in rng.sample(bank,count):
        program = native.from_node(tree)
        paths = [(), rng.choice([path for path,node in walk(tree) if node.symbol in grammar.fields])]
        for path in dict.fromkeys(paths):
            baseline = native.edits_at(program,path)
            row = dict(source=tree.text(), path=list(path),
                       full_native=sum(action.replacement!=native.positions(program)[path] for action in baseline))
            for name,kernel in kernels.items():
                start = perf_counter()
                actions = kernel.menu(kernel.from_node(tree),path)
                elapsed = perf_counter()-start
                subtree = kernel.to_node(kernel.positions(program)[path])
                tags = kernel.compiler.tags(subtree)
                relevant, language = 0, 0
                for action, origin in actions:
                    kernel.validate(kernel.apply(program,action))
                    if origin.startswith("language:"):
                        language += 1
                        relevant += int(kernel.compiler.relevance(kernel.action_guide(program,action),tags)>0)
                row[name] = dict(actions=sum(origin!="hold" for _,origin in actions), language=language,
                                 relevant=relevant, seconds=elapsed)
            records.append(row)
    return dict(positions=len(records), mean_full_native=float(np.mean([r["full_native"] for r in records])),
                arms={name:dict(mean_actions=float(np.mean([r[name]["actions"] for r in records])),
                                language_actions=sum(r[name]["language"] for r in records),
                                relevant_language_actions=sum(r[name]["relevant"] for r in records),
                                seconds=sum(r[name]["seconds"] for r in records)) for name in kernels},
                records=records)


def inverse_distribution(editor,row):
    tree,task,action,step,_=row
    query=editor.task_embedding(task,editor.actor_encoder,editor.actor_task)
    # A known forward corruption requires an inverse edit. The noise-step
    # embedding conditions the structural task without training STOP labels.
    return LowerPolicy._sampling_distributions(editor,tree,step,query,allow_stop=False)


def conditional_inverse_loss(editor,pairs):
    losses=[]
    for row in pairs:
        paths,locations,replacements,_=inverse_distribution(editor,row)
        action=row[2]
        position=paths.index(action.path)
        choices,conditional=replacements(position)
        losses.append(-locations.logits[position]-conditional.logits[choices.index(action)])
    return torch.stack(losses).mean()


@torch.no_grad()
def inverse_accuracy(editor,pairs):
    top_one=top_five=restored=0
    for row in pairs:
        tree,_,action,_,previous=row
        paths,locations,replacements,_=inverse_distribution(editor,row)
        target_position=paths.index(action.path)
        choices,dist=replacements(target_position)
        target=float(locations.logits[target_position]+dist.logits[choices.index(action)])
        higher=0
        best_value=-float("inf")
        best_action=None
        for index in range(len(paths)):
            options,conditional=replacements(index)
            probabilities=locations.logits[index]+conditional.logits
            higher+=int((probabilities>target+1e-8).sum())
            value,selected=probabilities.max(0)
            if float(value)>best_value:
                best_value=float(value)
                best_action=options[int(selected)]
        top_one+=int(best_action==action)
        top_five+=int(higher<5)
        restored+=int(editor.edit_kernel.apply(tree,best_action)==previous)
    return dict(exact_top1=top_one,exact_top5=top_five,restored_top1=restored)


def denoise(editor,archive,market,home,train_count=384,test_count=96,epochs=6):
    """Adapt inverse-edit prediction using a template-disjoint split."""
    rng=Random(761)
    grouped=defaultdict(list)
    for row in archive:
        grouped[row["family"]].append(row)
    train,test=[],[]
    train_guides,test_guides=set(),set()
    for family in FAMILIES:
        ids=sorted({r["guide_id"] for r in grouped[family]})
        if len(ids)<2:
            raise ValueError("Need two templates per family for a template-disjoint split")
        held=set(rng.sample(ids,max(1,len(ids)//4)))
        for row in grouped[family]:
            tree=Node.from_dict(row["ast"])
            if row["guide_id"] in held:
                test.append(tree)
                test_guides.add(row["guide_id"])
            else:
                train.append(tree)
                train_guides.add(row["guide_id"])
    assert train_guides.isdisjoint(test_guides)
    start=perf_counter()
    training=inverse_pairs(editor,train,market,rng,train_count,include_step=True)
    testing=inverse_pairs(editor,test,market,rng,test_count,include_step=True)
    with torch.no_grad():
        before=float(conditional_inverse_loss(editor,testing))
        before_exact=inverse_accuracy(editor,testing)
    optimizer=torch.optim.Adam(editor.parameters(),lr=.0003)
    losses=[]
    for _ in range(epochs):
        order=rng.sample(training,len(training))
        for offset in range(0,len(order),8):
            loss=conditional_inverse_loss(editor,order[offset:offset+8])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(editor.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
    with torch.no_grad():
        after=float(conditional_inverse_loss(editor,testing))
        after_exact=inverse_accuracy(editor,testing)
    checkpoint=home/"denoised_editor.pt"
    save_torch(checkpoint,{k:v.detach().cpu().clone() for k,v in editor.state_dict().items()})
    return dict(training_pairs=len(training),test_pairs=len(testing),train_templates=len(train_guides),
                heldout_templates=len(test_guides),training_seed_count=len(train),heldout_seed_count=len(test),
                corruption_steps=2,epochs=epochs,conditional_on_inverse=True,nll_before=before,nll_after=after,
                recovery_before=before_exact,recovery_after=after_exact,train_loss=losses,seconds=perf_counter()-start,sha256=file_hash(checkpoint))


def scores(evaluator,trees,known=()):
    candidates=CandidatePool(len(trees))
    qualities,raw,known_count=[],0,0
    for i,tree in enumerate(trees):
        candidate,eligible=evaluator.assess(tree,f"language_{i}")
        qualities.append(candidate.quality)
        raw+=int(eligible)
        if tree.id in known:
            known_count+=1
        else:
            candidates.add(dict(candidate=candidate,eligible=eligible))
    passed=[]
    for candidate in candidates.discoveries:
        valid,metrics=check_marks(evaluator,candidate)
        if valid:
            passed.append(dict(formula=candidate.tree.text(),id=candidate.tree.id,metrics=metrics))
    return dict(attempts=len(trees),unique_formulas=len({tree.id for tree in trees}),g_pass_attempts=raw,
                known_seed_attempts=known_count,distinct_qualified=len(candidates.discoveries),
                passed=len(passed),mean_g_quality=float(np.mean(qualities)),passed_formulas=passed)


@torch.inference_mode()
def fixed_decisions(editor,schedule,market):
    finals,origins=[],Counter()
    for source,seed in schedule:
        with proposal_rng(torch.device("cpu"),seed):
            program=editor.edit_kernel.from_node(source)
            task=LowerTask(source,(),(),0.,market=market)
            query=editor.task_embedding(task,editor.actor_encoder,editor.actor_task)
            for step in (0,1):
                paths,locations,replacements,_=editor._sampling_distributions(program,step,query,allow_stop=False)
                index=int(locations.sample())
                choices,dist=replacements(index)
                action=choices[int(dist.sample())]
                origin=editor.edit_kernel.action_origin(program,action)
                origins[origin.split(":",1)[0]]+=1
                program=editor.edit_kernel.apply(program,action)
            finals.append(editor.as_node(program))
    return finals,dict(origins)


def run_pool(pool,guides,output,attempts,windows):
    home=output/pool
    home.mkdir(parents=True,exist_ok=True)
    with run_lock(home/"component"):
        config,grammar,archive,bank,old,info=prepare_bank(pool,guides,home)
        config={**config,"device":"cpu","signal_cache_size":24}
        result=dict(pool=pool, archive=info, thresholds=CHECK_THRESHOLDS,
                    protocol="same fixed two edit decisions, starts, policy weights and search attempts; "
                             "all windows are historical development diagnostics")
        path=home/"comparison.json"
        result["menu"]=menu_audit(grammar,guides,bank)
        save_json(path,result)
        print(pool,"menu audit",result["menu"]["mean_full_native"],
              {k:v["mean_actions"] for k,v in result["menu"]["arms"].items()},flush=True)
        editor=create_editor(grammar,config,"cpu")
        old_arm="deepseek_15" if pool=="csi300" else "deepseek_24"
        source=ORIGINAL_SHORT/pool/"batches_6_attempts_64"/f"{old_arm}.pt"
        editor.load_state_dict(torch.load(source,map_location="cpu",weights_only=True))
        result["initial_editor_sha256"]=file_hash(source)
        attach_language_menu(editor,guides,MENU_SIZE)
        task=independent_tasks(pool)[0]
        ev=evaluator_for(task,config,grammar)
        market=ev.lower_market
        del ev
        gc.collect()
        result["denoising"]=denoise(editor,archive,market,home)
        save_json(path,result)
        print(pool,"denoising",result["denoising"]["nll_before"],"->",result["denoising"]["nll_after"],flush=True)
        result["windows"]={}
        known={t.id for t in bank}
        for task in independent_tasks(pool)[:windows]:
            evaluator=evaluator_for(task,config,grammar)
            seed=seed_number("nlp_component",task["name"])
            schedules=dict(grammar=search_schedule(old,attempts,seed,"seed_bank"),
                           language=search_schedule(bank,attempts,seed,"seed_bank"))
            entry=dict(periods={key:{k:v for k,v in task[key].items() if k!="cache"}
                                for key in ("fit","search","validation","feedback")},seeds={},edits={})
            for name,schedule in schedules.items():
                entry["seeds"][name]=scores(evaluator,[tree for tree,_ in schedule])
            schedule=schedules["language"]
            for name in ("bounded_native","unconditioned_language","conditioned_language"):
                if name=="bounded_native":
                    attach_menu(editor,[],MENU_SIZE)
                else:
                    attach_language_menu(editor,guides,MENU_SIZE,conditioned=name=="conditioned_language")
                editor.eval()
                started=perf_counter()
                trees,origins=fixed_decisions(editor,schedule,evaluator.lower_market)
                timing=perf_counter()-started
                entry["edits"][name]=dict(**scores(evaluator,trees,known),decisions=2*len(schedule),
                                           action_origins=origins,search_seconds=timing)
            result["windows"][task["name"]]=entry
            save_json(path,result)
            print(pool,task["name"],"seed passes",{k:v["passed"] for k,v in entry["seeds"].items()},
                  "edit passes",{k:v["passed"] for k,v in entry["edits"].items()},flush=True)
            del evaluator
            gc.collect()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT/"refined")
    parser.add_argument("--guides",type=Path)
    parser.add_argument("--pool",choices=(*POOLS,"both"),default="both")
    parser.add_argument("--attempts",type=int,default=32)
    parser.add_argument("--windows",type=int,default=3)
    parser.add_argument("--translation-only",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed_all(71)
    raw=args.output/"raw" if (args.output/"raw").exists() else OUTPUT/"raw"
    if not raw.exists():
        raw=ASSETS/"raw"
    save_json(args.output/"translation_audit.json",translation_audit(raw))
    if (raw/"translation_challenge_guided.json").exists():
        save_json(args.output/"translation_challenge_audit.json",translation_audit(raw,challenge=True))
    if not args.translation_only:
        guides=read_guides(args.guides or raw/"guides.json")
        for pool in POOLS if args.pool=="both" else (args.pool,):
            run_pool(pool,guides,args.output,args.attempts,args.windows)
            gc.collect()
