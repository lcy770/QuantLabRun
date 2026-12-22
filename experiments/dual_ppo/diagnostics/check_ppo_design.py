"""Measure lower PPO edit budgets and stopping behavior on saved policies."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint

from experiments.dual_ppo.history_run import CHECKPOINT, NODE, ROOT, compact_task
from experiments.dual_ppo.joint.per_pool_research_study import OUTPUT as BASE
from experiments.dual_ppo.common import POOLS, read_json
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.comparison.generators import create_generator
from single_factor.hierarchical.comparison.training import seed_all, seed_number
from single_factor.hierarchical.runtime.io import save_json
from single_factor.hierarchical.generation.models import LowerTask
from single_factor.hierarchical.selection.evaluation import SelectionEvaluator


OUTPUT = ROOT / "var/experiments/market_dual_csi_ppo_design_20261216"
BUDGETS = (4, 20, 50, 80, 120)
STOP_MINIMUMS = (0, 1, 4, 8)
STOP_BUDGET = 50
LOWER_WINDOWS = (20, 40, 60)


def inputs(pool):
    root = BASE / pool
    protocol = read_json(root / "train_trade_protocol/protocol.json")
    config = {**protocol["config"], "device": "cpu"}
    return root, protocol, config, Grammar(**config["grammar"])


def evaluator_for(task, config, grammar):
    return SelectionEvaluator(grammar, compact_task(task, config, with_feedback=True), config)


@torch.inference_mode()
def trace_editor(editor, source, task, seed, *, budget=max(BUDGETS), min_edits=0):
    """Measure prefixes of one sampled path with the mature policy's original step input."""
    seed_all(seed)
    tree = editor.edit_kernel.from_node(source)
    query = editor.task_embedding(task, editor.actor_encoder, editor.actor_task)
    trees, sites, timings = [source], [], [0.]
    started = perf_counter()
    stopped = False
    for edits in range(budget):
        paths, distribution, replacements_at, _ = editor._sampling_distributions(tree, 1, query)
        position = int(distribution.sample())
        if position == len(paths):
            if edits >= min_edits:
                stopped = True
                break
            # Conditional draw only when the original policy asked to stop early.
            position = int(torch.distributions.Categorical(logits=distribution.logits[:len(paths)]).sample())
        choices, replacements = replacements_at(position)
        action = choices[int(replacements.sample())]
        tree = editor.edit_kernel.apply(tree, action)
        trees.append(editor.as_node(tree))
        sites.append(paths[position])
        timings.append(perf_counter() - started)
    return trees, sites, timings, stopped


def check_prefixes(trees, sites, timings, stopped, evaluator):
    start_candidate, _ = evaluator.assess(trees[0], "budget_start")
    start_signal = evaluator.segment(trees[0], "search")[1] * start_candidate.direction
    scored = []
    for budget in BUDGETS:
        end = min(budget, len(trees) - 1)
        candidate, eligible = evaluator.assess(trees[end], f"budget_{budget}")
        signal = evaluator.segment(trees[end], "search")[1] * candidate.direction
        # Keep detection independent of the arithmetic order of commutative expressions.
        identities = [tree.id for tree in trees[:end + 1]]
        edits_by_site = Counter(sites[:end])
        scored.append(dict(budget=budget, edits=end, reached_cap=end == budget, voluntary_stop=stopped and end < budget,
                           seconds=timings[end], unique_states=len(set(identities)), repeats=len(identities) - len(set(identities)),
                           reversals=sum(a == b for a, b in zip(identities, identities[2:])),
                           unique_sites=len(edits_by_site), dominant_site=max(edits_by_site.values(), default=0),
                           changed=identities[0] != identities[-1], text=trees[end].text(),
                           signal_hash=candidate.signal_hash, signal_changed=candidate.signal_hash != start_candidate.signal_hash,
                           material_signal_change=float(np.sqrt(np.mean((signal - start_signal)**2))) > .01,
                           quality=candidate.quality, eligible=eligible))
    return scored


def load_editor(pool):
    root, protocol, config, grammar = inputs(pool)
    generator = create_generator(protocol["nodes"][NODE]["generator"], grammar, config)
    checkpoint = load_checkpoint(root / "train_trade_results" / CHECKPOINT, map_location="cpu")
    generator.restore(checkpoint["generator"])
    editor = generator.policy.editor.eval()
    bank = [Node.from_dict(json.loads(line)["ast"]) for line in Path(config["initial_library"]).read_bytes().splitlines() if line]
    return config, grammar, editor, bank, checkpoint["state"]["continuation_iteration"]


def check_lower(pool, paths_per_window):
    config, grammar, editor, bank, joint_batches = load_editor(pool)
    rows = []
    for index in LOWER_WINDOWS:
        window = config["tasks"][index]
        evaluation = evaluator_for(window, config, grammar)
        starting = Random(seed_number(17, window["name"], "starts")).sample(bank, paths_per_window)
        for sample, source in enumerate(starting):
            task = LowerTask(source, (), (), 0., market=evaluation.lower_market)
            trajectory = trace_editor(editor, source, task, seed_number(17, window["name"], sample))
            rows.append(dict(window=window["name"], source=source.text(),
                             prefixes=check_prefixes(*trajectory, evaluation)))
        print(pool, "edit-budget window", index, "finished", flush=True)
    summary = []
    for index, budget in enumerate(BUDGETS):
        samples = [r["prefixes"][index] for r in rows]
        edit_count = sum(r["edits"] for r in samples)
        summary.append(dict(budget=budget, paths=len(samples), cap_hits=sum(r["reached_cap"] for r in samples),
                            eligible=sum(r["eligible"] for r in samples), unique_signals=len({r["signal_hash"] for r in samples}),
                            changed_signals=sum(r["signal_changed"] for r in samples),
                            materially_changed_signals=sum(r["material_signal_change"] for r in samples),
                            mean_quality=float(np.mean([r["quality"] for r in samples])),
                            median_unique_states=float(np.median([r["unique_states"] for r in samples])),
                            median_unique_sites=float(np.median([r["unique_sites"] for r in samples])),
                            repeat_rate=sum(r["repeats"] for r in samples) / max(edit_count, 1),
                            reversal_rate=sum(r["reversals"] for r in samples) / max(edit_count, 1),
                            median_seconds=float(np.median([r["seconds"] for r in samples]))))
    return dict(checkpoint_joint_batches=joint_batches, summary=summary, paths=rows)


def check_stop(pool, paths_per_window):
    config, grammar, editor, bank, joint_batches = load_editor(pool)
    rows = []
    for index in LOWER_WINDOWS:
        window = config["tasks"][index]
        evaluation = evaluator_for(window, config, grammar)
        starting = Random(seed_number(17, window["name"], "starts")).sample(bank, paths_per_window)
        for sample, source in enumerate(starting):
            task = LowerTask(source, (), (), 0., market=evaluation.lower_market)
            seed = seed_number(17, window["name"], sample)
            arms = []
            for minimum in STOP_MINIMUMS:
                trees, _, timings, stopped = trace_editor(editor, source, task, seed, budget=STOP_BUDGET,
                                                          min_edits=minimum)
                candidate, eligible = evaluation.assess(trees[-1], f"min_edits_{minimum}")
                arms.append(dict(minimum=minimum, edits=len(trees) - 1, voluntary_stop=stopped,
                                 seconds=timings[-1], eligible=eligible, quality=candidate.quality,
                                 changed=trees[-1].id != source.id))
            rows.append(dict(window=window["name"], source=source.text(), arms=arms))
        print(pool, "minimum-edit window", index, "finished", flush=True)
    baseline = [row["arms"][0] for row in rows]
    summary = []
    for index, minimum in enumerate(STOP_MINIMUMS):
        arms = [row["arms"][index] for row in rows]
        summary.append(dict(minimum=minimum, total=len(arms), no_edits=sum(a["edits"] == 0 for a in arms),
                            changed=sum(a["changed"] for a in arms), eligible=sum(a["eligible"] for a in arms),
                            gained=sum(a["eligible"] and not b["eligible"] for a, b in zip(arms, baseline, strict=True)),
                            lost=sum(not a["eligible"] and b["eligible"] for a, b in zip(arms, baseline, strict=True)),
                            mean_quality_delta=float(np.mean([a["quality"] - b["quality"]
                                                              for a, b in zip(arms, baseline, strict=True)])),
                            mean_edits=float(np.mean([a["edits"] for a in arms])),
                            median_seconds=float(np.median([a["seconds"] for a in arms]))))
    return dict(checkpoint_joint_batches=joint_batches, edit_budget=STOP_BUDGET, summary=summary, paths=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    parser.add_argument("--paths-per-window", type=int, default=6)
    parser.add_argument("--check", choices=("budget", "stop"), default="budget")
    args = parser.parse_args()
    if args.paths_per_window < 1:
        parser.error("--paths-per-window must be positive")
    torch.set_num_threads(2)
    report = (check_lower if args.check == "budget" else check_stop)(args.pool, args.paths_per_window)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    save_json(OUTPUT / f"{args.pool}_lower_{args.check}_{report['checkpoint_joint_batches']}.json", report)
    print(json.dumps(report["summary"], ensure_ascii=False), flush=True)
