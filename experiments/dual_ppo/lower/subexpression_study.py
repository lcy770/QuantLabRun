"""Matched-budget comparisons of primitive editing, typed macros and DeepSeek menus."""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint

from experiments.dual_ppo.joint.calibrated_dual_per_pool_study import OUTPUT as CALIBRATED
from experiments.dual_ppo.diagnostics.check_factor_search import CHECK_THRESHOLDS, check_marks, search_schedule
from experiments.dual_ppo.diagnostics.check_ppo_design import evaluator_for
from experiments.dual_ppo.history_run import CHECKPOINT, ROOT, keep_computer_awake
from experiments.dual_ppo.common import POOLS, read_json
from experiments.dual_ppo.lower.subexpression_editor import attach_menu, load_deepseek_formulas
from experiments.dual_ppo.joint.train_continuation_budget_trial import (
    BATCH, CRITIC_ROLLOUTS, FIXED_DRAWS, MAX_EDITS, checkpoint, create_editor, critic_rows,
    study_inputs, targets, training_fixture,
)
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.comparison.training import seed_all, seed_number
from single_factor.hierarchical.runtime.io import run_lock, save_json, save_torch
from single_factor.hierarchical.learning.ppo import update
from single_factor.hierarchical.selection.search import CandidatePool, proposal_rng


OUTPUT = ROOT / "var/experiments/market_dual_csi_subexpression_20261218"
DEEPSEEK = ROOT / "var/experiments/csi_seed_library_2025_2026"
ARMS = {
    "native_15": (15, "native"),
    "bounded_15": (15, "bounded"),
    "typed_15": (15, "typed"),
    "deepseek_15": (15, "deepseek"),
    "deepseek_24": (24, "deepseek"),
    "deepseek_32": (32, "deepseek"),
}
MENU_SIZE = 48


def create_arm(config, arm, device, bank, proposals):
    nodes, kind = ARMS[arm]
    grammar = Grammar(**{**config["grammar"], "max_nodes": nodes})
    editor = create_editor(grammar, config, device)
    if kind != "native":
        formulae = [] if kind == "bounded" else bank if kind == "typed" else proposals
        attach_menu(editor, formulae, MENU_SIZE)
    return grammar, editor


def train_arm(editor, config, fixtures, bank, batches, *, optimizer=None, start_iteration=0):
    if optimizer is None:
        optimizer = torch.optim.Adam(editor.parameters(), lr=config["lower"]["learning_rate"])
    started = perf_counter()
    history = []
    for iteration in range(start_iteration, start_iteration + batches):
        name, market, raw = fixtures[iteration % len(fixtures)]
        score = lru_cache(maxsize=512)(raw.quality)
        schedule = search_schedule(bank, BATCH, "subexpression_train", iteration, name)
        traces, finals = [], []
        device = next(editor.parameters()).device
        for tree, seed in schedule:
            with proposal_rng(device, seed):
                final, trace, _ = editor.discover(tree, market, first_edit=True, record=True)
            traces.append(trace)
            finals.append(final)
        selected = critic_rows(traces, Random(seed_number(name, iteration, "critic_states")))
        rows, gains, draws, origins, calibration = [], [], [], {}, []
        for index, (trace, (_, seed)) in enumerate(zip(traces, schedule, strict=True)):
            gain, counts, _ = targets(editor, trace, score, "calibrated", seed,
                                       calibrate_rows=selected.get(index, ()))
            gains.append(gain)
            draws.extend(counts)
            rows.extend(trace)
            calibration.extend(row["critic_calibration"] for row in trace if "critic_calibration" in row)
            for row in trace:
                action = row["action"]
                if action is not None:
                    kind = (editor.edit_kernel.action_origin(row["tree"], action)
                            if hasattr(editor.edit_kernel, "action_origin") else "native")
                    origins[kind] = origins.get(kind, 0) + 1
        metrics = update(editor, optimizer, rows, rng=Random(seed_number("subexpression_update", iteration)),
                         **config["lower"]["ppo"])
        # Keep all targets and continuation counts tied to the actual completed PPO batch.
        history.append(dict(iteration=iteration, task=name, mean_gain=float(np.mean(gains)), attempts=BATCH, main_draws=sum(draws),
                            candidate_states=len(draws), action_origins=origins,
                            mean_final_nodes=float(np.mean([tree.node_count for tree in finals])),
                            maximum_final_nodes=max(tree.node_count for tree in finals),
                            critic_calibration=calibration, elapsed=perf_counter()-started, **metrics))
    return history


@torch.inference_mode()
def verify(editor, config, grammar, task, schedule, bank_ids):
    evaluator = evaluator_for(task, config, grammar)
    pool = CandidatePool(config["search"]["candidate_capacity"])
    finals, edits, novelty, better = [], [], 0, 0
    started = perf_counter()
    for index, (source, seed) in enumerate(schedule):
        with proposal_rng(next(editor.parameters()).device, seed):
            final, _, count = editor.discover(source, evaluator.lower_market, first_edit=True)
        finals.append(final.node_count)
        edits.append(count)
        if final.id in bank_ids:
            continue
        novelty += 1
        candidate, ok = evaluator.assess(final, str(index))
        better += candidate.quality > evaluator.assess(source, "start")[0].quality
        pool.add({"candidate": candidate, "eligible": ok})
    passed = []
    for candidate in pool.discoveries:
        ok, metrics = check_marks(evaluator, candidate)
        if ok:
            passed.append(dict(id=candidate.tree.id, formula=candidate.tree.text(), nodes=candidate.tree.node_count,
                               metrics=metrics))
    return dict(attempts=len(schedule), distinct_qualified=len(pool.discoveries), passed=passed,
                novel_attempts=novelty, better_than_start=better, mean_edits=float(np.mean(edits)),
                mean_nodes=float(np.mean(finals)), max_nodes=max(finals), above_15=sum(n > 15 for n in finals),
                seconds=perf_counter()-started)


def run(pool, batches, attempts, device, arms):
    keep_computer_awake()
    seed_all(71)
    torch.set_num_threads(2)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.25)
    config, grammar, tasks, bank, later, _, _ = study_inputs(pool)
    root = OUTPUT / pool / f"batches_{batches}_attempts_{attempts}"
    path = root / "comparison.json"
    with run_lock(root):
        saved = load_checkpoint(CALIBRATED / pool / "rounds_1_cuda" / "results" / CHECKPOINT,
                           map_location="cpu")
        initial = {key.removeprefix("editor."): value for key, value in saved["generator"]["policy"].items()
                   if key.startswith("editor.")}
        library_file = root / "deepseek_proposals.json"
        if library_file.exists():
            records = read_json(library_file)
        else:
            records = [dict(ast=tree.to_dict(), source=file, index=index)
                       for tree, file, index in load_deepseek_formulas(DEEPSEEK, grammar)]
            save_json(library_file, records)
        proposals = [Node.from_dict(row["ast"]) for row in records]
        fixtures = [training_fixture(task, config, grammar) for task in tasks]
        report = read_json(path) if path.exists() else dict(pool=pool, device=device, batches=batches,
            attempts_per_window=attempts, continuation_samples=FIXED_DRAWS, terminal_rollouts=CRITIC_ROLLOUTS,
            max_edits=MAX_EDITS, menu_size=MENU_SIZE, llm_formula_count=len(proposals),
            thresholds=CHECK_THRESHOLDS, arms={})
        if report["device"] != device:
            raise ValueError("Use the original device to resume a paired comparison")
        for arm in arms:
            if arm in report["arms"] and len(report["arms"][arm]["verification"]) == len(later):
                continue
            gram, editor = create_arm(config, arm, device, bank, proposals)
            if arm not in report["arms"]:
                editor.load_state_dict(initial)
                for _, _, scorer in fixtures:
                    scorer.grammar = gram
                    scorer.target_ranks.clear()
                    scorer.calls = 0
                history = train_arm(editor, config, fixtures, bank, batches)
                save_torch(root / f"{arm}.pt", checkpoint(editor))
                report["arms"][arm] = dict(max_nodes=ARMS[arm][0], mode=ARMS[arm][1], training=history,
                                          verification={})
                save_json(path, report)
                print(pool, arm, "trained", batches, "batches", round(history[-1]["elapsed"], 1), "seconds", flush=True)
            # Run every frozen evaluation on the CPU with an identical search budget and seed list.
            gram, editor = create_arm(config, arm, "cpu", bank, proposals)
            editor.load_state_dict(torch.load(root / f"{arm}.pt", map_location="cpu", weights_only=True))
            editor.eval()
            for task in later:
                if task["name"] in report["arms"][arm]["verification"]:
                    continue
                schedule = search_schedule(bank, attempts, "subexpression_test", task["name"])
                row = verify(editor, config, gram, task, schedule, {tree.id for tree in bank})
                report["arms"][arm]["verification"][task["name"]] = row
                save_json(path, report)
                print(pool, arm, task["name"], "passed", len(row["passed"]),
                      "mean nodes", round(row["mean_nodes"], 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--attempts", type=int, default=64)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=tuple(ARMS))
    args = parser.parse_args()
    if min(args.batches, args.attempts) < 1:
        parser.error("Training batches and mining attempts must be positive")
    run(args.pool, args.batches, args.attempts, args.device, args.arms)
