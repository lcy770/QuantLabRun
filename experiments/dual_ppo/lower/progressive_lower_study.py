"""Verify that the new editing policies learn rather than only changing search coverage."""
from __future__ import annotations

import argparse
from random import Random
from time import perf_counter

import numpy as np
import torch

from experiments.dual_ppo.diagnostics.check_factor_search import check_marks, search_schedule
from experiments.dual_ppo.diagnostics.check_ppo_design import evaluator_for
from experiments.dual_ppo.history_run import ROOT, keep_computer_awake
from experiments.dual_ppo.joint.per_pool_research_study import OUTPUT as DATA_SOURCE
from experiments.dual_ppo.common import POOLS, read_json
from experiments.dual_ppo.lower.subexpression_study import OUTPUT as SHORT, create_arm, train_arm, verify
from experiments.dual_ppo.joint.train_continuation_budget_trial import checkpoint, study_inputs, training_fixture
from single_factor.hierarchical.expressions.ast import Edit, Node
from single_factor.hierarchical.comparison.training import seed_all, seed_number
from single_factor.hierarchical.runtime.io import run_lock, save_json, save_torch
from single_factor.hierarchical.generation.models import LowerTask
from single_factor.hierarchical.selection.search import CandidatePool, proposal_rng


OUTPUT = ROOT / "var/experiments/market_dual_csi_progressive_lower_20261218"
AUDIT_WINDOWS = (62, 63, 64, 66, 67)
ADDITIONAL_BATCHES = 24
ARMS = {"csi300": ("bounded_15", "typed_15", "deepseek_15", "denoise_deepseek_15"),
        "csi500": ("bounded_15", "typed_15", "deepseek_24", "denoise_deepseek_24")}


def independent_tasks(pool):
    source = read_json(DATA_SOURCE / pool / "train_trade_protocol/config.json")
    return [source["tasks"][index] for index in AUDIT_WINDOWS]


def inverse_pairs(editor, bank, market, rng, target, *, include_step=False):
    """Construct real forward perturbations and supported exact inverse labels."""
    kernel, pairs = editor.edit_kernel, []
    for source in rng.sample(bank, min(len(bank), target * 6)):
        program = kernel.from_node(source)
        task = LowerTask(source, (), (), 0., market=market)
        for depth in range(2):
            paths = list(kernel.edit_paths(program))
            rng.shuffle(paths)
            accepted = False
            for path in paths[:6]:
                old = kernel.positions(program)[path]
                options = [a for a in kernel.edits_at(program, path) if a.replacement != old]
                for action in rng.sample(options, min(8, len(options))):
                    changed = kernel.apply(program, action)
                    inverse = kernel.native_edit(changed, Edit(path, kernel.to_node(old)))
                    if inverse in kernel.edits_at(changed, path) and kernel.apply(changed, inverse) == program:
                        pairs.append((changed, task, inverse, depth + 1, program) if include_step else (changed, task, inverse))
                        program = changed
                        accepted = True
                        break
                if accepted:
                    break
            if not accepted or len(pairs) >= target:
                break
        if len(pairs) >= target:
            return pairs
    raise ValueError("Insufficient reversible perturbations in the bounded edit menu")


def inverse_loss(editor, pairs):
    losses = []
    for tree, task, action in pairs:
        query = editor.task_embedding(task, editor.actor_encoder, editor.actor_task)
        paths, locations, replacements, _ = editor._sampling_distributions(tree, 1, query)
        position = paths.index(action.path)
        choices, conditional = replacements(position)
        losses.append(-locations.logits[position] - conditional.logits[choices.index(action)])
    return torch.stack(losses).mean()


def denoise(editor, bank, market):
    rng = Random(761)
    sources = rng.sample(bank, len(bank))
    training = inverse_pairs(editor, sources[:2400], market, rng, 96)
    testing = inverse_pairs(editor, sources[2400:], market, rng, 24)
    with torch.no_grad():
        before = float(inverse_loss(editor, testing))
    optimizer = torch.optim.Adam(editor.parameters(), lr=.0003)
    for _ in range(2):
        order = rng.sample(training, len(training))
        for start in range(0, len(training), 8):
            loss = inverse_loss(editor, order[start:start+8])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(editor.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    with torch.no_grad():
        after = float(inverse_loss(editor, testing))
    return dict(training_pairs=len(training), check_pairs=len(testing), heldout_nll_before=before,
                heldout_nll_after=after, corruption_steps=2)


def random_edit(editor, source, count, rng):
    kernel = editor.edit_kernel
    program = kernel.from_node(source)
    for step in range(count):
        paths = list(kernel.edit_paths(program))
        rng.shuffle(paths)
        for path in paths:
            choices = kernel.edits_at(program, path)
            if step == 0:
                old = kernel.positions(program)[path]
                choices = [action for action in choices if action.replacement != old]
            if choices:
                program = kernel.apply(program, rng.choice(choices))
                break
        else:
            break
    return editor.as_node(program)


@torch.inference_mode()
def paired_verify(editor, config, grammar, task, schedule, bank_ids):
    evaluator = evaluator_for(task, config, grammar)
    pools = {mode: CandidatePool(config["search"]["candidate_capacity"])
             for mode in ("ppo", "random_edits", "random_formula")}
    improvements, gains, nodes = {mode: [] for mode in pools}, {mode: [] for mode in pools}, {mode: [] for mode in pools}
    device = next(editor.parameters()).device
    for index, (source, seed) in enumerate(schedule):
        with proposal_rng(device, seed):
            final, _, count = editor.discover(source, evaluator.lower_market, first_edit=True)
        random = random_edit(editor, source, count, Random(seed_number(seed, "matched_random_edit")))
        arbitrary = grammar.sample(Random(seed_number(seed, "random_formula")))
        start = evaluator.assess(source, "start")[0].quality
        for mode, tree in (("ppo", final), ("random_edits", random), ("random_formula", arbitrary)):
            candidate, passed = evaluator.assess(tree, str(index))
            gains[mode].append(candidate.quality-start)
            improvements[mode].append(candidate.quality > start)
            nodes[mode].append(tree.node_count)
            if tree.id not in bank_ids:
                pools[mode].add({"candidate": candidate, "eligible": passed})
    result = {}
    for mode, pool in pools.items():
        passed = []
        for candidate in pool.discoveries:
            ok, metrics = check_marks(evaluator, candidate)
            if ok:
                passed.append(dict(id=candidate.tree.id, formula=candidate.tree.text(), metrics=metrics))
        result[mode] = dict(attempts=len(schedule), passed=passed, qualified=len(pool.discoveries),
                            mean_gain=float(np.mean(gains[mode])), improvement_rate=float(np.mean(improvements[mode])),
                            mean_nodes=float(np.mean(nodes[mode])))
    return result


def run(pool, device, batches, attempts):
    keep_computer_awake()
    seed_all(71)
    torch.set_num_threads(2)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.25)
    config, _, tasks, bank, development, _, _ = study_inputs(pool)
    short = SHORT / pool / "batches_6_attempts_64"
    previous = read_json(short / "comparison.json")
    proposals = [Node.from_dict(row["ast"]) for row in read_json(short / "deepseek_proposals.json")]
    later = independent_tasks(pool)
    root = OUTPUT / pool / f"additional_{batches}_attempts_{attempts}"
    with run_lock(root):
        path = root / "comparison.json"
        report = read_json(path) if path.exists() else dict(pool=pool, device=device, additional_batches=batches,
            attempts=attempts, independent_windows=[t["name"] for t in later], arms={})
        bank_ids = {tree.id for tree in bank}
        for arm in ("native_15", *ARMS[pool]):
            base = arm.removeprefix("denoise_")
            grammar, editor = create_arm(config, base, device, bank, proposals)
            editor.load_state_dict(torch.load(short / f"{base}.pt", map_location="cpu", weights_only=True))
            result = report["arms"].setdefault(arm, dict(base=base, stages=[], independent={}))
            checkpoint_path = root / f"{arm}.pt"
            if arm != "native_15" and not result["stages"]:
                fixtures = [training_fixture(task, config, grammar) for task in tasks]
                if arm.startswith("denoise"):
                    result["denoising"] = denoise(editor, bank, fixtures[0][1])
                optimizer = torch.optim.Adam(editor.parameters(), lr=config["lower"]["learning_rate"])
                total = 0
                for end in sorted(set((batches//2, batches)) - {0}):
                    history = train_arm(editor, config, fixtures, bank, end-total, optimizer=optimizer,
                                        start_iteration=6+total)
                    total = end
                    # Re-evaluate against the same three development windows used for the initial screen.
                    monitor = {}
                    for task in development:
                        schedule = search_schedule(bank, attempts, "subexpression_test", task["name"])
                        monitor[task["name"]] = verify(editor, config, grammar, task, schedule, bank_ids)
                    result["stages"].append(dict(total_batches=6+total, training=history, monitoring=monitor))
                    print(pool, arm, "batches", 6+total, "development passed",
                          sum(len(row["passed"]) for row in monitor.values()), flush=True)
                save_torch(checkpoint_path, checkpoint(editor))
                save_json(path, report)
            elif arm != "native_15":
                editor.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
            # Hold the final policy fixed and compare against both non-learning baselines.
            editor = editor.to("cpu").eval()
            for task in later:
                if task["name"] in result["independent"]:
                    continue
                started = perf_counter()
                schedule = search_schedule(bank, attempts, "subexpression_independent", task["name"])
                row = paired_verify(editor, config, grammar, task, schedule, bank_ids)
                result["independent"][task["name"]] = row
                save_json(path, report)
                print(pool, arm, task["name"], {mode:len(values["passed"]) for mode, values in row.items()},
                      round(perf_counter()-started,1), "seconds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    parser.add_argument("--device", choices=("cpu","cuda"), default="cuda")
    parser.add_argument("--batches", type=int, default=ADDITIONAL_BATCHES)
    parser.add_argument("--attempts", type=int, default=64)
    args = parser.parse_args()
    if args.batches < 2 or args.attempts < 1:
        parser.error("Use at least two batches and one verification attempt")
    run(args.pool, args.device, args.batches, args.attempts)
