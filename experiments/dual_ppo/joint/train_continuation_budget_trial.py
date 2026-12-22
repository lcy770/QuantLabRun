"""Compare sampled continuation policies under the same training clock and search budget."""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch

from experiments.dual_ppo.diagnostics.check_factor_search import CHECK_THRESHOLDS, check_marks, lower_search, search_schedule
from experiments.dual_ppo.diagnostics.check_ic_objective import RealFirstEdit
from experiments.dual_ppo.diagnostics.check_ppo_design import evaluator_for
from experiments.dual_ppo.lower.factor_search_policy import MAX_EDITS
from experiments.dual_ppo.history_run import ROOT, compact_task, keep_computer_awake
from experiments.dual_ppo.joint.ic_only_per_pool_study import OUTPUT as SOURCE, grammar_tree
from experiments.dual_ppo.common import POOLS, read_json
from single_factor.hierarchical.expressions.ast import Grammar
from single_factor.hierarchical.comparison.training import seed_all, seed_number
from single_factor.hierarchical.runtime.io import check_budget, run_lock, save_json, save_torch
from single_factor.hierarchical.learning.ppo import complete_returns, gae_targets, update
from single_factor.hierarchical.selection.config import file_hash
from single_factor.hierarchical.selection.evaluation import ContinuationQuality
from single_factor.hierarchical.selection.search import proposal_rng


OUTPUT = ROOT / "var/experiments/market_dual_csi_continuation_budget_20261217"
CALIBRATION_OUTPUT = ROOT / "var/experiments/market_dual_csi_critic_calibration_20261217"
MODES = ("two", "thirty_two", "adaptive")
FIXED_DRAWS = 100
CRITIC_ROLLOUTS = 8
BATCH = 6
ATTEMPTS = 64
EDIT_COST = .002
PILOT_DRAWS = 8
TRAIN_TASK_ROWS = (2, 6, 9, 13, 16, 19)


def checkpoint(editor):
    return {name: value.detach().cpu().clone() for name, value in editor.state_dict().items()}


def create_editor(grammar, config, device):
    return RealFirstEdit(grammar, config["width"], config["corpus"]["noise_steps"], use_task=True,
                         representation="rpn", edit_backend="rpn", learned_stop=True,
                         market_width=config["market_width"]).to(device)


def adaptive_draws(pilot, stop_probability, stop_value, current_value):
    """Allocate more draws where the sampled advantage might change sign."""
    continuation_mass = 1. - stop_probability
    pilot_advantage = stop_probability * stop_value + continuation_mass * float(np.mean(pilot)) - EDIT_COST - current_value
    half_width = 2. * continuation_mass * float(np.std(pilot, ddof=1)) / np.sqrt(len(pilot))
    return 128 if abs(pilot_advantage) <= half_width else 32


@torch.no_grad()
def estimate_next(editor, row, stop_value, mode, seed):
    """Pay for only sampled successor values, while handling STOP analytically."""
    state, task = row["after"], row["task"]
    query = editor.task_embedding(task, editor.actor_encoder, editor.actor_task)
    paths, locations, replacements, _ = editor._sampling_distributions(state, 1, query)
    probabilities = locations.logits.double().softmax(0).cpu().numpy()
    if len(probabilities) != len(paths) + 1:
        raise ValueError("Continuation requires a STOP action")
    mass = float(probabilities[:-1].sum())
    if mass == 0.:
        return stop_value, 0, 0
    by_location, values = {}, {}

    def draw(n, rng):
        upcoming = []
        for position in rng.choices(range(len(paths)), weights=probabilities[:-1], k=n):
            if position not in by_location:
                actions, scores = replacements(position)
                by_location[position] = actions, scores.logits.double().softmax(0).cpu().numpy()
            actions, weights = by_location[position]
            action = rng.choices(actions, weights=weights, k=1)[0]
            upcoming.append(editor.edit_kernel.apply(state, action))
        unseen = [tree for tree in dict.fromkeys(upcoming) if tree not in values]
        if unseen:
            v = editor.state_values([(tree, 1, task) for tree in unseen]).cpu().tolist()
            values.update(zip(unseen, v, strict=True))
        return [values[tree] - EDIT_COST for tree in upcoming]

    count, pilot_count = {"two": 2, "thirty_two": 32, "adaptive": 32, "one_twenty_eight": 128,
                          "one_hundred": FIXED_DRAWS, "calibrated": FIXED_DRAWS}[mode], 0
    if mode == "adaptive":
        pilot = draw(PILOT_DRAWS, Random(seed_number(seed, "pilot")))
        pilot_count = PILOT_DRAWS
        count = adaptive_draws(pilot, float(probabilities[-1]), stop_value, row["value"])
    # A separate random stream keeps the main estimate unbiased conditional on its sample count.
    outcomes = draw(count, Random(seed_number(seed, "main")))
    return float(probabilities[-1] * stop_value + mass * float(np.mean(outcomes))), count, pilot_count


@torch.no_grad()
def endpoint_target(editor, row, score, starting_quality, remaining, samples, seed):
    """Estimate the critic's state value from complete paths sampled under the frozen actor."""
    task, tree = row["task"], row["tree"]
    query = editor.task_embedding(task, editor.actor_encoder, editor.actor_task)
    rng = Random(seed)

    @lru_cache(maxsize=128)
    def choices(state, step):
        paths, locations, replacements, _ = editor._sampling_distributions(state, step, query)
        weights = locations.logits.double().softmax(0).cpu().tolist()

        @lru_cache(maxsize=None)
        def edit_at(index):
            actions, distribution = replacements(index)
            return actions, distribution.logits.double().softmax(0).cpu().tolist()

        return weights[:len(paths)], weights[-1] if len(weights) > len(paths) else 0., edit_at

    def apply(state, location, edits):
        actions, probabilities = edits(location)
        return editor.edit_kernel.apply(state, rng.choices(actions, weights=probabilities, k=1)[0])

    edit_weights, p_stop, first_edits = choices(tree, row["step"])
    mass = sum(edit_weights)
    terminal_if_stop = score(editor.as_node(tree)) - starting_quality if p_stop else 0.
    returns, cap_hits = [], 0
    if mass:
        for _ in range(samples):
            check_budget()
            location = rng.choices(range(len(edit_weights)), weights=edit_weights, k=1)[0]
            state = apply(tree, location, first_edits)
            edits = 1
            while edits < remaining:
                check_budget()
                weights, stop, replacements = choices(state, 1)
                location = rng.choices(range(len(weights) + 1), weights=[*weights, stop], k=1)[0]
                if location == len(weights):
                    break
                state = apply(state, location, replacements)
                edits += 1
            cap_hits += int(edits == remaining)
            returns.append(score(editor.as_node(state)) - starting_quality - EDIT_COST * edits)
    continuation = float(np.mean(returns)) if returns else 0.
    standard_error = mass * float(np.std(returns, ddof=1)) / np.sqrt(len(returns)) if len(returns) > 1 else 0.
    return dict(target=p_stop * terminal_if_stop + mass * continuation, samples=len(returns),
                cap_hits=cap_hits, stop_probability=p_stop, standard_error=float(standard_error))


def targets(editor, trajectory, score, mode, seed, *, calibrate_rows=()):
    """Train the saved critic in its original quality-gain scale, with dense edit rewards."""
    quality = score(editor.as_node(trajectory[0]["tree"]))
    starting = quality
    offsets, budgets, pilot_count = [], [], 0
    for index, row in enumerate(trajectory):
        offsets.append(quality - starting)
        if row["action"] is None:
            row["reward"] = 0.
            continue
        next_quality = score(editor.as_node(row["after"]))
        row["reward"] = next_quality - quality - EDIT_COST
        quality = next_quality
        if index + 1 < len(trajectory):
            future, count, pilot = estimate_next(editor, row, quality - starting, mode, seed_number(seed, index))
            row["continuation_advantage"] = future - EDIT_COST - row["value"]
            budgets.append(count)
            pilot_count += pilot
    complete_returns(trajectory)
    gae_targets(trajectory, 1., value_offsets=offsets)
    for row in trajectory:
        if "continuation_advantage" in row:
            row["advantage"] = row["continuation_advantage"]
    for index in calibrate_rows:
        row = trajectory[index]
        calibration = endpoint_target(editor, row, score, starting, MAX_EDITS - index,
                                      CRITIC_ROLLOUTS, seed_number(seed, index, "critic_terminal"))
        row["critic_calibration"] = {**calibration, "single_path_target": row["value_target"],
                                     "prediction": row["value"]}
        row["value_target"] = calibration["target"]
    return quality - starting, budgets, pilot_count


def critic_rows(traces, rng):
    """Choose an initial and a visited state from different trajectories."""
    available = [i for i, trace in enumerate(traces) if trace]
    if not available:
        return {}
    initial = rng.choice(available)
    selected = {initial: (0,)}
    later = [(i, j) for i in available if i != initial for j in range(1, len(traces[i]))]
    if later:
        i, j = rng.choice(later)
        selected[i] = (j,)
    return selected


def timed_fit(editor, optimizer, fixtures, bank, mode, seconds, settings, *, max_batches=None):
    started = perf_counter()
    history = []
    accepted_weights = checkpoint(editor)
    while perf_counter() - started < seconds and (max_batches is None or len(history) < max_batches):
        iteration = len(history)
        name, market, score = fixtures[iteration % len(fixtures)]
        schedule = search_schedule(bank, BATCH, "same_train_starts", iteration, name)
        rows, gains, draws, pilots, traces = [], [], [], 0, []
        batch_start = perf_counter()
        for source, seed in schedule:
            with proposal_rng(next(editor.parameters()).device, seed):
                _, trace, _ = editor.discover(source, market, first_edit=True, record=True)
            traces.append((trace, seed))
            if perf_counter() - started >= seconds:
                break
        if len(traces) != BATCH or perf_counter() - started >= seconds:
            break
        selected = {}
        if mode == "calibrated":
            selector = Random(seed_number(iteration, name, "critic_states"))
            selected = critic_rows([trace for trace, _ in traces], selector)
        for index, (trace, seed) in enumerate(traces):
            gain, counts, pilot = targets(editor, trace, score, mode, seed, calibrate_rows=selected.get(index, ()))
            rows.extend(trace)
            gains.append(gain)
            draws.extend(counts)
            pilots += pilot
            if perf_counter() - started >= seconds:
                break
        if len(gains) != BATCH or perf_counter() - started >= seconds:
            break
        metrics = update(editor, optimizer, rows, rng=Random(seed_number("update", iteration)), **settings)
        proposed_weights = checkpoint(editor)
        elapsed = perf_counter() - started
        if elapsed > seconds:
            editor.load_state_dict(accepted_weights)
            break
        accepted_weights = proposed_weights
        calibrated = [row["critic_calibration"] for row in rows if "critic_calibration" in row]
        history.append(dict(task=name, elapsed=elapsed, batch_seconds=perf_counter() - batch_start,
                            attempts=BATCH, mean_gain=float(np.mean(gains)), candidate_states=len(draws),
                            main_draws=sum(draws), pilot_draws=pilots, raised_to_128=draws.count(128),
                            critic_calibration=calibrated, **metrics))
        if len(history) == 1 or len(history) % 5 == 0:
            print(mode, len(history), "accepted batches", round(history[-1]["elapsed"], 1), "seconds", flush=True)
    if not history:
        raise ValueError("Training budget did not reach a complete update")
    return history, accepted_weights


def fit_from_checkpoint(grammar, config, device, initial, fixtures, bank, mode, seconds, *, max_batches=None):
    editor = create_editor(grammar, config, device)
    editor.load_state_dict(initial)
    optimizer = torch.optim.Adam(editor.parameters(), lr=config["lower"]["learning_rate"])
    # Give each arm a cold scoring cache, keeping the data loading outside the clock.
    for _, _, evaluator in fixtures:
        evaluator.target_ranks.clear()
        evaluator.calls = 0
    scored = [(name, market, lru_cache(maxsize=512)(evaluator.quality)) for name, market, evaluator in fixtures]
    return timed_fit(editor, optimizer, scored, bank, mode, seconds, config["lower"]["ppo"], max_batches=max_batches)


def training_fixture(task, config, grammar):
    panels = compact_task(task, config, with_feedback=False)
    market = panels["search"].market_before
    evaluator = ContinuationQuality(grammar, {part: panels[part] for part in ("fit", "search")}, config)
    return task["name"], market, evaluator


@torch.inference_mode()
def verify(pool, grammar, config, tasks, bank, weights, path, report, *, attempts=ATTEMPTS):
    editor = create_editor(grammar, config, "cpu").eval()
    known = {tree.id for tree in bank}
    for task in tasks:
        evaluator = evaluator_for(task, config, grammar)
        schedule = search_schedule(bank, attempts, "same_later_starts", task["name"])
        rows = {}
        for mode, state in weights.items():
            editor.load_state_dict(state)
            candidates, effort = lower_search(editor, mode, known, evaluator, schedule)
            passed = []
            for candidate in candidates.discoveries:
                qualified, details = check_marks(evaluator, candidate)
                if qualified:
                    passed.append(dict(id=candidate.tree.id, formula=candidate.tree.text(), direction=candidate.direction,
                                       metrics=details))
            rows[mode] = dict(**effort, passed=passed)
        report["verification"][task["name"]] = dict(start=task["feedback"]["start"], end=task["feedback"]["end"],
                                                    label_end=str(evaluator.panels["feedback"].ends.max()), arms=rows)
        save_json(path, report)
        print(pool, task["name"], {arm: len(x["passed"]) for arm, x in rows.items()}, flush=True)


def study_inputs(pool):
    old = SOURCE / pool / "rounds_20"
    protocol = read_json(old / "protocol/protocol.json")
    config = protocol["config"]
    grammar = Grammar(**config["grammar"])
    tasks = [config["tasks"][i] for i in TRAIN_TASK_ROWS]
    bank = [grammar_tree(row) for row in Path(config["initial_library"]).read_bytes().splitlines()]
    later = protocol["heldout_tasks"]
    if protocol["dates"]["training_label_cutoff"] >= later[0]["fit"]["start"]:
        raise ValueError("Frozen policy history overlaps evaluation")
    old_weights = old / "results/snapshots/020_020_020.pt"
    parent = torch.load(old_weights, map_location="cpu", weights_only=True)
    initial = {name.removeprefix("editor."): tensor for name, tensor in parent["generator"].items() if name.startswith("editor.")}
    return config, grammar, tasks, bank, later, old_weights, initial


@torch.inference_mode()
def verify_critic(grammar, config, tasks, bank, weights):
    """Compare all critics to the same held-out returns from the frozen starting actor."""
    editor = create_editor(grammar, config, "cpu").eval()
    cases = []
    for task in tasks:
        editor.load_state_dict(weights["frozen"])
        name, market, evaluator = training_fixture(task, config, grammar)
        score = lru_cache(maxsize=512)(evaluator.quality)
        for i, (source, seed) in enumerate(search_schedule(bank, 2, "critic_heldout", name)):
            with proposal_rng(torch.device("cpu"), seed):
                _, trace, _ = editor.discover(source, market, first_edit=True, record=True)
            index = min(i * 3, len(trace) - 1)
            row = trace[index]
            start = editor.as_node(trace[0]["tree"])
            target = endpoint_target(editor, row, score, score(start), MAX_EDITS - index,
                                     16, seed_number(seed, "heldout_endpoint"))
            cases.append((row, dict(window=name, edits_before=index, **target, predictions={})))
    for name, state in weights.items():
        editor.load_state_dict(state)
        predictions = editor.state_values([(row["tree"], 1, row["task"]) for row, _ in cases]).tolist()
        for (_, case), value in zip(cases, predictions, strict=True):
            case["predictions"][name] = value
    observations = [case for _, case in cases]
    summary = {}
    for name in weights:
        errors = np.array([case["predictions"][name] - case["target"] for case in observations])
        summary[name] = dict(mean_absolute_error=float(np.abs(errors).mean()), mean_signed_error=float(errors.mean()))
    return dict(summary=summary, states=observations)


def run_calibrated(pool, device, seconds, only_verify, batches=None, *, compare=False, attempts=ATTEMPTS):
    config, grammar, tasks, bank, later, old_weights, initial = study_inputs(pool)
    suffix = f"batches_{batches}" if batches else f"seconds_{seconds}"
    out = CALIBRATION_OUTPUT / pool / f"{suffix}_{device}"
    result = out / "comparison.json"
    report = dict(pool=pool, training_device=device, continuation_samples=FIXED_DRAWS,
                  terminal_rollouts_per_calibrated_state=CRITIC_ROLLOUTS,
                  maximum_edits=MAX_EDITS, attempts_per_window=attempts, checkpoint_sha256=file_hash(old_weights),
                  training_windows=[task["name"] for task in tasks], check_thresholds=CHECK_THRESHOLDS,
                  training={}, verification={})
    with run_lock(out):
        weights = {"frozen": initial}
        if only_verify:
            report = read_json(result)
            attempts = report["attempts_per_window"]
            for mode in report["training"]:
                weights[mode] = torch.load(out / f"{mode}.pt", map_location="cpu", weights_only=True)
        else:
            if device == "cuda":
                torch.cuda.set_per_process_memory_fraction(.25)
            fixtures = [training_fixture(task, config, grammar) for task in tasks]
            modes = ("calibrated", "one_hundred") if compare else ("calibrated",)
            count = batches
            for mode in modes:
                history, weights[mode] = fit_from_checkpoint(
                    grammar, config, device, initial, fixtures, bank, mode,
                    float("inf") if count else seconds, max_batches=count)
                if count and len(history) != count:
                    raise ValueError("Training did not finish the requested number of complete PPO batches")
                count = len(history)
                report["training"][mode] = history
                save_torch(out / f"{mode}.pt", weights[mode])
                save_json(result, report)
                print(pool, mode, "training complete", count, flush=True)
        report["critic_verification"] = verify_critic(grammar, config, later, bank, weights)
        save_json(result, report)
        print(pool, "held-out critic errors", report["critic_verification"]["summary"], flush=True)
        verify(pool, grammar, config, later, bank, weights, result, report, attempts=attempts)


def run(pool, device, seconds, only_verify, matched_batches=False):
    config, grammar, tasks, bank, later, old_weights, initial = study_inputs(pool)
    previous = OUTPUT / pool / f"seconds_{seconds}"
    previous_report = read_json(previous / "comparison.json") if matched_batches else {}
    count = len(previous_report.get("training", {}).get("thirty_two", []))
    if matched_batches and (not count or previous_report["training_device"] != device
                            or previous_report["checkpoint_sha256"] != file_hash(old_weights)):
        raise ValueError("The reference 32-draw run must use the same frozen policy and device")
    out = OUTPUT / pool / f"matched_batches_{count}" if matched_batches else previous
    modes = ("two", "thirty_two", "one_twenty_eight") if matched_batches else MODES
    result = out / "comparison.json"
    report = dict(pool=pool, seconds_per_arm=None if matched_batches else seconds,
                  batches_per_arm=count if matched_batches else None, attempts_per_window=ATTEMPTS, training_device=device,
                  checkpoint_sha256=file_hash(old_weights), training_windows=[t["name"] for t in tasks],
                  maximum_edits=MAX_EDITS, check_thresholds=CHECK_THRESHOLDS, training={}, verification={})
    with run_lock(out):
        weights = {"frozen": initial}
        if only_verify:
            report = read_json(result)
            weights.update({mode: torch.load(out / f"{mode}.pt", map_location="cpu", weights_only=True) for mode in modes})
        else:
            if device == "cuda":
                torch.cuda.set_per_process_memory_fraction(.25)
            fixtures = [training_fixture(task, config, grammar) for task in tasks]
            for mode in modes:
                if matched_batches and mode == "thirty_two":
                    history = previous_report["training"][mode]
                    weights[mode] = torch.load(previous / f"{mode}.pt", map_location="cpu", weights_only=True)
                else:
                    history, weights[mode] = fit_from_checkpoint(grammar, config, device, initial, fixtures, bank, mode,
                        float("inf") if matched_batches else seconds, max_batches=count if matched_batches else None)
                if matched_batches and len(history) != count:
                    raise ValueError("A training arm did not finish all matched update batches")
                report["training"][mode] = history
                save_torch(out / f"{mode}.pt", weights[mode])
                save_json(result, report)
                print(pool, mode, "training complete", len(history), flush=True)
        verify(pool, grammar, config, later, bank, weights, result, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seconds", type=int, default=150)
    parser.add_argument("--batches", type=int, help="run a fixed number of complete training batches")
    parser.add_argument("--attempts", type=int, default=ATTEMPTS, help="factor mining attempts per held-out window and model")
    parser.add_argument("--compare-critic", action="store_true", help="also train a 100-draw single-endpoint control")
    parser.add_argument("--only-verify", action="store_true")
    parser.add_argument("--legacy-comparison", action="store_true", help="reproduce the previous sampling-count comparison")
    parser.add_argument("--matched-batches", action="store_true", help="match the completed PPO batches of the 32-draw run")
    args = parser.parse_args()
    if args.seconds < 15:
        parser.error("Training time must be at least 15 seconds per arm")
    if args.attempts < 1 or (args.batches is not None and args.batches < 1):
        parser.error("Training batches and verification attempts must be positive")
    keep_computer_awake()
    torch.set_num_threads(2)
    seed_all(71)
    if args.legacy_comparison or args.matched_batches:
        if args.batches or args.compare_critic or args.attempts != ATTEMPTS:
            parser.error("Use the legacy sampling comparison with its existing batch and verification settings")
        run(args.pool, args.device, args.seconds, args.only_verify, args.matched_batches)
    else:
        run_calibrated(args.pool, args.device, args.seconds, args.only_verify, args.batches,
                       compare=args.compare_critic, attempts=args.attempts)
