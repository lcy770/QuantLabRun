"""Compare factor counts on common, chronology-safe candidate pools."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint

from experiments.dual_ppo.joint.calibrated_dual_per_pool_study import OUTPUT as CALIBRATED
from experiments.dual_ppo.diagnostics.check_ppo_design import evaluator_for
from experiments.dual_ppo.history_run import CHECKPOINT, ROOT, keep_computer_awake
from experiments.dual_ppo.common import POOLS, read_json
from experiments.dual_ppo.joint.train_continuation_budget_trial import study_inputs
from single_factor.hierarchical.evaluation.metrics import prediction_for, prediction_rank_ic
from single_factor.hierarchical.comparison.selectors import create_selector
from single_factor.hierarchical.comparison.training import seed_number
from single_factor.hierarchical.runtime.io import run_lock, save_json
from single_factor.hierarchical.selection.search import CandidatePool


OUTPUT = ROOT / "var/experiments/market_dual_csi_upper_scale_20261218"
COUNTS = (1, 3, 5, 8, 12, 20, 30, 50)
ROSTER = 64
MAX_SCREEN = 1200
DRAWS = 32


def regime(market):
    offset = 0 if market[-2] > market[-1] else 3
    trend, volatility, drawdown = market[offset:offset + 3]
    return 2 if volatility >= np.log1p(1.5) or drawdown <= -.50 else int(
        volatility >= np.log1p(1.) or trend < 0.)


def market_for(task):
    cache = Path(task["validation"]["cache"])
    manifest = read_json(cache / "manifest.json")
    dates = np.load(cache / "dates.npy", mmap_mode="r")
    index = dates.searchsorted(np.datetime64(task["validation"]["end"]), side="right") - 1
    return tuple(np.load(cache / manifest["market_file"], mmap_mode="r")[index])


def select_training_tasks(tasks):
    """Choose early and late examples of each market regime without viewing rewards."""
    selected = {}
    for state in range(3):
        matches = [task for task in tasks if regime(market_for(task)) == state]
        for task in matches[:1] + matches[-1:]:
            selected[task["name"]] = task
    return sorted(selected.values(), key=lambda task: task["fit"]["start"])


def roster_for(evaluator, bank, task):
    pool = CandidatePool(ROSTER)
    rng = Random(seed_number("upper_scale_roster", task["name"]))
    attempts = 0
    for tree in rng.sample(bank, min(MAX_SCREEN, len(bank))):
        candidate, ok = evaluator.assess(tree, str(attempts))
        attempts += 1
        pool.add({"candidate": candidate, "eligible": ok})
        if len(pool.candidates) == ROSTER:
            break
    return tuple(pool.candidates), attempts


@torch.inference_mode()
def greedy(policy, observation, count, actor_encoding, critic_encoding):
    observation = replace(observation, maximum=count, fixed_count=True, independent_stop=False)
    group = ()
    for _ in range(count):
        state = replace(observation, selected=group)
        distribution, _ = policy.distribution(state, actor_encoding, critic_encoding)
        index = int(distribution.logits.argmax())
        if index in group or index >= len(observation.trees):
            raise AssertionError("The count comparison violated the selected-member mask")
        group = (*group, index)
    return tuple(sorted(group))


def measure(evaluator, candidates, group):
    result = evaluator.utility(candidates, group, "feedback")
    daily = np.asarray(result["daily_ic"])
    rank_ic = prediction_rank_ic(prediction_for(evaluator, candidates, group, "feedback"),
                                 evaluator.panels["feedback"].target)
    return dict(utility=result["utility"], ic=result["ic"], rank_ic=rank_ic,
                icir=float(daily.mean()/daily.std()) if daily.std() else 0.,
                mean_member_deficiency=result["deficiency"])


def compare(task, config, grammar, bank, selector):
    started = perf_counter()
    evaluator = evaluator_for(task, config, grammar)
    candidates, attempts = roster_for(evaluator, bank, task)
    observation = evaluator.observation(candidates, config["upper"]["max_members"])
    state = regime(evaluator.upper_market)
    if observation.maximum != min((3, 5, 8)[state], max(1, len(candidates))):
        raise AssertionError("Market regime differs from the current selection rule")
    policy = selector.policy
    with torch.inference_mode():
        actor = policy.actor.encoder.encode([], roots=observation.trees)
        critic = policy.critic.encoder.encode([], roots=observation.trees)
    rng = Random(seed_number(task["name"], "common_permutations"))
    orders = [rng.sample(range(len(candidates)), len(candidates)) for _ in range(DRAWS)]
    ranked = sorted(range(len(candidates)), key=lambda i: observation.features[i][0], reverse=True)
    by_count = {}
    old = (3, 5, 8)[state]
    for count in sorted(set((*COUNTS, min(old, len(candidates)))) - {0}):
        if count > len(candidates):
            continue
        scores = [measure(evaluator, candidates, tuple(sorted(order[:count]))) for order in orders]
        result = dict(random_mean={k: float(np.mean([row[k] for row in scores])) for k in scores[0]},
                      random_std=float(np.std([row["utility"] for row in scores])),
                      quality=measure(evaluator, candidates, tuple(sorted(ranked[:count]))),
                      frozen_ppo=measure(evaluator, candidates, greedy(policy, observation, count, actor, critic)))
        by_count[str(count)] = result
    return dict(task=task["name"], regime=state, old_count=min(old, len(candidates)), screening_attempts=attempts,
                candidate_count=len(candidates), candidate_ids=[c.tree.id for c in candidates],
                feedback=task["feedback"], by_count=by_count, seconds=perf_counter()-started)


def recommend(training):
    counts = []
    for state in range(3):
        windows = [row for row in training if row["regime"] == state]
        common = [count for count in COUNTS if windows and all(str(count) in row["by_count"] for row in windows)]
        # Score equally across mature training windows. Select only counts actually available everywhere.
        winner = max(common, key=lambda k: (np.mean([w["by_count"][str(k)]["random_mean"]["utility"]
                                                   for w in windows]), -k)) if common else (3, 5, 8)[state]
        counts.append(winner)
    return counts


def run(pool):
    keep_computer_awake()
    torch.set_num_threads(2)
    config, grammar, _, bank, later, _, _ = study_inputs(pool)
    config = {**config, "device": "cpu", "signal_cache_size": 192}
    tasks = select_training_tasks(config["tasks"])
    selector = create_selector("upper_ppo", grammar, config)
    saved = load_checkpoint(CALIBRATED / pool / "rounds_1_cuda" / "results" / CHECKPOINT,
                       map_location="cpu")
    selector.restore(saved["selector"])
    selector.policy.eval()
    root = OUTPUT / pool
    path = root / "comparison.json"
    with run_lock(root):
        report = read_json(path) if path.is_file() else dict(pool=pool, counts=COUNTS, draws=DRAWS,
            roster_target=ROSTER, max_screen=MAX_SCREEN, training=[], holdout=[])
        for phase, phase_tasks in (("training", tasks), ("holdout", later)):
            if phase == "holdout":
                report["recommended_counts"] = recommend(report["training"])
                save_json(path, report)
            completed = {row["task"] for row in report[phase]}
            for task in phase_tasks:
                if task["name"] in completed:
                    continue
                row = compare(task, config, grammar, bank, selector)
                report[phase].append(row)
                save_json(path, report)
                print(pool, phase, row["task"], "regime", row["regime"], "roster", row["candidate_count"],
                      "attempts", row["screening_attempts"], "seconds", round(row["seconds"], 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    run(parser.parse_args().pool)
