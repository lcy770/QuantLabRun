"""Run paired upper PPO ablations with fixed, chronology-safe candidate pools."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from random import Random

import numpy as np
import torch

from experiments.dual_ppo.diagnostics.check_ppo_design import OUTPUT, evaluator_for, inputs
from experiments.dual_ppo.joint.stabilized_per_pool_study import normalize_rewards, seed_all, seed_number
from experiments.dual_ppo.common import POOLS, read_json
from single_factor.hierarchical.comparison.selectors import create_selector
from single_factor.hierarchical.runtime.io import save_json
from single_factor.hierarchical.learning.ppo import complete_returns, gae_targets
from single_factor.hierarchical.selection.search import CandidatePool, select_members


TRAIN_WINDOWS = (40, 48, 56)
TEST_WINDOWS = (61, 65, 69)
MODEL_SEEDS = (17, 29)
TEST_DRAWS = 4
RANDOM_DRAWS = 24
POOL_SIZE = 12


@dataclass(frozen=True)
class Settings:
    episodes: int
    trade_balance: bool = False
    normalize: bool = False
    incremental: bool = False
    production_minibatches: bool = False


ARMS = {
    "terminal_4": Settings(4),
    "terminal_16": Settings(16),
    "balanced_terminal_16": Settings(16, trade_balance=True),
    "normalized_terminal_16": Settings(16, trade_balance=True, normalize=True),
    "incremental_16": Settings(16, trade_balance=True, normalize=True, incremental=True),
    "production_4": Settings(4, production_minibatches=True),
    "production_terminal_16": Settings(16, production_minibatches=True),
    "proposed_16": Settings(16, trade_balance=True, normalize=True, incremental=True, production_minibatches=True),
}


class FixedPool:
    """Screen before feedback and cache the value of each unordered equal-weight set."""

    def __init__(self, task, config, grammar):
        self.task = task
        self.evaluator = evaluator_for(task, config, grammar)
        bank = CandidatePool(POOL_SIZE)
        seen = set()
        rng = Random(seed_number(2026, task["name"], "unscreened_fixed_pool"))
        for i in range(512):
            tree = grammar.sample(rng, exclude=seen)
            seen.add(tree.id)
            candidate, passed = self.evaluator.assess(tree, f"prior_{i}")
            bank.add({"candidate": candidate, "eligible": passed})
            if len(bank.candidates) == POOL_SIZE:
                break
        if len(bank.candidates) < 9:
            raise ValueError(f"{task['name']} has too few eligible candidates for a meaningful selection contest")
        self.candidates = tuple(bank.candidates)
        self.observation = self.evaluator.observation(self.candidates, config["upper"]["max_members"])
        self.scores = {}

    def utility(self, candidates, selected, segment="feedback"):
        key = segment, tuple(sorted(selected))
        if key not in self.scores:
            self.scores[key] = self.evaluator.utility(candidates, key[1], segment)
        return self.scores[key]

    def contributions(self, candidates, selected, segment, *, proposal_ids):
        if proposal_ids != ():
            raise ValueError("fixed upper comparison only scores portfolios")
        return self.utility(candidates, selected, segment), {}

    def sample(self, selector, seed, deterministic=False, method="upper_ppo"):
        seed_all(seed)
        return select_members(selector, self.observation, self, self.candidates, method=method,
                              rng=Random(seed), deterministic=deterministic, contribution_ids=())


def objective(score, settings):
    if not settings.trade_balance:
        return score["utility"]
    return (.30 * (score["prediction_score"] - score["stability_penalty"] - score["quality_penalty"])
            + 2. * score["portfolio_reward"])


def update_window(selector, pool, settings, model_seed, *, score_objective=objective):
    trajectories, prefixes, finals, members = [], [], [], set()
    for episode in range(settings.episodes):
        rows, selected, score, _ = pool.sample(selector, seed_number(model_seed, pool.task["name"], episode))
        trajectories.append(rows)
        members.add(tuple(sorted(selected)))
        finals.append(score_objective(score, settings))
        if settings.incremental:
            prefixes.append([score_objective(pool.utility(pool.candidates, selected[:end]), settings)
                             for end in range(1, len(rows))] + [finals[-1]])
    center, scale = float(np.mean(finals)), max(.1, float(np.std(finals)))
    if settings.incremental:
        normalize_rewards(trajectories, prefixes, 1.)
    else:
        for rows, value in zip(trajectories, finals, strict=True):
            rows[-1]["reward"] = (value - center) / scale if settings.normalize else value
            complete_returns(rows)
            gae_targets(rows, 1.)
    # Fix optimizer step count across the controlled variants. The last arm uses production minibatches.
    batch_size = 16 if settings.production_minibatches else sum(map(len, trajectories))
    selector.settings["ppo"]["batch_size"] = batch_size
    metrics = selector.learn(trajectories, Random(seed_number(model_seed, pool.task["name"], "update")))
    return dict(window=pool.task["name"], mean_raw_reward=center, unique_combinations=len(members),
                raw_reward_std=float(np.std(finals)), **metrics)


def check_policy(selector, fixed, seed, method="upper_ppo"):
    _, selected, greedy, _ = fixed.sample(selector, seed, deterministic=True, method=method)
    draws = [fixed.sample(selector, seed_number(seed, j), method=method)[2] for j in range(TEST_DRAWS)]
    def excess(score, key):
        return score[key] - score["portfolio_benchmark_return"]
    return dict(window=fixed.task["name"], pool_id=fixed.observation.pool_id,
                selected=[fixed.candidates[index].tree.id for index in selected],
                greedy_net_excess=excess(greedy, "portfolio_net_return"),
                greedy_stress_excess=excess(greedy, "portfolio_stress_return"),
                mean_sampled_net_excess=float(np.mean([excess(row, "portfolio_net_return") for row in draws])),
                mean_sampled_stress_excess=float(np.mean([excess(row, "portfolio_stress_return") for row in draws])),
                mean_sampled_ic=float(np.mean([row["ic"] for row in draws])))


def check_baselines(pool):
    """Retest held-out pools against untrained, uniform, and ranked selectors."""
    _, _, config, grammar = inputs(pool)
    prior = read_json(OUTPUT / f"{pool}_upper_ablation.json")
    rows = []
    for index in TEST_WINDOWS:
        fixed = FixedPool(config["tasks"][index], config, grammar)
        old = prior["fixed_pools"][str(index)]
        if (old["pool_id"] != fixed.observation.pool_id
                or old["members"] != [c.tree.id for c in fixed.candidates]):
            raise ValueError(f"held-out candidate pool changed for window {index}")
        if not fixed.observation.fixed_count:
            raise ValueError("the uniform and ranked comparisons require the same fixed member count")
        with torch.no_grad():
            initial = []
            for seed in MODEL_SEEDS:
                seed_all(seed)
                selector = create_selector("upper_ppo", grammar, config)
                initial.append(check_policy(selector, fixed, seed_number(seed, index, "test")))
            ranked = fixed.sample(None, 0, method="quality")[2]
            draws = [fixed.sample(None, seed_number(index, "uniform_test", j), method="random")[2]
                     for j in range(RANDOM_DRAWS)]
        rows.append(dict(window=fixed.task["name"], pool_id=fixed.observation.pool_id,
                         member_count=fixed.observation.maximum, random_draws=RANDOM_DRAWS, initial=initial,
                         ranked_net_excess=ranked["portfolio_net_return"] - ranked["portfolio_benchmark_return"],
                         random_net_excess=float(np.mean([row["portfolio_net_return"] - row["portfolio_benchmark_return"]
                                                          for row in draws]))))
        print(pool, "baseline window", index, "finished", flush=True)
    return dict(test_indices=TEST_WINDOWS, baselines=rows)


def check_upper(pool):
    _, _, config, grammar = inputs(pool)
    tasks = config["tasks"]
    dates = np.load(Path(tasks[0]["fit"]["cache"]) / "dates.npy")
    last_label = np.searchsorted(dates, np.datetime64(tasks[TRAIN_WINDOWS[-1]]["feedback"]["end"])) + config["target_horizon"]
    if dates[last_label] >= np.datetime64(tasks[TEST_WINDOWS[0]]["fit"]["start"]):
        raise ValueError("optimizer labels overlap the out-of-training windows")
    fixtures = {}
    for index in (*TRAIN_WINDOWS, *TEST_WINDOWS):
        fixtures[index] = FixedPool(tasks[index], config, grammar)
        print(pool, "frozen window", index, len(fixtures[index].candidates), flush=True)
    results = {}
    for name, settings in ARMS.items():
        arms = []
        for seed in MODEL_SEEDS:
            seed_all(seed)
            upper = {**config["upper"], "ppo": {**config["upper"]["ppo"], "target_kl": .02}}
            selector = create_selector("upper_ppo", grammar, {**config, "upper": upper})
            training = [update_window(selector, fixtures[index], settings, seed) for index in TRAIN_WINDOWS]
            with torch.no_grad():
                testing = [check_policy(selector, fixtures[index], seed_number(seed, index, "test")) for index in TEST_WINDOWS]
            arms.append(dict(seed=seed, train=training, test=testing))
        results[name] = arms
        print(pool, name, "finished", flush=True)
    pairs = {}
    for name, arms in results.items():
        pairs[name] = {key: [float(np.mean([arm["test"][i][key] for arm in arms])) for i in range(len(TEST_WINDOWS))]
                       for key in ("greedy_net_excess", "mean_sampled_net_excess", "mean_sampled_stress_excess", "mean_sampled_ic")}
    return dict(training_indices=TRAIN_WINDOWS, test_indices=TEST_WINDOWS, training_last_label=str(dates[last_label]),
                fixed_pools={index: dict(pool_id=fixture.observation.pool_id, members=[c.tree.id for c in fixture.candidates],
                                        feedback=fixture.task["feedback"]) for index, fixture in fixtures.items()},
                arms=results, seed_averaged_by_test_window=pairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    parser.add_argument("--baselines", action="store_true", help="evaluate reference selectors on existing held-out pools")
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = check_baselines(args.pool) if args.baselines else check_upper(args.pool)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = "baselines" if args.baselines else "ablation"
    save_json(OUTPUT / f"{args.pool}_upper_{report}.json", result)
    print(args.pool, "upper", report, "complete", flush=True)
