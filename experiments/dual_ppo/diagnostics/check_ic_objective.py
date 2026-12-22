"""Test direct RankIC rewards and a first edit that cannot be an explicit hold."""
from __future__ import annotations

import argparse
from random import Random

import numpy as np
import torch
from torch.distributions import Categorical

from experiments.dual_ppo.diagnostics.audit_ic_only_learning import draw
from experiments.dual_ppo.diagnostics.check_factor_search import REWARD_TRAIN, check_marks
from experiments.dual_ppo.diagnostics.check_ppo_design import inputs
from experiments.dual_ppo.diagnostics.check_upper_ppo_design import FixedPool, Settings, update_window
from experiments.dual_ppo.lower.factor_search_policy import draw_members
from experiments.dual_ppo.joint.ic_only_per_pool_study import OUTPUT, TrainingEditor, outcome, summarize_draws
from experiments.dual_ppo.common import POOLS, read_json
from single_factor.hierarchical.evaluation.metrics import prediction_for, prediction_rank_ic
from single_factor.hierarchical.comparison.selectors import create_selector
from single_factor.hierarchical.comparison.training import seed_all, seed_number
from single_factor.hierarchical.runtime.io import save_json
from single_factor.hierarchical.selection.search import proposal_rng


class RealFirstEdit(TrainingEditor):
    """Remove the explicit root hold from both initial sampling and probability replay."""

    def _sampling_distributions(self, tree, step, query, legal_actions=None, *, allow_stop=True):
        paths, locations, replacements, ordered = super()._sampling_distributions(
            tree, step, query, legal_actions, allow_stop=allow_stop)
        if step != 0 or () not in paths:
            return paths, locations, replacements, ordered
        root = paths.index(())
        actions = self.edit_kernel.edits_at(tree, ())
        allowed = [i for i, action in enumerate(actions) if action.replacement != tree]
        if allowed:
            def filtered(position):
                choices, distribution = replacements(position)
                if position == root:
                    if tuple(choices) != tuple(actions):
                        raise ValueError("Root action ordering changed")
                    return [choices[i] for i in allowed], Categorical(logits=distribution.logits[allowed])
                return choices, distribution
            return paths, locations, filtered, ordered
        keep = [i for i in range(len(paths)) if i != root]
        if not keep:
            raise ValueError("No formula-changing first edit is legal")
        return tuple(paths[i] for i in keep), Categorical(logits=locations.logits[keep]), lambda i: replacements(keep[i]), ordered


class RankRewardPool:
    def __init__(self, fixed, diversify):
        self.fixed = fixed
        self.task = fixed.task
        self.diversify = diversify
        self.cache = {}

    def sample(self, selector, seed):
        rows, selected, score, credit = self.fixed.sample(selector, seed)
        key = tuple(sorted(selected))
        if key not in self.cache:
            evaluator = self.fixed.evaluator
            prediction = prediction_for(evaluator, self.fixed.candidates, key, "feedback")
            rank_ic = prediction_rank_ic(prediction, evaluator.panels["feedback"].target)
            if self.diversify and len(key) > 1:
                matrix = np.asarray(self.fixed.observation.correlations)[np.ix_(key, key)]
                redundancy = float(np.maximum(0., matrix[np.triu_indices(len(key), k=1)]).mean())
            else:
                redundancy = 0.
            reward = evaluator.config["reward"]
            self.cache[key] = (reward["alpha"] * .5 * (score["ic"] + rank_ic) - score["stability_penalty"]
                               - score["quality_penalty"] - .5 * redundancy)
        return rows, selected, {**score, "utility": self.cache[key]}, credit


def check_window(pool, models):
    observation = pool.observation
    checked = [check_marks(pool.evaluator, candidate)[0] for candidate in pool.candidates]
    cache = {}

    def score(members):
        if members not in cache:
            cache[members] = outcome(pool, members, checked)
        return cache[members]

    seed = seed_number(pool.task["name"], "objective_comparison")
    rng = Random(seed)
    uniform = [score(tuple(sorted(rng.sample(range(len(pool.candidates)), observation.maximum)))) for _ in range(64)]
    result = dict(uniform=summarize_draws(uniform))
    with torch.inference_mode():
        for name, selector in models.items():
            policy = selector.policy
            actor = policy.actor.encoder.encode([], roots=observation.trees)
            critic = policy.critic.encoder.encode([], roots=observation.trees)
            with proposal_rng(torch.device("cpu"), seed):
                scores = [score(draw(policy, observation, actor, critic)) for _ in range(64)]
            result[name] = dict(sampled=summarize_draws(scores), greedy=score(draw_members(selector, observation, greedy=True)))
    return result


def run(pool):
    _, _, config, grammar = inputs(pool)
    home = OUTPUT / pool / "rounds_20"
    protocol = read_json(home / "protocol/protocol.json")
    config["reward"]["portfolio_weight"] = 0.
    training_tasks = [FixedPool(config["tasks"][index], config, grammar) for index in REWARD_TRAIN]
    cutoff = training_tasks[-1].evaluator.panels["feedback"].ends.max()
    settings = Settings(16, production_minibatches=True)
    models, logs = {}, {}
    for name in ("ic_only", "ic_rank", "ic_rank_diversified"):
        seed_all(17)
        model = create_selector("upper_ppo", grammar, {**config, "upper": {**config["upper"], "ppo": {**config["upper"]["ppo"], "target_kl": .02}}})
        fixtures = training_tasks if name == "ic_only" else [RankRewardPool(fixed, name == "ic_rank_diversified") for fixed in training_tasks]
        logs[name] = [update_window(model, fixture, settings, 17) for fixture in fixtures]
        models[name] = model
        print(pool, name, "objective comparison trained", flush=True)
    windows = {}
    for task in protocol["heldout_tasks"]:
        if str(cutoff) >= task["fit"]["start"]:
            raise ValueError("Training labels overlap the held-out data")
        fixture = FixedPool(task, config, grammar)
        windows[task["name"]] = check_window(fixture, models)
        print(pool, task["name"], "objective comparison checked", flush=True)
    save_json(home / "results/objective_check.json", dict(training_windows=REWARD_TRAIN, draws=64, training=logs, windows=windows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    torch.set_num_threads(2)
    run(parser.parse_args().pool)
