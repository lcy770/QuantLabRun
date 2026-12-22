"""Train member selection across the measured factor-count range."""
from __future__ import annotations

import argparse
from dataclasses import replace
from random import Random
from time import perf_counter

import numpy as np
import torch
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint
from torch import nn

from experiments.dual_ppo.joint.calibrated_dual_per_pool_study import OUTPUT as CALIBRATED
from experiments.dual_ppo.diagnostics.check_ppo_design import evaluator_for
from experiments.dual_ppo.history_run import ROOT, CHECKPOINT, keep_computer_awake
from experiments.dual_ppo.common import POOLS, read_json
from experiments.dual_ppo.joint.train_continuation_budget_trial import study_inputs
from experiments.dual_ppo.upper.count.upper_scale_study import COUNTS, OUTPUT as SCALE, measure
from single_factor.hierarchical.comparison.selectors import PPOSelector
from single_factor.hierarchical.comparison.training import seed_all, seed_number
from single_factor.hierarchical.runtime.io import run_lock, save_json, save_torch
from single_factor.hierarchical.learning.ppo import complete_returns, gae_targets
from single_factor.hierarchical.selection.models import SelectionTower
from single_factor.hierarchical.selection.search import proposal_rng


OUTPUT = ROOT / "var/experiments/market_dual_csi_count_aware_20261218"
EPISODES = 2
TEST_DRAWS = 8


class CountAwareTower(SelectionTower):
    """Expose the intended count at every selection step, keeping old tensors compatible."""
    def __init__(self, grammar, width, market_width):
        super().__init__(grammar, width, market_width)
        if not market_width:
            raise ValueError("Count-aware selection requires market context")
        self.count_context = nn.Linear(2, width, bias=False)
        nn.init.zeros_(self.count_context.weight)

    def forward(self, observation, encoded=None):
        values, context, relations = super().forward(observation, encoded)
        frac = observation.maximum / max(1, len(observation.trees))
        relative = np.log1p(observation.maximum) / np.log1p(64.)
        shift = self.count_context(context.new_tensor([frac, relative]))
        context = torch.cat((context[:-self.width], context[-self.width:] + shift))
        return values, context, relations


class CountAwareSelector(PPOSelector):
    def __init__(self, grammar, config):
        super().__init__(grammar, config["width"], config["upper"], config["device"], config["market_width"])
        for branch in ("actor", "critic"):
            setattr(self.policy, branch, CountAwareTower(grammar, config["width"], config["market_width"]).to(config["device"]))
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config["upper"]["learning_rate"])

    def warm_start(self, weights):
        missing, extra = self.policy.load_state_dict(weights, strict=False)
        if set(missing) != {"actor.count_context.weight", "critic.count_context.weight"} or extra:
            raise ValueError("The upper checkpoint is incompatible with count-context initialization")


def roster(evaluator, bank, record):
    candidates = []
    for i, identity in enumerate(record["candidate_ids"]):
        candidate, passed = evaluator.assess(bank[identity], str(i))
        if not passed:
            raise AssertionError("A frozen roster member no longer satisfies its original gate")
        candidates.append(candidate)
    return tuple(candidates)


@torch.no_grad()
def draw(policy, observation, count, encodings, device, seed, record=False):
    current = replace(observation, maximum=count, fixed_count=True, independent_stop=False)
    selected, trace = (), []
    with proposal_rng(device, seed):
        for _ in range(count):
            state = replace(current, selected=selected)
            distribution, value = policy.distribution(state, *encodings)
            index = int(distribution.sample())
            if index in selected or index >= len(observation.trees):
                raise AssertionError("The selector violated its fixed-count mask")
            if record:
                trace.append(dict(observation=state, index=index, logp=float(distribution.logits[index]),
                                  value=float(value), reward=0.))
            selected = (*selected, index)
    return tuple(sorted(selected)), trace


def encode(policy, observation):
    with torch.no_grad():
        return (policy.actor.encoder.encode([], roots=observation.trees),
                policy.critic.encoder.encode([], roots=observation.trees))


def train_window(selector, evaluator, candidates, task):
    observation = evaluator.observation(candidates, 1)
    counts = [k for k in COUNTS if k <= len(candidates)]
    encodings = encode(selector.policy, observation)
    device = next(selector.policy.parameters()).device
    rollouts, rewards = [], {}
    for count in counts:
        values = []
        for i in range(EPISODES):
            group, trace = draw(selector.policy, observation, count, encodings, device,
                                seed_number("count_aware_train", task, count, i), record=True)
            value = evaluator.utility(candidates, group, "feedback")["utility"]
            trace[-1]["reward"] = value
            complete_returns(trace)
            gae_targets(trace, 1.)
            values.append(value)
            rollouts.append(trace)
        rewards[str(count)] = float(np.mean(values))
    return dict(episodes=len(rollouts), reward_by_count=rewards,
                **selector.learn(rollouts, Random(seed_number(task, "count_aware_update"))))


def evaluate(selector, evaluator, candidates, task):
    observation = evaluator.observation(candidates, 1)
    encodings = encode(selector.policy, observation)
    device = next(selector.policy.parameters()).device
    rng = Random(seed_number("count_aware_random", task))
    orders = [rng.sample(range(len(candidates)), len(candidates)) for _ in range(TEST_DRAWS)]
    output = {}
    for count in COUNTS:
        if count > len(candidates):
            continue
        sampled, random = [], []
        for i, order in enumerate(orders):
            group, _ = draw(selector.policy, observation, count, encodings, device,
                            seed_number("count_aware_eval", task, count, i))
            sampled.append(measure(evaluator, candidates, group))
            random.append(measure(evaluator, candidates, tuple(sorted(order[:count]))))
        output[str(count)] = {mode: {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
                              for mode, rows in (("ppo", sampled), ("random", random))}
    return output


def fit_rule(rows):
    common = [k for k in COUNTS if all(str(k) in row["results"] for row in rows)]
    if not common:
        raise ValueError("No common count for the market rule")
    global_score = {k: float(np.mean([row["results"][str(k)]["ppo"]["utility"] for row in rows])) for k in common}
    global_count = max(common, key=lambda k: (global_score[k], -k))
    regime_counts = []
    for state in range(3):
        relevant = [row for row in rows if row["regime"] == state]
        if not relevant:
            regime_counts.append(global_count)
            continue
        # Shrink regime means towards all training windows because each regime has few observations.
        local = {k: (sum(row["results"][str(k)]["ppo"]["utility"] for row in relevant) + 2.*global_score[k]) /
                 (len(relevant)+2.) for k in common}
        regime_counts.append(max(common, key=lambda k: (local[k], -k)))
    return dict(global_count=global_count, regime_counts=regime_counts, global_scores=global_score)


def run(pool, device):
    keep_computer_awake()
    seed_all(93)
    torch.set_num_threads(2)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.20)
    config, grammar, _, bank, later, _, _ = study_inputs(pool)
    config = {**config, "device": device, "signal_cache_size": 192}
    by_id = {tree.id:tree for tree in bank}
    tasks = {task["name"]:task for task in [*config["tasks"], *later]}
    scale = read_json(SCALE / pool / "comparison.json")
    root = OUTPUT / pool
    path = root / "comparison.json"
    with run_lock(root):
        report = read_json(path) if path.exists() else dict(pool=pool, device=device, counts=COUNTS,
            training_episodes_per_count=EPISODES, evaluation_draws=TEST_DRAWS,
            training=[], calibration=[], holdout=[])
        if report["device"] != device:
            raise ValueError("The comparison must resume on its original device")
        selector = CountAwareSelector(grammar, config)
        weights_path = root / "selector.pt"
        if report["training"]:
            selector.restore(torch.load(weights_path, map_location=device, weights_only=True))
        else:
            initial = load_checkpoint(CALIBRATED / pool / "rounds_1_cuda" / "results" / CHECKPOINT,
                                 map_location="cpu")
            selector.warm_start(initial["selector"]["policy"])
        for record in scale["training"][len(report["training"]):]:
            task = tasks[record["task"]]
            evaluator = evaluator_for(task, config, grammar)
            candidates = roster(evaluator, by_id, record)
            started = perf_counter()
            metrics = train_window(selector, evaluator, candidates, task["name"])
            report["training"].append(dict(task=task["name"], seconds=perf_counter()-started, **metrics))
            save_torch(weights_path, selector.checkpoint())
            save_json(path, report)
            print(pool, "trained", task["name"], "seconds", round(report["training"][-1]["seconds"],1), flush=True)
        selector.policy.eval()
        for phase, original in (("calibration", scale["training"]), ("holdout", scale["holdout"])):
            if phase == "holdout":
                report["rule"] = fit_rule(report["calibration"])
                save_json(path, report)
            for record in original[len(report[phase]):]:
                task = tasks[record["task"]]
                evaluator = evaluator_for(task, config, grammar)
                candidates = roster(evaluator, by_id, record)
                started = perf_counter()
                results = evaluate(selector, evaluator, candidates, task["name"])
                report[phase].append(dict(task=task["name"], regime=record["regime"], old_count=record["old_count"],
                                          candidate_count=len(candidates), results=results,
                                          seconds=perf_counter()-started))
                save_json(path, report)
                print(pool, phase, task["name"], "seconds", round(report[phase][-1]["seconds"],1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    run(args.pool, args.device)
