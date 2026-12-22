"""Train and verify bounded lower PPO and normalized upper PPO for each CSI pool."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from random import Random
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from experiments.dual_ppo.history_run import DeadlineRunner, NODE, ROOT, compact_task
from experiments.dual_ppo.joint.per_pool_research_study import OUTPUT as BASE, configure_cuda_memory
from experiments.dual_ppo.common import POOLS, read_json
from single_factor.hierarchical.comparison import training as comparison_training
from single_factor.hierarchical.comparison_cli import run_study
from single_factor.hierarchical.comparison.generators import DiffusionBackend
from single_factor.hierarchical.comparison.selectors import create_selector
from single_factor.hierarchical.runtime.io import check_budget, digest, run_lock, save_json, save_torch
from single_factor.hierarchical.generation.models import LowerPolicy
from single_factor.hierarchical.learning.ppo import complete_returns, gae_targets, update
from single_factor.hierarchical.selection.config import file_hash, load_selection_config
from single_factor.hierarchical.selection.evaluation import ContinuationQuality
from single_factor.hierarchical.selection.search import CandidatePool, quality_change_rewards, select_members


OUTPUT = ROOT / "var/experiments/market_dual_csi_stabilized_50_20261216"
EDIT_BUDGET = 50
EDIT_COST = .002
UPPER_EPISODES = 16
UPPER_REWARDS = ("terminal", "incremental")
MIN_REWARD_SCALE = .1
seed_all = comparison_training.seed_all
seed_number = comparison_training.seed_number


@contextmanager
def measure_gradients():
    """Collect the norm returned by the same clip operation the optimizer uses."""
    norms = []
    clip = torch.nn.utils.clip_grad_norm_

    def record(parameters, max_norm, *args, **kwargs):
        norm = clip(parameters, max_norm, *args, **kwargs)
        norms.append((float(norm), max_norm))
        return norm

    with patch.object(torch.nn.utils, "clip_grad_norm_", record):
        yield norms


def gradient_metrics(norms):
    values = [value for value, _ in norms]
    return dict(gradient_norm_median=float(np.median(values)) if values else None,
                gradient_norm_max=max(values) if values else None,
                gradient_clipped_steps=sum(value > limit for value, limit in norms),
                gradient_measured_steps=len(norms))


class BoundedEditor(LowerPolicy):
    def __init__(self, *args, edit_budget=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.edit_budget = self.noise_steps if edit_budget is None else edit_budget
        if type(self.edit_budget) is not int or self.edit_budget < 1:
            raise ValueError("edit budget must be a positive integer")

    @torch.no_grad()
    def sample(self, tree, remaining=None, record=True, task=None, *, time_edits=False,
               allow_stop=True, pack_actions=False):
        """Sample genuine edits or STOP until the budget is exhausted."""
        if not allow_stop:
            return super().sample(tree, remaining, record, task, time_edits=time_edits,
                                  allow_stop=False, pack_actions=pack_actions)
        steps = self.edit_budget if remaining is None else remaining
        if not 0 <= steps <= self.edit_budget:
            raise ValueError("invalid remaining edit budget")
        tree = self.edit_kernel.from_node(tree)
        self.edit_kernel.validate(tree)
        query = self.task_embedding(task, self.actor_encoder, self.actor_task)
        bias = self.task_embedding(task, self.critic_encoder, self.critic_task) if record else None
        rows = []
        for edits_left in range(steps, 0, -1):
            check_budget()
            # Encode relative time remaining with the existing embedding table.
            step = 1 + (edits_left - 1) * self.noise_steps // self.edit_budget
            legal = self.edit_kernel.edits(tree) if record else None
            paths, locations, replacements_at, ordered = self._sampling_distributions(tree, step, query, legal)
            position = int(locations.sample())
            action, logp = None, locations.logits[position]
            if position < len(paths):
                choices, edits = replacements_at(position)
                index = int(edits.sample())
                action, logp = choices[index], logp + edits.logits[index]
            after = self.edit_kernel.apply(tree, action) if action is not None else tree
            if record:
                row = dict(tree=tree, step=step, edits_left=edits_left, action=action, after=after, task=task,
                           logp=float(logp), value=float(self._sampling_value(tree, step, bias)))
                if pack_actions:
                    row["packed_legal_actions"] = self.edit_kernel.pack_edits(ordered)
                else:
                    row["legal_actions"] = ordered
                if time_edits:
                    row["edit_completed_at"] = perf_counter()
                if action is not None:
                    row["token_edit"] = dict(start=action.start, stop=action.stop,
                                             replacement_tokens=action.replacement.tokens)
                rows.append(row)
            tree = after
            if action is None:
                break
        return self.edit_kernel.to_node(tree), rows


def bounded_targets(editor, proposals, measure_quality, contributions, eta, edit_cost, gae_lambda):
    rows, feedback = [], []
    for proposal in proposals:
        trajectory = proposal["rows"]
        quality_change_rewards(proposal, editor, measure_quality, cost_rate=0.)
        edits = [row for row in trajectory[1:] if row["action"] is not None]
        for row in edits:
            row["reward"] -= edit_cost
        contribution = contributions.get(proposal["proposal_id"], {}).get("value", 0.)
        trajectory[-1]["reward"] += eta * contribution
        total = complete_returns(trajectory)
        gae_targets(trajectory, gae_lambda)
        rows.extend(trajectory)
        formula_ids = ([editor.as_node(edits[0]["tree"]).id, *(editor.as_node(row["after"]).id for row in edits)]
                       if edits else [])
        feedback.append(dict(proposal_id=proposal["proposal_id"], base_reward=proposal["base_reward"],
                             contribution=contribution, reward=total, edit_steps=len(edits),
                             budget_exhausted=len(edits) == editor.edit_budget,
                             distinct_formulas=len(set(formula_ids)), revisits=len(formula_ids) - len(set(formula_ids)),
                             immediate_reversals=sum(first == third for first, third in zip(formula_ids, formula_ids[2:])),
                             changed_formula=bool(formula_ids and formula_ids[0] != formula_ids[-1])))
    return rows, feedback


class BoundedDiffusion(DiffusionBackend):
    def __init__(self, grammar, config):
        super().__init__(grammar, config)
        previous = self.policy.editor
        self.policy.editor = BoundedEditor(grammar, config["width"], config["corpus"]["noise_steps"],
            use_task=True, representation="rpn", edit_backend="rpn", learned_stop=True,
            market_width=config["market_width"], edit_budget=config["lower"]["edit_budget"]).to(self.device)
        self.policy.editor.load_state_dict(previous.state_dict())
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config["lower"]["learning_rate"])
        self.syntax_optimizer = torch.optim.Adam(self.policy.editor.parameters(), lr=config["pretrain"]["learning_rate"])

    def learn(self, proposals, rng, contributions=None, *, evaluator=None, reference_seconds=None):
        config = self.config
        quality = ContinuationQuality(evaluator.grammar,
            {name: evaluator.panels[name] for name in ("fit", "search")}, evaluator.config)

        @lru_cache(maxsize=512)
        def measure(tree):
            return quality.quality(tree), 0.

        eta = config["reward"]["eta"] if contributions is not None else 0.
        rows, feedback = bounded_targets(self.policy.editor, proposals, measure, contributions or {}, eta,
                                         config["lower"]["edit_cost"], config["lower"]["gae_lambda"])
        with measure_gradients() as norms:
            metrics = update(self.policy, self.optimizer, rows, rng=rng, **config["lower"]["ppo"])
        total_edits = sum(item["edit_steps"] for item in feedback)
        return {**metrics, **gradient_metrics(norms), "feedback": feedback, "update_type": "ppo",
                "eta_effective": eta, "edit_budget": self.policy.editor.edit_budget,
                "max_edit_steps": max(item["edit_steps"] for item in feedback),
                "edit_budget_hits": sum(item["budget_exhausted"] for item in feedback),
                "edit_revisit_rate": sum(item["revisits"] for item in feedback) / max(total_edits, 1),
                "edit_immediate_reversals": sum(item["immediate_reversals"] for item in feedback),
                "changed_formula_paths": sum(item["changed_formula"] for item in feedback),
                "edit_continuations": {"states": total_edits,
                                       "policy_states": 0, "evaluator_calls": quality.calls}}


def normalize_rewards(rollouts, prefix_utilities, trace_lambda):
    """Assign each selection its change in utility on a shared within-window scale."""
    finals = [values[-1] for values in prefix_utilities]
    center = float(np.mean(finals))
    scale = max(float(np.std(finals)), MIN_REWARD_SCALE)
    for rows, utilities in zip(rollouts, prefix_utilities, strict=True):
        previous = 0.
        for row, utility in zip(rows, utilities, strict=True):
            value = (utility - center) / scale
            row["reward"] = value - previous
            previous = value
        complete_returns(rows)
        gae_targets(rows, trace_lambda)
    return center, scale


class StabilizedRunner(DeadlineRunner):
    def upper_step(self, task, tag):
        frozen = self.pools.get(task["name"])
        if frozen is None or frozen["generator_version"] != self.state["generator_version"]:
            self.freeze_pool(task, f"frozen_{tag}_{task['name']}")
            frozen = self.pools[task["name"]]
        evaluator = self.evaluator(task)
        candidates = frozen["candidates"]
        settings = self.config["upper"]
        incremental = settings["reward_style"] == "incremental"
        rollouts, scores, prefix_utilities, combinations = [], [], [], set()

        @lru_cache(maxsize=256)
        def utility(indices):
            return evaluator.utility(candidates, indices, "feedback")["utility"]

        for episode in range(settings["episodes_per_batch"]):
            seed_all(seed_number(self.seed, tag, episode))
            rows, selected, score, _ = select_members(self.selector, frozen["observation"], evaluator,
                candidates, method=self.method, trace_lambda=settings["gae_lambda"], contribution_ids=())
            rollouts.append(rows)
            scores.append(score)
            combinations.add(tuple(sorted(selected)))
            # The final score is taken from the actual sampled trajectory, including STOP.
            if incremental:
                prefix_utilities.append([utility(tuple(sorted(selected[:end]))) for end in range(1, len(rows))]
                                        + [score["utility"]])
        if incremental:
            center, scale = normalize_rewards(rollouts, prefix_utilities, settings["gae_lambda"])
        else:
            center = float(np.mean([score["utility"] for score in scores]))
            scale = 1.
        with measure_gradients() as norms:
            metrics = self.selector.learn(rollouts, Random(seed_number(self.seed, tag, "update")))
        portfolio = [score for score in scores if "portfolio_reward" in score]
        self.state["selector_version"] += 1
        self.state["history"].append(dict(stage="upper", tag=tag, task=task["name"],
            pool_id=frozen["observation"].pool_id, generator_version=frozen["generator_version"],
            candidate_count=len(candidates), market_fixed_count=frozen["observation"].maximum,
            mean_return=center, reward_style=settings["reward_style"], reward_scale=scale,
            training_return_std=float(np.std([x[0]["return"] for x in rollouts])),
            episodes=len(rollouts), unique_combinations=len(combinations),
            mean_ic=float(np.mean([score["ic"] for score in scores])),
            mean_members=float(np.mean([len(score["members"]) for score in scores])),
            **{field: float(np.mean([score[field] for score in portfolio])) for field in (
                "portfolio_reward", "portfolio_net_return", "portfolio_stress_return", "portfolio_signal_rebalances") if portfolio},
            **metrics, **gradient_metrics(norms)))
        if self.config["record_rollouts"] and self.state["selector_version"] % self.study.profile.get("rollout_every", 10) == 0:
            save_torch(self.root / "rollouts" / f"{tag}.pt", {"rows": rollouts, "task": task["name"], "metrics": metrics})


def prepare(pool, mode, output, device, upper_reward="terminal"):
    directory = output / "protocol"
    path = directory / "protocol.json"
    source_sha = file_hash(Path(__file__))
    if path.is_file():
        frozen = read_json(path)
        if (frozen["coverage"]["stabilized_source_sha256"] != source_sha
                or frozen["config"]["device"] != device
                or frozen["config"]["upper"]["reward_style"] != upper_reward):
            raise ValueError("this output belongs to a different code revision or device")
        return path
    source = BASE / pool / "train_trade_protocol"
    config = read_json(source / "config.json")
    protocol = read_json(source / "protocol.json")
    all_tasks = config["tasks"]
    fixed = all_tasks[-1]
    dates = np.load(Path(fixed["fit"]["cache"]) / "dates.npy")
    first_fixed = np.searchsorted(dates, np.datetime64(fixed["fit"]["start"]))
    horizon = config["target_horizon"]
    training = [task for task in all_tasks
                if np.searchsorted(dates, np.datetime64(task["feedback"]["end"])) + horizon < first_fixed]
    if mode == "smoke":
        training = [training[0]]
    config.update(tasks=training, device=device)
    config["lower"].update(edit_budget=EDIT_BUDGET, edit_cost=EDIT_COST, continuation_samples=0)
    config["upper"].update(episodes_per_batch=UPPER_EPISODES, reward_style=upper_reward)
    if upper_reward == "incremental":
        config["reward"].update(alpha=15., beta=7.5, gamma=.15, portfolio_weight=2.)
    if mode == "smoke":
        config["lower"]["batch_formulas"] = 2
        config["upper"]["pool_attempts"] = 8
    for layer in ("lower", "upper"):
        config[layer]["ppo"]["target_kl"] = .02
    for phase in ("lower", "upper", "continuation"):
        protocol["settings"][f"{phase}_iterations"] = len(training)
    protocol["settings"].update(edit_budget=EDIT_BUDGET, episodes_per_batch=UPPER_EPISODES)
    protocol["profile"] = f"stabilized_{mode}"
    protocol["dates"].update(training_tasks=len(training), training_label_cutoff=str(
        dates[np.searchsorted(dates, np.datetime64(training[-1]["feedback"]["end"])) + horizon]),
        independent_test_available=False)
    protocol["coverage"]["stabilized_source_sha256"] = source_sha
    protocol["fixed_pool_observation_task"] = fixed
    directory.mkdir(parents=True, exist_ok=True)
    save_json(directory / "config.json", config)
    protocol["config"] = load_selection_config(directory / "config.json")
    protocol.pop("fingerprint", None)
    protocol["fingerprint"] = digest(protocol)
    save_json(path, protocol)
    return path


def check_fixed_pool(protocol, output):
    study = comparison_training.Study(protocol, output)
    task = study.protocol["fixed_pool_observation_task"]
    evaluator = study.evaluator(task)
    bank = CandidatePool(study.config["search"]["candidate_capacity"])
    candidates = Random(seed_number(0, task["name"], "fixed_check")).sample(study.initial, len(study.initial))
    for index, tree in enumerate(candidates):
        candidate, eligible = evaluator.assess(tree, f"fixed_{index}")
        bank.add({"candidate": candidate, "eligible": eligible})
        if len(bank.candidates) >= max(12, study.config["upper"]["seed_target"]):
            break
    if len(bank.candidates) < 2:
        raise ValueError("fixed evaluation window has fewer than two eligible factors")
    observation = evaluator.observation(bank.candidates, study.config["upper"]["max_members"])
    seed_all(seed_number(0, "selector_initial"))
    selector = create_selector("upper_ppo", study.grammar, study.config)
    results = {}
    for label in ("initial", "trained"):
        if label == "trained":
            selector.restore(study.saved_node(NODE, 0)["selector"])
        with torch.no_grad():
            _, selected, score, _ = select_members(selector, observation, evaluator, bank.candidates,
                                                   deterministic=True, contribution_ids=())
        results[label] = dict(selected=[bank.candidates[i].tree.id for i in selected],
                              **{key: score[key] for key in ("ic", "portfolio_net_return", "portfolio_stress_return", "utility")})
    report = dict(task=task, candidate_ids=[item.tree.id for item in bank.candidates], pool_id=observation.pool_id,
                  candidates=len(bank.candidates), seed_library_label_cutoff=read_json(
                    Path(study.config["initial_library"]).with_name("library_manifest.json"))["latest_screening_label"],
                  results=results)
    save_json(output / "fixed_pool_comparison.json", report)
    return report


def run(pool, mode, device, upper_reward="terminal"):
    home = OUTPUT / pool / upper_reward / mode
    results = home / "results"

    def create(method, grammar, config):
        if method != "diffusion_ppo":
            raise ValueError("the bounded experiment requires diffusion PPO")
        return BoundedDiffusion(grammar, config)

    with (run_lock(home / "study_lock"),
          patch.object(comparison_training, "NodeRunner", StabilizedRunner),
          patch.object(comparison_training, "create_generator", create),
          patch.object(comparison_training, "load_selection_task", compact_task)):
        protocol = prepare(pool, mode, home, device, upper_reward)
        if device == "cuda":
            configure_cuda_memory(.15)
        run_study(protocol, results, [0], [NODE], train_only=True)
        report = check_fixed_pool(protocol, results)
    comparison_training.event("stabilized_per_pool_complete", pool=pool, mode=mode,
                              candidates=report["candidates"], report=results / "fixed_pool_comparison.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    parser.add_argument("--mode", choices=("smoke", "train"), default="smoke")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--upper-reward", choices=UPPER_REWARDS, default="terminal")
    args = parser.parse_args()
    run(args.pool, args.mode, args.device or ("cpu" if args.mode == "smoke" else "cuda"), args.upper_reward)
