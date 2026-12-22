"""Retrain both PPO layers with statistical rewards and audit frozen later windows."""
from __future__ import annotations

from experiments.dual_ppo.paths import experiment_source
import argparse
import json
from pathlib import Path
from random import Random
from unittest.mock import patch

import numpy as np
import torch

from experiments.dual_ppo.diagnostics.check_factor_search import CHECK_THRESHOLDS, check_marks
from experiments.dual_ppo.diagnostics.check_upper_ppo_design import FixedPool
from experiments.dual_ppo.lower.factor_search_policy import MAX_EDITS, SearchEditor, draw_members
from experiments.dual_ppo.history_run import CHECKPOINT, NODE, ROOT, compact_task, keep_computer_awake
from experiments.dual_ppo.joint.per_pool_research_study import OUTPUT as BASE
from experiments.dual_ppo.joint.stabilized_per_pool_study import StabilizedRunner, gradient_metrics, measure_gradients
from experiments.dual_ppo.common import POOLS, read_json
from single_factor.hierarchical.comparison import training
from single_factor.hierarchical.expressions.ast import Grammar
from single_factor.hierarchical.comparison_cli import run_study
from single_factor.hierarchical.comparison.generators import DiffusionBackend
from single_factor.hierarchical.evaluation.metrics import prediction_for, prediction_rank_ic
from single_factor.hierarchical.comparison.selectors import create_selector
from single_factor.hierarchical.runtime.io import digest, run_lock, save_json, save_torch
from single_factor.hierarchical.learning.ppo import complete_returns, gae_targets, update
from single_factor.hierarchical.selection.config import file_hash, load_selection_config
from single_factor.hierarchical.selection.evaluation import SelectionEvaluator
from single_factor.hierarchical.selection.search import StartBank, build_candidate_pool


OUTPUT = ROOT / "var/experiments/market_dual_csi_ic_only_20261217"
HOLDOUT = (61, 65, 69)
UPDATE_ROUNDS = 20
EVAL_ATTEMPTS = 32
EVAL_DRAWS = 16
SEED = 0


class TrainingEditor(SearchEditor):
    def sample(self, tree, remaining=None, record=True, task=None, *, time_edits=False,
               allow_stop=True, pack_actions=False):
        final, rows, _ = self.discover(tree, task.market, first_edit=True, record=record)
        return final, rows


class StatisticalGenerator(DiffusionBackend):
    def __init__(self, grammar, config):
        super().__init__(grammar, config)
        editor = TrainingEditor(grammar, config["width"], config["corpus"]["noise_steps"], use_task=True,
                                representation="rpn", edit_backend="rpn", learned_stop=True,
                                market_width=config["market_width"]).to(self.device)
        editor.load_state_dict(self.policy.editor.state_dict())
        self.policy.editor = editor
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config["lower"]["learning_rate"])
        self.syntax_optimizer = torch.optim.Adam(editor.parameters(), lr=config["pretrain"]["learning_rate"])

    def learn(self, proposals, rng, contributions=None, *, evaluator=None, reference_seconds=None):
        rows, feedback = [], []
        for proposal in proposals:
            trace = proposal["rows"]
            start = self.policy.editor.as_node(trace[1]["tree"])
            before = evaluator.assess(start, "before_edit")[0].quality
            candidate = proposal["candidate"]
            improvement = candidate.quality - before
            new = candidate.tree.id not in trace[0]["observation"].ids
            credit = (contributions or {}).get(proposal["proposal_id"], {}).get("value", 0.) if new else 0.
            edits = [row for row in trace[1:] if row["action"] is not None]
            for row in trace:
                row["reward"] = -.002 if row["kind"] == "edit" and row["action"] is not None else 0.
            trace[-1]["reward"] += (improvement if new else min(0., improvement)) + self.config["reward"]["eta"] * credit
            total = complete_returns(trace)
            gae_targets(trace, self.config["lower"]["gae_lambda"])
            rows.extend(trace)
            feedback.append(dict(proposal_id=proposal["proposal_id"], edits=len(edits), changed=candidate.tree.id != start.id,
                                 novel=new, quality_improvement=improvement, reward=total, contribution=credit))
        with measure_gradients() as norms:
            result = update(self.policy, self.optimizer, rows, rng=rng, **self.config["lower"]["ppo"])
        return dict(**result, **gradient_metrics(norms), feedback=feedback, edit_budget=MAX_EDITS,
                    max_edit_steps=max(row["edits"] for row in feedback),
                    changed_formulas=sum(row["changed"] for row in feedback),
                    mean_quality_improvement=float(np.mean([row["quality_improvement"] for row in feedback])))


class MonitoredRunner(StabilizedRunner):
    def commit(self):
        super().commit()
        lower, upper, joint = (self.state[key] for key in ("lower_iteration", "upper_iteration", "continuation_iteration"))
        rounds = self.study.profile["continuation_iterations"]
        marks = {0, rounds // 4, rounds // 2, rounds * 3 // 4, rounds}
        if (lower == upper == joint == 0 or (lower == upper == rounds and joint in marks)):
            path = self.study.output / "snapshots" / f"{lower:03d}_{upper:03d}_{joint:03d}.pt"
            if not path.is_file():
                save_torch(path, dict(generator=self.generator.policy.state_dict(), selector=self.selector.policy.state_dict(),
                                      lower=lower, upper=upper, joint=joint))


def syntax_bank(home, config):
    grammar = Grammar(**config["grammar"])
    rng = Random(603)
    items = {}
    while len(items) < 3000:
        formula = grammar.sample(rng, exclude=items)
        items[formula.id] = dict(ast=formula.to_dict(), validated=True)
    path = home / "library" / "formulas.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(item) + "\n" for item in items.values()), encoding="utf-8")
    save_json(path.with_name("library_manifest.json"), dict(complete=True, grammar=config["grammar"],
              latest_screening_label="NaT", screened_with_returns=False, count=len(items)))
    return path


def prepare(pool, home, rounds, device):
    path = home / "protocol" / "protocol.json"
    code = {str(item.name): file_hash(item) for item in (Path(__file__), experiment_source("factor_search_policy.py"),
                                                         experiment_source("stabilized_per_pool_study.py"))}
    if path.is_file():
        frozen = read_json(path)
        if frozen["coverage"]["runner_sha"] != code or frozen["config"]["device"] != device:
            raise ValueError("Saved training has different code or device")
        return path
    source = BASE / pool / "train_trade_protocol"
    protocol = read_json(source / "protocol.json")
    config = read_json(source / "config.json")
    tasks = config["tasks"]
    heldout = [tasks[i] for i in HOLDOUT]
    dates = np.load(Path(tasks[0]["fit"]["cache"]) / "dates.npy")
    horizon = config["target_horizon"]
    first_test = np.datetime64(heldout[0]["fit"]["start"])
    early = [(task, dates[dates.searchsorted(np.datetime64(task["feedback"]["end"])) + horizon]) for task in tasks]
    eligible = [(task, label) for task, label in early if label < first_test]
    selected = [eligible[i] for i in np.linspace(0, len(eligible) - 1, rounds, dtype=int)]
    if len({task["name"] for task, _ in selected}) != rounds:
        raise ValueError("Training round count exceeds distinct chronological tasks")
    config.update(tasks=[task for task, _ in selected], initial_library=str(syntax_bank(home, config)),
                  library_screening_mode="chronological", device=device, signal_cache_size=48)
    config["lower"].update(full_bank_size=3000, perturbation_steps=0, batch_formulas=6, continuation_samples=0)
    config["upper"].update(episodes_per_batch=16, pool_attempts=10, reward_style="terminal")
    config["reward"]["portfolio_weight"] = 0.
    for layer in ("lower", "upper"):
        config[layer]["ppo"]["target_kl"] = .02
    for phase in ("lower", "upper", "continuation"):
        protocol["settings"][f"{phase}_iterations"] = rounds
    protocol["settings"].update(batch_formulas=6, pool_attempts=10, episodes_per_batch=16, edit_budget=MAX_EDITS)
    protocol["profile"] = "ic_only_dual_ppo"
    protocol["dates"].update(mode="chronological_holdout", training_tasks=rounds, comparison_tasks=len(heldout),
                              training_label_cutoff=str(selected[-1][1]), comparison_uses_training_data=False,
                              independent_test_available=True, screening_labels_overlap=False)
    protocol["coverage"]["runner_sha"] = code
    protocol["heldout_tasks"] = heldout
    protocol["heldout_thresholds"] = CHECK_THRESHOLDS
    save_json(path.with_name("config.json"), config)
    protocol["config"] = load_selection_config(path.with_name("config.json"))
    protocol.pop("fingerprint", None)
    protocol["fingerprint"] = digest(protocol)
    save_json(path, protocol)
    return path


def verify_trade_unused(*args, **kwargs):
    raise AssertionError("An evaluation backtest was called during IC-only training")


def generator_for(method, grammar, config):
    if method != "diffusion_ppo":
        raise ValueError("Expected the diffusion PPO generator")
    return StatisticalGenerator(grammar, config)


def outcome(fixed, group, checked):
    metrics = fixed.utility(fixed.candidates, group)
    prediction = prediction_for(fixed.evaluator, fixed.candidates, group, "feedback")
    return dict(utility=metrics["utility"], ic=metrics["ic"],
                rank_ic=prediction_rank_ic(prediction, fixed.evaluator.panels["feedback"].target),
                checked=sum(checked[i] for i in group), selected=group)


@torch.inference_mode()
def evaluate(protocol, root):
    config = dict(protocol["config"], device="cpu")
    grammar = Grammar(**config["grammar"])
    torch.set_num_threads(2)
    library = [grammar.validate(grammar_tree(item)) for item in Path(config["initial_library"]).read_bytes().splitlines()]
    known = {tree.id for tree in library}
    generator = StatisticalGenerator(grammar, config)
    selector = create_selector("upper_ppo", grammar, config)
    snapshots = sorted((root / "snapshots").glob("*.pt"))
    report = dict(config=protocol["fingerprint"], attempts=EVAL_ATTEMPTS, draws=EVAL_DRAWS,
                  thresholds=CHECK_THRESHOLDS, windows={})
    for task in protocol["heldout_tasks"]:
        fixed = FixedPool(task, config, grammar)
        checked = [check_marks(fixed.evaluator, candidate)[0] for candidate in fixed.candidates]
        observation = fixed.observation
        count = observation.maximum
        rng = Random(training.seed_number(task["name"], "uniform"))
        cache = {}

        def measure(group):
            if group not in cache:
                cache[group] = outcome(fixed, group, checked)
            return cache[group]

        uniform = [measure(tuple(sorted(rng.sample(range(len(fixed.candidates)), count)))) for _ in range(EVAL_DRAWS)]
        rows = []
        for snapshot in snapshots:
            state = torch.load(snapshot, map_location="cpu", weights_only=True)
            generator.policy.load_state_dict(state["generator"])
            selector.policy.load_state_dict(state["selector"])
            distribution, _ = selector.policy.distribution(observation)
            greedy = measure(draw_members(selector, observation, greedy=True))
            sampled = []
            for draw in range(EVAL_DRAWS):
                training.seed_all(training.seed_number(task["name"], "frozen_draw", draw))
                sampled.append(measure(draw_members(selector, observation)))
            found, _, effort = build_candidate_pool(generator, fixed.evaluator, StartBank(library), config,
                Random(training.seed_number(task["name"], "common_discovery")), 1., task, EVAL_ATTEMPTS, "heldout", None)
            if effort["attempts"] != EVAL_ATTEMPTS:
                raise ValueError("Unequal held-out search attempts")
            discoveries = [candidate for candidate in found.discoveries if candidate.tree.id not in known]
            rows.append(dict(lower=state["lower"], upper=state["upper"], joint=state["joint"], greedy=greedy,
                             sampled=summarize_draws(sampled), first_distribution=distribution.probs.tolist(),
                             discovered=len(discoveries), lower_passed=sum(check_marks(fixed.evaluator, c)[0]
                                                                        for c in discoveries)))
        report["windows"][task["name"]] = dict(verification=task["feedback"],
             label_end=str(fixed.evaluator.panels["feedback"].ends.max()), candidate_ids=[c.tree.id for c in fixed.candidates],
             uniform=summarize_draws(uniform), checkpoints=rows)
        save_json(root / "convergence.json", report)
        print(task["name"], "frozen convergence evaluation complete", flush=True)


def summarize_draws(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in ("utility", "ic", "rank_ic", "checked")}


def grammar_tree(raw):
    from single_factor.hierarchical.expressions.ast import Node
    return Node.from_dict(json.loads(raw)["ast"])


def run(pool, device, rounds):
    keep_computer_awake()
    home = OUTPUT / pool / f"rounds_{rounds}"
    root = home / "results"
    with run_lock(home / "launch"):
        path = prepare(pool, home, rounds, device)
        if device == "cuda":
            torch.cuda.set_per_process_memory_fraction(.28)
        with (patch.object(training, "NodeRunner", MonitoredRunner),
              patch.object(training, "create_generator", generator_for),
              patch.object(training, "load_selection_task", compact_task),
              patch.object(SelectionEvaluator, "trade_feedback", verify_trade_unused)):
            run_study(path, root, [SEED], [NODE], train_only=True)
        checkpoint = read_json((root / CHECKPOINT).with_name("progress.json"))
        if tuple(checkpoint[f"{stage}_iteration"] for stage in ("lower", "upper", "continuation")) != (rounds,) * 3:
            raise ValueError("Some training phases did not reach their budget")
        if device == "cuda":
            torch.cuda.empty_cache()
        evaluate(read_json(path), root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True, choices=POOLS)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--rounds", type=int, default=UPDATE_ROUNDS)
    args = parser.parse_args()
    if not 4 <= args.rounds <= 50:
        parser.error("--rounds must be between 4 and 50")
    run(args.pool, args.device, args.rounds)
