"""Continue the statistical dual PPO with the 100-draw, endpoint-trained lower editor."""
from __future__ import annotations

from experiments.dual_ppo.paths import experiment_source
import argparse
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint

from experiments.dual_ppo.history_run import CHECKPOINT, NODE, ROOT, compact_task, keep_computer_awake
from experiments.dual_ppo.joint.ic_only_per_pool_study import OUTPUT as PARENT, verify_trade_unused
from experiments.dual_ppo.joint.stabilized_per_pool_study import StabilizedRunner
from experiments.dual_ppo.common import POOLS, read_json
from experiments.dual_ppo.joint.train_continuation_budget_trial import (
    CALIBRATION_OUTPUT, CRITIC_ROLLOUTS, EDIT_COST, FIXED_DRAWS, MAX_EDITS, create_editor, critic_rows, targets,
)
from single_factor.hierarchical.comparison import training
from single_factor.hierarchical.comparison_cli import run_study
from single_factor.hierarchical.comparison.generators import DiffusionBackend
from single_factor.hierarchical.runtime.io import digest, run_lock, save_json
from single_factor.hierarchical.learning.ppo import complete_returns, gae_targets, update
from single_factor.hierarchical.selection.config import file_hash, load_selection_config
from single_factor.hierarchical.selection.evaluation import ContinuationQuality, SelectionEvaluator


OUTPUT = ROOT / "var/experiments/market_dual_csi_calibrated_dual_20261217"


class CalibratedGenerator(DiffusionBackend):
    def __init__(self, grammar, config):
        super().__init__(grammar, config)
        self.policy.editor = create_editor(grammar, config, self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=config["lower"]["learning_rate"])
        self.syntax_optimizer = torch.optim.Adam(self.policy.editor.parameters(), lr=config["pretrain"]["learning_rate"])

    def learn(self, proposals, rng, contributions=None, *, evaluator=None, reference_seconds=None):
        scorer = ContinuationQuality(self.grammar, {key: evaluator.panels[key] for key in ("fit", "search")}, self.config)
        score = lru_cache(maxsize=512)(scorer.quality)
        traces = [proposal["rows"][1:] for proposal in proposals]
        selected = critic_rows(traces, rng)
        eta = self.config["reward"]["eta"] if contributions is not None else 0.
        rows, gains, counts, endpoints = [], [], [], []
        for index, (proposal, trace) in enumerate(zip(proposals, traces, strict=True)):
            start = proposal["rows"][0]
            candidate = proposal["candidate"]
            novel = candidate is not None and candidate.tree.id not in start["observation"].ids
            credit = eta * (contributions or {}).get(proposal["proposal_id"], {}).get("value", 0.) if novel else 0.
            if trace:
                gain, draws, _ = targets(self.policy.editor, trace, score, "calibrated", proposal["seed"],
                                          calibrate_rows=selected.get(index, ()))
                counts.extend(draws)
                endpoints.extend(row["critic_calibration"] for row in trace if "critic_calibration" in row)
                for row in trace:
                    # Upper feedback affects the actor. The editor critic still learns the statistical endpoint.
                    row["advantage"] += credit
            else:
                gain = -1.
            edits = sum(row["action"] is not None for row in trace)
            start["reward"] = (gain if novel else min(0., gain)) - EDIT_COST * edits + credit
            complete_returns([start])
            gae_targets([start], 1.)
            rows.extend((start, *trace))
            gains.append(gain)
        result = update(self.policy, self.optimizer, rows, rng=rng, **self.config["lower"]["ppo"])
        return dict(**result, update_type="ppo", eta_effective=eta, attempts=len(proposals),
                    mean_quality_improvement=float(np.mean(gains)), samples_per_state=FIXED_DRAWS,
                    candidate_states=len(counts), main_draws=sum(counts), critic_calibration=endpoints)


class CalibratedRunner(StabilizedRunner):
    def __init__(self, study, name, seed):
        resumed = (study.node_path(name, seed) / "checkpoint.pt").exists()
        super().__init__(study, name, seed)
        if resumed:
            return
        init = study.protocol["calibrated_continuation"]
        original = load_checkpoint(init["dual_checkpoint"], map_location="cpu")
        if original["state"]["phase"] != "complete":
            raise ValueError("The starting dual PPO checkpoint is incomplete")
        editor = torch.load(init["editor_checkpoint"], map_location="cpu", weights_only=True)
        self.generator.policy.load_state_dict(original["generator"]["policy"])
        self.generator.policy.editor.load_state_dict(editor)
        self.selector.restore(original["selector"])
        self.state["generator_version"] = original["state"]["generator_version"] + init["editor_batches"]
        self.state["selector_version"] = original["state"]["selector_version"]
        save_json(self.root / "initialization.json", {**init,
                  "generator_parameter_hash": training.policy_hash(self.generator.policy.state_dict()),
                  "selector_parameter_hash": training.policy_hash(self.selector.policy.state_dict())})


def prepare(pool, device, rounds, home):
    parent = PARENT / pool / "rounds_20"
    calibrated = CALIBRATION_OUTPUT / pool / "batches_6_cuda"
    report = read_json(calibrated / "comparison.json")
    matches = report["training"]["calibrated"]
    if (report["pool"] != pool or report["continuation_samples"] != FIXED_DRAWS
            or report["terminal_rollouts_per_calibrated_state"] != CRITIC_ROLLOUTS
            or report["maximum_edits"] != MAX_EDITS or not matches
            or report["checkpoint_sha256"] != file_hash(parent / "results/snapshots/020_020_020.pt")):
        raise ValueError("The calibrated editor does not match the starting dual PPO")
    paths = {"dual_checkpoint": parent / "results" / CHECKPOINT, "editor_checkpoint": calibrated / "calibrated.pt"}
    init = {name: str(path) for name, path in paths.items()}
    init["sha256"] = {name: file_hash(path) for name, path in paths.items()}
    init["editor_batches"] = len(matches)
    init["code_sha256"] = {name: file_hash(experiment_source(name)) for name in (
        Path(__file__).name, "train_continuation_budget_trial.py", "check_ic_objective.py",
        "factor_search_policy.py", "ic_only_per_pool_study.py", "stabilized_per_pool_study.py",
    )}
    path = home / "protocol/protocol.json"
    if path.is_file():
        previous = read_json(path)
        if (previous["calibrated_continuation"] != init or previous["config"]["device"] != device
                or previous["settings"]["continuation_iterations"] != rounds):
            raise ValueError("The output already belongs to a different continuation protocol")
        return path
    protocol = read_json(parent / "protocol/protocol.json")
    config = protocol["config"]
    config["device"] = device
    config["lower"].update(continuation_samples=FIXED_DRAWS, critic_endpoint_rollouts=CRITIC_ROLLOUTS, edit_budget=MAX_EDITS)
    protocol["settings"].update(lower_iterations=0, upper_iterations=0, continuation_iterations=rounds)
    protocol["profile"] = "calibrated_dual_continuation"
    protocol["calibrated_continuation"] = init
    save_json(path.with_name("config.json"), config)
    protocol["config"] = load_selection_config(path.with_name("config.json"))
    protocol.pop("fingerprint")
    protocol["fingerprint"] = digest(protocol)
    save_json(path, protocol)
    return path


def generator_for(method, grammar, config):
    if method != "diffusion_ppo":
        raise ValueError("The calibrated dual study requires the diffusion editor")
    return CalibratedGenerator(grammar, config)


def run(pool, device, rounds):
    keep_computer_awake()
    home = OUTPUT / pool / f"rounds_{rounds}_{device}"
    with run_lock(home / "launch"):
        protocol = prepare(pool, device, rounds, home)
        if device == "cuda":
            torch.cuda.set_per_process_memory_fraction(.28)
        with (patch.object(training, "NodeRunner", CalibratedRunner),
              patch.object(training, "create_generator", generator_for),
              patch.object(training, "load_selection_task", compact_task),
              patch.object(SelectionEvaluator, "trade_feedback", verify_trade_unused)):
            run_study(protocol, home / "results", [0], [NODE], train_only=True)
        progress = read_json((home / "results" / CHECKPOINT).with_name("progress.json"))
        if progress["phase"] != "complete" or progress["continuation_iteration"] != rounds:
            raise RuntimeError("The requested alternating PPO rounds did not complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    run(args.pool, args.device, args.rounds)
