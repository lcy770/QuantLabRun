"""Train the empirically sized upper policy with a bounded lower expression editor."""
from __future__ import annotations

from experiments.dual_ppo.paths import experiment_source
import argparse
from pathlib import Path
from shutil import copy2
from unittest.mock import patch

import torch
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint

from experiments.dual_ppo.joint.calibrated_dual_per_pool_study import CalibratedGenerator, OUTPUT as CALIBRATED
from experiments.dual_ppo.joint.count_aware_study import CountAwareSelector, OUTPUT as COUNT_AWARE
from experiments.dual_ppo.diagnostics.count_rule_validation import OUTPUT as COUNT_VALIDATION
from experiments.dual_ppo.language.generate_edit_suggestions import OUTPUT as LLM
from experiments.dual_ppo.history_run import CHECKPOINT, NODE, ROOT, compact_task, keep_computer_awake
from experiments.dual_ppo.joint.ic_only_per_pool_study import verify_trade_unused
from experiments.dual_ppo.lower.progressive_lower_study import OUTPUT as PROGRESSIVE
from experiments.dual_ppo.joint.stabilized_per_pool_study import StabilizedRunner, measure_gradients, gradient_metrics
from experiments.dual_ppo.common import POOLS, read_json
from experiments.dual_ppo.lower.subexpression_editor import attach_menu
from experiments.dual_ppo.lower.subexpression_study import ARMS, MENU_SIZE, OUTPUT as SHORT
from experiments.dual_ppo.lower.targeted_edit_study import OUTPUT as TARGETED
from experiments.dual_ppo.upper.policy.upper_swap_study import OUTPUT as UPPER_SWAP, train_window as train_upper_window
from single_factor.hierarchical.comparison import training
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.comparison_cli import run_study
from single_factor.hierarchical.runtime.io import digest, run_lock, save_json, save_torch
from single_factor.hierarchical.selection.config import file_hash, load_selection_config
from single_factor.hierarchical.selection.evaluation import SelectionEvaluator


OUTPUT = ROOT / "var/experiments/market_dual_csi_improved_dual_20261218"
TARGETED_ARMS = {"targeted_15": (15, "targeted"), "targeted_24": (24, "targeted")}


class ImprovedGenerator(CalibratedGenerator):
    def __init__(self, grammar, config):
        super().__init__(grammar, config)
        mode = config["lower"]["proposal_mode"]
        if mode == "native":
            return
        if mode == "language":
            from experiments.dual_ppo.language.language_guidance import attach_language_menu, read_guides
            attach_language_menu(self.policy.editor, read_guides(config["lower"]["proposal_library"]),
                                 config["lower"]["menu_size"],
                                 conditioned=config["lower"].get("language_conditioned", True))
            return
        if mode in {"deepseek", "targeted"}:
            records = read_json(Path(config["lower"]["proposal_library"]))
            formulas = [Node.from_dict(row["ast"]) for row in records]
        elif mode == "typed":
            import json
            formulas = [Node.from_dict(json.loads(row)["ast"])
                        for row in Path(config["initial_library"]).read_text(encoding="utf-8").splitlines()]
        elif mode == "bounded":
            formulas = []
        else:
            raise ValueError("Unknown edit proposal mode")
        attach_menu(self.policy.editor, formulas, config["lower"]["menu_size"],
                    targeted=records if mode == "targeted" else ())


def generator_for(method, grammar, config):
    if method != "diffusion_ppo":
        raise ValueError("The improved study requires the lower editing policy")
    return ImprovedGenerator(grammar, config)


def selector_for(method, grammar, config):
    if method != "upper_ppo":
        raise ValueError("The improved study requires count-aware upper PPO")
    return CountAwareSelector(grammar, config)


class ImprovedRunner(StabilizedRunner):
    def __init__(self, study, name, seed):
        resume = (study.node_path(name, seed) / "checkpoint.pt").is_file()
        super().__init__(study, name, seed)
        if resume:
            return
        init = study.protocol["improved_algorithm"]
        parent = load_checkpoint(init["base_dual_checkpoint"], map_location="cpu")
        self.generator.policy.load_state_dict(parent["generator"]["policy"])
        self.generator.policy.editor.load_state_dict(torch.load(init["editor_checkpoint"], map_location="cpu", weights_only=True))
        self.selector.restore(torch.load(init["upper_checkpoint"], map_location="cpu", weights_only=True))
        self.state["generator_version"] = parent["state"]["generator_version"] + init["editor_batches"]
        self.state["selector_version"] = parent["state"]["selector_version"] + init["upper_batches"]
        save_json(self.root / "initialization.json", {**init,
            "generator_parameter_hash": training.policy_hash(self.generator.policy.state_dict()),
            "selector_parameter_hash": training.policy_hash(self.selector.policy.state_dict())})

    def upper_step(self, task, tag):
        frozen = self.pools.get(task["name"])
        if frozen is None or frozen["generator_version"] != self.state["generator_version"]:
            self.freeze_pool(task,f"frozen_{tag}_{task['name']}")
            frozen = self.pools[task["name"]]
        candidates = frozen["candidates"]
        if not candidates or self.config["upper"]["credit_mode"] != "swap":
            return super().upper_step(task,tag)
        with measure_gradients() as norms:
            metrics, rollouts = train_upper_window(self.selector,self.evaluator(task),candidates,
                                                   f"{task['name']}:{tag}","swap",return_rollouts=True)
        self.state["selector_version"] += 1
        self.state["history"].append(dict(stage="upper",tag=tag,task=task["name"],
            pool_id=frozen["observation"].pool_id,generator_version=frozen["generator_version"],
            candidate_count=len(candidates),market_fixed_count=metrics["count"],mean_members=metrics["count"],
            mean_return=metrics["mean_reward"],reward_style="exact_swap",**metrics,**gradient_metrics(norms)))
        if self.config["record_rollouts"] and self.state["selector_version"] % self.study.profile.get("rollout_every",10) == 0:
            save_torch(self.root/"rollouts"/f"{tag}.pt",dict(rows=rollouts,task=task["name"],metrics=metrics))


def prepare(pool, arm, stage, device, rounds, home):
    base_arm = arm.removeprefix("denoise_")
    max_nodes, mode = {**ARMS, **TARGETED_ARMS}[base_arm]
    parent = CALIBRATED / pool / "rounds_1_cuda"
    short = SHORT / pool / "batches_6_attempts_64"
    if stage == "targeted":
        lower = TARGETED / pool
        editor_batches = read_json(lower / "comparison.json")["stages"][-1]["total_batches"]
        editor_file = lower / "targeted.pt"
        proposal_file = LLM / pool / "proposals.json"
    else:
        lower = short if stage == "short" else PROGRESSIVE / pool / "additional_24_attempts_64"
        editor_file = lower / f"{arm}.pt"
        proposal_file = short / "deepseek_proposals.json"
    upper = COUNT_AWARE / pool
    swapped = UPPER_SWAP / pool
    count_report = COUNT_VALIDATION / pool / "comparison.json"
    count_validation = COUNT_VALIDATION / pool / "validated_counts.json"
    count_rule = read_json(count_validation)["regime_counts"]
    if stage == "short":
        arm_report = read_json(lower / "comparison.json")["arms"][arm]
        editor_batches = len(arm_report["training"])
    elif stage == "progressive":
        arm_report = read_json(lower / "comparison.json")["arms"][arm]
        editor_batches = 6 + sum(len(row["training"]) for row in arm_report["stages"])
    upper_report = read_json(upper / "comparison.json")
    swap_report = read_json(swapped / "comparison.json")
    outcomes = list(swap_report["verification"].values())
    differences = [row["results"]["swap"]["utility"]-row["results"]["absolute"]["utility"] for row in outcomes]
    use_swap = len(differences) >= 5 and sum(differences) > 0. and 2*sum(value>0. for value in differences)>len(differences)
    upper_mode = "swap" if use_swap else "absolute"
    files = dict(base_dual_checkpoint=parent / "results" / CHECKPOINT,
                 editor_checkpoint=editor_file, upper_checkpoint=swapped / f"{upper_mode}.pt",
                 edit_report=lower / "comparison.json", count_report=count_report, validated_counts=count_validation,
                 proposal_library=proposal_file, swap_report=swapped/"comparison.json")
    init = {name:str(path) for name,path in files.items()}
    init.update(arm=arm, stage=stage, editor_batches=editor_batches, upper_mode=upper_mode,
                upper_batches=len(upper_report["training"])+len(swap_report["training"][upper_mode]),
                regime_counts=count_rule, sha256={name:file_hash(path) for name,path in files.items()},
                code_sha256={name:file_hash(experiment_source(name)) for name in (
                    Path(__file__).name, "subexpression_editor.py", "subexpression_study.py",
                    "count_aware_study.py", "calibrated_dual_per_pool_study.py", "train_continuation_budget_trial.py",
                    "stabilized_per_pool_study.py", "targeted_edit_study.py", "generate_edit_suggestions.py",
                    "upper_swap_study.py")})
    path = home / "protocol/protocol.json"
    if path.is_file():
        saved = read_json(path)
        if (saved["improved_algorithm"] != init or saved["config"]["device"] != device
                or saved["settings"]["continuation_iterations"] != rounds):
            raise ValueError("Resume requires the frozen improved algorithm and training budget")
        return path
    protocol = read_json(parent / "protocol/protocol.json")
    config = protocol["config"]
    config["device"] = device
    config["grammar"]["max_nodes"] = max_nodes
    config["lower"].update(proposal_mode=mode, menu_size=MENU_SIZE, proposal_library=init["proposal_library"])
    config["upper"].update(dynamic_fixed_counts=count_rule, seed_target=64, seed_screen_limit=1200, pool_attempts=32,
                           credit_mode=upper_mode)
    config["search"]["candidate_capacity"] = 64
    config["signal_cache_size"] = 192
    # Preserve the full bank's order and identities when the grammar permits larger formulas.
    library = home / "library"
    library.mkdir(parents=True, exist_ok=True)
    original_library = Path(config["initial_library"])
    target = library / "formulas.jsonl"
    copy2(original_library, target)
    import json
    grammar = Grammar(**config["grammar"])
    for row in target.read_text(encoding="utf-8").splitlines():
        grammar.validate(Node.from_dict(json.loads(row)["ast"]))
    manifest = read_json(original_library.with_name("library_manifest.json"))
    manifest["grammar"] = config["grammar"]
    save_json(target.with_name("library_manifest.json"), manifest)
    config["initial_library"] = str(target)
    protocol["settings"].update(lower_iterations=0, upper_iterations=0, continuation_iterations=rounds,
                                pool_attempts=32, candidate_capacity=64)
    protocol["profile"] = "improved_dual_continuation"
    protocol["improved_algorithm"] = init
    save_json(path.with_name("config.json"), config)
    protocol["config"] = load_selection_config(path.with_name("config.json"))
    protocol.pop("fingerprint")
    protocol["fingerprint"] = digest(protocol)
    save_json(path, protocol)
    return path


def run(pool, arm, stage, device, rounds):
    keep_computer_awake()
    home = OUTPUT / pool / f"{arm}_{stage}_final_{rounds}_{device}"
    with run_lock(home / "launch"):
        protocol = prepare(pool, arm, stage, device, rounds, home)
        if device == "cuda":
            torch.cuda.set_per_process_memory_fraction(.28)
        with (patch.object(training, "NodeRunner", ImprovedRunner),
              patch.object(training, "create_generator", generator_for),
              patch.object(training, "create_selector", selector_for),
              patch.object(training, "load_selection_task", compact_task),
              patch.object(SelectionEvaluator, "trade_feedback", verify_trade_unused)):
            run_study(protocol, home / "results", [0], [NODE], train_only=True)
        result = read_json((home / "results" / CHECKPOINT).with_name("progress.json"))
        if result["phase"] != "complete" or result["continuation_iteration"] != rounds:
            raise RuntimeError("The alternating training run is incomplete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    parser.add_argument("--arm", required=True, choices=(*ARMS, *TARGETED_ARMS, "denoise_deepseek_15", "denoise_deepseek_24"))
    parser.add_argument("--stage", choices=("short", "progressive", "targeted"), default="progressive")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--rounds", type=int, default=20)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Rounds must be positive")
    if (args.stage == "targeted") != (args.arm in TARGETED_ARMS) or (args.stage == "short" and args.arm.startswith("denoise_")):
        parser.error("Select the training stage corresponding to the lower editor checkpoint")
    if args.stage == "progressive" and args.arm == "native_15":
        parser.error("The native reference only has a short-trained checkpoint")
    run(args.pool, args.arm, args.stage, args.device, args.rounds)
