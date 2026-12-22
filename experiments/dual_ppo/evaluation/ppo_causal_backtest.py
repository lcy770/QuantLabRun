"""Verify nearby edits are distinct signals and replay their locked portfolios."""
from argparse import ArgumentParser
from pathlib import Path
import random

import numpy as np
import torch

from experiments.dual_ppo.evaluation.ppo_causal_diagnosis import EDITS, POOLS, History, model_from, random_from, read, rng_for, mining
from experiments.dual_ppo.evaluation.walk_forward_factor_backtest import score

ARMS = ("random_noisy", "random_direct", "ppo_noisy", "ppo_direct", "local")
SIMILARITY_LIMIT = .995


def profile(evaluator, tree, direction):
    signal = evaluator.segment(tree, "search")[1].astype("float32").reshape(-1) * direction
    norm = np.linalg.norm(signal)
    return signal / norm if norm else signal


def materialize(arm, known, root, editor, evaluator, perturbation, seed):
    kernel = editor.edit_kernel
    if arm == "local":
        return evaluator.grammar.parse(known["formula"])
    program = kernel.from_node(root)
    if arm.endswith("noisy"):
        program, _ = kernel.corrupt(program, EDITS, random.Random(perturbation))
    if arm.startswith("random"):
        return random_from(kernel, program, seed)
    return model_from(editor, kernel.to_node(program), root, evaluator, seed)


@torch.inference_mode()
def run(source, diagnosis):
    torch.set_num_threads(1)
    result = {"similarity_limit": SIMILARITY_LIMIT, "folds": {}}
    for year in (2023, 2024, 2025):
        fold = read(source / f"{year}-seed0.json")
        weights = torch.load(source / f"{year}-seed0.pt", map_location="cpu", weights_only=True)
        report = read(diagnosis / f"{year}.json")
        local = read(diagnosis / f"{year}-local.json")
        config = weights["config"]
        config["signal_cache_size"] = 24
        grammar = mining.Grammar(**config["grammar"])
        editor = mining.create_generator("diffusion_ppo", grammar, config).policy.editor
        editor.load_state_dict(weights["lower"])
        editor.eval()
        bank = [grammar.validate(mining.Node.from_dict(row)) for row in weights["seed_bank"]]
        bank_ids = {tree.id for tree in bank}
        result["folds"][year] = {}
        for name in POOLS:
            market = History(name, config["lookback"])
            window = fold["phases"]["validation"][name]["calendar"]
            evaluator, spans = market.make(grammar, config, *market.bounds(window["start"], window["end"]), lower_checks=True)
            lower = report["pools"][name]["lower"]
            if spans != lower["windows"]:
                raise ValueError("The locked search data changed")
            backtest = fold["phases"]["test"][name]["calendar"]
            if spans["retest"]["label_end"] >= backtest["start"]:
                raise ValueError("Recheck labels overlap the portfolio backtest")
            left, right = market.bounds(backtest["start"], backtest["end"])
            execution, benchmark = market.execution(left, right, opening_only=True)
            test_panel = market.features(left, right)
            initial = np.stack([profile(evaluator, tree, evaluator.direction(tree)) for tree in bank])
            rng = rng_for("lower_cause", 0, name)
            schedule = [(rng.choice(bank), rng.randrange(2**31), rng.randrange(2**31))
                        for _ in range(lower["attempts_per_arm"])]
            if [tree.id for tree, _, _ in schedule] != [row["root_id"] for row in local[name]]:
                raise ValueError("Local and control arms have different starting formulas")
            arms = {}
            for arm in ARMS:
                rows = local[name] if arm == "local" else lower["paired_attempts"][arm]
                records, previous_ids, previous_profiles = [], set(bank_ids), []
                counts = dict(attempts=len(schedule), duplicate=0, distinct_search_pass=0, consecutive_pass=0, trade_pass=0)
                for row, (root, perturbation, seed) in zip(rows, schedule, strict=True):
                    if not row["search_pass"]:
                        continue
                    tree = materialize(arm, row, root, editor, evaluator, perturbation, seed)
                    if tree.id != row["id"]:
                        raise ValueError("Generated formula did not reproduce")
                    direction = evaluator.direction(tree)
                    signature = profile(evaluator, tree, direction)
                    if (tree.id in previous_ids or np.max(np.abs(initial @ signature)) >= SIMILARITY_LIMIT
                            or any(abs(float(previous @ signature)) >= SIMILARITY_LIMIT for previous in previous_profiles)):
                        counts["duplicate"] += 1
                        continue
                    previous_ids.add(tree.id)
                    previous_profiles.append(signature)
                    counts["distinct_search_pass"] += 1
                    if not row["both_pass"]:
                        continue
                    counts["consecutive_pass"] += 1
                    raw = grammar.compile(tree).evaluate(test_panel).cpu().numpy()
                    signal = np.where(market.member[left:right + 1], raw * direction, np.nan)
                    perf = score(signal, execution, benchmark)
                    counts["trade_pass"] += perf["passed"]
                    records.append(dict(formula=tree.text(), id=tree.id, direction=direction, **perf))
                arms[arm] = {"counts": counts, "backtests": records}
            result["folds"][year][name] = arms
            print(year, name, {arm: value["counts"] for arm, value in arms.items()}, flush=True)
    mining.save_json(diagnosis / "candidate-backtests.json", result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("diagnosis", type=Path)
    args = parser.parse_args()
    run(args.source, args.diagnosis)
