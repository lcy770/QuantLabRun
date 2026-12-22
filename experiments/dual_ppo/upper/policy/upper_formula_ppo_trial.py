"""Audit formula-aware observations within the existing cardinality PPO."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from experiments.dual_ppo.upper.count.upper_cardinality_trial import RISK, menu_features, mining, read, train_policy
from experiments.dual_ppo.upper.policy.upper_marginal_credit_trial import FactorStructure
from experiments.dual_ppo.upper.rolling.upper_rolling_books import FIRST_YEAR, LAST_YEAR
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import FIRST_TEST, POOLS, SEEDS, as_menu, assess, inputs, realized

MODES = ("ppo_formula", "ppo_formula_pool")


def make_state(encoder, record, mode):
    menu = as_menu(record, False)
    exposures = encoder.portfolio_structure(record)
    terms = [menu.features, exposures]
    if mode == "ppo_formula_pool":
        sign = 1. if record["pool"] == "csi300" else -1.
        terms.append(sign * exposures)
    menu.features = np.column_stack(terms)
    return menu


def run(directory, pretrained, year):
    torch.set_num_threads(1)
    grammar = mining.Grammar(**torch.load(pretrained, map_location="cpu", weights_only=True)["config"]["grammar"])
    encoder = FactorStructure(grammar)
    locked = read(directory / "experiments" / f"{year}-decision-lock.json")
    historical = []
    for past in range(FIRST_YEAR, year):
        for half in (1, 2):
            for name in POOLS:
                record = inputs(directory, past, half, name)
                if record["outcome_calendar"]["end"] >= f"{year}-01-01":
                    raise ValueError("Training outcome crosses the forecast cutoff")
                historical.append((record, realized(directory, record)["standard"]["groups"]))
    assert [record["id"] for record, _ in historical] == locked["affected_training"]
    prepared = {name: inputs(directory, year, 2, name) for name in POOLS}
    decisions, models, traces = {name: {} for name in POOLS}, {}, {}
    for mode in MODES:
        entries = [(make_state(encoder, record, mode), outcomes) for record, outcomes in historical]
        training = np.concatenate([menu.features for menu, _ in entries])
        sigma = training.std(0)
        sigma[sigma < 1e-8] = 1.
        packing = (training.mean(0), sigma)
        policies, traces[mode] = zip(*(train_policy(entries, packing, seed, RISK) for seed in SEEDS), strict=True)
        models[mode] = {"packing": [torch.from_numpy(value) for value in packing],
                        "weights": [policy.state_dict() for policy in policies]}
        for name, record in prepared.items():
            menu = make_state(encoder, record, mode)
            state = menu_features(menu, packing)
            decisions[name][mode] = [policy.choose(state, menu.blocks)[0] for policy in policies]
    scope = dict(year=year, books=locked["affected_training"], baseline=locked["baseline"])
    mining.save_torch(directory / "experiments" / f"{year}-formula-ppo-weights.pt", {"scope": scope, "models": models})
    mining.save_json(directory / "experiments" / f"{year}-formula-ppo-lock.json", {**scope, "decisions": decisions})
    test = {name: assess(record, realized(directory, record), decisions[name], scope["baseline"])
            for name, record in prepared.items()}
    mining.save_json(directory / "experiments" / f"{year}-formula-ppo.json", {"scope": scope, "second_half": test, "traces": traces})
    print(year, "formula PPO", {name: {mode: round(window["standard"][mode]["relative_excess"], 5) for mode in MODES}
                               for name, window in test.items()}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--year", required=True, type=int, choices=range(FIRST_TEST, max(LAST_YEAR, 2026) + 1))
    args = parser.parse_args()
    run(args.directory, args.checkpoint, args.year)
