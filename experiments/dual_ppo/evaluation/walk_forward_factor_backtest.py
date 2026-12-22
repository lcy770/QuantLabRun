"""Trade only individual factors that passed both earlier lower-layer checks."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from experiments.dual_ppo.evaluation.long_factor_validation import TRADE_GATES
from experiments.dual_ppo.evaluation.walk_forward_selector_trial import BOOK, HOLD, POOLS, History, mining, portfolio_curve


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def score(signal, execution, benchmark):
    result = portfolio_curve(execution, signal, BOOK)
    nav = np.array([row["nav"] for row in result["daily"]])
    relative = nav / benchmark
    endpoints = np.arange(1, len(nav), HOLD)
    positives = np.diff(relative[endpoints]) > 0
    positive_fraction = float(positives.mean()) if len(positives) else 0.
    gates = {
        "net_return": result["net_return"] > TRADE_GATES["net_return"],
        "net_excess": relative[-1] - 1 >= TRADE_GATES["net_excess"],
        "maximum_drawdown": result["maximum_drawdown"] >= -TRADE_GATES["max_drawdown"],
        "fill_ratio": result["fill_ratio"] >= TRADE_GATES["fill_ratio"],
        "positive_period_ratio": positive_fraction >= TRADE_GATES["positive_period_ratio"],
        "sample": len(nav) - 1 >= TRADE_GATES["min_sessions"] and len(positives) >= TRADE_GATES["min_periods"],
    }
    return {**result, "net_excess": float(relative[-1] - 1), "benchmark_return": float(benchmark[-1] - 1),
            "complete_periods": len(positives), "positive_period_ratio": positive_fraction,
            "passed": all(gates.values()), "gates": gates}


@torch.inference_mode()
def run(directory, seed):
    torch.set_num_threads(1)
    config, _ = mining.mining_protocol()
    grammar = mining.Grammar(**config["grammar"])
    markets = {name: History(name, config["lookback"]) for name in POOLS}
    output = {"gates": TRADE_GATES, "portfolio": BOOK, "folds": {}}
    for year in (2023, 2024, 2025):
        key = f"{year}-seed{seed}"
        reference = read(directory / f"{key}.json")
        additional_path = directory / f"{key}-lower-reward.json"
        additional = read(additional_path)["phases"]["validation"] if additional_path.is_file() else {}
        output["folds"][year] = {}
        for name, market in markets.items():
            period = reference["phases"]["test"][name]["calendar"]
            first, last = market.bounds(period["start"], period["end"])
            validation = reference["phases"]["validation"][name]
            if validation["windows"]["retest"]["label_end"] >= period["start"]:
                raise ValueError("Factor verification and portfolio backtest overlap")
            cohorts = {arm: row["persisted_factors"] for arm, row in validation["lower"].items()}
            if name in additional:
                if additional[name]["windows"] != validation["windows"]:
                    raise ValueError("Alternate reward used a different factor verification window")
                cohorts["persistence_reward"] = additional[name]["counts"]["persistence_reward"]["persisted_factors"]
            execution, benchmark = market.execution(first, last, opening_only=True)
            panel = market.features(first, last)
            results = {}
            for arm, cohort in cohorts.items():
                for candidate in cohort:
                    direction = candidate["direction"]
                    identity = f"{candidate['id']}:{direction}"
                    if identity not in results:
                        formula = grammar.parse(candidate["formula"])
                        if formula.id != candidate["id"] or direction not in (-1, 1):
                            raise ValueError("Formula or direction changed after the second verification window")
                        raw = grammar.compile(formula).evaluate(panel).cpu().numpy()
                        signal = np.where(market.member[first:last + 1], direction * raw, np.nan)
                        results[identity] = {**candidate, "arms": [], **score(signal, execution, benchmark)}
                    results[identity]["arms"].append(arm)
            counts = {arm: {"candidates": len(cohort),
                            "passed": sum(row["passed"] for row in results.values() if arm in row["arms"])}
                      for arm, cohort in cohorts.items()}
            output["folds"][year][name] = {"calendar": period, "counts": counts, "results": list(results.values())}
            print(year, name, counts, flush=True)
    mining.save_json(directory / f"individual-backtests-seed{seed}.json", output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.directory, args.seed)
