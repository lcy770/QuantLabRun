"""Select the factor count from stability across historical windows, then use PPO for members."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments.dual_ppo.upper.count.upper_cardinality_trial import (GATES, POOLS, RISK, CountPortfolioPPO, History, PortfolioBook,
    make_menu, menu_features, mining, objective, read)

MIN_HISTORY = 6
UNCERTAINTY = .5


def historical_scores(package):
    scores = []
    for window, book in zip(package["windows"], package["books"], strict=True):
        average = {int(k): mean(objective(book["metrics"][index], RISK) for index in ids)
                   for k, ids in book["blocks"].items()}
        baseline = mean(average.values())
        scores.append((window["pool"], {k: mean(average[i] for i in (k - 1, k, k + 1) if i in average) - baseline
                                        for k in average}))
    return scores


def choose_size(history, name, possible):
    scores = {}
    for size in possible:
        pairs = [(values[size], 2 if pool == name else 1) for pool, values in history if size in values]
        if len(pairs) < MIN_HISTORY:
            continue
        returns, weights = np.asarray(pairs).T
        estimation = np.average(returns, weights=weights)
        dispersion = np.sqrt(np.average((returns - estimation)**2, weights=weights))
        scores[size] = float(estimation - UNCERTAINTY * dispersion)
    if not scores:
        raise ValueError("Too few historical windows support any offered count")
    return max(scores, key=scores.get), scores


@torch.inference_mode()
def run(source, output, year):
    torch.set_num_threads(1)
    fold = read(output / f"{year}.json")
    package = read(output / f"{year}-training-books.json")
    past = historical_scores(package)
    if package["windows"] != fold["windows"] or any(item["calendar"]["end"] >= f"{year}-01-01" for item in package["windows"]):
        raise ValueError("The cross-window count data was not fixed before validation")
    starting = torch.load(source / f"{year}-seed0.pt", map_location="cpu", weights_only=True)
    locked = torch.load(output / f"{year}-policy.pt", map_location="cpu", weights_only=True)
    config = starting["config"]
    config.update(device="cpu", signal_cache_size=32)
    config["reward"]["thresholds"] = list(GATES.values())
    grammar = mining.Grammar(**config["grammar"])
    bank = [grammar.validate(mining.Node.from_dict(item)) for item in starting["seed_bank"]]
    kernel = mining.create_generator("random_edit", grammar, config).kernel
    packing = (locked["location"].numpy(), locked["scale"].numpy())
    models = []
    for state in locked["models"][fold["lock"]["ppo_reward"]]:
        model = CountPortfolioPPO(len(packing[0]))
        model.load_state_dict(state)
        models.append(model)
    markets = {name: History(name, config["lookback"]) for name in POOLS}
    results = {"year": year, "uncertainty": UNCERTAINTY, "min_history": MIN_HISTORY, "stages": {}}
    for phase in ("validation", "test"):
        results["stages"][phase] = {}
        for name, market in markets.items():
            record = fold[f"{phase}_inputs"][name]
            first, last = market.bounds(record["calendar"]["start"], record["calendar"]["end"])
            menu = make_menu(market, grammar, config, kernel, bank, first, last)
            if ([c.tree.id for c in menu.roster] != [r["id"] for r in record["menu"]["roster"]]
                    or menu.groups != tuple(tuple(group) for group in record["menu"]["groups"])):
                raise ValueError("Comparison menu changed")
            size, estimates = choose_size(past, name, menu.blocks)
            chosen = [model.choose(menu_features(menu, packing), menu.blocks)[1][size] for model in models]
            # Scores realized in this book are unavailable until after the count and its three member choices are set.
            book = PortfolioBook(market, grammar, menu, first, last)
            costs = {label: [book.score(menu.groups[index], doubled) for index in chosen]
                     for label, doubled in (("standard_cost", False), ("double_cost", True))}
            results["stages"][phase][name] = {"size": size, "estimates": estimates, "choices": chosen, **costs}
            print(year, phase, name, "count", size, "net excess",
                  round(mean(item["relative_excess"] for item in costs["standard_cost"]), 5), flush=True)
    mining.save_json(output / f"{year}-cross-window-size.json", results)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--year", type=int, choices=(2023, 2024, 2025), required=True)
    args = parser.parse_args()
    run(args.source, args.output, args.year)
