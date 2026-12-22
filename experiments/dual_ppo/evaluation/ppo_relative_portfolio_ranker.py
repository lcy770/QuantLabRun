"""Check whether historical conditioning can predict which fixed-size portfolio wins."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from experiments.dual_ppo.evaluation.ppo_causal_diagnosis import K, POOLS, History, SelectionPool, read, rng_for, score_group, mining
from experiments.dual_ppo.evaluation.walk_forward_selector_trial import assemble

PENALTY = .30
RIDGE = 18.
GROUPS = 20


def group_features(pool, groups):
    observation = pool.observation
    past = np.array(observation.features)
    search = np.array([[c.search_metrics["ic"], c.search_metrics["rank_ic"]] for c in pool.roster])
    stats = np.column_stack((past, search))
    pairwise = np.abs(np.array(observation.correlations))
    triangle = np.triu_indices(K, 1)
    raw = []
    for group in groups:
        selected = stats[list(group)]
        correlations = pairwise[np.ix_(group, group)][triangle]
        raw.append(np.r_[selected.mean(axis=0), selected.std(axis=0), correlations.mean(), correlations.max()])
    features = np.stack(raw)
    features -= features.mean(axis=0)
    interactions = features[:, [0, 1, 6, 7, -2]]
    market = np.asarray(observation.market[:7], dtype=float)
    cross = interactions[:, :, None] * market[None, None, :]
    return np.column_stack((features, cross.reshape((len(groups), -1))))


def sampled_groups(pool, rng):
    return [tuple(sorted(rng.sample(range(len(pool.roster)), len(pool.roster))[:K])) for _ in range(GROUPS)]


def fit(samples):
    features = np.concatenate([x for x, _ in samples])
    outcomes = np.concatenate([y for _, y in samples])
    scale = features.std(axis=0)
    scale[scale < 1e-9] = 1.
    normalized = features / scale
    coefficients = np.linalg.solve(normalized.T @ normalized + RIDGE * np.eye(normalized.shape[1]), normalized.T @ outcomes)
    return scale, coefficients


def score_known(pool, groups):
    scores = [score_group(pool, group) for group in groups]
    criterion = np.array([row["relative_excess"] + PENALTY * row["maximum_drawdown"] for row in scores])
    return scores, criterion


def create_frozen_pool(config, grammar, market, group):
    start, end = market.bounds(group["calendar"]["start"], group["calendar"]["end"])
    evaluator, dates = market.make(grammar, config, start, end)
    if dates != group["windows"]:
        raise ValueError("The holding period changed")
    roster = []
    for row in group["roster"]:
        tree = grammar.parse(row["formula"])
        candidate, valid = evaluator.assess(tree, row["id"])
        if not valid or candidate.direction != row["direction"] or tree.id != row["id"]:
            raise ValueError("The roster changed")
        roster.append(candidate)
    return SelectionPool(market, evaluator, roster, start, end)


@torch.inference_mode()
def run(source, output):
    torch.set_num_threads(1)
    for year in (2023, 2024, 2025):
        fold = read(source / f"{year}-seed0.json")
        weights = torch.load(source / f"{year}-seed0.pt", map_location="cpu", weights_only=True)
        config = weights["config"]
        config["signal_cache_size"] = 24
        grammar = mining.Grammar(**config["grammar"])
        kernel = mining.create_generator("random_edit", grammar, config).kernel
        bank = [grammar.validate(mining.Node.from_dict(row)) for row in weights["seed_bank"]]
        markets = {name: History(name, config["lookback"]) for name in POOLS}
        train = []
        for window in fold["training_windows"]:
            name = window["pool"]
            market = markets[name]
            cutoff = window["feedback"]["label_end"]
            if cutoff >= f"{year}-01-01":
                raise ValueError("Training reward crosses the start of verification")
            start, end = market.bounds(window["feedback"]["start"], cutoff)
            evaluator, _ = market.make(grammar, config, start, end)
            roster = assemble(kernel, bank, evaluator, (name, start, end))
            if len(roster) < K:
                continue
            pool = SelectionPool(market, evaluator, roster, start, end)
            groups = sampled_groups(pool, rng_for("ranker_training", name, start, end))
            _, objective = score_known(pool, groups)
            train.append((group_features(pool, groups), objective - objective.mean()))
            SelectionPool.finance.cache_clear()
        if len(train) < 4:
            raise ValueError("Too few separate historical market windows to fit a ranker")
        scale, coefficients = fit(train)
        result = {"year": year, "ridge": RIDGE, "drawdown_penalty": PENALTY, "training_windows": len(train),
                  "training_combinations": GROUPS * len(train), "scale": scale, "coefficients": coefficients, "pools": {}}
        mining.save_json(output / f"ranker-{year}-lock.json", result)
        for name, market in markets.items():
            group = fold["phases"]["test"][name]
            pool = create_frozen_pool(config, grammar, market, group)
            randomizer = rng_for("upper_cause", 0, name, group["calendar"]["start"])
            groups = sampled_groups(pool, randomizer)
            predictions = group_features(pool, groups) / scale @ coefficients
            chosen = int(predictions.argmax())
            metrics, objective = score_known(pool, groups)
            baseline = {key: float(np.mean([row[key] for row in metrics])) for key in metrics[0]}
            result["pools"][name] = {"random_same_groups": baseline, "chosen": metrics[chosen],
                                      "selected": [pool.roster[index].tree.id for index in groups[chosen]],
                                      "portfolio_ppo": group["upper"]["portfolio_ppo"]["relative_excess"],
                                      "score_rank": int((objective > objective[chosen]).sum()) + 1}
            SelectionPool.finance.cache_clear()
            print(year, name, round(metrics[chosen]["relative_excess"], 5), round(baseline["relative_excess"], 5), flush=True)
        mining.save_json(output / f"ranker-{year}.json", result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
