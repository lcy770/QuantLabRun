"""Test upper trading reward with the same dated candidates, PPO seeds and edit budget."""
from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments.dual_ppo.coverage_studies.strict_coverage_cadence import CompleteHistory, factor_signals, trade
from experiments.dual_ppo.coverage_studies.strict_coverage_study import DEFAULT, POOLS
from experiments.dual_ppo.upper.portfolio_book import BOOK, DOUBLE_COST, mining, rng_for
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.comparison.selectors import create_selector
from single_factor.hierarchical.comparison.training import seed_all, seed_number
from single_factor.hierarchical.selection.config import load_selection_config
from single_factor.hierarchical.selection.evaluation import SelectionEvaluator
from single_factor.hierarchical.selection.search import select_members

MODES = ("ic", "trade")
TRAINING = range(2018, 2023)
TESTING = range(2023, 2027)


def candidate_book(market, grammar, config, library, year, half):
    bounds = ("01-01", "06-30") if half == 1 else ("07-01", "12-31")
    first, last = market.bounds(*(f"{year}-{value}" for value in bounds))
    evaluator, known = market.make(grammar, config, first, last, lower_checks=True)
    for scoring in evaluator.panels.values():
        offsets = market.dates.searchsorted(scoring.panel.dates.values.astype("datetime64[D]"))
        scoring.benchmark_values = market.index[offsets]
    assert known["validation"]["label_end"] < str(market.dates[first])
    sampled = rng_for("strict_reward_candidates", year, half, market.name).sample(library, min(80, len(library)))
    sampled_ids = {tree.id for tree in sampled}
    choices = [*sampled, *(tree for tree in library if tree.id not in sampled_ids)]
    roster, signals = [], set()
    for idx, tree in enumerate(choices):
        candidate, valid = evaluator.assess(tree, f"fixed_{idx}")
        if valid and candidate.signal_hash not in signals:
            roster.append(candidate)
            signals.add(candidate.signal_hash)
        if len(roster) == 14 or (idx + 1 >= len(sampled) and len(roster) >= 2):
            break
    if len(roster) < 2:
        raise ValueError(f"{year} {half} {market.name} does not have a matched comparison pool")
    return evaluator, roster, known, first, last


def averaged(results):
    return {fee: {metric: mean(row[fee][metric] for row in results)
                   for metric in ("net_return", "relative_excess", "maximum_drawdown", "turnover", "fill_ratio")}
            for fee in ("standard", "stress")}


def run(root):
    torch.set_num_threads(1)
    cfg = load_selection_config(root / "train_trade_protocol" / "config.json")
    cfg.update(device="cpu", torch_threads=1, signal_cache_size=18)
    configs = {mode: dict(cfg, reward=dict(cfg["reward"], portfolio_weight=.5 if mode == "trade" else 0.))
               for mode in MODES}
    grammar = Grammar(**cfg["grammar"])
    library = [grammar.validate(Node.from_dict(json.loads(line)["ast"]))
               for line in (root / "library" / "library.jsonl").read_bytes().splitlines()]
    markets = {pool: CompleteHistory(pool, root / "panels" / pool, cfg["lookback"]) for pool in POOLS}
    policies = {}
    for mode, config in configs.items():
        seed_all(0)
        policies[mode] = create_selector("upper_ppo", grammar, config)
    evidence = []
    artifact = root / "reward_ablation" / "weights.pt"
    previous = torch.load(artifact, map_location="cpu", weights_only=True) if artifact.is_file() else None
    if previous:
        for mode, model in policies.items():
            model.policy.load_state_dict(previous[mode])
        ledger = artifact.with_name("training.json")
        if ledger.is_file():
            evidence = json.loads(ledger.read_text(encoding="utf-8"))
    for year in (() if previous else TRAINING):
        for half in (1, 2):
            for pool, market in markets.items():
                with torch.no_grad():
                    holder, roster, calendar, _, _ = candidate_book(market, grammar, configs["ic"], library, year, half)
                    observation = holder.observation(roster, None)
                assert calendar["feedback"]["label_end"] < "2023-01-01"
                traces = {}
                for mode, selector in policies.items():
                    evaluator = SelectionEvaluator(grammar, holder.panels, configs[mode])
                    episodes, rewards = [], []
                    for episode in range(4):
                        seed_all(seed_number("strict_reward", year, half, pool, episode))
                        with torch.no_grad():
                            rows, _, utility, _ = select_members(selector, observation, evaluator, roster, contribution_ids=())
                        episodes.append(rows)
                        rewards.append(utility.get("portfolio_reward", 0.))
                    updates = selector.learn(episodes, rng_for("strict_reward_update", year, half, pool))
                    traces[mode] = dict(steps=updates["optimizer_steps"], average_trading_reward=mean(rewards))
                evidence.append(dict(year=year, half=half, pool=pool, last_label=calendar["feedback"]["label_end"],
                                     count=observation.maximum, traces=traces))
        print("paired training", year, "shared windows", len(evidence), flush=True)
    if not previous:
        mining.save_torch(artifact, {name: selector.policy.state_dict() for name, selector in policies.items()})
        mining.save_json(artifact.with_name("training.json"), evidence)
    all_results = {}
    with torch.inference_mode():
        for year in TESTING:
            all_results[year] = {}
            for pool, market in markets.items():
                holder, roster, calendar, first, last = candidate_book(market, grammar, configs["ic"], library, year, 2)
                observation = holder.observation(roster, None)
                picked = {mode: select_members(selector, observation, holder, roster, segment="validation",
                                              deterministic=True, contribution_ids=())[1]
                          for mode, selector in policies.items()}
                picked["rank"] = tuple(sorted(range(len(roster)), key=lambda i: -observation.features[i][1])[:observation.maximum])
                random = rng_for("strict_reward_matched_random", year, pool)
                controls = [random.sample(range(len(roster)), observation.maximum) for _ in range(12)]
                execution, index = market.execution(first, last)

                def score(ids):
                    _, signal = factor_signals(market, grammar, [roster[i] for i in ids], first, last)
                    return {cost: trade(execution, index, signal, 10, fee)
                            for cost, fee in (("standard", BOOK), ("stress", DOUBLE_COST))}

                stats = {mode: score(ids) for mode, ids in picked.items()}
                stats["matched_random"] = averaged([score(ids) for ids in controls])
                all_results[year][pool] = dict(count=observation.maximum, asof=calendar["validation"]["label_end"],
                    period=market.calendar(first, last), actions=picked, results=stats)
                print(year, pool, {key: round(100. * value["standard"]["net_return"], 2)
                                   for key, value in stats.items()}, flush=True)
    mining.save_json(root / "reward_ablation" / "summary.json",
                     dict(training_years=list(TRAINING), training_windows=4 * len(TRAINING),
                          training=evidence, tests=all_results))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    run(parser.parse_args().root)
