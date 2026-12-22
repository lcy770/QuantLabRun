"""Evaluate a completed clean-data model at the formula and portfolio levels."""
from argparse import ArgumentParser
import json
from pathlib import Path

import torch
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint

from experiments.dual_ppo.coverage_studies.strict_coverage_cadence import CADENCES, YEARS, CompleteHistory, accuracy, factor_signals, locked_candidates, trade
from experiments.dual_ppo.coverage_studies.strict_coverage_study import DEFAULT, HORIZON, POOLS
from experiments.dual_ppo.upper.portfolio_book import BOOK, DOUBLE_COST, mining, rng_for
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.comparison.generators import create_generator
from single_factor.hierarchical.comparison.selectors import create_selector
from single_factor.hierarchical.selection.config import load_selection_config
from single_factor.hierarchical.selection.search import StartBank, build_candidate_pool, select_members

CHECKPOINT = Path("seed_0/nodes/market_dual_ppo/checkpoint.pt")


@torch.inference_mode()
def run(root, result, protocol, output, years, attempts):
    torch.set_num_threads(1)
    config = load_selection_config(root / protocol / "config.json")
    config.update(device="cpu", signal_cache_size=22)
    grammar = Grammar(**config["grammar"])
    records = (root / "library" / "library.jsonl").read_bytes().splitlines()
    library = [grammar.validate(Node.from_dict(json.loads(line)["ast"])) for line in records]
    bank_ids = {item.id for item in library}
    checkpoint = load_checkpoint(root / result / CHECKPOINT, map_location="cpu")
    if checkpoint["state"]["phase"] != "complete":
        raise ValueError("Evaluate only a fully committed checkpoint")
    lower = create_generator("diffusion_ppo", grammar, config)
    upper = create_selector("upper_ppo", grammar, config)
    lower.policy.load_state_dict(checkpoint["generator"]["policy"])
    upper.policy.load_state_dict(checkpoint["selector"]["policy"])
    lower.policy.eval()
    upper.policy.eval()
    for year in years:
        for pool in POOLS:
            target = root / output / f"{year}-{pool}.json"
            if target.is_file():
                continue
            market = CompleteHistory(pool, root / "panels" / pool, config["lookback"])
            first, last = market.bounds(f"{year}-07-01", f"{year}-12-31")
            evaluator, windows = market.make(grammar, config, first, last, with_feedback=False)
            if windows["validation"]["label_end"] >= str(market.dates[first]):
                raise ValueError("The search window reaches a future return")
            background, _ = locked_candidates(market, grammar, config, library, year, 2, first, last)
            candidates, _, search = build_candidate_pool(lower, evaluator, StartBank(library), config,
                rng_for("strict_model_review", year, pool), 1., {"name": f"{year}-{pool}"}, attempts,
                f"review_{year}_{pool}", None, background=background)
            obs = evaluator.observation(candidates.candidates, None)
            if len(candidates.candidates) < 2:
                raise ValueError("The final replay did not return a matched candidate pool")
            picks = {mode: select_members(upper, obs, evaluator, candidates.candidates, segment="validation",
                                         method=mode, rng=rng_for("strict_model_random", year, pool),
                                         deterministic=True, contribution_ids=())[1]
                     for mode in ("upper_ppo", "quality", "random")}
            execution, index = market.execution(first, last)
            labels = market.bounded_slice(first, last - HORIZON - 1).target
            results = {}
            for mode, indices in picks.items():
                selected = [candidates.candidates[i] for i in indices]
                signals, combined = factor_signals(market, grammar, selected, first, last)
                individual = []
                for factor, signal in zip(selected, signals, strict=True):
                    individual.append(dict(id=factor.tree.id, formula=factor.tree.text(), direction=factor.direction,
                                           new=factor.tree.id not in bank_ids,
                                           quality=accuracy(signal[:len(labels)], labels),
                                           portfolio=trade(execution, index, signal, 10, BOOK)))
                results[mode] = dict(factor_count=len(selected), factors=individual,
                                     combination=accuracy(combined[:len(labels)], labels),
                                     portfolio={days: {name: trade(execution, index, combined, days, fees)
                                         for name, fees in (("standard", BOOK), ("stress", DOUBLE_COST))}
                                         for days in CADENCES})
            mining.save_json(target, dict(pool=pool, year=year, period=market.calendar(first, last), known=windows,
                              replay="historical development replay of the final checkpoint",
                              attempts=search["attempts"], results=results))
            print(year, pool, "reviewed", {key: row["factor_count"] for key, row in results.items()}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--result", default="train_trade_results")
    parser.add_argument("--protocol", default="train_trade_protocol")
    parser.add_argument("--output", default="model_review")
    parser.add_argument("--years", type=int, nargs="+", default=YEARS)
    parser.add_argument("--attempts", type=int, default=24)
    args = parser.parse_args()
    run(args.root, args.result, args.protocol, args.output, args.years, args.attempts)
