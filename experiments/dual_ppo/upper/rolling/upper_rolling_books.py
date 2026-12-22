"""Prepare separately stored as-of observations and realized portfolio outcomes."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from experiments.dual_ppo.upper.portfolio_book import BOOK, GATES, POOLS, History, PortfolioBook, make_menu, mining, read, rng_for

FIRST_YEAR = 2016
LAST_YEAR = 2025
PREVIOUS_SESSIONS = 82


def book_id(year, half, pool):
    return f"{year}H{half}-{pool}"


@torch.inference_mode()
def prepare(checkpoint, output, start=FIRST_YEAR, end=LAST_YEAR, *, aligned_recent=False,
            invariant_formulas=False, without_valuation=False, raw_catalogue_budget=0):
    torch.set_num_threads(1)
    config = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]
    config.update(device="cpu", signal_cache_size=24)
    config["reward"]["thresholds"] = list(GATES.values())
    grammar = mining.Grammar(**config["grammar"])
    kernel = mining.create_generator("random_edit", grammar, config).kernel
    rng, seen, bank = rng_for("rolling_upper_structures_v1"), set(), []
    for _ in range(96):
        tree = grammar.sample(rng, exclude=seen)
        seen.add(tree.id)
        bank.append(tree)
    eligible = None
    without_valuation = without_valuation or raw_catalogue_budget > 0
    if invariant_formulas or without_valuation:
        from experiments.dual_ppo.upper.data.upper_basis_invariant import independent_of_valuation, invariant, starting_formulas
        bank = starting_formulas(grammar)
        eligible = independent_of_valuation if without_valuation else invariant
    if raw_catalogue_budget:
        from experiments.dual_ppo.upper.diagnostics.upper_unscreened_bank_trial import candidate_rank, unlabelled
        raw_bank = unlabelled(grammar)
        mining.save_json(output / "raw-expression-catalogue.json",
                         [dict(category=family, id=tree.id, expression=tree.text()) for family, tree in raw_bank])
    for year in range(start, end + 1):
        if year == 2026:
            from experiments.dual_ppo.upper.rolling.upper_monthly_books import RecentHistory
            markets = {name: RecentHistory(name, config["lookback"], aligned=aligned_recent) for name in POOLS}
        else:
            markets = {name: History(name, config["lookback"]) for name in POOLS}
        for half, mmdd in enumerate((("01-01", "06-30"), ("07-01", "12-31")), start=1):
            for name, market in markets.items():
                identifier = book_id(year, half, name)
                inputs_path = output / "inputs" / f"{identifier}.json"
                outcomes_path = output / "outcomes" / f"{identifier}.json"
                if inputs_path.is_file() and outcomes_path.is_file():
                    stored = read(inputs_path)
                    if (stored.get("without_valuation", False) != without_valuation
                            or stored.get("raw_catalogue_budget", 0) != raw_catalogue_budget):
                        raise ValueError("The resumed book has different candidate rules. Use a separate output directory.")
                    continue
                first, last = market.bounds(*(f"{year}-{value}" for value in mmdd))
                diagnostics, group_rng, roster_factory = {}, None, None
                if raw_catalogue_budget:
                    identity = (year, name) if half == 2 else (year, name, half)
                    group_rng = rng_for("raw_bank_combinations", *identity)

                    def roster_factory(evaluator):
                        roster, evidence, steps = candidate_rank(evaluator, raw_bank, identity, raw_catalogue_budget)
                        diagnostics.update(evidence=evidence, stages=steps)
                        return roster

                menu = make_menu(market, grammar, config, kernel, bank, first, last, eligible=eligible,
                                 roster_factory=roster_factory, group_rng=group_rng)
                full = tuple(range(len(menu.roster)))
                # Store the same as-of candidate menu for all selectors.
                inputs = menu.serialized()
                prior_first = first - PREVIOUS_SESSIONS
                if np.datetime64(menu.windows["fit"]["label_end"]) >= market.dates[prior_first]:
                    raise ValueError("Fit direction is not mature at the prior simulated entry")
                prior = PortfolioBook(market, grammar, menu, prior_first, first - 1)
                baseline = prior.score(full)
                observed = []
                for members in menu.groups:
                    row = prior.score(members)
                    observed.append([row["active_log_return"], row["maximum_drawdown"], row["turnover"], row["fill_ratio"],
                                     row["active_log_return"] - baseline["active_log_return"],
                                     row["maximum_drawdown"] - baseline["maximum_drawdown"]])
                inputs.update(id=identifier, year=year, half=half, pool=name,
                              prior=observed, outcome_calendar=market.calendar(first, last),
                              observation_calendar=market.calendar(prior_first, first - 1),
                              known_cost=BOOK, full_action=menu.blocks[len(full)][0],
                              invariant_formulas=invariant_formulas or without_valuation, without_valuation=without_valuation,
                              raw_catalogue_budget=raw_catalogue_budget, roster_diagnostics=diagnostics)
                mining.save_json(inputs_path, inputs)
                # The reader that scores the candidate menu never receives this file until its decisions are locked.
                performance = PortfolioBook(market, grammar, menu, first, last)
                metrics = {}
                for label, stress in (("standard", False), ("stress", True)):
                    metrics[label] = {"groups": [performance.score(group, stress) for group in menu.groups],
                                      "historical_ic": {size: performance.score(ids, stress)
                                                        for size, ids in menu.ic.items() if size in (5, 10, 15)},
                                      "full": performance.score(full, stress)}
                mining.save_json(outcomes_path, {"id": identifier, **metrics})
                print(identifier, "roster", len(full), "groups", len(menu.groups), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, choices=range(FIRST_YEAR, 2027), default=FIRST_YEAR)
    parser.add_argument("--end", type=int, choices=range(FIRST_YEAR, 2027), default=LAST_YEAR)
    parser.add_argument("--aligned-recent", action="store_true")
    parser.add_argument("--invariant-formulas", action="store_true")
    parser.add_argument("--without-valuation", action="store_true")
    parser.add_argument("--raw-catalogue-budget", type=int, default=0)
    args = parser.parse_args()
    if args.raw_catalogue_budget < 0:
        parser.error("raw catalogue budget cannot be negative")
    prepare(args.checkpoint, args.output, args.start, args.end, aligned_recent=args.aligned_recent,
            invariant_formulas=args.invariant_formulas, without_valuation=args.without_valuation,
            raw_catalogue_budget=args.raw_catalogue_budget)
