"""Audit whether the sampled combination menu hides upper-layer opportunities."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.dual_ppo.upper.count.upper_cardinality_trial import History, PortfolioBook, RISK_TOLERANCE, mining, read, rng_for
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import baseline, inputs, realized

CASES = ((2021, "csi500"), (2025, "csi500"))
EXTENDED_DRAWS = 48


@torch.inference_mode()
def audit(directory, checkpoint):
    torch.set_num_threads(1)
    config = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]
    grammar = mining.Grammar(**config["grammar"])
    output = {}
    for year, pool in CASES:
        record = inputs(directory, year, 2, pool)
        source = realized(directory, record)
        lock = read(directory / "experiments" / f"{year}-decision-lock.json")
        reference, reference2 = (baseline(source[fee], lock["baseline"]) for fee in ("standard", "stress"))
        roster = []
        for item in record["roster"]:
            tree = grammar.parse(item["formula"])
            if tree.id != item["id"]:
                raise ValueError("Menu formula did not reproduce")
            roster.append(SimpleNamespace(tree=tree, direction=item["direction"]))
        market = History(pool, config["lookback"])
        period = record["outcome_calendar"]
        first, last = market.bounds(period["start"], period["end"])
        book = PortfolioBook(market, grammar, SimpleNamespace(roster=roster), first, last)
        seen = set(tuple(group) for group in record["groups"])
        extended = dict.fromkeys(tuple(group) for group in record["groups"])
        random = rng_for("upper_menu_coverage_v1", year, pool)
        universe = range(len(roster))
        for _ in range(EXTENDED_DRAWS):
            permutation = random.sample(universe, len(roster))
            for size in range(1, len(roster) + 1):
                extended.setdefault(tuple(sorted(permutation[:size])), None)
        for size in (1, 2):
            for group in combinations(universe, size):
                extended.setdefault(group, None)
        ordinary, positive, robust = {}, [], []
        original_positive = sum(row["relative_excess"] > 0 for row in source["standard"]["groups"])
        for group in extended:
            ordinary[group] = now = book.score(group)
            if now["relative_excess"] <= 0.:
                continue
            doubled = book.score(group, True)
            positive.append(dict(size=len(group), group=group, standard=now, stress=doubled, original=group in seen))
            if (doubled["relative_excess"] > 0. and now["maximum_drawdown"] >= reference["maximum_drawdown"] - RISK_TOLERANCE
                    and doubled["maximum_drawdown"] >= reference2["maximum_drawdown"] - RISK_TOLERANCE):
                robust.append(positive[-1])
        top = max(ordinary, key=lambda group: ordinary[group]["relative_excess"])
        output[record["id"]] = {"original": len(seen), "original_positive": original_positive,
                                 "expanded": len(extended), "positive": len(positive), "risk_and_cost_positive": len(robust),
                                 "top": ordinary[top], "top_size": len(top),
                                 "positive_examples": sorted(positive, key=lambda row: -row["standard"]["relative_excess"])[:10]}
        print(record["id"], len(seen), original_positive, len(extended), len(positive), len(robust),
              round(ordinary[top]["relative_excess"], 5), flush=True)
    mining.save_json(directory / "menu-coverage.json", output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    audit(args.directory, args.checkpoint)
