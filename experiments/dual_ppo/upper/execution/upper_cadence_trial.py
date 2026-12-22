"""Test signal refresh cadence without changing the 20-session factor target."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments.dual_ppo.upper.portfolio.upper_active_weight_trial import objective, weights_for
from experiments.dual_ppo.upper.count.upper_cardinality_trial import BOOK, DOUBLE_COST, POOLS, RISK_TOLERANCE, mining, portfolio_curve, read
from experiments.dual_ppo.upper.execution.upper_execution_ablation import Industries
from experiments.dual_ppo.upper.rolling.upper_monthly_books import LAST_YEAR, NAMES, combine, history_for, period_bounds, sleeve_scores
from experiments.dual_ppo.upper.rolling.upper_monthly_policy import FIRST_TEST
from experiments.dual_ppo.upper.portfolio.upper_stock_ranker import xsection

CADENCE = (5, 10, 20)
BASELINES = ("equal", "trend")
MODELS = ("linear", "tail", "pool_blend")


class Tape:
    def __init__(self, year, half, pool, industry, weights):
        market = history_for(pool, year)
        first, last = period_bounds(market, year, half)
        self.period = market.calendar(first, last)
        self.execution, self.benchmark = market.execution(first, last, opening_only=True)
        self.shape = market.member[first:last + 1].shape
        self.steps = []
        for day in range(first, last, 5):
            f, _, member = xsection(market, day)
            cap = market.panel._arrays["log_floatcap"][day - 1]
            sector = industry.at(market.panel.stock_ids, market.dates[day])
            sleeve = sleeve_scores(market, day)
            observed = {name: np.where(member, f @ weights[name], np.nan) for name in MODELS[:2]}
            observed["equal"] = combine(sleeve)
            observed["trend"] = sleeve[NAMES.index("trend")]
            # The pointwise alpha and the supplied economic sleeves share the portfolio instead of switching wholesale.
            from experiments.dual_ppo.upper.rolling.upper_monthly_books import rank
            observed["pool_blend"] = combine([rank(observed["linear"], member), rank(observed["tail"], member), observed["equal"]])
            self.steps.append((day - first, member, cap, sector, observed))

    def score(self, mode, period, style, gross=False):
        signals = np.full(self.shape, np.nan)
        positions = np.zeros(self.shape)
        for offset, member, cap, industry, ranks in self.steps:
            if offset % period:
                continue
            vector = ranks[mode]
            signals[offset] = vector
            positions[offset] = weights_for(vector, member, cap, industry, style)
        settings = dict(DOUBLE_COST if gross else BOOK, rebalance_days=period)
        result = portfolio_curve(self.execution, signals, settings, target_weights=positions)
        result["relative_excess"] = float((1. + result["net_return"]) / self.benchmark[-1] - 1.)
        return result


def summarized(report):
    return {key: value for key, value in report.items() if key != "daily"}


def run(output):
    torch.set_num_threads(1)
    industries = Industries()
    for year in range(FIRST_TEST, LAST_YEAR + 1):
        path = output / "cadence-runs" / f"{year}.json"
        if path.is_file():
            continue
        fit = torch.load(output / "active-weight-runs" / f"{year}-weights.pt", map_location="cpu", weights_only=True)
        assert fit["cutoff"] < f"{year}-01-01"
        weights = {name: fit["weights"][name].numpy() for name in MODELS[:2]}
        validation, test, locks = {}, {}, {}
        for pool in POOLS:
            style = fit["locks"][pool]["style"]
            before = Tape(year, 1, pool, industries, weights)
            scores = {(name, duration): {"standard": summarized(before.score(name, duration, style)),
                                         "stress": summarized(before.score(name, duration, style, True))}
                      for name, duration in product((*BASELINES, *MODELS), CADENCE)}
            pinned = max(product(BASELINES, CADENCE), key=lambda parameters: mean(objective(row) for row in scores[parameters].values()))
            profiled = {name: max(CADENCE, key=lambda duration: mean(objective(row) for row in scores[(name, duration)].values()))
                        for name in MODELS}
            locks[pool] = {"style": style, "baseline": pinned[0], "baseline_cadence": pinned[1], "model_cadence": profiled}
            validation[pool] = {f"{name}-{duration}": values for (name, duration), values in scores.items()}
        mining.save_json(output / "cadence-runs" / f"{year}-lock.json", {"cutoff": fit["cutoff"], "locks": locks})
        for pool in POOLS:
            lock = locks[pool]
            after = Tape(year, 2, pool, industries, weights)
            trials = {(name, duration): {"standard": summarized(after.score(name, duration, lock["style"])),
                                         "stress": summarized(after.score(name, duration, lock["style"], True))}
                      for name, duration in product((*BASELINES, *MODELS), CADENCE)}
            benchmark = trials[(lock["baseline"], lock["baseline_cadence"])]
            test[pool] = dict(period=after.period, baseline=benchmark, alternatives={},
                              per_cadence={f"{name}-{duration}": row for (name, duration), row in trials.items()})
            for name, elapsed in lock["model_cadence"].items():
                row = trials[(name, elapsed)]
                normal, control = row["standard"], benchmark["standard"]
                passed = bool(normal["net_return"] > control["net_return"] + 1e-12
                              and normal["fill_ratio"] >= .90
                              and normal["maximum_drawdown"] >= control["maximum_drawdown"] - RISK_TOLERANCE
                              and objective(row["stress"]) > objective(benchmark["stress"]) + 1e-12)
                test[pool]["alternatives"][name] = dict(cadence=elapsed, passed=passed, **row)
            print("cadence", year, pool, lock, {name: round(value["standard"]["relative_excess"], 4)
                                                for name, value in test[pool]["alternatives"].items()}, flush=True)
        mining.save_json(path, {"year": year, "locks": locks, "validation": validation, "test": test})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.output)
