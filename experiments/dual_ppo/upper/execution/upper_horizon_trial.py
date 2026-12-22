"""Separate the effect of stock label horizons from the rebalance interval."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
import torch

from experiments.dual_ppo.upper.portfolio_book import BOOK, DOUBLE_COST, POOLS, RISK, History, mining, portfolio_curve
from experiments.dual_ppo.upper.portfolio.upper_factor_weight_trial import METRICS, beats
from experiments.dual_ppo.upper.rolling.upper_monthly_books import FIRST_YEAR, LAST_YEAR, NAMES, RecentHistory, choices, combine, period_bounds, rank, safe_ratio, sleeve_scores
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import FIRST_TEST
from experiments.dual_ppo.upper.portfolio.upper_stock_ranker import xsection

HORIZONS = (5, 10, 20)
CADENCES = (5, 10, 20)
BASELINES = ("equal", "trend", "linear20")
METHODS = (*BASELINES, "linear5", "linear10", "multi")
STYLE = "size"


def lock_score(result):
    return min(row["active_log_return"] - RISK * row["excess_drawdown"] for row in result.values())


def yearly_moments(market, year):
    first, last = market.bounds(f"{year}-01-01", f"{year}-12-31")
    opening = market.panel._arrays["open"]
    xx, xy = None, None
    samples = []
    for day in range(first, last - max(HORIZONS), min(CADENCES)):
        signals, _, member = xsection(market, day)
        targets = np.column_stack([safe_ratio(opening[day + duration + 1], opening[day + 1])
                                   for duration in HORIZONS])
        # The same stocks and signal dates feed every model, including the 20-session control.
        known = member & np.isfinite(targets).all(axis=1)
        if known.sum() < 100:
            continue
        training = signals[known]
        returns = targets[known]
        bottom, top = np.quantile(returns, [.10, .90], axis=0)
        standardized = np.clip((returns - np.median(returns, axis=0)) / np.maximum(top - bottom, .02), -1.5, 1.5)
        gram = training.T @ training / len(returns)
        response = training.T @ standardized / len(returns)
        xx = gram if xx is None else xx + gram
        xy = response if xy is None else xy + response
        maturity = str(market.dates[day + max(HORIZONS) + 1])
        assert maturity <= f"{year}-12-31"
        samples.append((str(market.dates[day]), maturity, int(known.sum())))
    if len(samples) < 30:
        raise ValueError(f"Insufficient matched target dates for {market.name} {year}")
    return xx, xy, samples


def fit(history):
    xx = sum(book[0] for book in history)
    xy = sum(book[1] for book in history)
    scales = np.sqrt(np.diag(xx) / sum(len(book[2]) for book in history))
    scales[scales < 1e-7] = 1.
    correlation = xx / scales[:, None] / scales[None, :]
    return np.linalg.solve(correlation + 8. * np.eye(len(scales)), xy / scales[:, None]) / scales[:, None]


class Basket:
    def __init__(self, market, year, half, weights):
        first, last = period_bounds(market, year, half)
        self.period = market.calendar(first, last)
        self.execution, self.benchmark = market.execution(first, last, opening_only=True)
        self.benchmark_dd = np.min(self.benchmark / np.maximum.accumulate(self.benchmark) - 1.)
        self.shape = market.member[first:last + 1].shape
        self.signals = {name: np.full(self.shape, np.nan) for name in METHODS}
        cap = market.panel._arrays["log_floatcap"]
        for day in range(first, last, min(CADENCES)):
            factors, _, member = xsection(market, day)
            scores = factors @ weights
            ranks = [rank(vector, member) for vector in scores.T]
            observed = sleeve_scores(market, day)
            vectors = dict(zip((f"linear{size}" for size in HORIZONS), ranks, strict=True))
            vectors.update(equal=combine(observed), trend=observed[NAMES.index("trend")], multi=combine(ranks))
            for mode, vector in vectors.items():
                selected = choices(vector, cap[day - 1], member, None, STYLE)
                self.signals[mode][day - first, selected] = vector[selected]

    def result(self, name, cadence, fee):
        settings = dict(fee, rebalance_days=cadence)
        result = portfolio_curve(self.execution, self.signals[name], settings)
        ratio = (1. + result["net_return"]) / self.benchmark[-1]
        result.update(relative_excess=float(ratio - 1.), active_log_return=float(np.log(ratio)),
                      excess_drawdown=float(max(0., self.benchmark_dd - result["maximum_drawdown"])))
        return {name: result[name] for name in METRICS}

    def grid(self):
        return {(name, cadence): {cost: self.result(name, cadence, fee)
                                  for cost, fee in (("standard", BOOK), ("stress", DOUBLE_COST))}
                for name, cadence in product(METHODS, CADENCES)}


def stringify(grid):
    return {f"{name}-{days}": value for (name, days), value in grid.items()}


@torch.inference_mode()
def run(output, start, end):
    torch.set_num_threads(1)
    markets = {pool: History(pool, 126) for pool in POOLS}
    previous = []
    for year in range(FIRST_YEAR, end + 1):
        target = output / f"{year}.json"
        if year >= start and not target.is_file():
            scope = dict(latest_training_target=max(row[1] for book in previous for row in book[2]),
                         training_dates=sum(len(book[2]) for book in previous),
                         training_stock_observations=sum(row[2] for book in previous for row in book[2]),
                         horizon_sessions=HORIZONS, rebalance_sessions=CADENCES, top50_allocation=STYLE)
            assert scope["latest_training_target"] < f"{year}-01-01"
            weights = fit(previous)
            test, validation, locks = {}, {}, {}
            for pool in POOLS:
                market = markets[pool] if year < 2026 else RecentHistory(pool, 126, aligned=True)
                first = Basket(market, year, 1, weights)
                h1 = first.grid()
                simple = max(product(BASELINES, CADENCES), key=lambda arm: lock_score(h1[arm]))
                variants = ("linear5", "linear10", "multi")
                selected = max(product(variants, CADENCES), key=lambda arm: lock_score(h1[arm]))
                locks[pool] = dict(validation=first.period, simple=simple, selected=selected)
                validation[pool] = stringify(h1)
                del first
            mining.save_json(output / f"{year}-lock.json", dict(scope=scope, locks=locks, weights=weights))
            for pool in POOLS:
                market = markets[pool] if year < 2026 else RecentHistory(pool, 126, aligned=True)
                after = Basket(market, year, 2, weights)
                assert locks[pool]["validation"]["end"] < after.period["start"]
                h2 = after.grid()
                candidate, cadence = locks[pool]["selected"]
                simple = tuple(locks[pool]["simple"])
                chosen = h2[(candidate, cadence)]
                matched = h2[("linear20", cadence)]
                simple_pass, horizon_pass = beats(chosen, h2[simple]), beats(chosen, matched)
                test[pool] = dict(period=after.period, selected=chosen, matched_20d=matched, locked_baseline=h2[simple],
                                  pass_locked=simple_pass, pass_matched=horizon_pass, pass_both=simple_pass and horizon_pass,
                                  all_results=stringify(h2))
                print(year, pool, (candidate, cadence), "baseline", simple, "excess",
                      round(chosen["standard"]["relative_excess"] * 100, 2),
                      "net", round(chosen["standard"]["net_return"] * 100, 2), "passed", simple_pass and horizon_pass,
                      flush=True)
                del after, market
            mining.save_json(target, dict(year=year, scope=scope, locks=locks, validation=validation, test=test))
        if year < end:
            previous.extend(yearly_moments(markets[pool], year) for pool in POOLS)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, choices=range(FIRST_TEST, LAST_YEAR + 1), default=FIRST_TEST)
    parser.add_argument("--end", type=int, choices=range(FIRST_TEST, LAST_YEAR + 1), default=LAST_YEAR)
    args = parser.parse_args()
    run(args.output, args.start, args.end)
