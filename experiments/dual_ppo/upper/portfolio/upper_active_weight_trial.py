"""Match Top50 sector weights and train a tail-focused upper factor combination."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments.dual_ppo.upper.count.upper_cardinality_trial import BOOK, DOUBLE_COST, RISK, RISK_TOLERANCE, mining, portfolio_curve, read
from experiments.dual_ppo.upper.execution.upper_execution_ablation import Industries, bins, compute_proxy, strata
from experiments.dual_ppo.upper.rolling.upper_monthly_books import FIRST_YEAR, HOLD, LAST_YEAR, NAMES, POOLS, choices, combine, history_for, period_bounds, sleeve_scores
from experiments.dual_ppo.upper.portfolio.upper_stock_ranker import FREQUENCY, targets, xsection

FIRST_TEST = 2020
MODES = ("equal", "trend", "linear", "tail", "tail_market")
STYLES = ("top50", "strata_equal", "strata_weighted")


def collect(market, year):
    first, last = market.bounds(f"{year}-01-01", f"{year}-12-31")
    result = {"labels": [], "tail": None, "tail_market": None}
    for index in range(first, last - HOLD, FREQUENCY):
        valid, outcome = targets(market, index)
        if valid.sum() < 100:
            continue
        raw, rich, _ = xsection(market, index)
        result["labels"].append(str(market.dates[index + HOLD + 1]))
        payoff = outcome[valid]
        high, low = np.quantile(payoff, [.82, .18])
        label = (payoff >= high).astype(float) - .50 * (payoff <= low)
        label -= label.mean()
        for method, design in (("tail", raw), ("tail_market", rich)):
            x = design[valid]
            xx, xy = x.T @ x / len(x), x.T @ label / len(x)
            if result[method] is None:
                result[method] = [xx, xy]
            else:
                result[method][0] += xx
                result[method][1] += xy
    if len(result["labels"]) < 15:
        raise ValueError("No adequate stock-tail training labels")
    return result


def estimate(rows):
    fits = {}
    count = sum(len(row["labels"]) for row in rows)
    for mode, penalty in (("tail", 5.), ("tail_market", 16.)):
        xx = sum(np.asarray(row[mode][0]) for row in rows)
        xy = sum(np.asarray(row[mode][1]) for row in rows)
        scale = np.sqrt(np.diag(xx) / count)
        scale[scale < 1e-8] = 1.
        covariance = xx / scale[:, None] / scale[None, :]
        fits[mode] = np.linalg.solve(covariance + penalty * np.eye(len(scale)), xy / scale) / scale
    return fits


def weights_for(ranking, member, cap, sectors, style):
    n = BOOK["top_k"]
    proxy = compute_proxy(cap, member)
    size = bins(cap, member, 3).astype(str)
    groups = np.char.add(np.char.add(sectors, "-"), size)
    weights = np.zeros(len(ranking))
    if style == "top50":
        selected = choices(ranking, cap, member, sectors, "top50")
    else:
        selected = strata(ranking, groups, proxy, n)
    weights[selected] = 1. / n
    if style == "strata_weighted" and len(selected):
        _, labels = np.unique(groups, return_inverse=True)
        mass = np.bincount(labels, weights=proxy)
        count = np.bincount(labels[selected], minlength=len(mass))
        present = mass[count > 0].sum()
        if present:
            adjusted = mass[labels[selected]] / count[labels[selected]] / present
            # Shrink towards equal weights so sparse industry cells cannot dominate the book.
            weights[selected] = .50 / n + .50 * adjusted
            too_large = weights > .04
            while too_large.any():
                room = (weights > 0.) & (weights < .04)
                surplus = (weights[too_large] - .04).sum()
                weights[too_large] = .04
                if not room.any() or surplus < 1e-12:
                    break
                weights[room] += surplus * weights[room] / weights[room].sum()
                too_large = weights > .040000000001
    return weights


class Trades:
    def __init__(self, market, year, half, industries, models):
        first, last = period_bounds(market, year, half)
        self.execution, self.index = market.execution(first, last, opening_only=True)
        self.period = market.calendar(first, last)
        self.shape = market.member[first:last + 1].shape
        self.events = []
        for index in range(first, last, HOLD):
            base, rich, member = xsection(market, index)
            risk_cap = market.panel._arrays["log_floatcap"][index - 1]
            sector = industries.at(market.panel.stock_ids, market.dates[index])
            sleeves = sleeve_scores(market, index)
            forecasts = {"equal": combine(sleeves), "trend": sleeves[NAMES.index("trend")]}
            forecasts.update({name: np.where(member, (rich if name == "tail_market" else base) @ weights, np.nan)
                              for name, weights in models.items()})
            self.events.append((index - first, member, risk_cap, sector, forecasts))

    def run(self, mode, style, stress=False):
        signal = np.full(self.shape, np.nan)
        weights = np.zeros(self.shape)
        for day, member, cap, industry, forecasts in self.events:
            selection = forecasts[mode]
            signal[day] = selection
            weights[day] = weights_for(selection, member, cap, industry, style)
        result = portfolio_curve(self.execution, signal, DOUBLE_COST if stress else BOOK, target_weights=weights)
        result.pop("daily")
        result["relative_excess"] = float((1. + result["net_return"]) / self.index[-1] - 1.)
        return result


def objective(row):
    return np.log1p(row["net_return"]) + RISK * row["maximum_drawdown"]


def run(output):
    torch.set_num_threads(1)
    industries = Industries()
    cached = {pool: history_for(pool, FIRST_YEAR) for pool in POOLS}
    past = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        if year >= FIRST_TEST:
            before = torch.load(output / "stock-ranks" / f"{year}-weights.pt", map_location="cpu", weights_only=True)
            models = {"linear": before["weights"]["linear"].numpy(), **estimate(past)}
            cutoff = max(label for book in past for label in book["labels"])
            assert cutoff < f"{year}-01-01"
            validation, test, locks = {}, {}, {}
            for pool in POOLS:
                market = history_for(pool, year)
                book = Trades(market, year, 1, industries, models)
                validation[pool] = {style: {} for style in STYLES}
                for style, mode in product(STYLES, MODES):
                    validation[pool][style][mode] = {"standard": book.run(mode, style), "stress": book.run(mode, style, True)}
                style, comparator = max(product(STYLES, MODES[:2]), key=lambda pair: mean(objective(result)
                                                                        for result in validation[pool][pair[0]][pair[1]].values()))
                locks[pool] = {"style": style, "baseline": comparator}
            mining.save_torch(output / "active-weight-runs" / f"{year}-weights.pt", {"cutoff": cutoff, "locks": locks,
                             "weights": {key: torch.from_numpy(value) for key, value in models.items()}})
            for pool in POOLS:
                lock = locks[pool]
                book = Trades(history_for(pool, year), year, 2, industries, models)
                test[pool] = {mode: {"standard": book.run(mode, lock["style"]), "stress": book.run(mode, lock["style"], True)} for mode in MODES}
                reference = test[pool][lock["baseline"]]
                for result in test[pool].values():
                    normal = result["standard"]
                    result["passed"] = bool(normal["net_return"] > reference["standard"]["net_return"] + 1e-12
                                            and normal["maximum_drawdown"] >= reference["standard"]["maximum_drawdown"] - RISK_TOLERANCE
                                            and normal["fill_ratio"] >= .9 and objective(result["stress"]) > objective(reference["stress"]) + 1e-12)
                print(year, pool, lock, {mode: round(result["standard"]["relative_excess"], 4)
                                         for mode, result in test[pool].items()}, flush=True)
            mining.save_json(output / "active-weight-runs" / f"{year}.json", {"cutoff": cutoff, "locked": locks, "validation": validation,
                                                                            "test": test})
        if year == LAST_YEAR:
            break
        for pool in POOLS:
            path = output / "tail-stats" / f"{year}-{pool}.json"
            if not path.is_file():
                mining.save_json(path, collect(cached[pool], year))
            past.append(read(path))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.output)
