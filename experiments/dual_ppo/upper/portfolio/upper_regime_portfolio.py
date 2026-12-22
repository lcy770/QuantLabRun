"""Test monthly factor selection with causal regime estimates and an explicit cash decision."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
import torch

from experiments.dual_ppo.upper.count.upper_cardinality_trial import BOOK, DOUBLE_COST, RISK, RISK_TOLERANCE, mining, portfolio_curve
from experiments.dual_ppo.upper.execution.upper_execution_ablation import Industries
from experiments.dual_ppo.upper.rolling.upper_monthly_books import BOOKS, GROUPS, NAMES, POOLS, ROOT, choices
from experiments.dual_ppo.upper.rolling.upper_monthly_policy import FIRST_TEST, LAST_YEAR, REFERENCE, TREND, Simulation, metric, records

MODES = ("equal", "trend", "gated_equal", "gated_trend", "state_subset", "state_ensemble")
CONTROLS = MODES[:4]
NEIGHBORS = 24
MINIMUM = 16
BUFFER = 20


class Benchmarks:
    def __init__(self):
        self.indices, parts = {}, []
        for name in POOLS:
            raw = pd.read_parquet(ROOT / "var" / name / "benchmark" / "total_return_official.parquet", columns=["trade_date", "close"])
            price = raw.set_index(pd.to_datetime(raw.trade_date)).close.astype(float).sort_index()
            self.indices[name] = price
            log = np.log(price)
            columns = [log.diff(day).rename(f"{name}_{day}") for day in (5, 20, 60, 120)]
            columns.extend((log.diff().rolling(20).std().rename(f"{name}_vol"),
                            (price / price.rolling(60).max() - 1.).rename(f"{name}_dd")))
            parts.extend(columns)
        self.context = pd.concat(parts, axis=1)

    def state(self, pool, date):
        features = self.context.loc[pd.Timestamp(date)]
        local = np.array([features[f"{pool}_{k}"] for k in (5, 20, 60, 120, "vol", "dd")], dtype=float)
        other = next(name for name in POOLS if name != pool)
        spread = local[[1, 2]] - features[[f"{other}_20", f"{other}_60"]].to_numpy()
        return np.r_[local, spread, local[1] - local[2] / 3]

    def gross(self, pool, first, last):
        prices = self.indices[pool]
        return prices.loc[last] / prices.loc[first]


class RegimeHistory:
    def __init__(self, dataset, indexes):
        self.indices, self.cases = indexes, {}
        for name, events in dataset.items():
            valid = []
            for event in events:
                state = indexes.state(name, event["date"])
                if not np.isfinite(state).all():
                    continue
                base = indexes.gross(name, event["date"], event["maturity"])
                labels = {style: np.column_stack((np.log(np.maximum(1e-9, np.minimum(values[:, 0], values[:, 1]) + 1) * base), values[:, 2]))
                          for style, values in event["results"].items()}
                valid.append((event["maturity"], state, labels))
            self.cases[name] = valid

    def weighted(self, pool, date, style):
        today = self.indices.state(pool, date)
        # Combine the same pool with matched out-of-time examples from the other pool.
        cases = [(other == pool, data) for other in POOLS for data in self.cases[other] if data[0] < date]
        if len(cases) < MINIMUM or not np.isfinite(today).all():
            return np.zeros(len(GROUPS)), np.zeros(len(GROUPS)), np.zeros(len(GROUPS))
        history = np.stack([item[1] for _, item in cases])
        scale = np.maximum(history.std(0), [.01, .02, .04, .06, .004, .02, .02, .03, .03])
        distance = ((history - today) / scale).clip(-4, 4)
        weight = 1. / (1. + np.square(distance).mean(1))**2
        age = np.array([(pd.Timestamp(date) - pd.Timestamp(data[0])).days for _, data in cases])
        weight *= np.exp(-age / 1800.) * np.array([1. if same else .55 for same, _ in cases])
        order = np.argsort(-weight, kind="stable")[:NEIGHBORS]
        payouts = np.stack([cases[index][1][2][style] for index in order])
        probability = weight[order] / weight[order].sum()
        active = np.average(payouts[:, :, 0], weights=probability, axis=0)
        loss = np.average(np.minimum(payouts[:, :, 0], 0.), weights=probability, axis=0)
        drawdown = np.average(payouts[:, :, 1], weights=probability, axis=0)
        return active, loss, drawdown


def budget_from_index(state):
    short, medium, long = state[:3]
    if long < 0. and medium < 0.:
        return 0. if short < 0. else .5
    return .5 if medium < 0. else 1.


def select(mode, style, pool, date, history, signals):
    if mode in CONTROLS:
        index = TREND if mode.endswith("trend") else REFERENCE
        budget = budget_from_index(history.indices.state(pool, date)) if mode.startswith("gated") else 1.
        return signals[index], budget, [index]
    expected, downside, drawdown = history.weighted(pool, date, style)
    conservative = expected + .35 * downside + .20 * drawdown
    # Concentration is evaluated on absolute stressed payoffs and stock-state drawdowns.
    ranking = np.argsort(-conservative, kind="stable")
    candidate = int(ranking[0])
    if mode == "state_subset":
        actions = [candidate]
    else:
        actions = []
        for index in ranking:
            if all(len(set(GROUPS[index]) & set(GROUPS[used])) / len(set(GROUPS[index]) | set(GROUPS[used])) <= .8
                   for used in actions):
                actions.append(int(index))
            if len(actions) == 4:
                break
    weights = np.exp(np.clip((conservative[actions] - conservative[candidate]) / .006, -20., 0.))
    weights /= weights.sum()
    edge = float(expected[actions] @ weights)
    risk = float(conservative[actions] @ weights)
    budget = 1. if risk > .004 else .5 if edge > .002 else 0.
    values = signals[actions]
    valid = np.isfinite(values)
    mass = np.sum(valid * weights[:, None], axis=0)
    combined = np.sum(np.where(valid, values, 0.) * weights[:, None], axis=0)
    return np.divide(combined, mass, out=np.full(combined.shape, np.nan), where=mass > 0), budget, actions


def evaluate(book, history, pool, mode, style, stress):
    matrix = np.full(book.shape, np.nan)
    risk = np.ones(book.shape[0])
    log = []
    for offset, date, regime, member, cap, sectors, groups in book.events:
        ranking, exposure, actions = select(mode, style, pool, date, history, groups)
        risk[offset] = exposure
        if style == "top50":
            matrix[offset] = ranking
        else:
            keep = choices(ranking, cap, member, sectors, style)
            matrix[offset, keep] = ranking[keep]
        log.append(dict(date=date, exposure=float(exposure), groups=[[NAMES[index] for index in GROUPS[group]] for group in actions]))
    settings = dict(DOUBLE_COST if stress else BOOK)
    if style == "top50":
        settings["hold_buffer"] = BUFFER
    result = portfolio_curve(book.execution, matrix, settings, exposure=risk)
    relative = (1. + result["net_return"]) / book.index[-1]
    drawdown = min(book.index / np.maximum.accumulate(book.index) - 1.)
    result.update(relative_excess=float(relative - 1.), active_log_return=float(np.log(relative)),
                  excess_drawdown=float(max(0., drawdown - result["maximum_drawdown"])), exposure=mean(row["exposure"] for row in log))
    return result, log


def stripped(result):
    return {key: value for key, value in result.items() if key != "daily"}


def utility(score):
    return np.log1p(score["net_return"]) + RISK * score["maximum_drawdown"]


def run(output):
    torch.set_num_threads(1)
    indexes = Benchmarks()
    history = RegimeHistory(records(output), indexes)
    source = Industries()
    for year in range(FIRST_TEST, LAST_YEAR + 1):
        validation, tests, locks = {}, {}, {}
        for pool in POOLS:
            before = Simulation(pool, year, 1, source)
            validation[pool] = {style: {} for style in BOOKS}
            for style, mode in product(BOOKS, MODES):
                validation[pool][style][mode] = {
                    fee: stripped(evaluate(before, history, pool, mode, style, stress)[0])
                    for fee, stress in (("standard", False), ("stress", True))
                }
            style, baseline = max(product(BOOKS, CONTROLS), key=lambda pair: mean(utility(val)
                                  for val in validation[pool][pair[0]][pair[1]].values()))
            locks[pool] = {"style": style, "baseline": baseline}
        mining.save_json(output / "regime-runs" / f"{year}-lock.json", locks)
        for pool in POOLS:
            after = Simulation(pool, year, 2, source)
            style, baseline = locks[pool]["style"], locks[pool]["baseline"]
            tests[pool] = {}
            for mode in MODES:
                standard, path = evaluate(after, history, pool, mode, style, False)
                stress, stress_path = evaluate(after, history, pool, mode, style, True)
                assert path == stress_path
                tests[pool][mode] = {"standard": standard, "stress": stress, "actions": path}
            for result in tests[pool].values():
                controls = tests[pool][baseline]
                a, b = result["standard"], controls["standard"]
                result["passed"] = bool(a["net_return"] > b["net_return"] + 1e-12
                                       and a["maximum_drawdown"] >= b["maximum_drawdown"] - RISK_TOLERANCE
                                       and utility(result["stress"]) > utility(controls["stress"]) + 1e-12)
            print("regime", year, pool, locks[pool],
                  {mode: [round(value["standard"]["net_return"], 4), round(value["standard"]["relative_excess"], 4)]
                   for mode, value in tests[pool].items()}, flush=True)
        mining.save_json(output / "regime-runs" / f"{year}.json", {"year": year, "locked": locks, "validation": validation, "test": tests})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.output)
