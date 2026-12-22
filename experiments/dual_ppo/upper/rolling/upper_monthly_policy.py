"""Train the upper policy on monthly episodes and test it using a continuous trade account."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments.dual_ppo.upper.count.upper_cardinality_trial import BOOK, DOUBLE_COST, RISK, RISK_TOLERANCE, Menu, menu_features, mining, portfolio_curve, read, train_policy
from experiments.dual_ppo.upper.execution.upper_execution_ablation import Industries
from experiments.dual_ppo.upper.policy.upper_full_information_trial import warm_start
from experiments.dual_ppo.upper.rolling.upper_monthly_books import BOOKS, FIRST_YEAR, GROUPS, HOLD, LAST_YEAR, MASK, NAMES, POOLS, choices, group_scores, history_for, period_bounds, sleeve_scores

FIRST_TEST = 2020
SEEDS = (0, 1, 2)
REFERENCE = len(GROUPS) - 1
MODES = ("equal", "trend", "trailing", "ridge", "warm", "ppo")
CONTROLS = MODES[:3]
TREND = GROUPS.index((NAMES.index("trend"),))
BLOCKS = {size: [index for index, item in enumerate(GROUPS) if len(item) == size] for size in range(1, len(NAMES) + 1)}


def records(directory):
    available = {name: [] for name in POOLS}
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        for half in (1, 2):
            for name in POOLS:
                item = read(directory / "monthly-books" / f"{year}H{half}-{name}.json")
                assert item["year"] == year and item["pool"] == name and item["half"] == half
                for event in item["events"]:
                    assert event["date"] < event["maturity"] <= item["period"]["end"]
                    event["results"] = {style: np.asarray(row) for style, row in event["results"].items()}
                    available[name].append(event)
    return available


def robust(payoffs):
    stressed = np.log1p(np.minimum(payoffs[:, 0], payoffs[:, 1]))
    risk = np.maximum(0., payoffs[REFERENCE, 2] - payoffs[:, 2])
    return stressed - stressed[REFERENCE] - RISK * risk


def features(known, pool, style, date, regimes):
    safe = [event for event in known[pool] if event["maturity"] < date]
    previous = [robust(event["results"][style]) for event in safe[-16:]]
    other_pool = next(name for name in POOLS if name != pool)
    other = [robust(event["results"][style]) for event in known[other_pool] if event["maturity"] < date][-12:]
    signals = []
    for length in (3, 6, 12):
        if previous:
            arr = np.stack(previous[-length:])
            signals.extend((arr.mean(0), arr.std(0), (arr > 0).mean(0)))
        else:
            signals.extend((np.zeros(len(GROUPS)),) * 3)
    signals.append(np.stack(other).mean(0) if other else np.zeros(len(GROUPS)))
    regime = np.asarray(regimes, dtype=float)
    rolling = np.stack(signals, axis=-1)
    state = np.column_stack((MASK, MASK.sum(1) / len(NAMES), rolling,
                             np.broadcast_to(regime, (len(GROUPS), len(regime))),
                             MASK * regime[0], MASK * regime[3], MASK * regime[6],
                             np.tile([float(style == kind) for kind in BOOKS], (len(GROUPS), 1))))
    if not np.isfinite(state).all():
        raise ValueError("Non-finite monthly state")
    return state


def relative_features(state):
    return state - state[REFERENCE]


def fit_ridge(x, rewards):
    centered = np.concatenate([relative_features(item) for item in x])
    scales = np.sqrt((centered**2).mean(0))
    scales[scales < 1e-8] = 1.
    centered /= scales
    labels = np.concatenate(rewards)
    model = np.linalg.solve(centered.T @ centered + 50. * np.eye(centered.shape[1]), centered.T @ labels)
    return scales, model


def fit(known, year):
    cutoff = f"{year}-01-01"
    x, y, calendar = [], [], []
    for name, events in known.items():
        for event in events:
            if event["maturity"] >= cutoff or event["date"] < "2016-07-01":
                continue
            calendar.append({"pool": name, "date": event["date"], "maturity": event["maturity"]})
            for style in BOOKS:
                x.append(features(known, name, style, event["date"], event["regimes"]))
                y.append(robust(event["results"][style]))
    if len(calendar) < 55:
        raise ValueError("Insufficient number of mature monthly episodes")
    X = np.concatenate(x)
    spread = X.std(0)
    spread[spread < 1e-8] = 1.
    normalization = (X.mean(0), spread)
    ranker = fit_ridge(x, y)
    entries = [(Menu([], GROUPS, BLOCKS, {}, inputs, {}), [{"active_log_return": row, "excess_drawdown": 0.} for row in outcome])
               for inputs, outcome in zip(x, y, strict=True)]
    warm, ppo, traces = [], [], []
    for seed in SEEDS:
        pre, loss = warm_start(entries, normalization, seed)
        new, trace = train_policy(entries, normalization, seed, 0., initial_weights=pre.state_dict(), steps=48)
        warm.append(pre)
        ppo.append(new)
        traces.append(dict(seed=seed, pretrain=loss, ppo=trace))
    return dict(ranker=ranker, normal=normalization, warm=warm, ppo=ppo), calendar, traces


def pick(state, models, mode):
    if mode == "equal":
        return REFERENCE
    if mode == "trend":
        return TREND
    if mode == "trailing":
        return int(np.argmax(state[:, 8 + 3] - .25 * state[:, 8 + 4]))
    if mode == "ridge":
        scale, weight = models["ranker"]
        return int(np.argmax(relative_features(state) / scale @ weight))
    menu = Menu([], GROUPS, BLOCKS, {}, state, {})
    packed = menu_features(menu, models["normal"])
    with torch.no_grad():
        probability = torch.stack([policy.distribution(packed)[0].probs for policy in models[mode]]).mean(0).numpy()
    size = max(BLOCKS, key=lambda k: float(probability[BLOCKS[k]].sum()))
    return max(BLOCKS[size], key=lambda index: probability[index])


class Simulation:
    def __init__(self, pool, year, half, industries):
        market = history_for(pool, year)
        first, last = period_bounds(market, year, half)
        self.execution, self.index = market.execution(first, last, opening_only=True)
        self.period = market.calendar(first, last)
        self.shape = market.member[first:last + 1].shape
        self.events = []
        for index in range(first, last, HOLD):
            day = market.dates[index]
            sector = industries.at(market.panel.stock_ids, day)
            cap = market.panel._arrays["log_floatcap"][index - 1]
            self.events.append((index - first, str(day), market.market[index], market.member[index], cap, sector,
                                group_scores(sleeve_scores(market, index))))

    def selection(self, pool, style, mode, known, models):
        signal = np.full(self.shape, np.nan)
        decisions = []
        for day, date, regime, member, cap, sector, scores in self.events:
            state = features(known, pool, style, date, regime)
            action = pick(state, models, mode)
            ranking = scores[action]
            selected = choices(ranking, cap, member, sector, style)
            signal[day, selected] = ranking[selected]
            decisions.append({"date": date, "sleeves": [NAMES[index] for index in GROUPS[action]], "action": action})
        return signal, decisions

    def score(self, signal, stress):
        scored = portfolio_curve(self.execution, signal, DOUBLE_COST if stress else BOOK)
        scaled = (1. + scored["net_return"]) / self.index[-1]
        drawdown = np.min(self.index / np.maximum.accumulate(self.index) - 1.)
        scored.update(relative_excess=float(scaled - 1.), active_log_return=float(np.log(scaled)),
                      excess_drawdown=float(max(0., drawdown - scored["maximum_drawdown"])),
                      benchmark_return=float(self.index[-1] - 1.))
        return scored


def metric(row):
    return row["active_log_return"] - RISK * row["excess_drawdown"]


def compact(row):
    return {key: value for key, value in row.items() if key != "daily"}


def pass_gate(auto, simple, auto2, simple2):
    return bool(auto["relative_excess"] > simple["relative_excess"] + 1e-12
                and auto["maximum_drawdown"] >= simple["maximum_drawdown"] - RISK_TOLERANCE
                and auto["fill_ratio"] >= .90 and metric(auto2) > metric(simple2) + 1e-12)


def run(output, year):
    torch.set_num_threads(1)
    known = records(output)
    models, dates, traces = fit(known, year)
    industries = Industries()
    validation, locked = {}, {}
    for pool in POOLS:
        market = Simulation(pool, year, 1, industries)
        validation[pool] = {}
        for mode in MODES:
            metrics = {}
            for style in BOOKS:
                signal, decisions = market.selection(pool, style, mode, known, models)
                metrics[style] = {"standard": compact(market.score(signal, False)), "stress": compact(market.score(signal, True)),
                                  "decisions": decisions}
            validation[pool][mode] = metrics
        # Lock the shared execution rule using only the simple controls, before comparing any learned model.
        execution = max(BOOKS, key=lambda style: mean(metric(validation[pool][mode][style][fee])
                                                     for mode in CONTROLS for fee in ("standard", "stress")))
        baseline = max(CONTROLS, key=lambda mode: mean(metric(validation[pool][mode][execution][fee])
                                                      for fee in ("standard", "stress")))
        locked[pool] = {"execution": execution, "simple_baseline": baseline}
    mining.save_torch(output / "monthly-runs" / f"{year}-weights.pt", {
        "year": year, "locked": locked, "training": dates,
        "tensors": {key: [torch.from_numpy(value) for value in models[key]] for key in ("ranker", "normal")},
        "models": {mode: [policy.state_dict() for policy in models[mode]] for mode in ("warm", "ppo")},
    })
    tests = {}
    for pool in POOLS:
        market = Simulation(pool, year, 2, industries)
        current = locked[pool]
        # The controller chooses each rebalance with outcomes whose maturity precedes that day's signal.
        trades = {mode: market.selection(pool, current["execution"], mode, known, models) for mode in MODES}
        mining.save_json(output / "monthly-runs" / f"{year}-{pool}-lock.json", {
            "year": year, "pool": pool, "locked": current, "period": market.period,
            "actions": {name: decisions for name, (_, decisions) in trades.items()},
        })
        realized = {mode: {"standard": market.score(signal, False), "stress": market.score(signal, True), "decisions": actions}
                    for mode, (signal, actions) in trades.items()}
        reference = realized[current["simple_baseline"]]
        for outcome in realized.values():
            outcome["passed"] = pass_gate(outcome["standard"], reference["standard"], outcome["stress"], reference["stress"])
        tests[pool] = {"period": market.period, "results": realized}
        print(year, pool, current, {mode: round(scored["standard"]["relative_excess"], 5) for mode, scored in realized.items()}, flush=True)
    mining.save_json(output / "monthly-runs" / f"{year}.json", {"year": year, "training": dates, "traces": traces,
                                                               "locked": locked, "validation": validation, "test": tests})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--year", type=int, required=True, choices=range(FIRST_TEST, LAST_YEAR + 1))
    args = parser.parse_args()
    run(args.output, args.year)
