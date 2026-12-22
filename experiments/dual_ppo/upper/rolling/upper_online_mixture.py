"""Adapt the upper factor mix to the matured returns of point-in-time shadow portfolios."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments.dual_ppo.upper.portfolio.upper_active_weight_trial import STYLES, weights_for
from experiments.dual_ppo.upper.count.upper_cardinality_trial import BOOK, DOUBLE_COST, RISK, RISK_TOLERANCE, mining, portfolio_curve, read
from experiments.dual_ppo.upper.execution.upper_execution_ablation import Industries
from experiments.dual_ppo.upper.rolling.upper_monthly_books import HOLD, LAST_YEAR, NAMES, POOLS, combine, history_for, period_bounds, rank, sleeve_scores
from experiments.dual_ppo.upper.rolling.upper_monthly_policy import FIRST_TEST
from experiments.dual_ppo.upper.portfolio.upper_stock_ranker import xsection

EXPERTS = ("equal", "trend", "defensive", "quality", "value", "linear", "tail")
BASELINES = ("equal", "trend", "linear", "trailing")
ADAPTIVE = ("decay_mix", "stable_mix")


def normalize(returns):
    scaled = np.asarray(returns, dtype=float)
    return np.log1p(np.maximum(scaled, -.99))


class Experts:
    def __init__(self, output, year, pool, industries):
        self.market = market = history_for(pool, year)
        linear = torch.load(output / "stock-ranks" / f"{year}-weights.pt", map_location="cpu", weights_only=True)["weights"]["linear"].numpy()
        tail = torch.load(output / "active-weight-runs" / f"{year}-weights.pt", map_location="cpu", weights_only=True)["weights"]["tail"].numpy()
        self.segment = {}
        for half in (1, 2):
            first, last = period_bounds(market, year, half)
            book, index = market.execution(first, last, opening_only=True)
            events = []
            for day in range(first, last, HOLD):
                date = market.dates[day]
                member = market.member[day]
                caps = market.panel._arrays["log_floatcap"][day - 1]
                industry = industries.at(market.panel.stock_ids, date)
                base, _, _ = xsection(market, day)
                factors = sleeve_scores(market, day)
                available = {name: factors[NAMES.index(name)] for name in ("trend", "defensive", "quality", "value")}
                available["equal"] = combine(factors)
                available["linear"] = base @ linear
                available["tail"] = base @ tail
                scores = np.stack([rank(available[name], member) for name in EXPERTS])
                events.append((day - first, str(date), member, caps, industry, scores))
            self.segment[half] = dict(shape=market.member[first:last + 1].shape, execution=book, index=index, events=events)

    def trading(self, half, style, signals, stress):
        selected = self.segment[half]
        raw, money = np.full(selected["shape"], np.nan), np.zeros(selected["shape"])
        for (day, _, member, cap, sectors, _), score in zip(selected["events"], signals, strict=True):
            raw[day] = score
            money[day] = weights_for(score, member, cap, sectors, style)
        output = portfolio_curve(selected["execution"], raw, DOUBLE_COST if stress else BOOK, target_weights=money)
        alpha = (1. + output["net_return"]) / selected["index"][-1] - 1.
        output.update(relative_excess=float(alpha))
        return output

    def shadows(self, style):
        paths = []
        for half in (1, 2):
            selection = self.segment[half]
            run = [self.trading(half, style, [step[-1][index] for step in selection["events"]], False)
                   for index in range(len(EXPERTS))]
            assert all([day["date"] for day in arm["daily"]] == [day["date"] for day in run[0]["daily"]] for arm in run)
            for day, group in zip(run[0]["daily"], zip(*(row["daily"] for row in run), strict=True), strict=True):
                paths.append((day["date"], [value["return"] for value in group]))
        return paths


def weights(mode, score):
    if mode in EXPERTS:
        return np.eye(len(EXPERTS))[EXPERTS.index(mode)]
    if mode == "trailing":
        return np.eye(len(EXPERTS))[int(np.argmax(score))]
    if mode == "decay_mix":
        attenuate = np.exp(np.clip((score - np.max(score)) / .012, -15., 0.))
        return .15 / len(score) + .85 * attenuate / attenuate.sum()
    strongest = np.argsort(-score, kind="stable")[:3]
    result = np.zeros(len(score))
    result[strongest] = [.50, .30, .20]
    return result


def select(experts, half, mode, shadows):
    logged, rank_scores = [], []
    historic_dates = np.array([date for date, _ in shadows], dtype="datetime64[D]")
    trade_returns = normalize([row for _, row in shadows])
    for _, date, _, _, _, scores in experts.segment[half]["events"]:
        end = historic_dates.searchsorted(np.datetime64(date), side="left")
        start = max(end - 65, 0)
        past = trade_returns[start:end]
        if len(past) > 8:
            matched = past - past[:, :1]
            duration = np.exp(-np.arange(len(past) - 1, -1, -1) / 27.)
            performance = 20. * np.average(matched, axis=0, weights=duration)
            risk = np.sqrt(20.) * np.sqrt(np.average(np.minimum(matched, 0.)**2, axis=0, weights=duration))
            utility = performance - .35 * risk
        else:
            utility = np.zeros(len(EXPERTS))
            utility[0] = .005
        portfolio = weights(mode, utility)
        mask = np.isfinite(scores)
        available = portfolio @ mask
        blended = portfolio @ np.nan_to_num(scores, nan=0.)
        rank_scores.append(np.divide(blended, available, out=np.full(blended.shape, np.nan), where=available > 0.))
        logged.append(dict(date=date, exposures=dict(zip(EXPERTS, portfolio.tolist(), strict=True)), known_through=str(historic_dates[end - 1]) if end else None))
    return rank_scores, logged


def utility(book):
    return np.log1p(book["net_return"]) + RISK * book["maximum_drawdown"]


@torch.inference_mode()
def run(output):
    torch.set_num_threads(1)
    industry = Industries()
    for year in range(FIRST_TEST, LAST_YEAR + 1):
        test, locks = {}, {}
        for pool in POOLS:
            book = Experts(output, year, pool, industry)
            style = read(output / "active-weight-runs" / f"{year}.json")["locked"][pool]["style"]
            shadow = book.shadows(style)
            validation = {}
            for mode in BASELINES:
                rankings, _ = select(book, 1, mode, shadow)
                validation[mode] = mean(utility(book.trading(1, style, rankings, stress)) for stress in (False, True))
            locked = max(validation, key=validation.get)
            locks[pool] = {"style": style, "baseline": locked}
            prefix = output / "mixture-runs"
            portfolios, decisions = {}, {}
            for mode in (*BASELINES, *ADAPTIVE):
                portfolios[mode], decisions[mode] = select(book, 2, mode, shadow)
            mining.save_json(prefix / f"{year}-{pool}-lock.json", {"locked": locks[pool], "actions": decisions})
            outcome = {mode: {fee: book.trading(2, style, values, stress)
                              for fee, stress in (("standard", False), ("stress", True))} for mode, values in portfolios.items()}
            benchmark = outcome[locked]
            for row in outcome.values():
                actual, anchor = row["standard"], benchmark["standard"]
                row["passed"] = bool(actual["net_return"] > anchor["net_return"] + 1e-12
                                     and actual["maximum_drawdown"] >= anchor["maximum_drawdown"] - RISK_TOLERANCE
                                     and utility(row["stress"]) > utility(benchmark["stress"]) + 1e-12)
            test[pool] = outcome
            print("shadow", year, pool, style, locked, {name: round(row["standard"]["relative_excess"], 5)
                                                        for name, row in outcome.items()}, flush=True)
        mining.save_json(output / "mixture-runs" / f"{year}.json", {"year": year, "locks": locks, "test": test})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.output)
