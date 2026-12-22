"""Measure what a disclosure-safe TTM refresh adds on matched trading dates."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.dual_ppo.upper.portfolio_book import BOOK, DOUBLE_COST, POOLS, History, mining, portfolio_curve
from experiments.dual_ppo.upper.portfolio.upper_factor_weight_trial import METRICS, beats
from experiments.dual_ppo.upper.data.upper_financial_ttm import OUTPUT, STATEMENTS, attach
from experiments.dual_ppo.upper.execution.upper_horizon_trial import STYLE, lock_score
from experiments.dual_ppo.upper.rolling.upper_monthly_books import FIRST_YEAR, LAST_YEAR, NAMES, RecentHistory, choices, combine, period_bounds, rank, sleeve_scores
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import FIRST_TEST
from experiments.dual_ppo.upper.portfolio.upper_stock_ranker import FREQUENCY, HOLD, targets, xsection
from experiments.dual_ppo.evaluation.walk_forward_selector_trial import ROOT

STANDARD = ("equal", "trend", "base")
MODELS = ("base", "vendor", "refreshed")
MAX_AGE = 135
FINANCIAL_COLUMNS = ("balance_TotalAssets", "balance_disclosure_date", "fundamental_derived_disclosure_date",
                     "fundamental_derived_OperatingRevenueTTM", "fundamental_derived_GrossProfitTTM",
                     "fundamental_derived_NPParentCompanyOwnersTTM", "fundamental_derived_NetOperateCashFlowTTM")


def proportion(numerator, denominator, known):
    valid = known & np.isfinite(numerator) & np.isfinite(denominator) & (denominator > 0.)
    return np.divide(numerator, denominator, out=np.full(len(numerator), np.nan), where=valid)


def known_recent(day, reported):
    elapsed = (day - pd.to_datetime(reported)).dt.days
    return elapsed.between(1, MAX_AGE).to_numpy(dtype=bool)


class FinancialTape:
    def __init__(self, market, year, events):
        self.market = market
        path = ROOT / "var" / market.name / "daily" / f"{year}.parquet"
        start, end = market.bounds(f"{year}-01-01", f"{year}-12-31")
        half = period_bounds(market, year, 2)[0]
        positions = set(range(start, end - HOLD, FREQUENCY))
        positions.update(range(start, half, HOLD))
        positions.update(range(half, end, HOLD))
        dates = market.panel.dates[sorted(positions)]
        frame = pd.read_parquet(path, columns=["trade_date", "company_id", "security_id", *FINANCIAL_COLUMNS])
        frame["trade_date"] = pd.to_datetime(frame.trade_date)
        frame = frame[frame.trade_date.isin(dates)].copy()
        frame["security_id"] = frame.security_id.astype(str)
        for statement, table in events.items():
            frame = attach(frame, table, statement)
        if frame.duplicated(["trade_date", "security_id"]).any():
            raise ValueError("Duplicate financial observations for one security and date")
        self.days = {date: data.set_index("security_id")
                     for date, data in frame.groupby("trade_date", sort=False)}

    def raw(self, day):
        member = self.market.member[day]
        date = self.market.panel.dates[day]
        snapshot = self.days[date].reindex(self.market.panel.stock_ids)
        assets = snapshot.balance_TotalAssets.to_numpy(dtype=float)
        assets_visible = known_recent(date, snapshot.balance_disclosure_date)
        legacy = snapshot[[name for name in FINANCIAL_COLUMNS[3:]]].to_numpy(dtype=float)
        rebuilt = snapshot[["income_OperatingRevenue", "income_OperatingCost", "income_NPParentCompanyOwners",
                            "cashflow_NetOperateCashFlow"]].to_numpy(dtype=float)
        rebuilt[:, 1] = rebuilt[:, 0] - rebuilt[:, 1]
        vendor_visible = known_recent(date, snapshot.fundamental_derived_disclosure_date)
        dates = [known_recent(date, snapshot[f"{part}_latest_report_disclosure"]) for part in STATEMENTS]
        outputs = {}
        for name, data, income, cashflow in (("vendor", legacy, vendor_visible, vendor_visible),
                                             ("refreshed", rebuilt, *dates)):
            revenue, gross, profit, cash = data.T
            ratios = (proportion(revenue, assets, assets_visible & income),
                      proportion(gross, revenue, income),
                      proportion(profit, assets, assets_visible & income),
                      proportion(cash, assets, assets_visible & cashflow),
                      proportion(cash - profit, assets, assets_visible & income & cashflow))
            ranked = np.column_stack([rank(values, member) for values in ratios])
            outputs[name] = ranked
        return outputs

    def designs(self, day):
        base, _, member = xsection(self.market, day)
        designs = {"base": base}
        for name, values in self.raw(day).items():
            designs[name] = np.column_stack((base, np.nan_to_num(values, nan=0.)))
        return designs, member


def stats(tape, year):
    market = tape.market
    first, last = market.bounds(f"{year}-01-01", f"{year}-12-31")
    moments = {}
    maturity_dates = []
    for day in range(first, last - HOLD, FREQUENCY):
        eligible, outcome = targets(market, day)
        if eligible.sum() < 100:
            continue
        designs, _ = tape.designs(day)
        end = str(market.dates[day + HOLD + 1])
        assert end <= f"{year}-12-31"
        maturity_dates.append(end)
        y = outcome[eligible]
        for mode, x in designs.items():
            observed = x[eligible]
            xx = observed.T @ observed / len(y)
            xy = observed.T @ y / len(y)
            if mode not in moments:
                moments[mode] = [xx, xy]
            else:
                moments[mode][0] += xx
                moments[mode][1] += xy
    if len(maturity_dates) < 15:
        raise ValueError("Training data does not contain enough mature dates")
    return moments, maturity_dates


def fit(history):
    result = {}
    n = sum(len(days) for _, days in history)
    for mode in MODELS:
        xx = sum(book[mode][0] for book, _ in history)
        xy = sum(book[mode][1] for book, _ in history)
        scale = np.sqrt(np.diag(xx) / n)
        scale[scale < 1e-7] = 1.
        standardized = xx / scale[:, None] / scale[None, :]
        result[mode] = np.linalg.solve(standardized + 5. * np.eye(len(scale)), xy / scale) / scale
    return result


def trade(tape, year, half, models):
    market = tape.market
    first, last = period_bounds(market, year, half)
    execution, benchmark = market.execution(first, last, opening_only=True)
    benchmark_dd = np.min(benchmark / np.maximum.accumulate(benchmark) - 1.)
    shape = market.member[first:last + 1].shape
    cap = market.panel._arrays["log_floatcap"]
    signals = {method: np.full(shape, np.nan) for method in (*STANDARD, "vendor", "refreshed")}
    for day in range(first, last, HOLD):
        design, member = tape.designs(day)
        sleeves = sleeve_scores(market, day)
        vectors = {mode: np.where(member, features @ models[mode], np.nan) for mode, features in design.items()}
        vectors.update(equal=combine(sleeves), trend=sleeves[NAMES.index("trend")])
        for mode, value in vectors.items():
            selected = choices(value, cap[day - 1], member, None, STYLE)
            signals[mode][day - first, selected] = value[selected]
    results = {}
    for method, signal in signals.items():
        results[method] = {}
        for fee, settings in (("standard", BOOK), ("stress", DOUBLE_COST)):
            row = portfolio_curve(execution, signal, settings)
            ratio = (1. + row["net_return"]) / benchmark[-1]
            row.update(relative_excess=float(ratio - 1.), active_log_return=float(np.log(ratio)),
                       excess_drawdown=float(max(0., benchmark_dd - row["maximum_drawdown"])))
            results[method][fee] = {name: row[name] for name in METRICS}
    return market.calendar(first, last), results


@torch.inference_mode()
def run(output):
    torch.set_num_threads(1)
    events = {name: pd.read_parquet(output / f"{name}-ttm-events.parquet") for name in STATEMENTS}
    old = {pool: History(pool, 126) for pool in POOLS}
    history = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        path = output / f"{year}.json"
        fit_year = year >= FIRST_TEST and not path.is_file()
        if fit_year:
            models = fit(history)
            cut = max(max(days) for _, days in history)
            assert cut < f"{year}-01-01"
            validation, locks, test = {}, {}, {}
            tapes = {}
        for pool in POOLS:
            market = old[pool] if year < 2026 else RecentHistory(pool, 126, aligned=True)
            tape = FinancialTape(market, year, events)
            if fit_year:
                period, h1 = trade(tape, year, 1, models)
                baseline = max(STANDARD, key=lambda mode: lock_score(h1[mode]))
                use = "refreshed" if beats(h1["refreshed"], h1[baseline]) else baseline
                locks[pool] = dict(period=period, baseline=baseline, deployment=use)
                validation[pool] = h1
                tapes[pool] = tape
        if fit_year:
            mining.save_json(output / f"{year}-lock.json", dict(last_training_label=cut, locks=locks, model_weights=models))
            for pool, tape in tapes.items():
                calendar, h2 = trade(tape, year, 2, models)
                assert locks[pool]["period"]["end"] < calendar["start"]
                fresh = h2["refreshed"]
                gate = dict(baseline=beats(fresh, h2[locks[pool]["baseline"]]), base=beats(fresh, h2["base"]),
                            stale_vendor=beats(fresh, h2["vendor"]))
                test[pool] = dict(period=calendar, results=h2, gate=gate)
                print(year, pool, {key: round(100 * val["standard"]["relative_excess"], 2) for key, val in h2.items()},
                      "passed", all(gate.values()), flush=True)
            mining.save_json(path, dict(year=year, last_training_label=cut, locks=locks, validation=validation, test=test))
        if year < LAST_YEAR:
            for pool in POOLS:
                tape = tapes[pool] if fit_year else FinancialTape(old[pool], year, events)
                history.append(stats(tape, year))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, default=OUTPUT, nargs="?")
    run(parser.parse_args().output)
