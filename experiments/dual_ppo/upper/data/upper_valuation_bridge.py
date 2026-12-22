"""Retest frozen upper choices after causal estimates for widespread valuation gaps."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
import torch

from experiments.dual_ppo.upper.portfolio_book import BOOK, DOUBLE_COST, POOLS, mining, portfolio_curve, read
from experiments.dual_ppo.upper.portfolio.upper_factor_weight_trial import FactorTape, average
from experiments.dual_ppo.upper.rolling.upper_monthly_books import RecentHistory
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import inputs
from experiments.dual_ppo.evaluation.walk_forward_selector_trial import ROOT
from single_factor.data import PanelData

LOG_CAPS = ("log_mcap", "log_floatcap")
YIELDS = ("earnings_yield", "book_to_price", "sales_to_price", "cashflow_to_price", "dividend_yield")
FIELDS = (*LOG_CAPS, *YIELDS, "free_float_ratio")
MAX_DAYS = 22
OUTPUT = ROOT / "var/reports/upper_valuation_bridge_20261212"


def fill_gap(values, close, affected, degree):
    """Anchor every estimate to an actual quote whose timestamp precedes the signal."""
    data = np.array(values, copy=True)
    columns = np.arange(data.shape[1])
    known = np.isfinite(data) & np.isfinite(close) & (close > 0.)
    days = np.arange(len(data))[:, None]
    previous = np.maximum.accumulate(np.where(known, days, -1), axis=0)
    sources = np.maximum(previous, 0)
    anchor_price = close[sources, columns]
    replace = (affected[:, None] & ~np.isfinite(data) & (previous >= 0) & (days > previous)
               & (days - previous <= MAX_DAYS) & np.isfinite(close) & (close > 0.) & (anchor_price > 0.))
    if replace.any():
        day, stock = np.nonzero(replace)
        source = sources[day, stock]
        ratios = close[day, stock].astype(float) / anchor_price[day, stock]
        base = values[source, stock].astype(float)
        value = base + np.log(ratios) if degree == "log" else base / ratios if degree == "inverse" else base
        data[day, stock] = value
    return data, replace


def shadow_test(arrays, dates, membership):
    measured = {}
    # Pick fixed 19-session blocks in 2025 with actual quotes available to score estimates.
    for start in ("2025-03-03", "2025-07-01", "2025-10-10"):
        first = dates.searchsorted(np.datetime64(start))
        stop = first + 19
        affected = np.zeros(len(dates), dtype=bool)
        affected[first:stop] = True
        measures = {}
        for field in FIELDS:
            observed = arrays[field]
            dropped = observed.copy()
            dropped[first:stop] = np.nan
            computed, _ = fill_gap(dropped, arrays["close"], affected,
                                   "log" if field in LOG_CAPS else "inverse" if field in YIELDS else "flat")
            rows = []
            for offset in range(first, stop):
                common = np.isfinite(observed[offset]) & np.isfinite(computed[offset]) & membership[offset]
                if common.sum() < 100:
                    continue
                pair = pd.DataFrame({"true": observed[offset, common], "estimated": computed[offset, common]}).rank()
                rho = pair["true"].corr(pair["estimated"])
                if np.isfinite(rho):
                    rows.append(float(rho))
            measures[field] = dict(sessions=len(rows), mean_rank_correlation=mean(rows) if rows else None)
        measured[start] = measures
    return measured


class ValuationHistory(RecentHistory):
    def __init__(self, name, lookback):
        super().__init__(name, lookback, aligned=True)
        fields = dict(self.panel._arrays)
        present = (np.isfinite(fields["log_floatcap"]) & self.member).sum(axis=1)
        affected = (self.dates >= np.datetime64("2026-01-01")) & (present < .90 * self.member.sum(1))
        self.affected = affected
        self.observed = fields
        names = {}
        for field in FIELDS:
            degree = "log" if field in LOG_CAPS else "inverse" if field in YIELDS else "flat"
            fields[field], estimated = fill_gap(fields[field], fields["close"], affected, degree)
            names[field] = int((estimated & self.member).sum())
        after = (np.isfinite(fields["log_floatcap"]) & self.member).sum(axis=1)
        if np.count_nonzero(affected) == 0:
            raise ValueError("No documented gaps to replay in the current snapshot")
        self.valuation_audit = dict(affected_days=int(affected.sum()), imputed_member_rows=names,
                                    dates=[dict(date=str(self.dates[i]), joint_input_before=int(present[i]),
                                                joint_input_after=int(after[i])) for i in np.flatnonzero(affected)])
        self.panel = PanelData(fields, self.panel.dates, self.panel.stock_ids)


@torch.inference_mode()
def run(source, output, checkpoint):
    torch.set_num_threads(1)
    config = torch.load(checkpoint, weights_only=True, map_location="cpu")["config"]
    grammar = mining.Grammar(**config["grammar"])
    experiment = source / "experiments"
    lock = read(experiment / "2026-formula-ppo-lock.json")
    report = {}
    for pool in POOLS:
        record = inputs(source, 2026, 2, pool)
        actions = [tuple(record["groups"][index]) for index in lock["decisions"][pool]["ppo_formula"]]
        full = tuple(range(len(record["roster"])))
        market = ValuationHistory(pool, config["lookback"])
        audit = market.valuation_audit
        audit["availability_shadow"] = shadow_test(market.observed, market.dates, market.member)
        replay = {}
        for label in ("native_valuation", "causal_estimates", "hold_if_sparse"):
            observed = market if label == "causal_estimates" else RecentHistory(pool, config["lookback"], aligned=True)
            tape = FactorTape(observed, grammar, record)
            policy, liquidity = {}, {}
            for method, selection in (("frozen_ppo", actions), ("full_equal", [full])):
                raw_signals = [tape.signal(group, "ppo_equal")[0] for group in selection]
                forecasts = []
                for raw in raw_signals:
                    signal = raw.copy()
                    if label == "hold_if_sparse":
                        # No orders are sent on a deficient score date. The position stays invested.
                        signal[np.isfinite(raw).sum(axis=1) < BOOK["top_k"]] = np.nan
                    forecasts.append(signal)
                policy[method] = {fee: average([tape.backtest(signal, settings) for signal in forecasts])
                                  for fee, settings in (("standard", BOOK), ("stress", DOUBLE_COST))}
                liquidity[method] = []
                for raw, signal in zip(raw_signals, forecasts, strict=True):
                    daily = portfolio_curve(tape.execution, signal, BOOK)["daily"]
                    liquidity[method].append([dict(signal_date=daily[day - tape.first]["date"],
                                                   tradable_signals=int(np.isfinite(raw[day - tape.first]).sum()),
                                                   kept_existing=bool(label == "hold_if_sparse"
                                                                      and not np.isfinite(signal[day - tape.first]).any()),
                                                   account_after_next_open=daily[day - tape.first + 1])
                                              for day in tape.days if market.affected[day]])
            replay[label] = dict(metrics=policy, valuation_gap_trading=liquidity)
            del observed, tape
        previously = read(experiment / "2026-formula-ppo.json")["second_half"][pool]
        original = replay["native_valuation"]["metrics"]["frozen_ppo"]["standard"]["relative_excess"]
        assert abs(original - previously["standard"]["ppo_formula"]["relative_excess"]) < .0015
        report[pool] = dict(audit=audit, period=record["outcome_calendar"], realized=replay)
        print(pool, "days", audit["affected_days"], {kind: {mode: round(100. * fees["standard"]["relative_excess"], 2)
                                                          for mode, fees in methods["metrics"].items()}
                                                   for kind, methods in replay.items()}, flush=True)
        del market
    mining.save_json(output / "valuation-gap-ablation.json", report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.source, args.output, args.checkpoint)
