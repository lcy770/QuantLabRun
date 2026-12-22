"""Create point-in-time monthly upper-layer actions and label-maturity ledgers."""
from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.dual_ppo.evaluation.long_factor_validation import SOURCE as RECENT_SOURCE
from experiments.dual_ppo.upper.execution.upper_execution_ablation import Industries, bins, compute_proxy, strata
from experiments.dual_ppo.evaluation.walk_forward_selector_trial import BOOK, HOLD, POOLS, ROOT, History, PanelData, mining

NAMES = ("value", "quality", "growth", "trend", "reversal", "defensive", "liquidity")
GROUPS = tuple(group for size in range(1, len(NAMES) + 1) for group in combinations(range(len(NAMES)), size))
MASK = np.zeros((len(GROUPS), len(NAMES)), dtype=float)
for index, group in enumerate(GROUPS):
    MASK[index, list(group)] = 1.
BOOKS = ("top50", "size", "sector_size")
FIRST_YEAR = 2016
LAST_YEAR = 2026
DATA_END = "2026-11-25"


class RecentHistory(History):
    def __init__(self, name, lookback, *, aligned=False):
        self.name, self.lookback = name, lookback
        cache = RECENT_SOURCE / name
        self.panel = PanelData.from_memmap(cache)
        if aligned:
            from experiments.dual_ppo.upper.data.upper_panel_bridge import align
            self.panel, self.basis_audit = align(self.panel, cache, name)
        self.dates = self.panel.dates.values.astype("datetime64[D]")
        self.member = np.load(cache / "membership.npy", mmap_mode="r")
        self.market = np.load(cache / "market_state.npy", mmap_mode="r")
        if str(self.dates[-1]) != DATA_END:
            raise ValueError("The verified recent cache has an unexpected end date")

    def outside_execution(self, dates):
        selected = self.panel.dates.get_indexer(dates)
        arrays = self.panel._arrays
        opened, previous = arrays["open"][selected], arrays["close"][selected - 1]
        possible = (opened > 0) & (previous > 0) & (arrays["volume"][selected] > 0)
        return np.divide(opened, previous, out=np.full(opened.shape, np.nan), where=possible) - 1.


def history_for(pool, year):
    return (RecentHistory if year == 2026 else History)(pool, 126)


def period_bounds(market, year, half):
    start, end = ("01-01", "06-30") if half == 1 else ("07-01", "12-31")
    return market.bounds(f"{year}-{start}", f"{year}-{end}")


def rank(values, member):
    masked = np.where(member & np.isfinite(values), values, np.nan)
    ranks = pd.Series(masked).rank(method="average", pct=True).to_numpy()
    return 2. * ranks - 1.


def combine(values):
    values = np.asarray(values)
    count = np.isfinite(values).sum(0)
    return np.divide(np.nansum(values, axis=0), count, out=np.full(count.shape, np.nan), where=count > 0)


def safe_ratio(left, right):
    valid = (np.isfinite(left) & np.isfinite(right) & (left > 0) & (right > 0))
    return np.divide(left, right, out=np.full(left.shape, np.nan, dtype=float), where=valid) - 1.


def sleeve_scores(market, index):
    arrays = market.panel._arrays
    member = market.member[index]
    close = arrays["close"]
    def family(items):
        return combine([rank(values, member) for values in items])
    current = {name: arrays[name][index] for name in ("earnings_yield", "book_to_price", "cashflow_to_price", "dividend_yield",
               "return_on_assets", "gross_margin", "operating_margin", "operating_cash_to_assets", "liabilities_to_assets")}
    value = family([current[name] for name in ("earnings_yield", "book_to_price", "cashflow_to_price", "dividend_yield")])
    quality = family([current["return_on_assets"], current["gross_margin"], current["operating_cash_to_assets"], -current["liabilities_to_assets"]])
    growth = family([current[name] - arrays[name][index - 120] for name in ("return_on_assets", "operating_margin", "operating_cash_to_assets")])
    trend = family([safe_ratio(close[index - 5], close[index - length]) for length in (40, 63, 126)]
                   + [safe_ratio(close[index], close[index - 20])])
    reversal = family([-safe_ratio(close[index], close[index - length]) for length in (3, 5, 10)])
    daily = arrays["daily_return"][index - 19:index + 1]
    downside = np.sqrt(np.mean(np.maximum(0., -np.where(np.isfinite(daily), daily, 0.))**2, axis=0))
    downside[np.isfinite(daily).sum(0) < 15] = np.nan
    ranges = arrays["relative_range"][index - 19:index + 1]
    defensive = family([-downside, -combine(ranges)])
    amount = arrays["amount"]
    volume = safe_ratio(combine(amount[index - 4:index + 1]), combine(amount[index - 59:index + 1]))
    flow = arrays["TurnoverRate"]
    liquidity = family([np.log1p(np.maximum(0., combine(amount[index - 19:index + 1]))), volume,
                        -combine(flow[index - 4:index + 1])])
    return np.stack((value, quality, growth, trend, reversal, defensive, liquidity))


def group_scores(sleeves):
    available = MASK @ np.isfinite(sleeves).astype(float)
    total = MASK @ np.nan_to_num(sleeves, nan=0.)
    return np.divide(total, available, out=np.full(total.shape, np.nan), where=available > 0)


def choices(score, cap, member, sector, kind):
    if kind == "top50":
        valid = np.flatnonzero(np.isfinite(score))
        return valid[np.lexsort((valid, -score[valid]))[:BOOK["top_k"]]]
    count = 5 if kind == "size" else 3
    groups = bins(cap, member, count)
    labels = groups if kind == "size" else np.char.add(np.char.add(sector, "-"), groups.astype(str))
    return strata(score, labels, compute_proxy(cap, member), BOOK["top_k"])


def single_trade_labels(execution, benchmark, offset, selections):
    # Training labels start fresh on the next open. The rolling test retains actual holdings and charges orders.
    values = execution.panel._arrays
    entry, maturity = offset + 1, offset + HOLD + 1
    active = (np.isfinite(values["open"][entry]) & (values["open"][entry] > 0)
              & ~values["Ifsuspend"][entry] & ~values["if_up"][entry])
    prices = np.array(values["close"][entry:maturity + 1], dtype=float)
    prices[-1] = values["open"][maturity]
    for day in range(len(prices)):
        previous = prices[day - 1] if day else values["open"][entry]
        prices[day] = np.where(np.isfinite(prices[day]) & (prices[day] > 0), prices[day], previous)
    path = np.divide(prices, values["open"][entry], out=np.ones(prices.shape), where=active)
    base = benchmark[offset:maturity + 1] / benchmark[offset]
    reference = base[-1]
    drawdown = np.min(base / np.maximum.accumulate(base) - 1.)
    n = BOOK["top_k"]
    fee = BOOK["fee_rate"] + BOOK["slippage"]
    scores = []
    for selected in selections:
        held = selected[active[selected]]
        fraction = len(held) / n
        nav = 1. - fraction + path[:, held].sum(axis=1) / n
        standard = 1. - fraction + (nav[-1] - 1. + fraction) * (1. - 2 * fee)
        stress = 1. - fraction + (nav[-1] - 1. + fraction) * (1. - 4 * fee)
        curve = np.r_[1., nav - fraction * fee]
        realized_drawdown = np.min(curve / np.maximum.accumulate(curve) - 1.)
        scores.append([float(standard / reference - 1.), float(stress / reference - 1.), float(realized_drawdown),
                       float(max(0., drawdown - realized_drawdown)), fraction])
    return scores


@torch.inference_mode()
def prepare(output, start_year, end_year):
    torch.set_num_threads(1)
    industry = Industries()
    for pool in POOLS:
        old = history_for(pool, start_year)
        for year in range(start_year, end_year + 1):
            market = history_for(pool, year) if year == 2026 and start_year != 2026 else old
            for half in (1, 2):
                target = output / "monthly-books" / f"{year}H{half}-{pool}.json"
                if target.is_file():
                    continue
                first, last = period_bounds(market, year, half)
                execution, benchmark = market.execution(first, last, opening_only=True)
                events = []
                for index in range(first, last, HOLD):
                    if index + HOLD + 1 > last:
                        continue
                    date = market.dates[index]
                    members = market.member[index]
                    cap = market.panel._arrays["log_floatcap"][index - 1]
                    sector = industry.at(market.panel.stock_ids, date)
                    sleeves = sleeve_scores(market, index)
                    aggregate = group_scores(sleeves)
                    labels = {kind: single_trade_labels(execution, benchmark, index - first,
                                [choices(score, cap, members, sector, kind) for score in aggregate]) for kind in BOOKS}
                    events.append(dict(date=str(date), maturity=str(market.dates[index + HOLD + 1]), regimes=market.market[index],
                                       industry_coverage=float(np.mean(sector[members] != "unknown")), results=labels))
                if len(events) < 4:
                    raise ValueError(f"Too few mature monthly episodes for {year}H{half} {pool}")
                mining.save_json(target, {"year": year, "half": half, "pool": pool, "period": market.calendar(first, last), "events": events})
                print(year, half, pool, len(events), "mature episodes", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=FIRST_YEAR)
    parser.add_argument("--end", type=int, default=LAST_YEAR)
    args = parser.parse_args()
    prepare(args.output, args.start, args.end)
