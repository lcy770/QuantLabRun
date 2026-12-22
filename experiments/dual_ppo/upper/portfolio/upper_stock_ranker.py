"""Train rolling combinations from point-in-time stock outcomes, then trade them."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from experiments.dual_ppo.upper.portfolio_book import BOOK, DOUBLE_COST, POOLS, mining, portfolio_curve, read
from experiments.dual_ppo.upper.execution.upper_execution_ablation import Industries
from experiments.dual_ppo.upper.rolling.upper_monthly_books import FIRST_YEAR, HOLD, LAST_YEAR, choices, history_for, period_bounds, rank, safe_ratio, sleeve_scores
from experiments.dual_ppo.upper.rolling.upper_monthly_policy import FIRST_TEST, pass_gate

OBSERVATIONS = ("earnings_yield", "book_to_price", "sales_to_price", "cashflow_to_price", "dividend_yield", "return_on_assets",
                "gross_margin", "operating_margin", "operating_cash_to_assets", "free_cashflow_to_assets", "asset_turnover",
                "liabilities_to_assets", "current_ratio", "log_floatcap", "free_float_ratio", "relative_range", "TurnoverRate")
FREQUENCY = 10
MODES = ("linear", "market_conditioned", "recent_conditioned")


def xsection(market, position):
    fields, member = market.panel._arrays, market.member[position]
    close = fields["close"]
    basics = [rank(fields[name][position], member) for name in OBSERVATIONS]
    horizons = [rank(safe_ratio(close[position], close[position - length]), member) for length in (3, 10, 40, 63, 126)]
    sleeves = sleeve_scores(market, position)
    raw = np.column_stack((*sleeves, *basics, *horizons))
    missing = (~np.isfinite(raw)).astype(float)
    factors = np.nan_to_num(raw, nan=0.)
    base = np.column_stack((factors, missing, factors * (1. if market.name == "csi300" else -1.)))
    # Formula exposures can vary with the two indexes' regimes and with each stock's liquidity and size.
    regimes = market.market[position][:7]
    active = factors[:, :len(sleeves)]
    market_state = (active[:, :, None] * regimes[None, None, :]).reshape(len(factors), -1)
    float_size = factors[:, len(sleeves) + OBSERVATIONS.index("log_floatcap")]
    curve = np.column_stack((active * float_size[:, None], active * np.abs(active), market_state))
    return base, np.column_stack((base, curve)), member


def targets(market, position):
    price = market.panel._arrays["open"]
    nominal = safe_ratio(price[position + HOLD + 1], price[position + 1])
    good = market.member[position] & np.isfinite(nominal)
    if good.sum() < 100:
        return good, nominal
    returns = nominal[good]
    low, high = np.quantile(returns, [.10, .90])
    # Winsorized relative returns keep magnitudes and limit influence from isolated extreme stock outcomes.
    nominal[good] = np.clip((returns - np.median(returns)) / max(high - low, .03), -1.5, 1.5)
    return good, nominal


def sufficient_statistics(market, year):
    first, last = market.bounds(f"{year}-01-01", f"{year}-12-31")
    book = {"days": [], "linear": None, "market_conditioned": None}
    for position in range(first, last - HOLD, FREQUENCY):
        known, outcome = targets(market, position)
        if known.sum() < 100:
            continue
        base, rich, _ = xsection(market, position)
        day = str(market.dates[position])
        maturity = str(market.dates[position + HOLD + 1])
        if maturity > f"{year}-12-31":
            raise ValueError("A stock target crossed the annual training cutoff")
        book["days"].append((day, maturity, int(known.sum())))
        for mode, values in (("linear", base), ("market_conditioned", rich)):
            table = values[known]
            y = outcome[known]
            # Give each realized period and stock pool equal weight.
            xx = table.T @ table / len(y)
            xy = table.T @ y / len(y)
            if book[mode] is None:
                book[mode] = [xx, xy]
            else:
                book[mode][0] += xx
                book[mode][1] += xy
    if len(book["days"]) < 12:
        raise ValueError("Not enough stock observations for the training year")
    return book


def fit(history, year):
    models = {}
    for name in MODES:
        recent = name.startswith("recent")
        basis = "market_conditioned" if recent else name
        books = [entry for entry in history if not recent or entry[0] >= year - 3]
        xx = sum(np.asarray(book[basis][0]) for _, _, book in books)
        xy = sum(np.asarray(book[basis][1]) for _, _, book in books)
        scales = np.sqrt(np.diag(xx) / sum(len(book["days"]) for _, _, book in books))
        scales[scales < 1e-7] = 1.
        covariance = xx / scales[None, :] / scales[:, None]
        regularization = 4. if name == "linear" else 12.
        weights = np.linalg.solve(covariance + regularization * np.eye(len(scales)), xy / scales) / scales
        models[name] = weights
    return models


class Basket:
    def __init__(self, pool, year, half, industries, models):
        market = history_for(pool, year)
        first, last = period_bounds(market, year, half)
        self.market = market
        self.period = market.calendar(first, last)
        self.execution, self.index = market.execution(first, last, opening_only=True)
        self.shape = market.member[first:last + 1].shape
        self.events = []
        for index in range(first, last, HOLD):
            base, rich, member = xsection(market, index)
            cap = market.panel._arrays["log_floatcap"][index - 1]
            sectors = industries.at(market.panel.stock_ids, market.dates[index])
            score = {name: np.where(member, (base if name == "linear" else rich) @ weights, np.nan)
                     for name, weights in models.items()}
            self.events.append((index - first, str(market.dates[index]), cap, member, sectors, score))

    def score(self, name, execution, stress=False):
        forecast = np.full(self.shape, np.nan)
        for offset, _, cap, members, sector, scores in self.events:
            ranking = scores[name]
            ordered = choices(ranking, cap, members, sector, execution)
            forecast[offset, ordered] = ranking[ordered]
        result = portfolio_curve(self.execution, forecast, DOUBLE_COST if stress else BOOK)
        normalized = (1. + result["net_return"]) / self.index[-1]
        reference_drawdown = np.min(self.index / np.maximum.accumulate(self.index) - 1.)
        result.update(relative_excess=float(normalized - 1.), active_log_return=float(np.log(normalized)),
                      excess_drawdown=float(max(0., reference_drawdown - result["maximum_drawdown"])))
        return result


def run(output):
    torch.set_num_threads(1)
    industries = Industries()
    markets = {name: history_for(name, FIRST_YEAR) for name in POOLS}
    history = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        if year >= FIRST_TEST:
            previous = output / "monthly-runs" / f"{year}.json"
            if not previous.is_file():
                raise ValueError(f"The shared comparison lock for {year} is missing")
            comparison = read(previous)
            weights = fit(history, year)
            scope = dict(year=year, training_episodes=sum(len(book["days"]) for _, _, book in history),
                         latest_label=max(maturity for _, _, book in history for _, maturity, _ in book["days"]))
            assert scope["latest_label"] < f"{year}-01-01"
            mining.save_torch(output / "stock-ranks" / f"{year}-weights.pt", {
                "scope": scope, "weights": {name: torch.from_numpy(value) for name, value in weights.items()},
            })
            results = {}
            for name in POOLS:
                controls = comparison["locked"][name]
                style = controls["execution"]
                benchmark = comparison["test"][name]["results"][controls["simple_baseline"]]
                book = Basket(name, year, 2, industries, weights)
                selected = {mode: {"standard": book.score(mode, style, False), "stress": book.score(mode, style, True)} for mode in MODES}
                for row in selected.values():
                    row["passed"] = pass_gate(row["standard"], benchmark["standard"], row["stress"], benchmark["stress"])
                results[name] = {"period": book.period, "execution": style, "test": selected}
                print("stock", year, name, {mode: round(row["standard"]["relative_excess"], 5) for mode, row in selected.items()}, flush=True)
            mining.save_json(output / "stock-ranks" / f"{year}.json", {"scope": scope, "results": results})
        if year == LAST_YEAR:
            break
        for pool, market in markets.items():
            path = output / "stock-stats" / f"{year}-{pool}.json"
            if not path.is_file():
                mining.save_json(path, sufficient_statistics(market, year))
            history.append((year, pool, read(path)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.output)
