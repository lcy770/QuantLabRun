"""Replay continuous factor weights on the same frozen upper-PPO choices."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments.dual_ppo.upper.count.upper_cardinality_trial import BOOK, DOUBLE_COST, POOLS, RISK, RISK_TOLERANCE, History, mining, normalize, portfolio_curve, read
from experiments.dual_ppo.upper.rolling.upper_monthly_books import RecentHistory
from experiments.dual_ppo.upper.rolling.upper_rolling_books import LAST_YEAR
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import FIRST_TEST, baseline, inputs, realized
from experiments.dual_ppo.evaluation.walk_forward_selector_trial import LABEL_END

BLOCK = BOOK["rebalance_days"]
MEMORY = 3 * BLOCK
METHODS = ("full_equal", "ppo_equal", "full_diverse", "full_ic", "ppo_diverse", "ppo_ic")
METRICS = ("net_return", "relative_excess", "active_log_return", "maximum_drawdown", "excess_drawdown", "turnover", "fill_ratio")


def simplex(score):
    descending = np.sort(score)[::-1]
    offsets = (descending.cumsum() - 1.) / np.arange(1, len(score) + 1)
    threshold = offsets[np.flatnonzero(descending > offsets)[-1]]
    return np.maximum(score - threshold, 0.)


class FactorTape:
    def __init__(self, market, grammar, record, *, estimate_weights=True):
        calendar = record["outcome_calendar"]
        self.market = market
        self.first, self.last = market.bounds(calendar["start"], calendar["end"])
        self.left = self.first - MEMORY - LABEL_END if estimate_weights else self.first
        if self.left < market.lookback:
            raise ValueError("Insufficient warmup for factor weights")
        panel = market.features(self.left, self.last)
        member = market.member[self.left:self.last + 1]
        signals = []
        for entry in record["roster"]:
            tree = grammar.parse(entry["formula"])
            if tree.id != entry["id"]:
                raise ValueError("Roster expression changed during replay")
            raw = grammar.compile(tree).evaluate(panel).detach().cpu().numpy()
            z, valid, _ = normalize(raw, member)
            signals.append(np.where(valid, z * entry["direction"], np.nan).astype("float32"))
        self.z = np.stack(signals)
        self.execution, self.index = market.execution(self.first, self.last, opening_only=True)
        self.shape = member[self.first - self.left:].shape
        self.days = range(self.first, self.last, BLOCK)
        self.stats = self.historical_statistics() if estimate_weights else {}

    def historical_statistics(self):
        price = self.market.panel._arrays["open"]
        statistics = {}
        for day in self.days:
            # An as-of decision uses only returns ending strictly before the signal date.
            stop = day - LABEL_END
            start = stop - MEMORY
            maturity = stop - 1 + LABEL_END
            assert self.left <= start and maturity < day
            entry, exit_price = price[start + 1:stop + 1], price[start + LABEL_END:stop + LABEL_END]
            member = self.market.member[start:stop]
            present = member & np.isfinite(entry) & np.isfinite(exit_price) & (entry > 0.) & (exit_price > 0.)
            returns = np.divide(exit_price, entry, out=np.full(entry.shape, np.nan), where=present) - 1.
            signals = self.z[:, start - self.left:stop - self.left].astype(float)
            common = np.isfinite(signals) & present[None, :, :]
            n = np.maximum(common.sum(axis=2), 1)
            a, b = np.where(common, signals, 0.), np.where(common, returns, 0.)
            numerator = (a * b).sum(axis=2) - a.sum(axis=2) * b.sum(axis=2) / n
            var_a = ((a * a).sum(axis=2) - a.sum(axis=2) ** 2 / n).clip(0.)
            var_b = ((b * b).sum(axis=2) - b.sum(axis=2) ** 2 / n).clip(0.)
            denominator = np.sqrt(var_a * var_b)
            daily_ic = np.divide(numerator, denominator, out=np.zeros_like(numerator),
                                 where=(n >= 50) & (denominator > 1e-12))
            by_block = daily_ic.reshape(len(signals), -1, BLOCK).mean(axis=2)
            expected_ic = np.median(by_block, axis=1) - .25 * by_block.std(axis=1)
            flat = np.nan_to_num(signals, nan=0.).reshape(len(signals), -1)
            flat /= np.maximum(np.linalg.norm(flat, axis=1), 1e-7)[:, None]
            covariance = flat @ flat.T
            statistics[day] = (expected_ic, covariance, str(self.market.dates[maturity]))
        return statistics

    def weights(self, chosen, previous, day, method):
        equal = np.full(len(chosen), 1. / len(chosen))
        if method.endswith("equal") or len(chosen) == 1:
            return equal
        expected, covariance, _ = self.stats[day]
        penalty = .65 * covariance[np.ix_(chosen, chosen)] + .35 * np.eye(len(chosen))
        penalty += 1.5 * np.eye(len(chosen))
        anchor = equal if previous is None else .65 * equal + .35 * previous
        strength = 3. if method.endswith("_ic") else 0.
        linear = 1.5 * anchor + strength * expected[list(chosen)]
        step = 1. / np.linalg.norm(penalty, ord=2)
        weights = anchor
        for _ in range(35):
            weights = simplex(weights - step * (penalty @ weights - linear))
        return weights

    def combine(self, chosen, weights, day):
        values = self.z[list(chosen), day - self.left]
        denominator = np.isfinite(values).T @ weights
        return np.divide(weights @ np.nan_to_num(values, nan=0.), denominator,
                         out=np.full(values.shape[1], np.nan), where=denominator > 0.)

    def signal(self, chosen, method):
        signal = np.full(self.shape, np.nan)
        previous = None
        trace = []
        for day, (_, _, maturity) in self.stats.items():
            weights = self.weights(chosen, previous, day, method)
            signal[day - self.first] = self.combine(chosen, weights, day)
            trace.append(dict(signal_date=str(self.market.dates[day]), latest_mature_return=maturity,
                              effective_factors=float(1. / (weights @ weights)), weights=weights.tolist()))
            previous = weights
        return signal, trace

    def backtest(self, signal, fee):
        result = portfolio_curve(self.execution, signal, fee)
        ratio = (1. + result["net_return"]) / self.index[-1]
        benchmark_dd = float(np.min(self.index / np.maximum.accumulate(self.index) - 1.))
        result.update(relative_excess=float(ratio - 1.), active_log_return=float(np.log(ratio)),
                      excess_drawdown=max(0., benchmark_dd - result["maximum_drawdown"]))
        return {name: result[name] for name in METRICS}


def average(rows):
    return {name: mean(row[name] for row in rows) for name in METRICS}


def beats(candidate, control):
    a, b = candidate["standard"], control["standard"]
    x, y = candidate["stress"], control["stress"]
    return bool(a["net_return"] > b["net_return"] + 1e-12 and a["fill_ratio"] >= .90
                and a["maximum_drawdown"] >= b["maximum_drawdown"] - RISK_TOLERANCE
                and x["maximum_drawdown"] >= y["maximum_drawdown"] - RISK_TOLERANCE
                and x["active_log_return"] - RISK * x["excess_drawdown"] >
                y["active_log_return"] - RISK * y["excess_drawdown"] + 1e-12)


@torch.inference_mode()
def run(source, output, checkpoint, start, end):
    torch.set_num_threads(1)
    cfg = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]
    grammar = mining.Grammar(**cfg["grammar"])
    for year in range(start, end + 1):
        path = output / f"{year}.json"
        if path.is_file():
            continue
        lock = read(source / "experiments" / f"{year}-formula-ppo-lock.json")
        assert all(int(book[:4]) < year for book in lock["books"])
        pools = {}
        for pool in POOLS:
            market = (RecentHistory(pool, cfg["lookback"], aligned=True) if year > LAST_YEAR
                      else History(pool, cfg["lookback"]))
            record = inputs(source, year, 2, pool)
            if not record["invariant_formulas"]:
                raise ValueError("Expected the adjusted-basis-invariant roster")
            ppo = [tuple(record["groups"][slot]) for slot in lock["decisions"][pool]["ppo_formula"]]
            full = [tuple(range(len(record["roster"])))]
            tape = FactorTape(market, grammar, record)
            trace, results = {}, {}
            for method in METHODS:
                selected = ppo if method.startswith("ppo") else full
                signals, trace[method] = zip(*(tape.signal(chosen, method) for chosen in selected), strict=True)
                results[method] = {tag: average([tape.backtest(signal, fee) for signal in signals])
                                   for tag, fee in (("standard", BOOK), ("stress", DOUBLE_COST))}
            outcome = realized(source, record)
            for tag in ("standard", "stress"):
                assert abs(results["full_equal"][tag]["net_return"] - outcome[tag]["full"]["net_return"]) < .0015
                old = average([outcome[tag]["groups"][index]
                               for index in lock["decisions"][pool]["ppo_formula"]])
                assert abs(results["ppo_equal"][tag]["net_return"] - old["net_return"]) < .0015
            reference = {tag: baseline(outcome[tag], lock["baseline"]) for tag in ("standard", "stress")}
            random = {}
            for tag in ("standard", "stress"):
                random[tag] = average([average([outcome[tag]["groups"][index]
                                               for index in record["blocks"][str(len(group))]]) for group in ppo])
            gate = {}
            for method, row in results.items():
                anchor = results["ppo_equal" if method.startswith("ppo") else "full_equal"]
                gate[method] = dict(same_factors=beats(row, anchor), locked_simple=beats(row, reference),
                                    same_count_random=beats(row, random) if method.startswith("ppo") else None)
            pools[pool] = dict(period=record["outcome_calendar"], baseline=reference, same_count_random=random,
                               results=results, gate=gate, traces=trace,
                               factor_ids=dict(full=[item["id"] for item in record["roster"]],
                                               ppo=[[record["roster"][i]["id"] for i in chosen] for chosen in ppo]))
            print(year, pool, {name: (round(100 * row["standard"]["relative_excess"], 2), gate[name])
                               for name, row in results.items()}, flush=True)
            del tape, market
        mining.save_json(path, dict(year=year, locked_simple=lock["baseline"], pools=pools))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--start", type=int, default=FIRST_TEST)
    parser.add_argument("--end", type=int, default=LAST_YEAR + 1)
    options = parser.parse_args()
    run(options.source, options.output, options.checkpoint, options.start, options.end)
