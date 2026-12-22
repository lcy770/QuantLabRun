"""Compare 5/10/20-session execution on exactly the same locked factor signals."""
from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from experiments.dual_ppo.coverage_studies.strict_coverage_study import DEFAULT, FLAGS, HORIZON, POOLS
from experiments.dual_ppo.upper.portfolio_book import BOOK, DOUBLE_COST, mining, normalize, portfolio_curve, read, rng_for
from experiments.dual_ppo.evaluation.walk_forward_selector_trial import History
from single_factor.data import PanelData
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.selection.evaluation import daily_correlation
from single_factor.hierarchical.selection.config import load_selection_config

CADENCES = (5, 10, 20)
YEARS = tuple(range(2020, 2027))


class CompleteHistory(History):
    def __init__(self, pool, cache, lookback):
        self.name, self.lookback = pool, lookback
        self.panel = PanelData.from_memmap(cache)
        self.dates = self.panel.dates.values.astype("datetime64[D]")
        self.member = np.load(cache / "membership.npy", mmap_mode="r")
        self.market = np.load(cache / "market_state.npy", mmap_mode="r")
        self.index = np.load(cache / "benchmark.npy", mmap_mode="r")

    def execution(self, first, last, *, opening_only=True):
        fields = {field: self.panel._arrays[field][first:last + 1] for field in ("open", "close", "volume", *FLAGS)}
        panel = PanelData(fields, self.panel.dates[first:last + 1], self.panel.stock_ids)
        return SimpleNamespace(panel=panel), self.index[first:last + 1] / self.index[first]


def locked_candidates(market, grammar, config, library, year, half, first, last):
    evaluator, windows = market.make(grammar, config, first, last, with_feedback=False)
    sampled = rng_for("complete_coverage_cadence", year, market.name, half).sample(library, min(160, len(library)))
    candidates = []
    for i, tree in enumerate(sampled):
        candidate, eligible = evaluator.assess(tree, f"cadence_{i}")
        if eligible:
            ready = evaluator.directed_metrics(tree, "validation", candidate.direction)
            if not ready.get("error") and np.isfinite(ready["rank_ic"]):
                candidates.append((ready["rank_ic"], candidate))
    candidates = [item for _, item in sorted(candidates, key=lambda pair: (-pair[0], pair[1].tree.id))]
    observation = evaluator.observation(candidates, None)
    selected, seen = [], set()
    for candidate in candidates:
        if candidate.signal_hash in seen:
            continue
        seen.add(candidate.signal_hash)
        selected.append(candidate)
        if len(selected) == observation.maximum:
            break
    if not selected:
        raise ValueError("No candidate met the known search gates")
    return selected, windows


def factor_signals(market, grammar, candidates, first, last):
    panel = market.features(first, last)
    members = market.member[first:last + 1]
    data = []
    for candidate in candidates:
        raw = grammar.compile(candidate.tree).evaluate(panel).detach().cpu().numpy()
        z, present, _ = normalize(raw, members)
        data.append(np.where(present, candidate.direction * z, np.nan))
    matrix = np.stack(data)
    n = np.isfinite(matrix).sum(0)
    combined = np.divide(np.nansum(matrix, axis=0), n, out=np.full(n.shape, np.nan), where=n > 0)
    return matrix, combined


def accuracy(signal, targets):
    good = np.isfinite(signal) & np.isfinite(targets)
    rank_x = pd.DataFrame(np.where(good, signal, np.nan)).rank(axis=1).to_numpy()
    rank_y = pd.DataFrame(np.where(good, targets, np.nan)).rank(axis=1).to_numpy()
    ic, rank = daily_correlation(signal, targets), daily_correlation(rank_x, rank_y)
    defined = ic[np.isfinite(ic)]
    mean = float(defined.mean()) if len(defined) else None
    spread = float(defined.std()) if len(defined) else 0.
    return dict(ic=mean, rank_ic=float(np.nanmean(rank)) if np.isfinite(rank).any() else None,
                icir=mean / spread if spread > 0. else None, coverage=float(good.sum() / max(np.isfinite(targets).sum(), 1)))


def trade(execution, index, signal, cadence, fee):
    scoring = np.where((np.isfinite(signal).sum(1) >= 50)[:, None], signal, np.nan)
    result = portfolio_curve(execution, scoring, dict(fee, rebalance_days=cadence))
    result.pop("daily")
    result["relative_excess"] = float((1. + result["net_return"]) / index[-1] - 1.)
    result["benchmark_return"] = float(index[-1] - 1.)
    return result


def replay(market, config, grammar, library, year, half):
    limits = ("01-01", "06-30") if half == 1 else ("07-01", "12-31")
    first, last = market.bounds(*(f"{year}-{part}" for part in limits))
    candidates, windows = locked_candidates(market, grammar, config, library, year, half, first, last)
    assert windows["validation"]["label_end"] < str(market.dates[first])
    signals, combined = factor_signals(market, grammar, candidates, first, last)
    execution, index = market.execution(first, last)
    mature = market.bounded_slice(first, last - HORIZON - 1)
    by_cadence = {cadence: {tag: trade(execution, index, combined, cadence, settings)
                            for tag, settings in (("standard", BOOK), ("stress", DOUBLE_COST))}
                  for cadence in CADENCES}
    individuals = []
    for candidate, signal in zip(candidates, signals, strict=True):
        beliefs = accuracy(signal[:len(mature.target)], mature.target)
        individuals.append(dict(id=candidate.tree.id, expression=candidate.tree.text(), direction=candidate.direction,
                                metrics=beliefs, trade=trade(execution, index, signal, 10, BOOK)))
    return dict(period=market.calendar(first, last), known_windows=windows, factor_count=len(candidates),
                combination=accuracy(combined[:len(mature.target)], mature.target),
                individuals=individuals, cadence=by_cadence)


@torch.inference_mode()
def run(root, config_path):
    torch.set_num_threads(1)
    config = load_selection_config(config_path)
    grammar = Grammar(**config["grammar"])
    library = [grammar.validate(Node.from_dict(json.loads(line)["ast"]))
               for line in (root / "library" / "library.jsonl").read_bytes().splitlines()]
    for year in YEARS:
        path = root / "cadence" / f"{year}.json"
        if path.is_file():
            continue
        results = {}
        for pool in POOLS:
            market = CompleteHistory(pool, root / "panels" / pool, config["lookback"])
            before = replay(market, config, grammar, library, year, 1)
            lock = max(CADENCES, key=lambda cadence: min(np.log1p(row["net_return"]) + .30 * row["maximum_drawdown"]
                for row in before["cadence"][cadence].values()))
            mining.save_json(root / "cadence" / f"{year}-{pool}-lock.json",
                             dict(pool=pool, year=year, selected_days=lock, validation=before))
            after = replay(market, config, grammar, library, year, 2)
            assert before["period"]["end"] < after["period"]["start"]
            results[pool] = dict(selected_days=lock, **after)
            print(year, pool, "locked", lock, "net",
                  {n: round(100 * row["standard"]["net_return"], 2) for n, row in after["cadence"].items()}, flush=True)
        mining.save_json(path, dict(year=year, pools=results))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    args = parser.parse_args()
    run(args.root, args.root / "smoke_trade_protocol" / "config.json")
