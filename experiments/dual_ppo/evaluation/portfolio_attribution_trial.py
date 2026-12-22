"""Replay the same discoveries and dates to attribute stock-level portfolio returns."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from random import Random
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch

from experiments.dual_ppo.diagnostics.check_factor_search import OUTPUT, PAIRS, REWARD_TRAIN, FixedPool, rebuilt_roster, reward_models
from experiments.dual_ppo.diagnostics.check_ppo_design import evaluator_for, inputs
from experiments.dual_ppo.lower.factor_search_policy import draw_members
from experiments.dual_ppo.history_run import TEMPORAL_OPERATORS
from single_factor.data import PanelData
from single_factor.hierarchical.evaluation.metrics import portfolio_curve
from single_factor.hierarchical.comparison.training import seed_number
from single_factor.hierarchical.generation.evaluation import normalize
from single_factor.hierarchical.runtime.io import save_json
from single_factor.hierarchical.selection.config import file_hash


POOL = "csi500"
ATTEMPTS = 96
SEEDS = (17, 29)
EXECUTION_FIELDS = ("open", "close", "volume", "Ifsuspend", "if_up", "if_down")
BOOK = dict(top_k=50, rebalance_days=10, initial_cash=1_000_000., fee_rate=.0015,
            slippage=.0005, minimum_fee=5.)


class PortfolioReplay:
    def __init__(self, trading):
        self.trading = trading
        scoring = trading.panels["feedback"]
        panel = scoring.panel
        start = panel.max_backtrack_days
        end = start + panel.n_days + scoring.horizon
        dates = panel.dates[start:end]
        arrays = {name: panel._arrays[name][start:end] for name in EXECUTION_FIELDS}
        self.execution = SimpleNamespace(panel=PanelData(arrays, dates, panel.stock_ids))
        self.signal_days = panel.n_days
        self.recorded_signal_days = self.signal_days
        self.dates = dates
        benchmark = scoring.benchmark_values[start:end]
        if not np.isfinite(benchmark).all() or not (benchmark > 0).all():
            raise ValueError("Missing official benchmark in the replay window")
        self.index = benchmark / benchmark[0]
        self.benchmark = float(self.index[-1] - 1.)
        self.signals = {}

    def original(self, candidate):
        key = candidate.tree.id, candidate.direction
        if key not in self.signals:
            raw, standardized, _, _ = self.trading.segment(candidate.tree, "feedback")
            self.signals[key] = np.where(np.isfinite(raw), standardized * candidate.direction, np.nan)
        return self.signals[key]

    def strategy_signal(self, members, minimum=50):
        size = self.execution.panel.n_stocks
        if not members:
            return np.full((self.signal_days, size), np.nan)
        signals = np.stack([self.original(member) for member in members])
        available = np.isfinite(signals).any(0)
        weight = 1. / len(signals)
        combined = sum(weight * np.nan_to_num(axis, nan=0.) for axis in signals)
        return np.where(available & (available.sum(1) >= minimum)[:, None], combined, np.nan)

    def report(self, signal, settings=BOOK, *, target_weights=None, include_curve=True):
        net = portfolio_curve(self.execution, signal, settings, target_weights=target_weights)
        gross = portfolio_curve(self.execution, signal, settings, gross=True, target_weights=target_weights)
        daily = net.pop("daily")
        # After this planned rebalance, the old implementation leaves the original holdings in place.
        interval = settings["rebalance_days"]
        last_cut = min(((self.recorded_signal_days - 1) // interval + 1) * interval, len(daily) - 1)
        cut_nav = daily[last_cut]["nav"]
        result = dict(**net, gross_return=gross["net_return"], fee_and_slippage_drag=gross["net_return"] - net["net_return"],
                      benchmark_return=self.benchmark, net_excess=net["net_return"] - self.benchmark,
                      net_before_missed_rebalance=cut_nav - 1., net_after_missed_rebalance=daily[-1]["nav"] / cut_nav - 1.,
                      benchmark_after_missed_rebalance=float(self.index[-1] / self.index[last_cut] - 1.),
                      last_regular_close=daily[last_cut]["date"], commission=sum(day["commission"] for day in daily))
        if include_curve:
            result["daily"] = daily
        return result

    def tail_check(self, signal, interval=10, k=50):
        """Measure the traded tail against the eligible universe on scheduled signal dates."""
        opening = self.execution.panel._arrays["open"]
        periods = []
        for day in range(0, len(signal), interval):
            if day + interval + 1 >= len(opening):
                break
            eligible = np.flatnonzero(np.isfinite(signal[day]))
            if len(eligible) < k:
                continue
            buy, sell = opening[day + 1], opening[day + interval + 1]
            valid = np.isfinite(buy) & np.isfinite(sell) & (buy > 0) & (sell > 0)
            forward = np.divide(sell, buy, out=np.full(buy.shape, np.nan), where=valid) - 1.
            ranks = eligible[np.lexsort((eligible, -signal[day, eligible]))]
            top, bottom, market = (forward[ids] for ids in (ranks[:k], ranks[-k:], eligible))
            if not all(np.isfinite(v).any() for v in (top, bottom, market)):
                continue
            hi, lo, base = map(np.nanmean, (top, bottom, market))
            periods.append(dict(date=str(self.dates[day].date()), top_minus_pool=float(hi - base),
                                top_minus_bottom=float(hi - lo), priced_top=int(np.isfinite(top).sum())))
        return periods


class RefreshedReplay(PortfolioReplay):
    """Extend causal feature evaluation to every close in the locked execution window."""

    def __init__(self, trading, cache):
        super().__init__(trading)
        cache = Path(cache)
        meta = json.loads((cache / "manifest.json").read_bytes())
        full = PanelData.from_memmap(cache)
        first, last = full.dates.get_indexer([self.dates[0], self.dates[-1]])
        lookback = trading.config["lookback"]
        membership = np.load(cache / meta["membership_file"], mmap_mode="r")[first:last + 1]
        if (first < lookback or last < first or not full.dates[first:last + 1].equals(self.dates)
                or not np.all(membership.sum(axis=1) == 500) or set(trading.grammar.operators) - TEMPORAL_OPERATORS):
            raise ValueError("Causal features or membership do not cover all locked trading dates")
        previous = trading.panels["feedback"].panel.stock_ids
        known = set(previous)
        used = np.flatnonzero(membership.any(axis=0) | np.array([stock in known for stock in full.stock_ids]))
        ids = [full.stock_ids[i] for i in used]
        self.membership = membership[:, used]
        self.execution = SimpleNamespace(panel=PanelData(
            {name: full._arrays[name][first:last + 1, used] for name in EXECUTION_FIELDS}, self.dates, ids))
        self.signal_days = len(self.dates)
        previous_index = {stock: i for i, stock in enumerate(previous)}
        self.common = np.array([previous_index.get(stock, -1) for stock in ids])
        if self.membership[:self.recorded_signal_days, self.common < 0].any():
            raise ValueError("The earlier replay was missing an active stock during its decision window")
        self.tail_panels = []
        tail = slice(first + self.recorded_signal_days - lookback, last + 1)
        for columns in (np.flatnonzero(self.common >= 0), np.flatnonzero(self.common < 0)):
            if len(columns):
                panel = PanelData({name: np.ascontiguousarray(values[tail, used[columns]])
                                   for name, values in full._arrays.items()}, full.dates[tail],
                                  [ids[i] for i in columns], lookback)
                self.tail_panels.append((columns, panel))

    def original(self, candidate):
        key = candidate.tree.id, candidate.direction
        if key not in self.signals:
            # Keep the audited first block byte-identical. Rolling float32 reductions can vary with the batch shape.
            # Each tail block evaluates only per-stock temporal operators through the current close.
            start = self.recorded_signal_days
            signal = np.full(self.membership.shape, np.nan)
            common = self.common >= 0
            old, z, _, _ = self.trading.segment(candidate.tree, "feedback")
            signal[:start, common] = np.where(np.isfinite(old), candidate.direction * z, np.nan)[:, self.common[common]]
            values = np.full(self.membership[start:].shape, np.nan)
            expression = self.trading.grammar.compile(candidate.tree)
            for columns, panel in self.tail_panels:
                values[:, columns] = expression.evaluate(panel).cpu().numpy()
            valid = self.membership[start:] & np.isfinite(values)
            standardized, _, _ = normalize(values, valid)
            signal[start:] = np.where(valid, standardized * candidate.direction, np.nan)
            self.signals[key] = signal
        return self.signals[key]


def factor_sleeves(signals, shape, *, k=50):
    """Equal-weight a TopK stock sleeve per member in one shared trading account."""
    desired = np.zeros(shape)
    if signals:
        for signal in signals:
            for day, axis in enumerate(signal):
                valid = np.flatnonzero(np.isfinite(axis))
                if len(valid) >= k and np.ptp(axis[valid]) > 1e-12:
                    members = valid[np.lexsort((valid, -axis[valid]))[:k]]
                    desired[day, members] += 1. / (k * len(signals))
    return desired


def ranked_weights(signal, breadth, *, sleeves=None):
    """Keep the requested stock count, optionally prioritizing the independent factor votes."""
    weights = np.zeros(signal.shape)
    for day, k in enumerate(breadth):
        axis = signal[day]
        valid = np.flatnonzero(np.isfinite(axis))
        if k == 0 or len(valid) < k or np.ptp(axis[valid]) <= 1e-12:
            continue
        votes = sleeves[day, valid] if sleeves is not None else np.zeros(len(valid))
        members = valid[np.lexsort((valid, -axis[valid], -votes))[:k]]
        weights[day, members] = 1. / k
    return weights


def checked(members, factors):
    return [member for member in members if factors[member.tree.id]["passed"]]


def locked_selection(models, mining, roster, archive_outcome, trading):
    observation = mining.observation(roster, mining.config["upper"]["max_members"])
    chosen = {}
    for style, selector in models.items():
        indices = draw_members(selector, observation, greedy=True)
        members = [roster[index] for index in indices]
        net = trading.report(trading.strategy_signal(members))["net_return"]
        if not np.isclose(net, archive_outcome[style]["greedy"]["portfolio_net_return"], atol=2e-8, rtol=0):
            raise ValueError(f"Upper portfolio {style} does not reproduce the locked net return: {net}")
        chosen[style] = members
    return chosen


def diagnose_arm(trading, roster, factors, selected):
    single = {}
    for member in roster:
        identity = member.tree.id
        item = factors[identity]
        signal = trading.strategy_signal([member])
        row = trading.report(signal)
        if item["passed"] and not np.isclose(row["net_return"], item["individual_backtest"]["portfolio_net_return"],
                                            atol=2e-8, rtol=0):
            raise ValueError(f"Single-factor replay differs for {identity}")
        single[identity] = dict(formula=item["formula"], direction=member.direction, passed=item["passed"],
                                metrics=item["check"], result=row, tail=trading.tail_check(signal))
    reports = {}
    cases = {"all_verified": checked(roster, factors)}
    for style, members in selected.items():
        cases[style] = members
        cases[f"{style}_verified"] = checked(members, factors)
        sleeve_signal = trading.strategy_signal(members)
        weights = factor_sleeves([trading.original(member) for member in members],
                                 trading.execution.panel._arrays["open"].shape)
        reports[f"{style}_sleeves"] = dict(members=[c.tree.id for c in members],
                                          result=trading.report(sleeve_signal, target_weights=weights))
    for name, members in cases.items():
        signal = trading.strategy_signal(members)
        reports[name] = dict(members=[c.tree.id for c in members], result=trading.report(signal),
                             tail=trading.tail_check(signal))
    return dict(single=single, combinations=reports)


def compare_execution(trading, members):
    signal = trading.strategy_signal(members)
    shape = trading.execution.panel._arrays["open"].shape
    sleeves = factor_sleeves([trading.original(member) for member in members], shape)
    sleeve_breadth = (sleeves > 0.).sum(1)
    breadth_matched = ranked_weights(signal, sleeve_breadth)
    exposure = sleeves.sum(1, keepdims=True)
    funded_sleeves = np.divide(sleeves, exposure, out=np.zeros_like(sleeves), where=exposure > 0.)
    votes50 = ranked_weights(signal, np.minimum(50, sleeve_breadth), sleeves=sleeves)
    choices = dict(score_top50=(signal, BOOK, None),
                   score_top100=(trading.strategy_signal(members, 100), {**BOOK, "top_k": 100}, None),
                   score_five_days=(signal, {**BOOK, "rebalance_days": 5}, None),
                   score_twenty_days=(signal, {**BOOK, "rebalance_days": 20}, None),
                   score_buffer=(signal, {**BOOK, "hold_buffer": 20}, None),
                   score_matched_breadth=(signal, BOOK, breadth_matched),
                   score_matched_breadth_exposure=(signal, BOOK, breadth_matched * exposure),
                   votes_top50=(signal, BOOK, votes50),
                   sleeves=(signal, BOOK, sleeves),
                   sleeves_full_exposure=(signal, BOOK, funded_sleeves))
    results = {}
    for label, (scores, settings, weights) in choices.items():
        interval = settings["rebalance_days"]
        scheduled = np.arange(0, len(scores), interval)
        scheduled = scheduled[scheduled < len(trading.dates) - 1]
        targets = ((weights[scheduled] > 0.).sum(1) if weights is not None else
                   np.minimum(settings["top_k"], np.isfinite(scores[scheduled]).sum(1)))
        scheduled_exposure = weights[scheduled].sum(1) if weights is not None else targets / settings["top_k"]
        results[label] = dict(**trading.report(scores, settings, target_weights=weights, include_curve=False),
                              signal_rebalances=int((targets > 0).sum()), expected_breadth=float(np.mean(targets)),
                              target_exposure=float(np.mean(scheduled_exposure)))
    return results


def verify_tail_gate(verification, candidates):
    # The label verification window, including next-open prices, has matured before the trading start.
    minimum_edge = 2. * (BOOK["fee_rate"] + BOOK["slippage"])
    accepted = []
    for candidate in candidates:
        observations = verification.tail_check(verification.strategy_signal([candidate]))
        if len(observations) >= 2 and np.mean([item["top_minus_pool"] for item in observations]) >= minimum_edge:
            accepted.append(candidate)
    return accepted


def random_selection_retest(trading, refreshed, roster, size, seed, expected, draws):
    """Keep the archived uniform portfolios, then run the same groups with the two execution rules."""
    rng = Random(seed)
    schedules = [tuple(sorted(rng.sample(range(len(roster)), size))) for _ in range(draws)]
    returns = {}
    for indices in dict.fromkeys(schedules):
        members = [roster[i] for i in indices]
        old_signal = trading.strategy_signal(members)
        signal = refreshed.strategy_signal(members)
        weights = factor_sleeves([refreshed.original(member) for member in members], signal.shape)
        returns[indices] = dict(original=trading.report(old_signal, include_curve=False)["net_return"],
                                score=refreshed.report(signal, include_curve=False)["net_return"],
                                sleeves=refreshed.report(signal, target_weights=weights, include_curve=False)["net_return"])
    result = {key: mean(returns[group][key] for group in schedules) for key in ("original", "score", "sleeves")}
    if not np.isclose(result["original"], expected, atol=2e-8, rtol=0.):
        raise ValueError("Uniform comparison failed to reproduce the archived search budget and return")
    return dict(draws=draws, unique=len(returns), net_returns=result)


def save_csv_reports(audit, retest):
    def write(name, rows):
        with (OUTPUT / f"{POOL}_{name}_{ATTEMPTS}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    singles, combinations = [], []
    for window, block in retest.items():
        for seed, arms in block["seeds"].items():
            for arm, data in arms.items():
                context = dict(window=window, seed=seed, arm=arm, start=block["start"], end=block["end"])
                original = audit["windows"][str(window)]["seeds"][str(seed)][arm]
                for identity, factor in data["individual_verified"].items():
                    old = original["single"][identity]
                    singles.append(dict(**context, factor_id=identity, formula=factor["formula"], direction=old["direction"],
                                        **old["metrics"], old_net=old["result"]["net_return"],
                                        refreshed_net=factor["result"]["net_return"], benchmark=factor["result"]["benchmark_return"]))
                for name, group in data["combinations"].items():
                    for strategy, score in group["trials"].items():
                        combinations.append(dict(**context, group=name, strategy=strategy, member_count=len(group["members"]),
                                                 factors="|".join(group["members"]), **{key: score[key] for key in (
                            "net_return", "gross_return", "benchmark_return", "net_excess", "turnover", "fill_ratio",
                            "signal_rebalances", "expected_breadth", "target_exposure")}))
    write("individual_verified", singles)
    write("portfolio_backtests", combinations)


def run(*, retest=False):
    _, _, config, grammar = inputs(POOL)
    tasks = config["tasks"]
    lower_path = OUTPUT / f"{POOL}_equal_budget_{ATTEMPTS}.json"
    upper_path = OUTPUT / f"{POOL}_trade_reward_upper_{ATTEMPTS}.json"
    lower = json.loads(lower_path.read_bytes())
    upper = json.loads(upper_path.read_bytes())
    if (lower["attempts_per_window_seed"] != ATTEMPTS or set(lower["seeds"]) != set(map(str, SEEDS))
            or tuple(upper["train_windows"]) != REWARD_TRAIN):
        raise ValueError("Archived search or selector protocol differs")
    audit_path = OUTPUT / f"{POOL}_portfolio_attribution_{ATTEMPTS}.json"
    lower_sha, upper_sha = file_hash(lower_path), file_hash(upper_path)
    if retest:
        audit = json.loads(audit_path.read_bytes())
        if (audit["lower_sha256"], audit["upper_sha256"]) != (lower_sha, upper_sha):
            raise ValueError("Input snapshots changed since the original attribution run")
    else:
        training = [FixedPool(tasks[index], config, grammar) for index in REWARD_TRAIN]
        models, _ = reward_models(grammar, config, training, SEEDS, POOL)
    results = {}
    for check_index, trade_index in PAIRS:
        mining = evaluator_for(tasks[check_index], config, grammar)
        trading = PortfolioReplay(evaluator_for(tasks[trade_index], config, grammar))
        if retest:
            refreshed = RefreshedReplay(trading.trading, tasks[trade_index]["feedback"]["cache"])
            verification = PortfolioReplay(mining)
        by_seed = {}
        for seed in SEEDS:
            window = lower["seeds"][str(seed)]["windows"][str(check_index)]
            if (window["verification_labels_end"] >= str(trading.dates[0].date())
                    or window["trade_labels_end"] != str(trading.dates[-1].date())):
                raise ValueError("Verification and trading replay dates differ")
            frozen = upper["windows"][str(check_index)]["seeds"][str(seed)]
            result = {}
            for arm, cohort in window["arms"].items():
                if cohort["attempts"] != ATTEMPTS:
                    raise ValueError("Unequal mining budget")
                roster, _ = rebuilt_roster(cohort, mining)
                if retest:
                    saved = audit["windows"][str(check_index)]["seeds"][str(seed)][arm]
                    indexed = {c.tree.id: c for c in roster}
                    groups = {key: [indexed[i] for i in saved["combinations"][key]["members"]]
                              for key in ("legacy", "trade_reward", "trade_reward_verified", "all_verified")}
                    groups["verified_tail"] = verify_tail_gate(verification, groups["all_verified"])
                    combinations = {key: dict(members=[c.tree.id for c in members],
                                              trials=compare_execution(refreshed, members)) for key, members in groups.items()}
                    individual = {}
                    for candidate in groups["all_verified"]:
                        identity = candidate.tree.id
                        signal = refreshed.strategy_signal([candidate])
                        individual[identity] = dict(formula=cohort["factors"][identity]["formula"],
                                                    result=refreshed.report(signal, include_curve=False),
                                                    tail=refreshed.tail_check(signal))
                    random = random_selection_retest(trading, refreshed, roster, len(groups["trade_reward"]),
                                                     seed_number(seed, check_index, "trade_reward"),
                                                     frozen[arm]["trade_reward"]["random"]["portfolio_net_return"],
                                                     upper["proposals"])
                    result[arm] = dict(combinations=combinations, individual_verified=individual, random=random)
                else:
                    chosen = locked_selection(models[seed], mining, roster, frozen[arm], trading)
                    result[arm] = diagnose_arm(trading, roster, cohort["factors"], chosen)
            by_seed[seed] = result
        results[check_index] = dict(start=str(trading.dates[0].date()), end=str(trading.dates[-1].date()),
                                    signal_end=str(trading.dates[trading.signal_days - 1].date()),
                                    seeds=by_seed)
        print(POOL, check_index, "attribution complete", flush=True)
    path = (OUTPUT / f"{POOL}_portfolio_retest_{ATTEMPTS}.json") if retest else audit_path
    save_json(path, dict(search_attempts=ATTEMPTS, seed_count=len(SEEDS), strategy=BOOK,
                         lower_sha256=lower_sha, upper_sha256=upper_sha, windows=results))
    if retest:
        save_csv_reports(audit, results)
    print(path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retest", action="store_true", help="use the audited factors and refresh through the same final date")
    args = parser.parse_args()
    torch.set_num_threads(2)
    run(retest=args.retest)
