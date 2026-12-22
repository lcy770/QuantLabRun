"""Let upper PPO add incremental factor ranks to a fully invested reference."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from experiments.dual_ppo.upper.count.upper_cardinality_trial import BOOK, DOUBLE_COST, POOLS, RISK, SEEDS, History, menu_features, mining, read, train_policy
from experiments.dual_ppo.upper.count.upper_contextual_count_trial import normalized
from experiments.dual_ppo.upper.portfolio.upper_factor_weight_trial import FactorTape, average, beats
from experiments.dual_ppo.upper.policy.upper_formula_ppo_trial import make_state
from experiments.dual_ppo.upper.policy.upper_marginal_credit_trial import FactorStructure
from experiments.dual_ppo.upper.rolling.upper_monthly_books import NAMES, RecentHistory, combine, rank, sleeve_scores
from experiments.dual_ppo.upper.rolling.upper_rolling_books import FIRST_YEAR, LAST_YEAR, book_id
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import FIRST_TEST, inputs

ANCHOR = [i for i, name in enumerate(NAMES) if name != "value"]
RESIDUAL_SHARE = .30
MIN_COVERAGE = .85
CONTROLS = ("anchor", "trend", "all_residual")


def pack_menu(record, encoder):
    menu = make_state(encoder, record, "ppo_formula")
    null = np.zeros(menu.features.shape[1])
    width = len(record["features"][0])
    null[width - 9:width] = menu.features[0, width - 9:width]
    menu.features = np.vstack([null, menu.features])
    menu.blocks = {0: [0], **{size: [index + 1 for index in options] for size, options in menu.blocks.items()}}
    return menu


def evaluate_book(market, record, grammar):
    tape = FactorTape(market, grammar, record, estimate_weights=False)
    anchor, trend = {}, {}
    for day in tape.days:
        sleeves = sleeve_scores(market, day)
        member = market.member[day]
        anchor[day] = rank(combine(sleeves[ANCHOR]), member)
        trend[day] = sleeves[NAMES.index("trend")]
    all_factors = tuple(range(len(record["roster"])))
    memo = {}

    def execute(group=(), use_trend=False):
        identity = tuple(group), use_trend
        if identity in memo:
            return memo[identity]
        signal = np.full(tape.shape, np.nan)
        weight = np.full(len(group), 1. / len(group)) if group else ()
        for day in tape.days:
            reference = trend[day] if use_trend else anchor[day]
            updated = reference
            if group:
                extra = tape.combine(group, weight, day)
                member = market.member[day]
                if np.isfinite(extra[member]).mean() >= MIN_COVERAGE:
                    residual = rank(extra, member)
                    updated = np.where(np.isfinite(residual), (1. - RESIDUAL_SHARE) * reference + RESIDUAL_SHARE * residual,
                                       reference)
            signal[day - tape.first] = updated
        result = {mode: tape.backtest(signal, fee) for mode, fee in (("standard", BOOK), ("stress", DOUBLE_COST))}
        memo[identity] = result
        return result

    groups = [execute(), *(execute(group) for group in record["groups"])]
    return dict(groups=groups, anchor=groups[0], trend=execute(use_trend=True), all_residual=execute(all_factors))


def training_labels(book):
    anchor = book["anchor"]
    targets = []
    for trial in book["groups"]:
        active = min(trial[tag]["active_log_return"] - anchor[tag]["active_log_return"] for tag in ("standard", "stress"))
        risk = max(0., *(anchor[tag]["maximum_drawdown"] - trial[tag]["maximum_drawdown"]
                         for tag in ("standard", "stress")))
        targets.append(dict(active_log_return=active, excess_drawdown=risk))
    return targets


def prepare(source, output, grammar, lookback):
    for year in range(FIRST_YEAR, LAST_YEAR + 2):
        for pool in POOLS:
            market = (RecentHistory(pool, lookback, aligned=True) if year > LAST_YEAR else History(pool, lookback))
            for half in (1, 2):
                path = output / "outcomes" / f"{book_id(year, half, pool)}.json"
                if path.is_file():
                    continue
                record = inputs(source, year, half, pool)
                if not record.get("without_valuation"):
                    raise ValueError("Residual experiment requires valuation-independent candidate inputs")
                results = evaluate_book(market, record, grammar)
                mining.save_json(path, dict(id=record["id"], year=year, **results))
                print(record["id"], "residual portfolios", len(results["groups"]), flush=True)
            del market


def gate_summary(scores, decisions, size_blocks, reference_name):
    chosen = {tag: average([scores["groups"][index][tag] for index in decisions]) for tag in ("standard", "stress")}
    sizes = {index: size for size, block in size_blocks.items() for index in block}
    random = {tag: average([average([scores["groups"][idx][tag] for idx in size_blocks[sizes[action]]])
                            for action in decisions]) for tag in ("standard", "stress")}
    return dict(selected=chosen, matched_random=random, baseline=scores[reference_name], anchor=scores["anchor"],
                counts=[sizes[action] for action in decisions],
                gate=dict(locked=beats(chosen, scores[reference_name]), matched=beats(chosen, random),
                          extra_over_anchor=beats(chosen, scores["anchor"])))


def robust_baseline(payoff):
    return max(CONTROLS, key=lambda name: min(val["active_log_return"] - RISK * val["excess_drawdown"]
                                              for val in payoff[name].values()))


def run(source, output, checkpoint):
    torch.set_num_threads(1)
    config = torch.load(checkpoint, weights_only=True, map_location="cpu")["config"]
    grammar = mining.Grammar(**config["grammar"])
    encoder = FactorStructure(grammar)
    with torch.inference_mode():
        prepare(source, output, grammar, config["lookback"])
    for year in range(FIRST_TEST, LAST_YEAR + 2):
        path = output / "experiments" / f"{year}.json"
        if path.is_file():
            continue
        entries = []
        for past in range(FIRST_YEAR, year):
            for pool in POOLS:
                for half in (1, 2):
                    record = inputs(source, past, half, pool)
                    if record["outcome_calendar"]["end"] >= f"{year}-01-01":
                        raise ValueError("A training reward crosses the forecast origin")
                    results = read(output / "outcomes" / f"{record['id']}.json")
                    entries.append((pack_menu(record, encoder), training_labels(results)))
        packing = normalized(entries)
        fitted = [train_policy(entries, packing, seed, RISK) for seed in SEEDS]
        locks, prepared = {}, {}
        for pool in POOLS:
            h1 = read(output / "outcomes" / f"{book_id(year, 1, pool)}.json")
            evaluation = inputs(source, year, 2, pool)
            menu = pack_menu(evaluation, encoder)
            state = menu_features(menu, packing)
            prepared[pool] = evaluation, menu
            locks[pool] = dict(baseline=robust_baseline(h1),
                               actions=[model.choose(state, menu.blocks)[0] for model, _ in fitted])
        mining.save_json(output / "experiments" / f"{year}-lock.json", dict(training_books=len(entries), pools=locks))
        mining.save_torch(output / "experiments" / f"{year}-weights.pt", {
            "weights": [model.state_dict() for model, _ in fitted], "packing": [torch.from_numpy(value) for value in packing],
        })
        checks = {}
        for pool, (evaluation, menu) in prepared.items():
            results = read(output / "outcomes" / f"{evaluation['id']}.json")
            lock = locks[pool]
            checks[pool] = gate_summary(results, lock["actions"], menu.blocks, lock["baseline"])
            print(year, pool, lock["baseline"], checks[pool]["counts"], checks[pool]["gate"], flush=True)
        mining.save_json(path, dict(year=year, training_books=len(entries), results=checks, traces=[trace for _, trace in fitted]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    run(args.source, args.output, args.checkpoint)
