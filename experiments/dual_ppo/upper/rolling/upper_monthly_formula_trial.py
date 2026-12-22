"""Train formula-level upper PPO against rewards at the executable rebalance horizon."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.dual_ppo.upper.count.upper_cardinality_trial import BOOK, POOLS, RISK, SEEDS, History, menu_features, mining, read, rng_for, train_policy
from experiments.dual_ppo.upper.count.upper_contextual_count_trial import MARKET_WIDTH, normalized
from experiments.dual_ppo.upper.count.upper_count_prior_trial import AnchoredCount, count_prior
from experiments.dual_ppo.upper.portfolio.upper_factor_weight_trial import average, beats
from experiments.dual_ppo.upper.policy.upper_formula_ppo_trial import make_state
from experiments.dual_ppo.upper.policy.upper_marginal_credit_trial import FactorStructure
from experiments.dual_ppo.upper.rolling.upper_monthly_books import RecentHistory, single_trade_labels
from experiments.dual_ppo.upper.rolling.upper_refresh_observation_trial import Replay
from experiments.dual_ppo.upper.rolling.upper_rolling_books import FIRST_YEAR, LAST_YEAR, book_id
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import FIRST_TEST, baseline, inputs, realized

HOLD = BOOK["rebalance_days"]
ARMS = ("monthly_ppo", "monthly_count")


def market_at(pool, year, lookback):
    return RecentHistory(pool, lookback, aligned=True) if year > LAST_YEAR else History(pool, lookback)


def event_state(record, regimes, channel, encoder):
    menu = make_state(encoder, record, "ppo_formula")
    width = len(record["features"][0])
    menu.features[:, width - MARKET_WIDTH:width] = regimes
    menu.features = np.column_stack((menu.features, channel))
    return menu


def risk_payoffs(rows, reference):
    normal, doubled, drawdown = rows[:, 0], rows[:, 1], rows[:, 2]
    active = np.log1p(np.minimum(normal, doubled))
    excess_risk = np.maximum(0., drawdown[reference] - drawdown)
    return active - active[reference] - RISK * excess_risk


def selections(replay, event):
    directed = replay.signals[:, event] * replay.initial_directions.astype("float32")[:, None]
    results = []
    for group in replay.groups:
        source = directed[list(group)]
        count = np.isfinite(source).sum(0)
        score = np.divide(np.nansum(source, axis=0), count, out=np.full(len(count), np.nan), where=count > 0)
        eligible = np.flatnonzero(np.isfinite(score))
        results.append(eligible[np.lexsort((eligible, -score[eligible]))[:BOOK["top_k"]]])
    return results


@torch.inference_mode()
def prepare(source, output, config, grammar):
    for year in range(FIRST_YEAR, LAST_YEAR + 2):
        for pool in POOLS:
            market = market_at(pool, year, config["lookback"])
            for half in (1, 2):
                identifier = book_id(year, half, pool)
                path = output / "monthly-outcomes" / f"{identifier}.json"
                if path.is_file():
                    continue
                record = inputs(source, year, half, pool)
                book = Replay(market, grammar, config, record, None, None)
                events = []
                for ordinal, day in enumerate(range(book.first, book.last, HOLD)):
                    maturity = day + HOLD + 1
                    if maturity > book.last:
                        continue
                    # These fresh-position labels guide training. Tests retain the executed holdings continuously.
                    positions = selections(book, ordinal)
                    result = np.asarray(single_trade_labels(book.execution, book.index, day - book.first, positions))
                    insufficient = np.asarray([len(selected) < BOOK["top_k"] for selected in positions])
                    # A coverage failure cannot earn a positive reward through involuntary cash.
                    result[insufficient] = result[record["full_action"]]
                    scores = risk_payoffs(result, record["full_action"])
                    events.append(dict(signal=str(market.dates[day]), maturity=str(market.dates[maturity]),
                                       state=market.market[day], reward=scores))
                if len(events) < 4:
                    raise ValueError(f"Not enough future-matured training observations for {identifier}")
                mining.save_json(path, dict(id=identifier, period=record["outcome_calendar"], events=events))
                print(identifier, len(events), "mature trade episodes", flush=True)
                del book
            del market


def memory(events, decision, width):
    available = [np.asarray(event["reward"]) for event in events if event["maturity"] < decision]
    if not available:
        return np.zeros((width, 2))
    recent = np.stack(available[-4:])
    return np.column_stack((recent.mean(0), recent.std(0)))


def history(source, output, encoder, before_year):
    training, dates = [], []
    for year in range(FIRST_YEAR, before_year):
        for half in (1, 2):
            for pool in POOLS:
                record = inputs(source, year, half, pool)
                old = read(output / "monthly-outcomes" / f"{record['id']}.json")
                for event in old["events"]:
                    assert event["signal"] < event["maturity"] <= old["period"]["end"] < f"{before_year}-01-01"
                    levels = memory(old["events"], event["signal"], len(record["groups"]))
                    state = event_state(record, event["state"], levels, encoder)
                    targets = [dict(active_log_return=reward, excess_drawdown=0.) for reward in event["reward"]]
                    training.append((state, targets))
                    dates.append(event["maturity"])
    return training, max(dates)


def replay_window(book, encoder, region, models, packing):
    book.dates = []
    book.decisions = {method: [] for method in ARMS}
    for day in range(book.first, book.last, HOLD):
        date = str(book.market.dates[day])
        book.dates.append(date)
        known = memory(region["events"], date, len(book.groups))
        state = event_state(book.record, book.market.market[day], known, encoder)
        packed = menu_features(state, packing)
        maturity = max((row["maturity"] for row in region["events"] if row["maturity"] < date), default=None)
        for method, seeds in models.items():
            actions = [model.choose(packed, state.blocks)[0] for model in seeds]
            book.decisions[method].append((actions, book.initial_directions, maturity))


def run(source, output, checkpoint):
    torch.set_num_threads(1)
    config = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]
    grammar = mining.Grammar(**config["grammar"])
    encoder = FactorStructure(grammar)
    prepare(source, output, config, grammar)
    for year in range(FIRST_TEST, LAST_YEAR + 2):
        path = output / "experiments" / f"{year}.json"
        if path.is_file():
            continue
        raw_lock = read(source / "experiments" / f"{year}-formula-ppo-lock.json")
        entries, cutoff = history(source, output, encoder, year)
        scope = inputs(source, year, 2, next(iter(POOLS)))
        market_index = len(scope["features"][0]) - MARKET_WIDTH
        state = normalized(entries)
        prior = count_prior(entries, state, market_index)
        factory = partial(AnchoredCount, context=market_index, prior=prior)
        trained = dict(monthly_ppo=[train_policy(entries, state, seed, RISK, steps=42) for seed in SEEDS],
                       monthly_count=[train_policy(entries, state, seed, RISK, model_factory=factory, steps=42) for seed in SEEDS])
        models = {method: [model for model, _ in artifacts] for method, artifacts in trained.items()}
        mining.save_torch(output / "experiments" / f"{year}-weights.pt", {
            "last_maturity": cutoff, "normalization": [torch.from_numpy(item) for item in state],
            "weights": {key: [model.state_dict() for model in value] for key, value in models.items()},
        })
        tested = {}
        with torch.inference_mode():
            for pool in POOLS:
                market = market_at(pool, year, config["lookback"])
                record = inputs(source, year, 2, pool)
                region = read(output / "monthly-outcomes" / f"{record['id']}.json")
                book = Replay(market, grammar, config, record, None, None)
                replay_window(book, encoder, region, models, state)
                mining.save_json(output / "experiments" / f"{year}-{pool}-lock.json",
                                 dict(cutoff=cutoff, dates=book.dates, actions=book.decisions, training_events=len(entries)))
                control = realized(source, record)
                reference = {tag: baseline(control[tag], raw_lock["baseline"]) for tag in ("standard", "stress")}
                static = {tag: average([control[tag]["groups"][index] for index in raw_lock["decisions"][pool]["ppo_formula"]])
                          for tag in ("standard", "stress")}
                scores = {method: book.results(method) for method in ARMS}
                random = {method: book.results(method, placebo=True) for method in ARMS}
                gate = {key: dict(simple=beats(scores[key], reference), same_count=beats(scores[key], random[key]),
                                  half_year=beats(scores[key], static)) for key in ARMS}
                tested[pool] = dict(period=record["outcome_calendar"],
                                    results=scores, matched_random=random, baseline=reference, half_year=static, gates=gate)
                print(year, pool, {key: round(value["standard"]["relative_excess"] * 100, 2)
                                   for key, value in scores.items()}, gate, flush=True)
                del book, market
        mining.save_json(path, dict(year=year, cutoff=cutoff, training_events=len(entries), pools=tested,
                                    traces={mode: [trace for _, trace in rows] for mode, rows in trained.items()}))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    run(args.source, args.output, args.checkpoint)
