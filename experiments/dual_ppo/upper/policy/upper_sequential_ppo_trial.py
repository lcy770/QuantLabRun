"""Compare immediate PPO credit with PPO that values subsequent rebalances."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from experiments.dual_ppo.upper.count.upper_cardinality_trial import BOOK, DOUBLE_COST, POOLS, CountPortfolioPPO, History, mining, portfolio_curve, rng_for, update
from experiments.dual_ppo.upper.portfolio.upper_factor_weight_trial import METRICS, average, beats
from experiments.dual_ppo.upper.execution.upper_horizon_trial import STYLE, lock_score
from experiments.dual_ppo.upper.rolling.upper_monthly_books import FIRST_YEAR, GROUPS, HOLD, LAST_YEAR, RecentHistory, choices, group_scores, period_bounds, sleeve_scores
from experiments.dual_ppo.upper.rolling.upper_monthly_policy import BLOCKS, FIRST_TEST, REFERENCE, TREND, features, records, robust
from single_factor.hierarchical.learning.ppo import complete_returns, gae_targets, immediate_targets

ARMS = ("immediate", "sequential")
CONTROLS = ("equal", "trend", "trailing")
SEEDS = (0, 1, 2)
FEE = DOUBLE_COST["fee_rate"] + DOUBLE_COST["slippage"]
BLOCK_LIST = tuple(BLOCKS.values())
STEPS = 48


@dataclass
class Decision:
    day: int
    date: str
    features: np.ndarray
    target_indices: np.ndarray
    rankings: np.ndarray
    outcome: np.ndarray | None

    def retained_fraction(self, previous):
        return (np.isin(self.target_indices, previous[previous >= 0]).mean(axis=1)
                if previous is not None else np.zeros(len(GROUPS)))

    def state(self, previous, normalizer):
        overlap = self.retained_fraction(previous)
        # This cost input uses yesterday's intended basket, with no future fills or returns.
        augmented = np.column_stack((self.features, overlap, overlap - overlap[REFERENCE]))
        center, scale = normalizer
        return (torch.tensor((augmented - center) / scale, dtype=torch.float32), BLOCK_LIST), overlap


class Replay:
    def __init__(self, market, calendar, half, known, event_index):
        first, last = period_bounds(market, calendar, half)
        self.period = market.calendar(first, last)
        self.execution, self.benchmark = market.execution(first, last, opening_only=True)
        self.benchmark_dd = np.min(self.benchmark / np.maximum.accumulate(self.benchmark) - 1.)
        self.shape = market.member[first:last + 1].shape
        self.events = []
        caps = market.panel._arrays["log_floatcap"]
        for position in range(first, last, HOLD):
            day = str(market.dates[position])
            signal = group_scores(sleeve_scores(market, position))
            indices = np.full((len(GROUPS), BOOK["top_k"]), -1, dtype=int)
            for action, scores in enumerate(signal):
                selected = choices(scores, caps[position - 1], market.member[position], None, STYLE)
                indices[action, :len(selected)] = selected
            inputs = features(known, market.name, STYLE, day, market.market[position])
            historical = event_index.get(day)
            target = robust(historical["results"][STYLE]) if historical is not None else None
            self.events.append(Decision(position - first, day, inputs, indices,
                                        np.take_along_axis(signal, indices, axis=1).astype("float32"), target))

    def backtest(self, actions):
        return {mode: self._score(actions, settings) for mode, settings in
                (("standard", BOOK), ("stress", DOUBLE_COST))}

    def _score(self, actions, fees):
        signal = np.full(self.shape, np.nan)
        for action, event in zip(actions, self.events, strict=True):
            members = event.target_indices[action]
            available = members >= 0
            signal[event.day, members[available]] = event.rankings[action, available]
        row = portfolio_curve(self.execution, signal, fees)
        ratio = (1. + row["net_return"]) / self.benchmark[-1]
        row.update(relative_excess=float(ratio - 1.), active_log_return=float(np.log(ratio)),
                   excess_drawdown=float(max(0., self.benchmark_dd - row["maximum_drawdown"])))
        return {name: row[name] for name in METRICS}


def train(episodes, arm, seed, normalizer):
    mining.seed_all(seed)
    rng = rng_for("upper_sequential_portfolio", seed)
    model = CountPortfolioPPO(len(normalizer[0]))
    optimizer = torch.optim.Adam(model.parameters(), lr=.0015)
    trace = []
    for _ in range(STEPS):
        rows = []
        for events in rng.sample(episodes, min(8, len(episodes))):
            previous = None
            trajectory = []
            with torch.no_grad():
                for event in events:
                    state, overlap = event.state(previous, normalizer)
                    distribution, value = model.distribution(state)
                    action = int(distribution.sample())
                    # The monthly ledger charges round trips. A retained order saves both sides.
                    # Approximation is used in training only. Tests use the complete next-open account.
                    avoided = 2. * FEE * (overlap[action] - overlap[REFERENCE])
                    reward = 20. * (event.outcome[action] + avoided)
                    trajectory.append(dict(state=state, index=action, logp=float(distribution.logits[action]),
                                           value=float(value), reward=float(reward)))
                    previous = event.target_indices[action]
            complete_returns(trajectory)
            if arm == "sequential":
                gae_targets(trajectory, .85)
            else:
                immediate_targets(trajectory)
            rows.extend(trajectory)
        result = update(model, optimizer, rows, epochs=2, batch_size=24, entropy_weight=.02, target_kl=.04, rng=rng)
        trace.append({key: result[key] for key in ("optimizer_steps", "old_logp_max_error", "value_explained_variance", "approx_kl")})
    return model, trace


@torch.inference_mode()
def choices_for(replay, model, normalizer, method, rng=None, counts=None):
    actions = []
    previous = None
    for index, event in enumerate(replay.events):
        if counts is not None:
            chosen = rng.choice(BLOCKS[counts[index]])
        elif model is not None:
            state, _ = event.state(previous, normalizer)
            chosen = model.choose(state, BLOCKS)[0]
        elif method == "trailing":
            chosen = int(np.argmax(event.features[:, 11] - .25 * event.features[:, 12]))
        else:
            chosen = REFERENCE if method == "equal" else TREND
        actions.append(chosen)
        previous = event.target_indices[chosen]
    return actions


def ensemble(replay, decisions):
    scores = [replay.backtest(actions) for actions in decisions]
    return {fee: average([row[fee] for row in scores]) for fee in ("standard", "stress")}


def recovered_normalizer(episodes):
    augmented = []
    for episode in episodes:
        previous = None
        for event in episode:
            overlap = event.retained_fraction(previous)
            augmented.append(np.column_stack((event.features, overlap, overlap - overlap[REFERENCE])))
            previous = event.target_indices[REFERENCE]
    values = np.concatenate(augmented)
    spread = values.std(0)
    spread[spread < 1e-8] = 1.
    return values.mean(0), spread


def run(source, output, start, end):
    torch.set_num_threads(1)
    known = records(source)
    indexed = {pool: {event["date"]: event for event in known[pool]} for pool in POOLS}
    old = {pool: History(pool, 126) for pool in POOLS}
    episodes = []
    for year in range(FIRST_YEAR, end + 1):
        target = output / f"{year}.json"
        evaluate = year >= start and not target.is_file()
        if evaluate:
            training = [episode for _, episode in episodes if len(episode) >= 4]
            cutoff = max(indexed[pool][event.date]["maturity"] for pool, episode in episodes
                         for event in episode if len(episode) >= 4)
            assert cutoff < f"{year}-01-01"
            assert len(training) >= 16
            normalizer = recovered_normalizer(training)
            arms = {name: [train(training, name, seed, normalizer) for seed in SEEDS] for name in ARMS}
            models = {name: [model for model, _ in items] for name, items in arms.items()}
            audits = {name: [trace for _, trace in items] for name, items in arms.items()}
            mining.save_torch(output / f"{year}-weights.pt", {
                "latest_training_maturity": cutoff, "center": torch.from_numpy(normalizer[0]), "scale": torch.from_numpy(normalizer[1]),
                "arm_weights": {name: [model.state_dict() for model in roster] for name, roster in models.items()},
            })
            gates, test, markets = {}, {}, {}
            for pool in POOLS:
                market = old[pool] if year < 2026 else RecentHistory(pool, 126, aligned=True)
                markets[pool] = market
                before = Replay(market, year, 1, known, indexed[pool])
                comparison = {name: ensemble(before, [choices_for(before, None, None, name)]) for name in CONTROLS}
                gates[pool] = dict(validation=before.period, baseline=max(CONTROLS, key=lambda label: lock_score(comparison[label])))
            mining.save_json(output / f"{year}-lock.json", dict(training_books=len(training), cutoff=cutoff, locked=gates))
            for pool, gate in gates.items():
                after = Replay(markets[pool], year, 2, known, indexed[pool])
                assert gate["validation"]["end"] < after.period["start"]
                simple = ensemble(after, [choices_for(after, None, None, gate["baseline"])])
                actions = {arm: [choices_for(after, model, normalizer, arm) for model in roster] for arm, roster in models.items()}
                matched = {}
                for arm, decisions in actions.items():
                    random = rng_for("upper_sequential_same_counts", year, pool)
                    draws = [choices_for(after, None, None, arm, rng=random, counts=[len(GROUPS[i]) for i in choices])
                             for choices in decisions for _ in range(4)]
                    matched[arm] = ensemble(after, draws)
                metrics = {arm: ensemble(after, candidates) for arm, candidates in actions.items()}
                acceptance = {arm: dict(simple=beats(result, simple), same_count=beats(result, matched[arm]))
                              for arm, result in metrics.items()}
                acceptance["sequential"]["immediate"] = beats(metrics["sequential"], metrics["immediate"])
                test[pool] = dict(period=after.period, baseline=simple, results=metrics, gates=acceptance,
                                  same_count=matched, dates=[event.date for event in after.events], selections=actions)
                print(year, pool, {name: (round(100. * row["standard"]["relative_excess"], 2), acceptance[name])
                                   for name, row in metrics.items()}, flush=True)
            mining.save_json(target, dict(year=year, cutoff=cutoff, locks=gates, test=test, traces=audits))
        if year < end:
            for pool in POOLS:
                for half in (1, 2):
                    past = Replay(old[pool], year, half, known, indexed[pool])
                    eligible = [event for event in past.events if event.outcome is not None]
                    episodes.append((pool, eligible))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=int, default=FIRST_TEST)
    parser.add_argument("--end", type=int, default=LAST_YEAR)
    args = parser.parse_args()
    run(args.source, args.output, args.start, args.end)
