"""Short, chronological diagnostics for the two PPO layers."""
from __future__ import annotations

import argparse
from dataclasses import replace
from functools import lru_cache
from itertools import chain
import json
from pathlib import Path
import random
from statistics import mean

import numpy as np
import torch
from torch.distributions import Categorical

from experiments.dual_ppo.evaluation.long_factor_validation import BACKTEST, GATES, POOLS, ROOT, Pool, mining
from single_factor.data import PanelData
from single_factor.hierarchical.evaluation.metrics import portfolio_curve
from single_factor.hierarchical.generation.evaluation import Slice, normalize
from single_factor.hierarchical.generation.models import LowerTask
from single_factor.hierarchical.learning.ppo import complete_returns, gae_targets, update
from single_factor.hierarchical.selection.evaluation import SelectionEvaluator, quality_score
from single_factor.hierarchical.selection.models import SelectorPolicy

HOLD = 20
LABEL_END = HOLD + 1
BLOCK = 20
K = 5
ATTEMPTS = 320
EDITS = 2
BOOK = {**BACKTEST, "rebalance_days": HOLD, "initial_cash": 1_000_000}
MODES = ("ic_ppo", "portfolio_ppo", "historical_ic", "random")
SOURCE = ROOT / "var/experiments/market_dual_csi_history_20261130/panels"


def accepted(metrics):
    return (not metrics.get("error") and not metrics.get("invalid_values")
            and all(np.isfinite(metrics[k]) and metrics[k] >= limit for k, limit in GATES.items()))


class History(Pool):
    def __init__(self, name, lookback):
        self.name, self.lookback = name, lookback
        cache = SOURCE / name
        self.panel = PanelData.from_memmap(cache)
        self.dates = self.panel.dates.values.astype("datetime64[D]")
        self.member = np.load(cache / "membership.npy", mmap_mode="r")
        self.market = np.load(cache / "market_state.npy", mmap_mode="r")
        revision = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))["cache_revision"]
        self.annual = SOURCE / "annual" / revision[:16]

    def outside_execution(self, dates):
        # An existing position can leave both indexes and still trade.
        gap = np.full((len(dates), self.panel.n_stocks), np.nan, dtype=np.float32)
        for year in sorted(set(dates.year)):
            lo, hi = self.bounds(f"{year}-01-01", f"{year}-12-31")
            selected = dates.year == year
            rows = self.panel.dates.get_indexer(dates[selected]) - lo
            with np.load(self.annual / f"{year}.npz", allow_pickle=False) as raw:
                if raw["open"].shape != (hi - lo + 1, self.panel.n_stocks):
                    raise ValueError("Historical quote cache dimensions do not match the trading calendar")
                opening, reference = raw["open"][rows], raw["prev_close"][rows]
                good = (opening > 0) & (reference > 0) & (raw["volume"][rows] > 0)
                gap[selected] = np.divide(opening, reference, out=np.full_like(opening, np.nan), where=good) - 1
        return gap

    def execution(self, first, last, *, opening_only=False):
        scoring, benchmark = super().execution(first, last, opening_only=opening_only)
        # Supplement stocks just outside the pool union, with conservative opening constraints.
        if not opening_only:
            return scoring, benchmark
        dates = self.panel.dates[first:last + 1]
        gap = self.outside_execution(dates)
        shape = self.member[first:last + 1].shape
        known = scoring.source_rows.reshape(shape)
        fallback = ~known & np.isfinite(gap)
        arrays = scoring.panel._arrays
        arrays["Ifsuspend"] = np.where(fallback, False, arrays["Ifsuspend"])
        arrays["if_up"] = np.where(fallback, gap >= .048, arrays["if_up"])
        arrays["if_down"] = np.where(fallback, gap <= -.048, arrays["if_down"])
        return scoring, benchmark

    def bounded_slice(self, start, end):
        opening = self.panel._arrays["open"]
        entry, exit_price = opening[start + 1:end + 2], opening[start + LABEL_END:end + LABEL_END + 1]
        target = np.full(entry.shape, np.nan, dtype=np.float64)
        good = np.isfinite(entry) & np.isfinite(exit_price) & (entry > 0) & (exit_price > 0)
        np.divide(exit_price, entry, out=target, where=good)
        return Slice(self.features(start, end, LABEL_END), LABEL_END, target - 1,
                     self.member[start:end + 1], tuple(self.market[start - 1]), tuple(self.market[end]))

    def make(self, grammar, config, first, last, lower_checks=False, *, with_feedback=True):
        spans = {}
        boundary = first
        for part in ("validation", "search", "fit"):
            end = boundary - LABEL_END - 1
            start = end - BLOCK + 1
            spans[part] = (start, end)
            boundary = start
        if boundary < self.lookback:
            raise ValueError("Insufficient warmup for chronological candidate data")
        if with_feedback:
            spans["feedback"] = (first, first + BLOCK - 1 if lower_checks else last - LABEL_END)
        if lower_checks:
            if not with_feedback:
                raise ValueError("Lower verification requires a feedback window")
            after = spans["feedback"][1] + LABEL_END + 1
            spans["retest"] = (after, after + BLOCK - 1)
            if spans["retest"][1] + LABEL_END > last:
                raise ValueError("Both lower checks must mature inside the half-year")
        ordered = ("fit", "search", "validation", "feedback", "retest")
        for a, b in zip(ordered, ordered[1:]):
            if b in spans and spans[a][1] + LABEL_END >= spans[b][0]:
                raise ValueError("Label maturity crossed a time boundary")
        panels = {part: self.bounded_slice(*span) for part, span in spans.items()}
        context = SelectionEvaluator(grammar, panels, config)
        dates = {part: dict(self.calendar(*span), label_end=str(self.dates[span[1] + LABEL_END]))
                 for part, span in spans.items()}
        return context, dates


def rng_for(*parts):
    return random.Random(mining.seed_number("walk_forward_selector_v1", *parts))


def build_bank(grammar, train):
    """Start with a reproducible grammar draw and rank only on training F/G."""
    rng = rng_for("bank")
    seen, candidates = set(), {}
    for index in range(384):
        tree = grammar.sample(rng, exclude=seen)
        seen.add(tree.id)
        evaluator = train[index % len(train)][0]
        candidate, valid = evaluator.assess(tree, f"seed_{index}")
        if valid:
            candidates[tree.id] = candidate
    ranked = sorted(candidates.values(), key=lambda row: (-row.quality, row.tree.id))[:64]
    if len(ranked) < K:
        raise ValueError("The chronological training data produced too few eligible starting formulas")
    return [row.tree for row in ranked]


def edited(editor, seed_tree, evaluator, seed, record=False):
    rng = random.Random(seed)
    noisy, _ = editor.corrupt(seed_tree, EDITS, rng)
    task = LowerTask(seed_tree, (), (), 0.0, market=evaluator.lower_market)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return editor.sample(noisy, remaining=EDITS, task=task, record=record, allow_stop=False,
                             pack_actions=record)


def random_edit(kernel, seed_tree, seed):
    rng = random.Random(seed)
    program, _ = kernel.corrupt(kernel.from_node(seed_tree), EDITS, rng)
    for _ in range(EDITS):
        index = rng.choice(kernel.edit_paths(program))
        program = kernel.apply(program, rng.choice(kernel.edits_at(program, index)))
    return kernel.to_node(program)


class EditorReplay(torch.nn.Module):
    def __init__(self, editor):
        super().__init__()
        self.editor = editor

    def replay_row(self, row):
        editor = self.editor
        tree, logp, positions, replacements, _ = editor._replay_action(row)
        path = editor.edit_kernel.native_edit(tree, row["action"]).path
        _, conditional = replacements(editor.edit_kernel.edit_paths(tree).index(path))
        task = row.get("task")
        bias = editor.task_embedding(task, editor.critic_encoder, editor.critic_task) if editor.use_task else None
        value = editor._sampling_value(tree, row["step"], bias)
        # A sampled path estimates conditional entropy without allocating a graph for every legal replacement.
        return logp, value, positions.entropy() + conditional.entropy()

    def rows(self, rows):
        return [self.replay_row(row) for row in rows]


def editor_trial(grammar, config, bank, train, seed, steps, *, persistence_reward=False):
    mining.seed_all(seed)
    generator = mining.create_generator("diffusion_ppo", grammar, config)
    editor = generator.policy.editor
    replay = EditorReplay(editor)
    original = {name: value.detach().clone() for name, value in editor.state_dict().items()}
    optimizer = torch.optim.Adam(editor.parameters(), lr=config["lower"]["learning_rate"])
    results = []
    for number in range(steps):
        collected = []
        for index in range(16):
            rng = rng_for("editor", seed, number, index)
            evaluator = train[(number + index) % len(train)][0]
            start = rng.choice(bank)
            tree, rows = edited(editor, start, evaluator, rng.randrange(2**31), record=True)
            old = evaluator.assess(start, f"start_{index}")[0].quality
            new = evaluator.assess(tree, f"edit_{index}")[0].quality
            gain = new - old
            if persistence_reward:
                following = [quality_score(evaluator.directed_metrics(formula, "validation"), evaluator.thresholds)
                             for formula in (start, tree)]
                gain = (gain + following[1] - following[0]) / 2
            for row in rows:
                row["reward"] = 0.
            rows[-1]["reward"] = gain
            complete_returns(rows)
            gae_targets(rows, 1.)
            collected.extend(rows)
        report = update(replay, optimizer, collected, epochs=1, batch_size=4)
        results.append({key: report[key] for key in ("value_explained_variance", "approx_kl", "optimizer_steps")})
        if (number + 1) % 4 == 0:
            print("editor", f"completed {number + 1}/{steps} updates", flush=True)
    current = {name: value.detach().clone() for name, value in editor.state_dict().items()}
    return editor, original, current, results


def lower_evaluate(editor, states, bank, evaluator, name, seed, attempts,
                   arms=("random_edit", "untrained_editor", "trained_editor")):
    seeds = rng_for("lower_check", seed, name)
    schedule = [(seeds.choice(bank), seeds.randrange(2**31)) for _ in range(attempts)]
    known = {tree.id for tree in bank}
    counts = {}
    for label in arms:
        signals, first, persisted, original = set(), set(), set(), {}
        gains = []
        if label != "random_edit":
            editor.load_state_dict(states[label])
        for index, (start, trial) in enumerate(schedule):
            tree = (random_edit(editor.edit_kernel, start, trial) if label == "random_edit"
                    else edited(editor, start, evaluator, trial)[0])
            if tree.id in known or tree.id in original:
                continue
            candidate, ok = evaluator.assess(tree, f"{label}_{index}")
            source = evaluator.assess(start, f"root_{index}")[0]
            gains.append(candidate.quality - source.quality)
            original[tree.id] = ok
            if not ok or candidate.signal_hash in signals:
                continue
            signals.add(candidate.signal_hash)
            if accepted(evaluator.directed_metrics(tree, "feedback", candidate.direction)):
                first.add(tree.id)
                if accepted(evaluator.directed_metrics(tree, "retest", candidate.direction)):
                    persisted.add(tree.id)
        counts[label] = dict(attempts=attempts, unique_new=len(original), search_pass=len(signals),
                             first_pass=len(first), consecutive_pass=len(persisted),
                             mean_quality_gain=mean(gains) if gains else None,
                             persisted_factors=[dict(id=identity, formula=evaluator.assessments[identity][0].tree.text(),
                                                     direction=evaluator.assessments[identity][0].direction)
                                                for identity in sorted(persisted)])
    return counts


class FixedSelector(SelectorPolicy):
    def distribution(self, observation, actor_encoding=None, critic_encoding=None):
        distribution, value = super().distribution(observation, actor_encoding, critic_encoding)
        logits = distribution.logits.clone()
        if len(observation.selected) < observation.maximum:
            logits[-1] = -torch.inf
        return Categorical(logits=logits), value


def assemble(kernel, bank, evaluator, identity):
    rng = rng_for("candidate_pool", identity)
    roster, signals, tried = [], set(), set()
    exploratory = (random_edit(kernel, rng.choice(bank), rng.randrange(2**31)) for _ in range(256))
    for index, tree in enumerate(chain(bank, exploratory)):
        if tree.id in tried:
            continue
        tried.add(tree.id)
        candidate, ok = evaluator.assess(tree, f"upper_{index}")
        if ok and candidate.signal_hash not in signals:
            roster.append(candidate)
            signals.add(candidate.signal_hash)
        if len(roster) == 16:
            break
    return roster


class SelectionPool:
    def __init__(self, market, evaluator, roster, first, last):
        self.roster = roster
        self.evaluator = evaluator
        self.observation = evaluator.observation(roster, K)
        self.execution, self.index = market.execution(first, last, opening_only=True)
        features = market.features(first, last)
        member = market.member[first:last + 1]
        self.signals = []
        for candidate in roster:
            raw = evaluator.grammar.compile(candidate.tree).evaluate(features).detach().cpu().numpy()
            valid = member & np.isfinite(raw)
            z, _, _ = normalize(raw, valid)
            self.signals.append(np.where(valid, z * candidate.direction, np.nan).astype("float32"))
        self.signals = np.stack(self.signals)

    @lru_cache(maxsize=160)
    def finance(self, selected):
        components = self.signals[list(selected)]
        count = np.isfinite(components).sum(0)
        signal = np.divide(np.nansum(components, axis=0), count,
                           out=np.full(count.shape, np.nan), where=count > 0)
        scored = portfolio_curve(self.execution, signal, BOOK)
        benchmark = self.index[-1] - 1
        target = self.evaluator.panels["feedback"].target
        scored.update(benchmark_return=float(benchmark), relative_excess=float((1 + scored["net_return"]) / (1 + benchmark) - 1),
                      rank_ic=mining.prediction_rank_ic(signal[:len(target)], target))
        return scored


def pick(policy, pool, deterministic=False):
    rows, ids = [], []
    for _ in range(K):
        state = replace(pool.observation, selected=tuple(ids))
        row = policy.sample(state, deterministic=deterministic)
        if row["index"] >= len(pool.roster):
            raise ValueError("STOP is disallowed during the fixed-size trial")
        ids.append(row["index"])
        rows.append(row)
    return rows, tuple(sorted(ids))


def train_selector(mode, grammar, config, pools, seed, steps):
    mining.seed_all(seed)
    model = FixedSelector(grammar, config["width"], config["market_width"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["upper"]["learning_rate"])
    traces = []
    rng = rng_for("selector", seed)
    for iteration in range(steps):
        combined, scores = [], []
        for pool in rng.sample(pools, min(4, len(pools))):
            rewards = []
            for _ in range(4):
                rows, picked = pick(model, pool)
                if mode == "ic_ppo":
                    reward = pool.evaluator.utility(pool.roster, picked, "feedback")["utility"]
                else:
                    score = pool.finance(picked)
                    reward = 10 * (score["relative_excess"] + .30 * score["maximum_drawdown"]) + .5 * score["rank_ic"]
                for row in rows:
                    row["reward"] = 0.
                rows[-1]["reward"] = reward
                complete_returns(rows)
                gae_targets(rows, 1.)
                rewards.append(reward)
                combined.extend(rows)
            scores.append(rewards)
        result = update(model, optimizer, combined, epochs=2, batch_size=16, rng=rng)
        traces.append(dict(mean_return=mean(mean(x) for x in scores),
                           within_pool_return_std=mean(float(np.std(x)) for x in scores),
                           value_explained_variance=result["value_explained_variance"],
                           approx_kl=result["approx_kl"], optimizer_steps=result["optimizer_steps"]))
        if (iteration + 1) % 4 == 0:
            print(mode, f"completed {iteration + 1}/{steps} updates", flush=True)
    return model, traces


def evaluate_selector(models, pool, seed):
    ids = range(len(pool.roster))
    frozen = {}
    for mode in ("ic_ppo", "portfolio_ppo"):
        frozen[mode] = [pick(models[mode], pool, deterministic=True)[1]]
    frozen["historical_ic"] = [tuple(sorted(sorted(ids, key=lambda i: (-pool.observation.features[i][0], i))[:K]))]
    rng = rng_for("random_baseline", seed)
    frozen["random"] = [tuple(sorted(rng.sample(list(ids), K))) for _ in range(8)]
    result = {}
    for mode, groups in frozen.items():
        trials = [pool.finance(group) for group in groups]
        result[mode] = {key: mean(trial[key] for trial in trials) for key in trials[0] if key != "daily"}
        result[mode]["selected"] = [[pool.roster[i].tree.id for i in group] for group in groups]
        result[mode]["daily"] = [dict(date=rows[0]["date"], nav=mean(row["nav"] for row in rows),
                                          benchmark_nav=float(benchmark))
                                  for rows, benchmark in zip(zip(*(trial["daily"] for trial in trials), strict=True),
                                                              pool.index, strict=True)]
    return result


def lock_validation(forecasts):
    if any("upper" not in record for record in forecasts.values()):
        return {"models": None, "reason": "Fewer than five eligible candidates in a validation pool"}
    aggregate = {name: mean(record["upper"][name]["relative_excess"] for record in forecasts.values())
                 for name in MODES}
    return {"criterion": "Mean relative excess across both validation pools",
            "baseline": max(("historical_ic", "random"), key=aggregate.__getitem__),
            "ppo_variant": max(("ic_ppo", "portfolio_ppo"), key=aggregate.__getitem__),
            "validation_relative_excess": aggregate}


def write_group(output, year, seed, short):
    torch.set_num_threads(1)
    config, _ = mining.mining_protocol()
    config.update(device="cpu", width=32, torch_threads=1, signal_cache_size=8, target_horizon=LABEL_END)
    config["lower"].update(learned_stop=False, full_bank_size=0)
    config["reward"]["thresholds"] = list(GATES.values())
    grammar = mining.Grammar(**config["grammar"])
    kernel = mining.create_generator("random_edit", grammar, config).kernel
    markets = {name: History(name, config["lookback"]) for name in POOLS}
    train, spans = [], []
    for name, market in markets.items():
        first, cutoff = market.bounds("2015-06-01", f"{year - 1}-12-31")
        for last in np.linspace(first + 100, cutoff, 4, dtype=int):
            start = int(last) - 59
            evaluator, dates = market.make(grammar, config, start, int(last))
            train.append((evaluator, dates))
            spans.append((name, start, int(last)))
    bank = build_bank(grammar, train)
    print(year, seed, "locked chronological starting formulas", len(bank), flush=True)
    upper_pools = []
    for (evaluator, _), (name, start, end) in zip(train, spans, strict=True):
        roster = assemble(kernel, bank, evaluator, (name, start, end))
        if len(roster) >= K:
            upper_pools.append(SelectionPool(markets[name], evaluator, roster, start, end))
    if len(upper_pools) < 4:
        raise ValueError("Too few eligible upper pools for mixed-window training")
    steps = 2 if short else 16
    models, history = {}, {}
    for mode in ("ic_ppo", "portfolio_ppo"):
        models[mode], history[mode] = train_selector(mode, grammar, config, upper_pools, seed, steps)
        print(year, seed, mode, "trained", steps, "updates", flush=True)
    editor, initial, trained, lower_trace = editor_trial(grammar, config, bank, train, seed, steps)
    states = {"untrained_editor": initial, "trained_editor": trained}
    forecasts, lock = {}, None
    for phase, left, right in (("validation", "01-01", "06-30"), ("test", "07-01", "12-31")):
        forecasts[phase] = {}
        for name, market in markets.items():
            first, last = market.bounds(f"{year}-{left}", f"{year}-{right}")
            evaluator, dates = market.make(grammar, config, first, last, lower_checks=phase == "validation")
            roster = assemble(kernel, bank, evaluator, (name, first, last))
            record = dict(calendar=market.calendar(first, last), windows=dates, candidates=len(roster),
                          roster=[dict(id=item.tree.id, formula=item.tree.text(), direction=item.direction)
                                  for item in roster])
            if len(roster) >= K:
                record["upper"] = evaluate_selector(models, SelectionPool(market, evaluator, roster, first, last), seed)
            if phase == "validation":
                record["lower"] = lower_evaluate(editor, states, bank, evaluator, name, seed, 24 if short else ATTEMPTS)
            forecasts[phase][name] = record
            print(year, seed, phase, name, "pool", len(roster), flush=True)
        if phase == "validation":
            lock = lock_validation(forecasts[phase])
            mining.save_json(output / f"{year}-seed{seed}-lock.json", lock)
            mining.save_torch(output / f"{year}-seed{seed}.pt", {
                "year": year, "seed": seed, "frozen": True, "config": config,
                "seed_bank": [item.to_dict() for item in bank], "selection_lock": lock,
                "upper": {name: model.state_dict() for name, model in models.items()}, "lower": trained,
            })
            print(year, seed, "validation locked; proceeding to blind comparison", flush=True)
    mining.save_json(output / f"{year}-seed{seed}.json", {
        "year": year, "seed": seed, "short": short, "training_windows": [dict(pool=name, **dates)
                                                                  for (_, dates), (name, _, _) in zip(train, spans, strict=True)],
        "upper_training_pools": len(upper_pools), "factor_gates": GATES, "portfolio_settings": BOOK,
        "seed_bank": [{"id": item.id, "formula": item.text(), "ast": item.to_dict()} for item in bank],
        "upper_training": history, "lower_training": lower_trace, "phases": forecasts, "selection_lock": lock,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--year", required=True, type=int, choices=(2023, 2024, 2025))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    write_group(args.output, args.year, args.seed, args.smoke)
