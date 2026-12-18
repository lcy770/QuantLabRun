"""Paired tests of upper-layer factor counts and executable portfolio rewards."""
from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import chain
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from walk_forward_selector_trial import BOOK, GATES, POOLS, History, mining, normalize, portfolio_curve, rng_for, update

FIXED = (5, 10, 15)
ROSTER_LIMIT = 26
MENU_COUNT = 8
TRAIN_SESSIONS = 100
SEEDS = (0, 1, 2)
RISK = .30
RISK_TOLERANCE = .02
DOUBLE_COST = {**BOOK, **{key: 2 * BOOK[key] for key in ("fee_rate", "slippage", "minimum_fee")}}
ARMS = {"net_only": 0., "net_and_risk": RISK}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def distinct_roster(kernel, bank, evaluator, identity, eligible=None):
    rng = rng_for("upper_count_candidates", identity)
    roster, seen, signatures = [], set(), []
    grammar = evaluator.grammar
    nearby = (kernel.to_node(kernel.corrupt(kernel.from_node(root), 1, rng)[0])
              for _ in range(2) for root in bank)
    generated = chain(nearby, (grammar.sample(rng, exclude=seen) for _ in range(256)))
    for index, tree in enumerate(chain(bank, generated)):
        if tree.id in seen:
            continue
        seen.add(tree.id)
        if eligible is not None and not eligible(tree):
            continue
        candidate, valid = evaluator.assess(tree, f"count_{index}")
        if not valid:
            continue
        z = evaluator.segment(tree, "search")[1].astype("float32").reshape(-1)
        norm = np.linalg.norm(z)
        if not norm:
            continue
        z /= norm
        if signatures and max(abs(float(previous @ z)) for previous in signatures) >= .995:
            continue
        signatures.append(z)
        roster.append(candidate)
        if len(roster) == ROSTER_LIMIT:
            break
    return roster


def nested_menu(count, rng):
    orders = [rng.sample(range(count), count) for _ in range(MENU_COUNT)]
    groups = {size: list(dict.fromkeys(tuple(sorted(order[:size])) for order in orders)) for size in range(1, count + 1)}
    return groups


@dataclass
class Menu:
    roster: list
    groups: tuple
    blocks: dict
    ic: dict
    features: np.ndarray
    windows: dict

    def serialized(self):
        return {"groups": self.groups, "blocks": self.blocks, "historical_ic": self.ic, "features": self.features,
                "windows": self.windows, "roster": [dict(id=c.tree.id, formula=c.tree.text(), direction=c.direction)
                                                        for c in self.roster]}


def make_menu(market, grammar, config, kernel, bank, first, last, *, eligible=None, roster_factory=None, group_rng=None):
    evaluator, windows = market.make(grammar, config, first, last, with_feedback=False)
    if evaluator.panels["validation"].ends[-1] >= market.dates[first] or "feedback" in evaluator.panels:
        raise ValueError("Group policy must only use matured inputs before the trading window")
    roster = (distinct_roster(kernel, bank, evaluator, (market.name, first, last), eligible)
              if roster_factory is None else roster_factory(evaluator))
    if not roster:
        raise ValueError(f"{market.name} {market.dates[first]} has no eligible candidates")
    return build_menu(evaluator, windows, roster, group_rng or rng_for("upper_count_groups", market.name, first, last))


def build_menu(evaluator, windows, roster, group_rng):
    observation = evaluator.observation(roster, len(roster))
    search = np.asarray([(item.search_metrics["ic"], item.search_metrics["rank_ic"]) for item in roster])
    search = np.nan_to_num(search, nan=0., posinf=0., neginf=0.)
    matrix = np.column_stack((np.asarray(observation.features), search))
    corr = np.abs(np.asarray(observation.correlations))
    ordered = sorted(range(len(roster)), key=lambda i: (-observation.features[i][0], i))
    groups, blocks, known, features = [], {}, {}, []
    proposals = nested_menu(len(roster), group_rng)
    for size, random_groups in proposals.items():
        blocks[size] = list(range(len(groups), len(groups) + len(random_groups)))
        groups.extend(random_groups)
        known[size] = tuple(sorted(ordered[:size]))
    for group in groups:
        summary = matrix[list(group)]
        relations = corr[np.ix_(group, group)][np.triu_indices(len(group), 1)]
        diversity = (float(relations.mean()), float(relations.max())) if len(relations) else (0., 0.)
        features.append(np.r_[np.log1p(len(group)), len(group) / len(roster), np.log1p(len(roster)),
                              summary.mean(0), summary.std(0), diversity, observation.market])
    return Menu(roster, tuple(groups), blocks, known, np.stack(features), windows)


class PortfolioBook:
    def __init__(self, market, grammar, menu, first, last):
        self.execution, self.index = market.execution(first, last, opening_only=True)
        self.benchmark_drawdown = float(np.min(self.index / np.maximum.accumulate(self.index) - 1.))
        panel = market.features(first, last)
        member = market.member[first:last + 1]
        self.signal_dates = slice(0, None, BOOK["rebalance_days"])
        self.signal_shape = member.shape
        signals = []
        for candidate in menu.roster:
            raw = grammar.compile(candidate.tree).evaluate(panel).detach().cpu().numpy()
            raw = raw[self.signal_dates]
            valid = member[self.signal_dates] & np.isfinite(raw)
            z, _, _ = normalize(raw, valid)
            signals.append(np.where(valid, z * candidate.direction, np.nan).astype("float32"))
        self.signals = np.stack(signals)
        self.memo = {}

    def score(self, chosen, stressed=False):
        key = (tuple(chosen), stressed)
        if key not in self.memo:
            components = self.signals[list(chosen)]
            count = np.isfinite(components).sum(0)
            signal = np.full(self.signal_shape, np.nan)
            signal[self.signal_dates] = np.divide(np.nansum(components, axis=0), count,
                                                  out=np.full(count.shape, np.nan), where=count > 0)
            # Allocate the next-open orders with the same official index, liquidity and fees for every K.
            result = portfolio_curve(self.execution, signal, DOUBLE_COST if stressed else BOOK)
            daily = result.pop("daily")
            ratio = (1. + result["net_return"]) / self.index[-1]
            result.update(relative_excess=float(ratio - 1.), active_log_return=float(np.log(ratio)),
                          benchmark_return=float(self.index[-1] - 1.),
                          benchmark_drawdown=self.benchmark_drawdown,
                          excess_drawdown=max(0., self.benchmark_drawdown - result["maximum_drawdown"]),
                          commissions=float(sum(row["commission"] for row in daily)))
            self.memo[key] = result
        return self.memo[key]


def objective(score, penalty):
    return score["active_log_return"] - penalty * score["excess_drawdown"]


def menu_features(menu, packing):
    location, scale = packing
    return (torch.tensor((menu.features - location) / scale, dtype=torch.float32), tuple(menu.blocks.values()))


class CountPortfolioPPO(nn.Module):
    """Pick a size, then one of the distinct combinations available at that size."""
    def __init__(self, features, width=32):
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(features, width), nn.Tanh())
        self.count_head = nn.Sequential(nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))
        self.group_head = nn.Linear(width, 1)
        self.critic = nn.Sequential(nn.Linear(features, width), nn.Tanh(), nn.Linear(width, 1))

    def distribution(self, state):
        features, blocks = state
        encoded = self.actor(features)
        aggregated = torch.stack([encoded[indices].mean(0) for indices in blocks])
        count = Categorical(logits=self.count_head(aggregated).flatten())
        group_logits = self.group_head(encoded).flatten()
        joint = torch.cat([group_logits[indices].log_softmax(0) + count.logits[index]
                           for index, indices in enumerate(blocks)])
        value = self.critic(torch.stack([features[indices].mean(0) for indices in blocks]).mean(0)).squeeze()
        return Categorical(logits=joint), value

    def rows(self, rows):
        saved = {}
        result = []
        for row in rows:
            state = row["state"]
            if id(state) not in saved:
                dist, value = self.distribution(state)
                saved[id(state)] = (dist.logits, value, dist.entropy())
            logits, value, entropy = saved[id(state)]
            result.append((logits[row["index"]], value, entropy))
        return result

    @torch.no_grad()
    def choose(self, state, by_size=None):
        dist, _ = self.distribution(state)
        # Maximise the size probability first, so menu size cannot bias the chosen cardinality.
        sized = {size: float(dist.probs[indices].sum()) for size, indices in by_size.items()}
        count = max(sized, key=sized.get)
        groups = {size: max(indices, key=lambda index: float(dist.logits[index])) for size, indices in by_size.items()}
        return groups[count], groups, sized


def train_policy(entries, packing, seed, penalty, *, initial_weights=None, steps=36, model_factory=CountPortfolioPPO):
    mining.seed_all(seed)
    state_rewards = []
    for menu, metrics in entries:
        ys = np.array([objective(row, penalty) for row in metrics])
        center = mean(float(ys[block].mean()) for block in menu.blocks.values())
        # One baseline per window across sizes preserves the differences between cardinalities.
        state_rewards.append((menu_features(menu, packing), (ys - center) * 20.))
    model = model_factory(entries[0][0].features.shape[1])
    if initial_weights is not None:
        model.load_state_dict(initial_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    rng = rng_for("upper_count_ppo", seed)
    train = []
    for _ in range(steps):
        rows = []
        with torch.no_grad():
            for state, rewards in rng.sample(state_rewards, min(6, len(state_rewards))):
                dist, value = model.distribution(state)
                for selected in dist.sample((6,)).tolist():
                    outcome = float(rewards[selected])
                    rows.append(dict(state=state, index=selected, logp=float(dist.logits[selected]), value=float(value),
                                     reward=outcome, **{"return": outcome}))
        report = update(model, optimizer, rows, epochs=2, batch_size=18, entropy_weight=.015, rng=rng)
        train.append({key: report[key] for key in ("optimizer_steps", "old_logp_max_error", "approx_kl",
                                                   "value_explained_variance", "entropy")})
    return model, train


def mean_metrics(rows):
    return {key: mean(row[key] for row in rows) for key in rows[0]}


def method_choices(menu, packing, models, requested=None):
    decisions = {}
    state = menu_features(menu, packing)
    for mode, versions in models.items():
        decisions[mode] = []
        for model in versions:
            chosen, fixed, probabilities = model.choose(state, menu.blocks)
            possible = {size: fixed[size] for size in FIXED if size in fixed}
            record = dict(auto=chosen, fixed=possible, size_probabilities=probabilities)
            if requested is not None:
                target = min(fixed, key=lambda size: (abs(size - requested), size))
                record.update(locked_fixed=fixed[target], locked_fixed_size=target)
            decisions[mode].append(record)
    return decisions


def assess_menu(menu, book, decisions, stress=False):
    groups = [book.score(group, stress) for group in menu.groups]
    matched = {size: mean_metrics([groups[index] for index in indices]) for size, indices in menu.blocks.items()}
    prior = {size: book.score(group, stress) for size, group in menu.ic.items()}
    outcomes = {"random_by_size": matched, "historical_ic_by_size": prior,
                "all_members": book.score(tuple(range(len(menu.roster))), stress)}
    for mode, runs in decisions.items():
        output = []
        for value in runs:
            selected = value["auto"]
            row = dict(auto=groups[selected], auto_count=len(menu.groups[selected]),
                       fixed={size: groups[index] for size, index in value["fixed"].items()},
                       size_probabilities=value["size_probabilities"])
            if "locked_fixed" in value:
                row.update(locked_fixed=groups[value["locked_fixed"]], locked_fixed_size=value["locked_fixed_size"])
            output.append(row)
        outcomes[mode] = output
    return outcomes


def select_validation(validation):
    support = set.intersection(*(set(p["random_by_size"]) for p in validation.values()))
    sizes = [size for size in FIXED if size in support]
    if not sizes:
        raise ValueError("No common fixed-size anchor in validation")
    mode_scores = {mode: mean(objective(run["auto"], RISK) for pool in validation.values() for run in pool[mode])
                   for mode in ARMS}
    best_mode = max(mode_scores, key=mode_scores.get)
    fixed_scores = {size: mean(objective(run["fixed"][size], RISK)
                               for pool in validation.values() for run in pool[best_mode]) for size in sizes}
    fixed = max(fixed_scores, key=fixed_scores.get)
    naive_scores = {(method, size): mean(objective(pool[method][size], RISK) for pool in validation.values())
                    for method in ("historical_ic_by_size", "random_by_size") for size in sizes}
    naive_method, naive_size = max(naive_scores, key=naive_scores.get)
    return dict(ppo_reward=best_mode, fixed_ppo_count=fixed, naive_method=naive_method, naive_count=naive_size,
                validation_reward_scores=mode_scores, validation_fixed_scores=fixed_scores)


def run_fold(source, output, year):
    torch.set_num_threads(1)
    weights = torch.load(source / f"{year}-seed0.pt", map_location="cpu", weights_only=True)
    if not weights["frozen"] or weights["year"] != year:
        raise ValueError("Wrong chronological starting bank")
    config = weights["config"]
    config.update(device="cpu", signal_cache_size=32)
    config["reward"]["thresholds"] = list(GATES.values())
    grammar = mining.Grammar(**config["grammar"])
    bank = [grammar.validate(mining.Node.from_dict(item)) for item in weights["seed_bank"]]
    kernel = mining.create_generator("random_edit", grammar, config).kernel
    markets = {name: History(name, config["lookback"]) for name in POOLS}
    training, windows = [], []
    for name, market in markets.items():
        first, cutoff = market.bounds("2015-08-17", f"{year - 1}-12-31")
        for right in np.linspace(first + TRAIN_SESSIONS - 1, cutoff, 4, dtype=int).tolist():
            left = right - TRAIN_SESSIONS + 1
            menu = make_menu(market, grammar, config, kernel, bank, left, right)
            book = PortfolioBook(market, grammar, menu, left, right)
            training.append((menu, [book.score(group) for group in menu.groups]))
            windows.append(dict(pool=name, roster=len(menu.roster), groups=len(menu.groups),
                                calendar=market.calendar(left, right), known_windows=menu.windows))
            print(year, "training book", name, market.dates[right], len(menu.roster), len(menu.groups), flush=True)
    if any(window["calendar"]["end"] >= f"{year}-01-01" for window in windows):
        raise ValueError("Training portfolio crossed verification cutoff")
    mining.save_json(output / f"{year}-training-books.json", {
        "windows": windows, "books": [dict(features=menu.features, blocks=menu.blocks, metrics=metrics)
                                      for menu, metrics in training],
    })
    raw = np.concatenate([menu.features for menu, _ in training])
    scale = raw.std(0)
    scale[scale < 1e-8] = 1.
    packing = (raw.mean(0), scale)
    models, traces = {}, {}
    for mode, penalty in ARMS.items():
        runs = [train_policy(training, packing, seed, penalty) for seed in SEEDS]
        models[mode], traces[mode] = zip(*runs, strict=True)
        print(year, "trained", mode, len(runs), "seeds", flush=True)

    validation, validation_menus = {}, {}
    for name, market in markets.items():
        first, last = market.bounds(f"{year}-01-01", f"{year}-06-30")
        menu = make_menu(market, grammar, config, kernel, bank, first, last)
        decisions = method_choices(menu, packing, models)
        validation_menus[name] = {"menu": menu.serialized(), "decisions": decisions, "calendar": market.calendar(first, last)}
        validation[name] = assess_menu(menu, PortfolioBook(market, grammar, menu, first, last), decisions)
    locked = select_validation(validation)
    mining.save_torch(output / f"{year}-policy.pt", {
        "year": year, "config": config, "location": torch.from_numpy(packing[0]), "scale": torch.from_numpy(packing[1]),
        "models": {name: [model.state_dict() for model in versions] for name, versions in models.items()},
        "seeds": SEEDS, "decision": locked, "fixed_counts": FIXED,
    })
    test, test_menus = {}, {}
    for name, market in markets.items():
        first, last = market.bounds(f"{year}-07-01", f"{year}-12-31")
        menu = make_menu(market, grammar, config, kernel, bank, first, last)
        decisions = method_choices(menu, packing, models, locked["fixed_ppo_count"])
        test_menus[name] = {"menu": menu.serialized(), "decisions": decisions, "calendar": market.calendar(first, last)}
        book = PortfolioBook(market, grammar, menu, first, last)
        test[name] = {"standard_cost": assess_menu(menu, book, decisions), "double_cost": assess_menu(menu, book, decisions, True)}
        print(year, "sealed test", name, "candidates", len(menu.roster), "sizes", list(menu.blocks), flush=True)
    mining.save_json(output / f"{year}.json", {
        "year": year, "windows": windows, "training": traces, "lock": locked, "seeds": SEEDS,
        "validation": validation, "validation_inputs": validation_menus, "test": test, "test_inputs": test_menus,
        "reward": {"turnover_charged_in_book": True, "drawdown_penalties": ARMS, "risk_tolerance": RISK_TOLERANCE},
        "standard_settings": BOOK, "stress_settings": DOUBLE_COST,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--year", choices=(2023, 2024, 2025), required=True, type=int)
    args = parser.parse_args()
    run_fold(args.source, args.output, args.year)
