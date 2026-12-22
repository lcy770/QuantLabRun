"""Shared portfolio menus and execution metrics."""
from dataclasses import dataclass
from itertools import chain
import json
from statistics import mean

import numpy as np
import torch

from experiments.dual_ppo.evaluation.walk_forward_selector_trial import BOOK, GATES, POOLS, History, mining, normalize, portfolio_curve, rng_for, update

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
    """Build a deterministic candidate roster without near-duplicate factor signals."""
    rng = rng_for("upper_count_candidates", identity)
    roster, seen, signatures = [], set(), []
    grammar = evaluator.grammar
    # Start from one-step perturbations of the frozen bank, then fill with grammar samples.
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
        # Reject candidates whose normalized signal is almost collinear with an earlier one.
        if signatures and max(abs(float(previous @ z)) for previous in signatures) >= .995:
            continue
        signatures.append(z)
        roster.append(candidate)
        if len(roster) == ROSTER_LIMIT:
            break
    return roster


def nested_menu(count, rng):
    """Sample random ordered menus so each size contains a subset of the larger menus."""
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
    # Menus are policy inputs, so they must not see labels that mature inside the trading window.
    if evaluator.panels["validation"].ends[-1] >= market.dates[first] or "feedback" in evaluator.panels:
        raise ValueError("Group policy must only use matured inputs before the trading window")
    roster = (distinct_roster(kernel, bank, evaluator, (market.name, first, last), eligible)
              if roster_factory is None else roster_factory(evaluator))
    if not roster:
        raise ValueError(f"{market.name} {market.dates[first]} has no eligible candidates")
    return build_menu(evaluator, windows, roster, group_rng or rng_for("upper_count_groups", market.name, first, last))


def build_menu(evaluator, windows, roster, group_rng):
    """Precompute candidate groups, their size blocks and summary features for the policy."""
    observation = evaluator.observation(roster, len(roster))
    search = np.asarray([(item.search_metrics["ic"], item.search_metrics["rank_ic"]) for item in roster])
    search = np.nan_to_num(search, nan=0., posinf=0., neginf=0.)
    matrix = np.column_stack((np.asarray(observation.features), search))
    corr = np.abs(np.asarray(observation.correlations))
    ordered = sorted(range(len(roster)), key=lambda i: (-observation.features[i][0], i))
    groups, blocks, known, features = [], {}, {}, []
    proposals = nested_menu(len(roster), group_rng)
    for size, random_groups in proposals.items():
        # Keep the index range of each cardinality so the policy can pick a size first.
        blocks[size] = list(range(len(groups), len(groups) + len(random_groups)))
        groups.extend(random_groups)
        known[size] = tuple(sorted(ordered[:size]))
    for group in groups:
        summary = matrix[list(group)]
        relations = corr[np.ix_(group, group)][np.triu_indices(len(group), 1)]
        diversity = (float(relations.mean()), float(relations.max())) if len(relations) else (0., 0.)
        # Group features: size ratios, member IC statistics, pairwise diversity and market state.
        features.append(np.r_[np.log1p(len(group)), len(group) / len(roster), np.log1p(len(roster)),
                              summary.mean(0), summary.std(0), diversity, observation.market])
    return Menu(roster, tuple(groups), blocks, known, np.stack(features), windows)


class PortfolioBook:
    """Evaluate arbitrary factor groups on one shared execution and benchmark window."""

    def __init__(self, market, grammar, menu, first, last):
        self.execution, self.index = market.execution(first, last, opening_only=True)
        self.benchmark_drawdown = float(np.min(self.index / np.maximum.accumulate(self.index) - 1.))
        panel = market.features(first, last)
        member = market.member[first:last + 1]
        # Only rebalance dates carry signals; intermediate days stay NaN in the weekly template.
        self.signal_dates = slice(0, None, BOOK["rebalance_days"])
        self.signal_shape = member.shape
        signals = []
        for candidate in menu.roster:
            raw = grammar.compile(candidate.tree).evaluate(panel).detach().cpu().numpy()
            raw = raw[self.signal_dates]
            valid = member[self.signal_dates] & np.isfinite(raw)
            z, _, _ = normalize(raw, valid)
            # Apply the frozen direction here so downstream groups are simple equal-weight averages.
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
    """Active log excess return minus a penalty for drawdown beyond the benchmark."""
    return score["active_log_return"] - penalty * score["excess_drawdown"]


def menu_features(menu, packing):
    """Standardize menu features with training-window statistics before policy input."""
    location, scale = packing
    return (torch.tensor((menu.features - location) / scale, dtype=torch.float32), tuple(menu.blocks.values()))
