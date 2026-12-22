"""Anchor PPO cardinality in observed returns of every matched count."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch.distributions import Categorical

from experiments.dual_ppo.upper.count.upper_cardinality_trial import CountPortfolioPPO, POOLS, RISK, SEEDS, menu_features, mining, read, train_policy
from experiments.dual_ppo.upper.count.upper_contextual_count_trial import MARKET_WIDTH, MAX_FACTORS, normalized
from experiments.dual_ppo.upper.policy.upper_formula_ppo_trial import make_state
from experiments.dual_ppo.upper.policy.upper_marginal_credit_trial import FactorStructure
from experiments.dual_ppo.upper.rolling.upper_rolling_books import FIRST_YEAR, LAST_YEAR
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import FIRST_TEST, assess, inputs, realized

TEMPERATURE = .018


def count_prior(entries, packing, context):
    standard = []
    labels = []
    for menu, rewards in entries:
        if tuple(menu.blocks) != tuple(range(1, len(menu.blocks) + 1)):
            raise ValueError("Factor count actions are not contiguous")
        location, scale = packing
        market = ((menu.features[0] - location) / scale)[context:context + MARKET_WIDTH].clip(-3., 3.)
        standard.append(np.r_[1., market])
        utility = np.asarray([row["active_log_return"] - RISK * row["excess_drawdown"] for row in rewards])
        means = np.array([utility[block].mean() for block in menu.blocks.values()])
        target = np.full(MAX_FACTORS, np.nan)
        target[:len(means)] = means - means.mean()
        labels.append(target)
    x, targets = np.asarray(standard), np.asarray(labels)
    ridge = np.diag(np.r_[1e-6, np.full(MARKET_WIDTH, 8.)])
    coefficients = np.zeros((MAX_FACTORS, x.shape[1]))
    for i, column in enumerate(targets.T):
        known = np.isfinite(column)
        if known.sum() < 6:
            continue
        predictors = x[known]
        coefficients[i] = np.linalg.solve(predictors.T @ predictors + ridge, predictors.T @ column[known])
    return coefficients


class AnchoredCount(CountPortfolioPPO):
    def __init__(self, width, context, prior):
        super().__init__(width)
        self.context = context
        self.register_buffer("prior", torch.tensor(prior, dtype=torch.float32))

    def count_logits(self, state):
        features, blocks = state
        regime = features[0, self.context:self.context + MARKET_WIDTH].clamp(-3., 3.)
        known = torch.cat((torch.ones_like(regime[:1]), regime))
        return self.prior[:len(blocks)] @ known / TEMPERATURE

    def distribution(self, state):
        features, blocks = state
        encoded = self.actor(features)
        summary = torch.stack([encoded[indices].mean(0) for indices in blocks])
        # Allow bounded PPO adjustments and keep nonzero probability for every available count.
        adjustment = .35 * self.count_head(summary).flatten().tanh()
        count = Categorical(logits=self.count_logits(state) + adjustment)
        group_logits = self.group_head(encoded).flatten()
        logits = torch.cat([group_logits[indices].log_softmax(0) + count.logits[i] for i, indices in enumerate(blocks)])
        value = self.critic(torch.stack([features[indices].mean(0) for indices in blocks]).mean(0)).squeeze()
        return Categorical(logits=logits), value


def choose_prior(model, state, menu):
    size = int(model.count_logits(state).argmax()) + 1
    features, _ = state
    available = menu.blocks[size]
    return max(available, key=lambda index: float(features[index, 3]))


def fit(entries, context):
    packing = normalized(entries)
    coefficients = count_prior(entries, packing, context)
    factory = partial(AnchoredCount, context=context, prior=coefficients)
    baseline = factory(len(packing[0]))
    runs = [train_policy(entries, packing, seed, RISK, model_factory=factory) for seed in SEEDS]
    return packing, baseline, runs


def cases(encoder, directory, mode):
    def generate(record):
        menu = make_state(encoder, record, "ppo_formula")
        expected = 5 if mode == "fixed" or record["pool"] == "csi300" else 15
        sizes = np.array([len(group) for group in record["groups"]])
        score = .05 - .095 * np.minimum(1., np.abs(sizes - expected) / 8.) + .008 * np.tanh(menu.features[:, 3])
        return menu, [dict(active_log_return=row, excess_drawdown=0.) for row in score], sizes, expected

    training = [inputs(directory, year, half, pool) for year in range(FIRST_YEAR, 2020) for half in (1, 2) for pool in POOLS]
    context = len(training[0]["features"][0]) - MARKET_WIDTH
    entries = [generate(item)[:2] for item in training]
    packing, prior, runs = fit(entries, context)
    control = [train_policy(entries, packing, seed, RISK)[0] for seed in SEEDS]
    report = {"known_count": [], "bounded_ppo": [], "original_ppo": []}
    for year in range(2020, 2026):
        for pool in POOLS:
            menu, _, sizes, expected = generate(inputs(directory, year, 2, pool))
            state = menu_features(menu, packing)
            report["known_count"].append(dict(year=year, pool=pool, expected=expected,
                                              chosen=int(sizes[choose_prior(prior, state, menu)])))
            for seed, (model, _), original in zip(SEEDS, runs, control, strict=True):
                report["bounded_ppo"].append(dict(year=year, pool=pool, seed=seed, expected=expected,
                                                  chosen=int(sizes[model.choose(state, menu.blocks)[0]])))
                report["original_ppo"].append(dict(year=year, pool=pool, seed=seed, expected=expected,
                                                   chosen=int(sizes[original.choose(state, menu.blocks)[0]])))
    return {name: dict(exact=sum(row["chosen"] == row["expected"] for row in rows), total=len(rows), rows=rows)
            for name, rows in report.items()}


def run(directory, output, checkpoint, *, pool_specific=False):
    torch.set_num_threads(1)
    grammar = mining.Grammar(**torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]["grammar"])
    encoder = FactorStructure(grammar)
    path = output / "matched-known-reward.json"
    if not pool_specific and not path.is_file():
        probe = {mode: cases(encoder, directory, mode) for mode in ("fixed", "pool_dependent")}
        mining.save_json(path, probe)
        print({mode: {name: (stats["exact"], stats["total"]) for name, stats in row.items()} for mode, row in probe.items()},
              flush=True)
    for year in range(FIRST_TEST, LAST_YEAR + 2):
        target = output / f"{year}.json"
        if target.is_file():
            continue
        lock = read(directory / "experiments" / f"{year}-formula-ppo-lock.json")
        entries = []
        for name in lock["books"]:
            offset, pool = name.split("-")
            if int(offset[:4]) >= year:
                raise ValueError("Training label crosses annual lock")
            record = inputs(directory, int(offset[:4]), int(offset[-1]), pool)
            case = make_state(encoder, record, "ppo_formula"), realized(directory, record)["standard"]["groups"]
            entries.append((pool, case))
        context = len(record["features"][0]) - MARKET_WIDTH
        if pool_specific:
            fitting = {pool: fit([case for name, case in entries if name == pool], context) for pool in POOLS}
        else:
            common = fit([case for _, case in entries], context)
            fitting = dict.fromkeys(POOLS, common)
        decisions, evaluations = {}, {}
        for pool in POOLS:
            packing, prior, runs = fitting[pool]
            evaluations[pool] = inputs(directory, year, 2, pool)
            menu = make_state(encoder, evaluations[pool], "ppo_formula")
            state = menu_features(menu, packing)
            decisions[pool] = dict(known_count=[choose_prior(prior, state, menu)],
                                   bounded_ppo=[model.choose(state, menu.blocks)[0] for model, _ in runs])
        mining.save_json(output / f"{year}-lock.json", dict(training=lock["books"], baseline=lock["baseline"], decisions=decisions))
        mining.save_torch(output / f"{year}-weights.pt", {
            "context": context, "pool_specific": pool_specific,
            "pools": {pool: dict(packing=[torch.from_numpy(value) for value in weights],
                                models=[model.state_dict() for model, _ in versions])
                      for pool, (weights, _, versions) in fitting.items()},
        })
        test = {pool: assess(record, realized(directory, record), decisions[pool], lock["baseline"])
                for pool, record in evaluations.items()}
        mining.save_json(target, dict(year=year, second_half=test,
                                      traces={pool: [trace for _, trace in versions]
                                              for pool, (_, _, versions) in fitting.items()}))
        print(year, {pool: {name: (row["sizes"][name], round(100. * row["standard"][name]["relative_excess"], 2))
                           for name in decisions[pool]} for pool, row in test.items()}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--pool-specific", action="store_true")
    args = parser.parse_args()
    run(args.directory, args.output, args.checkpoint, pool_specific=args.pool_specific)
