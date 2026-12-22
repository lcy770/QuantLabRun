"""Use chronological same-size ranking estimates to stabilize upper PPO group selection."""
from argparse import ArgumentParser
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from experiments.dual_ppo.upper.count.upper_cardinality_trial import POOLS, RISK, SEEDS, menu_features, mining, read, train_policy
from experiments.dual_ppo.upper.count.upper_contextual_count_trial import MARKET_WIDTH, normalized
from experiments.dual_ppo.upper.count.upper_count_prior_trial import AnchoredCount, count_prior
from experiments.dual_ppo.upper.policy.upper_formula_ppo_trial import make_state
from experiments.dual_ppo.upper.policy.upper_marginal_credit_trial import FactorStructure
from experiments.dual_ppo.upper.rolling.upper_rolling_books import LAST_YEAR
from experiments.dual_ppo.upper.rolling.upper_rolling_report import passed
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import FIRST_TEST, assess, credit, inputs, realized

RIDGE = 8.
GROUP_SCORE_SCALE = .018


def centered_group_features(menu):
    centered = np.empty_like(menu.features)
    for block in menu.blocks.values():
        centered[block] = menu.features[block] - menu.features[block].mean(0)
    return centered


def fit_group_prior(books):
    if len(books) < 4:
        return None
    design, targets, weights = [], [], []
    for _, menu, observed in books:
        features = centered_group_features(menu)
        relative = observed.copy()
        weight = np.zeros(len(relative))
        for block in menu.blocks.values():
            relative[block] -= observed[block].mean()
            weight[block] = 1. / (len(block) * len(menu.blocks))
        design.append(features)
        targets.append(relative)
        weights.append(weight)
    x, y, w = np.concatenate(design), np.concatenate(targets), np.concatenate(weights)
    scale = np.sqrt(np.average(x ** 2, axis=0, weights=w))
    scale[scale < 1e-7] = 1.
    design = x / scale
    weighted = design.T * w
    beta = np.linalg.solve(weighted @ design + RIDGE * np.eye(len(scale)), weighted @ y)
    return scale, beta


def augment(menu, model):
    scores = (np.zeros(len(menu.features)) if model is None
              else centered_group_features(menu) / model[0] @ model[1])
    return replace(menu, features=np.column_stack((menu.features, np.clip(scores / GROUP_SCORE_SCALE, -3., 3.))))


def packing_of(entries):
    center, scale = normalized(entries)
    # The prior channel is already on the logit scale. Keep zero equal to no historical evidence.
    center[-1], scale[-1] = 0., 1.
    return center, scale


class GroupPriorPPO(AnchoredCount):
    def distribution(self, state):
        features, blocks = state
        encoded = self.actor(features)
        summary = torch.stack([encoded[indices].mean(0) for indices in blocks])
        count = Categorical(logits=self.count_logits(state) + .35 * self.count_head(summary).flatten().tanh())
        group = features[:, -1] + .85 * self.group_head(encoded).flatten().tanh()
        logits = torch.cat([group[indices].log_softmax(0) + count.logits[i] for i, indices in enumerate(blocks)])
        value = self.critic(torch.stack([features[indices].mean(0) for indices in blocks]).mean(0)).squeeze()
        return Categorical(logits=logits), value

    @torch.no_grad()
    def earlier_estimate(self, state, menu):
        count = int(self.count_logits(state).argmax()) + 1
        return max(menu.blocks[count], key=lambda action: float(state[0][action, -1]))


def fit(history, forecast_year, context, ranks):
    entries = []
    for year, menu, outcome in history:
        # Every training episode receives predictions made from strictly earlier episodes.
        past = augment(menu, ranks[year])
        entries.append((past, [dict(active_log_return=value, excess_drawdown=0.) for value in outcome]))
    packing = packing_of(entries)
    prior = count_prior(entries, packing, context)
    factory = partial(GroupPriorPPO, context=context, prior=prior)
    runs = [train_policy(entries, packing, seed, RISK, model_factory=factory) for seed in SEEDS]
    if any(year >= forecast_year for year, _, _ in history):
        raise ValueError("Training used a label in the forecast year")
    return packing, runs


@torch.inference_mode()
def decide(encoder, record, ranking, packing, runs):
    menu = augment(make_state(encoder, record, "ppo_formula"), ranking)
    state = menu_features(menu, packing)
    return dict(group_prior=[runs[0][0].earlier_estimate(state, menu)],
                group_prior_ppo=[model.choose(state, menu.blocks)[0] for model, _ in runs])


def run(books, output, checkpoint, end):
    torch.set_num_threads(1)
    grammar = mining.Grammar(**torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]["grammar"])
    encoder = FactorStructure(grammar)
    for year in range(FIRST_TEST, end + 1):
        destination = output / f"{year}.json"
        if destination.is_file():
            continue
        decision_file = books / "experiments" / f"{year}-formula-ppo-lock.json"
        if not decision_file.is_file():
            break
        lock = read(decision_file)
        training, predictors = [], {}
        for name in lock["books"]:
            calendar, pool = name.split("-")
            past = int(calendar[:4])
            if past >= year:
                raise ValueError("A future outcome cannot enter the group prior")
            record = inputs(books, past, int(calendar[-1]), pool)
            if past not in predictors:
                predictors[past] = fit_group_prior([item for item in training if item[0] < past])
            training.append((past, make_state(encoder, record, "ppo_formula"), credit(realized(books, record))))
        context = len(record["features"][0]) - MARKET_WIDTH
        packing, runs = fit(training, year, context, predictors)
        group_prior = fit_group_prior(training)
        prepared = {pool: inputs(books, year, 2, pool) for pool in POOLS}
        decisions = {pool: decide(encoder, item, group_prior, packing, runs) for pool, item in prepared.items()}
        mining.save_json(output / f"{year}-lock.json", dict(year=year, training=lock["books"], decisions=decisions))
        mining.save_torch(output / f"{year}-weights.pt", {"context": context, "packing": [torch.from_numpy(x) for x in packing],
                          "prior": [torch.from_numpy(x) for x in group_prior], "models": [model.state_dict() for model, _ in runs]})
        report = {}
        for pool, item in prepared.items():
            row = assess(item, realized(books, item), decisions[pool], lock["baseline"])
            report[pool] = dict(period=item["outcome_calendar"], outcomes=row,
                                gates={method: passed(row, method) for method in decisions[pool]})
            print(year, pool, {method: round(row["standard"][method]["relative_excess"] * 100., 2) for method in decisions[pool]},
                  report[pool]["gates"], flush=True)
        mining.save_json(destination, dict(year=year, pools=report, traces=[trace for _, trace in runs]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("books", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--end", type=int, default=LAST_YEAR + 1)
    args = parser.parse_args()
    run(args.books, args.output, args.checkpoint, args.end)
