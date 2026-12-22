"""Train factor count explicitly and verify that the count head can learn known rewards."""
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from experiments.dual_ppo.upper.count.upper_cardinality_trial import CountPortfolioPPO, POOLS, RISK, SEEDS, menu_features, mining, read, rng_for, train_policy
from experiments.dual_ppo.upper.policy.upper_formula_ppo_trial import make_state
from experiments.dual_ppo.upper.policy.upper_marginal_credit_trial import FactorStructure
from experiments.dual_ppo.upper.rolling.upper_rolling_books import FIRST_YEAR, LAST_YEAR
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import FIRST_TEST, assess, inputs, realized

MAX_FACTORS = 26
WARM_STEPS = 36
PPO_STEPS = 27
MARKET_WIDTH = 9


class ContextualCount(CountPortfolioPPO):
    def __init__(self, width, context):
        super().__init__(width)
        self.context = context
        self.count_bias = nn.Parameter(torch.zeros(MAX_FACTORS))
        self.market_count = nn.Linear(MARKET_WIDTH, MAX_FACTORS, bias=False)
        nn.init.zeros_(self.market_count.weight)

    def distribution(self, state):
        features, blocks = state
        encoded = self.actor(features)
        representative = torch.stack([encoded[indices].mean(0) for indices in blocks])
        known_market = features[0, self.context:self.context + MARKET_WIDTH]
        adjustments = self.count_bias + .5 * self.market_count(known_market.clamp(-4., 4.))
        count = Categorical(logits=self.count_head(representative).flatten() + adjustments[:len(blocks)])
        individual = self.group_head(encoded).flatten()
        logits = torch.cat([individual[indices].log_softmax(0) + count.logits[k] for k, indices in enumerate(blocks)])
        value = self.critic(torch.stack([features[indices].mean(0) for indices in blocks]).mean(0)).squeeze()
        return Categorical(logits=logits), value


def fit_teacher(entries, packing, factory, seed):
    mining.seed_all(seed)
    model = factory(len(packing[0]))
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    rng = rng_for("upper_contextual_size_teacher", seed)
    books = []
    for menu, labels in entries:
        if tuple(menu.blocks) != tuple(range(1, len(menu.blocks) + 1)) or len(menu.blocks) > MAX_FACTORS:
            raise ValueError("Size actions must be all valid integers starting at one")
        reward = np.asarray([row["active_log_return"] - RISK * row["excess_drawdown"] for row in labels])
        means = np.asarray([reward[block].mean() for block in menu.blocks.values()])
        center = reward - means.mean()
        size_teacher = torch.tensor((means - means.mean()) / .012, dtype=torch.float32).softmax(0)
        conditional = [torch.tensor(center[indices] / .025, dtype=torch.float32).softmax(0)
                       for indices in menu.blocks.values()]
        target = torch.cat([probability * by_size for probability, by_size in zip(size_teacher, conditional, strict=True)])
        value = float(20. * (target.numpy() @ center))
        books.append((menu_features(menu, packing), target, value))
    losses = []
    for _ in range(WARM_STEPS):
        loss = []
        for state, target, value in rng.sample(books, min(8, len(books))):
            distribution, predicted = model.distribution(state)
            loss.append(-(target * distribution.logits).sum() + .5 * (predicted - value).square())
        total = torch.stack(loss).mean()
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(total.detach()))
    return model, losses


def normalized(entries):
    matrix = np.concatenate([menu.features for menu, _ in entries])
    scale = matrix.std(0)
    scale[scale < 1e-8] = 1.
    return matrix.mean(0), scale


def fit(entries, packing, market_index):
    factory = partial(ContextualCount, context=market_index)
    policies, trace = {"warm_count": [], "warm_count_ppo": []}, []
    for seed in SEEDS:
        teacher, losses = fit_teacher(entries, packing, factory, seed)
        tuned, report = train_policy(entries, packing, seed, RISK, initial_weights=teacher.state_dict(),
                                     model_factory=factory, steps=PPO_STEPS)
        if max(row["old_logp_max_error"] for row in report) >= 2e-5:
            raise ValueError("PPO likelihood replay diverged")
        policies["warm_count"].append(teacher)
        policies["warm_count_ppo"].append(tuned)
        trace.append(dict(seed=seed, teacher_losses=losses, ppo=report))
    return policies, trace


def synthetic(directory, encoder):
    booklets = [inputs(directory, year, half, pool) for year in range(2016, 2020) for half in (1, 2) for pool in POOLS]
    tests = [inputs(directory, year, 2, pool) for year in range(2020, 2026) for pool in POOLS]
    context = len(booklets[0]["features"][0]) - MARKET_WIDTH
    out = {}
    for mode in ("fixed", "pool_dependent"):
        def data(record):
            menu = make_state(encoder, record, "ppo_formula")
            target = 5 if mode == "fixed" or record["pool"] == "csi300" else 15
            sizes = np.asarray([len(group) for group in record["groups"]])
            values = .05 - .095 * np.minimum(1., np.abs(sizes - target) / 8.) + .008 * np.tanh(menu.features[:, 3])
            return menu, values, sizes, target
        entries = [(menu, [dict(active_log_return=val, excess_drawdown=0.) for val in scores])
                   for menu, scores, _, _ in (data(record) for record in booklets)]
        packing = normalized(entries)
        models, _ = fit(entries, packing, context)
        out[mode] = {}
        for name, candidates in models.items():
            cases = []
            for record in tests:
                menu, reward, sizes, optimum = data(record)
                state = menu_features(menu, packing)
                for seed, model in enumerate(candidates):
                    action = model.choose(state, menu.blocks)[0]
                    cases.append(dict(book=record["id"], seed=seed, target=optimum, chosen=int(sizes[action]),
                                      regret=float(reward.max() - reward[action])))
            exact = sum(row["chosen"] == row["target"] for row in cases)
            out[mode][name] = dict(exact=exact, total=len(cases), mean_regret=mean(row["regret"] for row in cases), cases=cases)
            print("known reward", mode, name, exact, "/", len(cases), flush=True)
    return out


def run(directory, output, checkpoint):
    torch.set_num_threads(1)
    grammar = mining.Grammar(**torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]["grammar"])
    encoder = FactorStructure(grammar)
    probe_path = output / "known-reward.json"
    if not probe_path.is_file():
        mining.save_json(probe_path, synthetic(directory, encoder))
    for year in range(FIRST_TEST, LAST_YEAR + 2):
        path = output / f"{year}.json"
        if path.is_file():
            continue
        lock = read(directory / "experiments" / f"{year}-formula-ppo-lock.json")
        entries = []
        for name in lock["books"]:
            if int(name[:4]) >= year:
                raise ValueError("A training label falls within the validation year")
            calendar, pool = name.split("-")
            record = inputs(directory, int(calendar[:4]), int(calendar[-1]), pool)
            entries.append((make_state(encoder, record, "ppo_formula"), realized(directory, record)["standard"]["groups"]))
        packing = normalized(entries)
        context = len(record["features"][0]) - MARKET_WIDTH
        models, trace = fit(entries, packing, context)
        decisions = {}
        for pool in POOLS:
            evaluation = inputs(directory, year, 2, pool)
            menu = make_state(encoder, evaluation, "ppo_formula")
            state = menu_features(menu, packing)
            decisions[pool] = {name: [model.choose(state, menu.blocks)[0] for model in candidates]
                               for name, candidates in models.items()}
        mining.save_json(output / f"{year}-lock.json", dict(scope=lock["books"], baseline=lock["baseline"], decisions=decisions))
        mining.save_torch(output / f"{year}-weights.pt", {
            "scope": lock["books"], "context": context, "packing": [torch.from_numpy(item) for item in packing],
            "models": {name: [model.state_dict() for model in versions] for name, versions in models.items()},
        })
        tests = {}
        for pool, picked in decisions.items():
            evaluation = inputs(directory, year, 2, pool)
            tests[pool] = assess(evaluation, realized(directory, evaluation), picked, lock["baseline"])
            print(year, pool, {name: (tests[pool]["sizes"][name], round(100. * tests[pool]["standard"][name]["relative_excess"], 2))
                               for name in picked}, flush=True)
        mining.save_json(path, dict(year=year, second_half=tests, traces=trace))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    run(args.directory, args.output, args.checkpoint)
