"""Isolate portfolio cardinality credit from individual combination credit."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from experiments.dual_ppo.upper.count.upper_cardinality_trial import (FIXED, GATES, POOLS, RISK, SEEDS, CountPortfolioPPO, History, PortfolioBook,
    make_menu, mean_metrics, menu_features, mining, objective, read, rng_for, update)

DISPERSION = .5


class SplitCreditPPO(CountPortfolioPPO):
    def __init__(self, features, width=32):
        super().__init__(features, width)
        self.member_critic = nn.Sequential(nn.Linear(features, width), nn.Tanh(), nn.Linear(width, 1))

    def heads(self, state):
        features, blocks = state
        encoded = self.actor(features)
        count_context = torch.stack([encoded[indices].mean(0) for indices in blocks])
        count = Categorical(logits=self.count_head(count_context).flatten())
        local_logits = self.group_head(encoded).flatten()
        groups = tuple(Categorical(logits=local_logits[indices]) for indices in blocks)
        critic_context = torch.stack([features[indices].mean(0) for indices in blocks])
        return count, groups, self.critic(critic_context.mean(0)).squeeze(), self.member_critic(critic_context).flatten()

    def rows(self, rows):
        cache, output = {}, []
        for row in rows:
            key = id(row["state"])
            if key not in cache:
                cache[key] = self.heads(row["state"])
            size, members, size_value, group_values = cache[key]
            if row["size_index"] is None:
                distribution, value = size, size_value
            else:
                distribution, value = members[row["size_index"]], group_values[row["size_index"]]
            output.append((distribution.logits[row["action"]], value, distribution.entropy()))
        return output

    @torch.no_grad()
    def choose(self, state, by_size):
        sizes, groups, _, _ = self.heads(state)
        wins = {size: indices[int(distribution.logits.argmax())]
                for (size, indices), distribution in zip(by_size.items(), groups, strict=True)}
        probabilities = {size: float(value) for size, value in zip(by_size, sizes.probs, strict=True)}
        winner = max(probabilities, key=probabilities.get)
        return wins[winner], wins, probabilities


def cross_window_dispersion(books):
    signed = {}
    for book in books:
        utility = np.array([objective(metric, RISK) for metric in book["metrics"]])
        means = {size: float(utility[block].mean()) for size, block in book["blocks"].items()}
        center = mean(means.values())
        for size, average in means.items():
            signed.setdefault(size, []).append(average - center)
    dispersion = {size: float(np.std(values, ddof=1)) for size, values in signed.items() if len(values) >= 6}
    if not dispersion:
        raise ValueError("Cross-window cardinality risk needs six training windows per count")
    conservative = max(dispersion.values())
    return {size: dispersion.get(size, conservative) for size in signed}


def train(books, packing, seed, across_windows=False):
    mining.seed_all(seed)
    dispersion = cross_window_dispersion(books) if across_windows else None
    training = []
    for book in books:
        location, scale = packing
        features = torch.tensor((np.asarray(book["features"]) - location) / scale, dtype=torch.float32)
        blocks = tuple(book["blocks"].values())
        total = np.array([objective(metric, RISK) for metric in book["metrics"]])
        mean_by_size = np.array([total[block].mean() for block in blocks])
        risk_by_size = np.array([total[block].std() for block in blocks] if dispersion is None
                                else [dispersion[size] for size in book["blocks"]])
        robust = mean_by_size - DISPERSION * risk_by_size
        credit = 20 * (robust - robust.mean())
        member_credit = [20 * (total[block] - avg) for block, avg in zip(blocks, mean_by_size, strict=True)]
        training.append(((features, blocks), credit, member_credit))
    model = SplitCreditPPO(len(packing[0]))
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    rng = rng_for("split_portfolio_credit", seed)
    trace = []
    for _ in range(36):
        rows = []
        with torch.no_grad():
            for state, size_rewards, group_rewards in rng.sample(training, min(6, len(training))):
                count, members, value, member_values = model.heads(state)
                for size in count.sample((6,)).tolist():
                    rows.append({"state": state, "size_index": None, "action": size, "logp": float(count.logits[size]),
                                 "value": float(value), "return": float(size_rewards[size])})
                    if len(members[size].logits) == 1:
                        continue
                    group = int(members[size].sample())
                    rows.append({"state": state, "size_index": size, "action": group, "logp": float(members[size].logits[group]),
                                 "value": float(member_values[size]), "return": float(group_rewards[size][group])})
        result = update(model, optimizer, rows, epochs=2, batch_size=24, entropy_weight=.015, rng=rng)
        trace.append({key: result[key] for key in ("old_logp_max_error", "optimizer_steps", "value_explained_variance")})
    return model, trace


def frozen_menu(market, grammar, config, kernel, bank, record):
    first, last = market.bounds(record["calendar"]["start"], record["calendar"]["end"])
    menu = make_menu(market, grammar, config, kernel, bank, first, last)
    saved = record["menu"]
    assert [c.tree.id for c in menu.roster] == [item["id"] for item in saved["roster"]]
    assert [c.direction for c in menu.roster] == [item["direction"] for item in saved["roster"]]
    assert menu.groups == tuple(tuple(group) for group in saved["groups"])
    assert np.allclose(menu.features, np.array(saved["features"]), atol=1e-10, rtol=0.)
    return first, last, menu


def outcomes(menu, book, decisions, stressed=False, fixed=None):
    runs = []
    for chosen, groups, probabilities in decisions:
        choices = {key: book.score(menu.groups[groups[key]], stressed) for key in FIXED if key in groups}
        row = dict(auto_count=len(menu.groups[chosen]), auto=book.score(menu.groups[chosen], stressed), fixed=choices,
                   selected=[menu.roster[i].tree.id for i in menu.groups[chosen]], probabilities=probabilities)
        if fixed is not None:
            alternative = min(groups, key=lambda size: (abs(size - fixed), size))
            row.update(locked_fixed_size=alternative, locked_fixed=book.score(menu.groups[groups[alternative]], stressed))
        runs.append(row)
    return runs


def run(source, output, year, across_windows=False):
    torch.set_num_threads(1)
    fold = read(output / f"{year}.json")
    weights = torch.load(source / f"{year}-seed0.pt", map_location="cpu", weights_only=True)
    config = weights["config"]
    config.update(device="cpu", signal_cache_size=32)
    config["reward"]["thresholds"] = list(GATES.values())
    grammar = mining.Grammar(**config["grammar"])
    bank = [grammar.validate(mining.Node.from_dict(item)) for item in weights["seed_bank"]]
    kernel = mining.create_generator("random_edit", grammar, config).kernel
    markets = {name: History(name, config["lookback"]) for name in POOLS}
    ledger = output / f"{year}-training-books.json"
    if not ledger.is_file():
        books = []
        for saved in fold["windows"]:
            market = markets[saved["pool"]]
            first, last = market.bounds(saved["calendar"]["start"], saved["calendar"]["end"])
            menu = make_menu(market, grammar, config, kernel, bank, first, last)
            if (len(menu.roster), len(menu.groups), menu.windows) != (saved["roster"], saved["groups"], saved["known_windows"]):
                raise ValueError("The split credit experiment requires the identical training menus")
            book = PortfolioBook(market, grammar, menu, first, last)
            books.append(dict(features=menu.features, blocks=menu.blocks, metrics=[book.score(group) for group in menu.groups]))
            print(year, "replayed shared book", saved["pool"], saved["calendar"]["end"], flush=True)
        mining.save_json(ledger, {"windows": fold["windows"], "books": books})
    package = read(ledger)
    if package["windows"] != fold["windows"] or any(row["calendar"]["end"] >= f"{year}-01-01" for row in package["windows"]):
        raise ValueError("Training book identity or cutoff changed")
    books = package["books"]
    raw = np.concatenate([np.asarray(book["features"]) for book in books])
    scale = raw.std(0)
    scale[scale < 1e-8] = 1.
    packing = (raw.mean(0), scale)
    models, traces = zip(*(train(books, packing, seed, across_windows) for seed in SEEDS), strict=True)
    validation = {}
    for name, market in markets.items():
        first, last, menu = frozen_menu(market, grammar, config, kernel, bank, fold["validation_inputs"][name])
        proposals = [model.choose(menu_features(menu, packing), menu.blocks) for model in models]
        validation[name] = outcomes(menu, PortfolioBook(market, grammar, menu, first, last), proposals)
    possible = [size for size in FIXED if all(size in arm["fixed"] for rows in validation.values() for arm in rows)]
    if not possible:
        raise ValueError("No paired fixed-size comparator")
    fixed = max(possible, key=lambda size: mean(objective(r["fixed"][size], RISK) for rows in validation.values() for r in rows))
    name_suffix = "split-cross-credit" if across_windows else "split-credit"
    mining.save_torch(output / f"{year}-{name_suffix}.pt", {"models": [model.state_dict() for model in models], "fixed": fixed,
                                                          "packing": [torch.from_numpy(value) for value in packing],
                                                          "risk": RISK, "dispersion": DISPERSION, "across_windows": across_windows})
    test = {}
    for name, market in markets.items():
        first, last, menu = frozen_menu(market, grammar, config, kernel, bank, fold["test_inputs"][name])
        proposals = [model.choose(menu_features(menu, packing), menu.blocks) for model in models]
        book = PortfolioBook(market, grammar, menu, first, last)
        test[name] = {"standard_cost": outcomes(menu, book, proposals, fixed=fixed),
                      "double_cost": outcomes(menu, book, proposals, stressed=True, fixed=fixed)}
        print(year, name, "split credit", [row["auto_count"] for row in test[name]["standard_cost"]],
              round(mean_metrics([row["auto"] for row in test[name]["standard_cost"]])["relative_excess"], 5), flush=True)
    mining.save_json(output / f"{year}-{name_suffix}.json", {"year": year, "training": traces, "fixed": fixed,
                                                             "validation": validation, "test": test,
                                                             "across_windows": across_windows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--year", type=int, choices=(2023, 2024, 2025), required=True)
    parser.add_argument("--cross-window-penalty", action="store_true")
    args = parser.parse_args()
    run(args.source, args.output, args.year, args.cross_window_penalty)
