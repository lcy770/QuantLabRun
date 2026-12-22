"""Check whether constituent structure and matched add-one labels improve selection."""
from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from experiments.dual_ppo.upper.rolling.upper_rolling_books import FIRST_YEAR, LAST_YEAR
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import FIRST_TEST, POOLS, assess, credit, delta_features, inputs, mining, read, realized
from single_factor.hierarchical.expressions.ast import walk

RIDGE = 6.
MODES = {"formula_summary": 0., "formula_structure": 0., "formula_marginal": 1., "formula_pool_specific": 0.}


@dataclass
class Book:
    design: np.ndarray
    target: np.ndarray
    add_one: np.ndarray


class FactorStructure:
    def __init__(self, grammar):
        self.grammar = grammar
        self.names = {item: index for index, item in enumerate((*grammar.fields, *grammar.operators))}
        self.fields = len(grammar.fields)
        self.width = len(self.names)
        self.cache = {}

    def raw(self, row):
        key = (row["id"], row["direction"])
        if key not in self.cache:
            tree = self.grammar.parse(row["formula"])
            if tree.id != row["id"] or row["direction"] not in (-1, 1):
                raise ValueError("Invalid formula identity or direction")
            counts, horizons = np.zeros(self.width), []
            for _, node in walk(tree):
                if node.symbol in self.names:
                    counts[self.names[node.symbol]] += 1.
                elif node.symbol == "window":
                    horizons.append(node.value)
            counts /= max(1., counts.sum())
            fields = counts[:self.fields]
            operators = counts[self.fields:]
            self.cache[key] = np.r_[fields * row["direction"], fields, operators,
                                    np.log1p(tree.node_count), np.log1p(tree.depth), np.log1p(max(horizons, default=0.))]
        return self.cache[key]

    def portfolio_structure(self, record):
        symbols = np.stack([self.raw(row) for row in record["roster"]])
        actions = np.stack([symbols[list(group)].mean(axis=0) for group in record["groups"]])
        actions -= actions[record["full_action"]].copy()
        return actions

    def matrix(self, record):
        actions = self.portfolio_structure(record)
        pool_sign = 1. if record["pool"] == "csi300" else -1.
        return np.column_stack((delta_features(record, False), actions, pool_sign * actions))


def add_one_pairs(record):
    groups = [frozenset(group) for group in record["groups"]]
    blocks = {int(size): indices for size, indices in record["blocks"].items()}
    pairs = []
    for size, indices in blocks.items():
        for member in indices:
            target = next((option for option in blocks.get(size + 1, ()) if groups[member] < groups[option]), None)
            if target is not None:
                pairs.append((member, target))
    return np.asarray(pairs, dtype=int).reshape(-1, 2)


def fit(books, marginal_weight):
    features, labels, weights = [], [], []
    for book in books:
        features.append(book.design)
        labels.append(book.target)
        weights.append(np.full(len(book.target), 1. / len(book.target)))
        if marginal_weight and len(book.add_one):
            before, after = book.add_one.T
            features.append(book.design[after] - book.design[before])
            labels.append(book.target[after] - book.target[before])
            weights.append(np.full(len(after), marginal_weight / len(after)))
    x, y, w = np.concatenate(features), np.concatenate(labels), np.concatenate(weights)
    rms = np.sqrt(np.average(x**2, axis=0, weights=w))
    rms[rms < 1e-7] = 1.
    z = x / rms
    weighted = z.T * w
    coefficients = np.linalg.solve(weighted @ z + RIDGE * np.eye(z.shape[1]), weighted @ y)
    return rms, coefficients


def run(directory, checkpoint):
    grammar = mining.Grammar(**torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]["grammar"])
    encoding = FactorStructure(grammar)
    pools = tuple(POOLS)
    reviewed = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        for half in (1, 2):
            for pool in pools:
                record = inputs(directory, year, half, pool)
                if year >= FIRST_TEST and half == 2:
                    # The fit uses no current-year outcomes, even when they are available in the ledger.
                    if pool == pools[0]:
                        history = [book for calendar, book in reviewed if calendar < year]
                        width = delta_features(record, False).shape[1]
                        structure_width = width + encoding.width + encoding.fields + 3
                        widths = {"formula_summary": width, "formula_structure": structure_width,
                                  "formula_marginal": structure_width, "formula_pool_specific": history[0].design.shape[1]}
                        models = {name: fit([Book(book.design[:, :widths[name]], book.target, book.add_one) for book in history], weight)
                                  for name, weight in MODES.items()}
                        locked = read(directory / "experiments" / f"{year}-decision-lock.json")
                        audit = {"year": year, "baseline": locked["baseline"], "book_count": len(history),
                                 "matched_add_one": sum(len(book.add_one) for book in history), "second_half": {}, "choices": {}}
                        mining.save_torch(directory / "experiments" / f"{year}-marginal-weights.pt", {
                            "models": {name: [torch.from_numpy(item) for item in params] for name, params in models.items()},
                            "ridge": RIDGE, "windows": locked["affected_training"],
                        })
                    design = encoding.matrix(record)
                    decisions = {name: [int((design[:, :len(scale)] / scale @ coef).argmax())]
                                 for name, (scale, coef) in models.items()}
                    audit["choices"][pool] = decisions
                    mining.save_json(directory / "experiments" / f"{year}-marginal-lock.json",
                                     {"year": year, "chosen": audit["choices"], "baseline": audit["baseline"]})
                    payout = realized(directory, record)
                    audit["second_half"][pool] = assess(record, payout, decisions, audit["baseline"])
                    if pool == pools[-1]:
                        mining.save_json(directory / "experiments" / f"{year}-marginal.json", audit)
                        print(year, "matched additions", audit["matched_add_one"],
                              {name: {mode: round(window["standard"][mode]["relative_excess"], 5) for mode in MODES}
                               for name, window in audit["second_half"].items()}, flush=True)
                else:
                    payout = realized(directory, record)
                    design = encoding.matrix(record)
                reviewed.append((year, Book(design, credit(payout), add_one_pairs(record))))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    run(args.directory, args.checkpoint)
