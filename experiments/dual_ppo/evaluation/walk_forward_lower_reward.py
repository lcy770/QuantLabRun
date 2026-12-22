"""Recheck one lower-layer change with the chronological starting bank held fixed."""
from argparse import ArgumentParser
import json
from pathlib import Path

from experiments.dual_ppo.evaluation.walk_forward_selector_trial import ATTEMPTS, POOLS, History, editor_trial, lower_evaluate, mining, torch


def run(directory, year, seed):
    torch.set_num_threads(1)
    key = f"{year}-seed{seed}"
    reference = json.loads((directory / f"{key}.json").read_text(encoding="utf-8"))
    weights = torch.load(directory / f"{key}.pt", map_location="cpu", weights_only=True)
    if reference["short"] or not weights["frozen"]:
        raise ValueError("The reward comparison requires a completed reference fold")
    config = weights["config"]
    grammar = mining.Grammar(**config["grammar"])
    bank = [grammar.validate(mining.Node.from_dict(item)) for item in weights["seed_bank"]]
    if [tree.id for tree in bank] != [item["id"] for item in reference["seed_bank"]]:
        raise ValueError("Frozen starting formula sequence did not match the reference fold")
    markets = {name: History(name, config["lookback"]) for name in POOLS}
    train = []
    for window in reference["training_windows"]:
        market = markets[window["pool"]]
        first, last = market.bounds(window["feedback"]["start"], window["feedback"]["label_end"])
        evaluator, rebuilt = market.make(grammar, config, first, last)
        if rebuilt != {name: value for name, value in window.items() if name != "pool"}:
            raise ValueError("One of the frozen training windows did not reproduce")
        train.append((evaluator, rebuilt))
    editor, initial, persistence, trace = editor_trial(grammar, config, bank, train, seed, len(reference["lower_training"]),
                                                        persistence_reward=True)
    states = {"untrained_editor": initial, "trained_editor": weights["lower"], "persistence_reward": persistence}
    prefix = directory / f"{key}-lower-reward"
    mining.save_torch(prefix.with_suffix(".pt"), {"source_fold": key, "frozen": True, "lower": persistence,
                                                  "reward": "equal-weight search and next matured training segment"})
    result = {"year": year, "seed": seed, "attempts_per_arm": ATTEMPTS, "training": trace, "phases": {}}
    for phase in ("validation", "test"):
        result["phases"][phase] = {}
        for name, market in markets.items():
            calendar = reference["phases"][phase][name]["calendar"]
            first, last = market.bounds(calendar["start"], calendar["end"])
            evaluator, dates = market.make(grammar, config, first, last, lower_checks=True)
            arms = ("persistence_reward",) if phase == "validation" else (
                "random_edit", "untrained_editor", "trained_editor", "persistence_reward")
            counts = lower_evaluate(editor, states, bank, evaluator, name, seed, ATTEMPTS, arms)
            if phase == "validation":
                if dates != reference["phases"][phase][name]["windows"]:
                    raise ValueError("Validation boundaries changed from the paired comparison")
                counts = reference["phases"][phase][name]["lower"] | counts
            result["phases"][phase][name] = {"windows": dates, "counts": counts}
            print(phase, name, {arm: row["consecutive_pass"] for arm, row in counts.items()}, flush=True)
        mining.save_json(prefix.with_suffix(".json"), result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    run(args.directory, args.year, args.seed)
