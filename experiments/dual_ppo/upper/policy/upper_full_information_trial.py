"""Test whether training on all available portfolio labels helps the upper PPO."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from experiments.dual_ppo.upper.count.upper_cardinality_trial import CountPortfolioPPO, menu_features, mining, read, rng_for, train_policy
from experiments.dual_ppo.upper.rolling.upper_rolling_books import FIRST_YEAR, LAST_YEAR
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import FIRST_TEST, POOLS, SEEDS, as_menu, assess, credit, inputs, realized

TEMPERATURE = .025


def warm_start(entries, packing, seed):
    mining.seed_all(seed)
    device = torch.device("cpu")
    booklets = []
    for menu, rewards in entries:
        outcomes = np.asarray([row["active_log_return"] for row in rewards])
        common = mean(float(outcomes[indices].mean()) for indices in menu.blocks.values())
        prior = np.zeros(len(outcomes))
        for indices in menu.blocks.values():
            prior[indices] = -np.log(len(indices))
        relative = torch.tensor(np.clip((outcomes - common) / TEMPERATURE, -8., 8.) + prior,
                                dtype=torch.float32, device=device)
        teacher = relative.softmax(0)
        targets = torch.tensor(20 * (outcomes - common), dtype=torch.float32, device=device)
        booklets.append((menu_features(menu, packing), teacher, (targets * teacher).sum()))
    model = CountPortfolioPPO(entries[0][0].features.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    chooser = rng_for("upper_full_labels", seed)
    losses = []
    for _ in range(48):
        scores = []
        for state, teacher, target in chooser.sample(booklets, min(8, len(booklets))):
            predicted, value = model.distribution(state)
            scores.append(-(teacher * predicted.logits).sum() + .5 * (value - target).square())
        loss = torch.stack(scores).mean()
        if not torch.isfinite(loss):
            raise FloatingPointError("Full information warm-start diverged")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    return model, losses


def run(directory, year):
    torch.set_num_threads(1)
    previous = read(directory / "experiments" / f"{year}-decision-lock.json")
    entries, book_ids = [], []
    for prior in range(FIRST_YEAR, year):
        for half in (1, 2):
            for pool in POOLS:
                record = inputs(directory, prior, half, pool)
                if record["outcome_calendar"]["end"] >= f"{year}-01-01":
                    raise ValueError("Teacher outcome crosses the training cutoff")
                outcomes = credit(realized(directory, record))
                entries.append((as_menu(record, False), [dict(active_log_return=item, excess_drawdown=0.) for item in outcomes]))
                book_ids.append(record["id"])
    assert book_ids == previous["affected_training"]
    column = np.concatenate([row.features for row, _ in entries])
    spread = column.std(0)
    spread[spread < 1e-8] = 1.
    packing = (column.mean(0), spread)
    models, metrics = {"matched_ppo": [], "full_labels": [], "full_labels_ppo": []}, []
    for seed in SEEDS:
        matched, matched_trace = train_policy(entries, packing, seed, 0., steps=48)
        teacher, losses = warm_start(entries, packing, seed)
        tuned, fine_trace = train_policy(entries, packing, seed, 0., initial_weights=teacher.state_dict())
        if sum(row["optimizer_steps"] for row in matched_trace) != len(losses) + sum(row["optimizer_steps"] for row in fine_trace):
            raise ValueError("PPO control and warm start must have the same number of optimizer steps")
        models["matched_ppo"].append(matched)
        models["full_labels"].append(teacher)
        models["full_labels_ppo"].append(tuned)
        metrics.append(dict(seed=seed, matched=matched_trace, warm_loss=losses, tuned=fine_trace))
    scope = dict(year=year, baseline=previous["baseline"], books=book_ids, temperature=TEMPERATURE)
    mining.save_torch(directory / "experiments" / f"{year}-full-label-weights.pt", {
        "scope": scope, "weights": {name: [model.state_dict() for model in versions] for name, versions in models.items()},
        "packing": [torch.from_numpy(value) for value in packing],
    })
    prepared = {pool: inputs(directory, year, 2, pool) for pool in POOLS}
    selected = {}
    for pool, record in prepared.items():
        menu = as_menu(record, False)
        state = menu_features(menu, packing)
        selected[pool] = {mode: [model.choose(state, menu.blocks)[0] for model in versions] for mode, versions in models.items()}
    mining.save_json(directory / "experiments" / f"{year}-full-label-lock.json", {**scope, "selected": selected})
    test = {pool: assess(record, realized(directory, record), selected[pool], scope["baseline"])
            for pool, record in prepared.items()}
    mining.save_json(directory / "experiments" / f"{year}-full-label.json", {"scope": scope, "training": metrics, "second_half": test})
    print(year, "all labels", {pool: {name: round(window["standard"][name]["relative_excess"], 5) for name in models}
                               for pool, window in test.items()}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--year", type=int, choices=range(FIRST_TEST, LAST_YEAR + 1), required=True)
    args = parser.parse_args()
    run(args.directory, args.year)
