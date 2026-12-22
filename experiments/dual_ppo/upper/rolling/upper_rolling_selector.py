"""Compare rolling upper-layer selection with complete counterfactual training labels."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
import torch

from experiments.dual_ppo.upper.count.upper_cardinality_trial import FIXED, POOLS, RISK, RISK_TOLERANCE, Menu, menu_features, mining, objective, read, train_policy
from experiments.dual_ppo.upper.rolling.upper_rolling_books import FIRST_YEAR, LAST_YEAR, book_id

FIRST_TEST = 2020
SEEDS = (0, 1, 2)
RIDGE = 2.
BASELINES = ("full", *(f"ic{size}" for size in FIXED))
MODES = {"ppo_original": (False, False), "ppo_replay": (True, False), "ppo_stress_relative": (True, True)}


def inputs(directory, year, half, pool):
    identifier = book_id(year, half, pool)
    record = read(directory / "inputs" / f"{identifier}.json")
    assert identifier == record["id"] and record["observation_calendar"]["end"] < record["outcome_calendar"]["start"]
    assert record["windows"]["fit"]["label_end"] < record["observation_calendar"]["start"]
    assert record["windows"]["validation"]["label_end"] < record["outcome_calendar"]["start"]
    assert len(record["prior"]) == len(record["features"]) == len(record["groups"])
    return record


def realized(directory, record):
    result = read(directory / "outcomes" / f"{record['id']}.json")
    assert result["id"] == record["id"]
    assert all(len(result[mode]["groups"]) == len(record["groups"]) for mode in ("standard", "stress"))
    return result


def net_relative(group, full):
    return group["active_log_return"] - full["active_log_return"]


def credit(outcome):
    standard, stressed = outcome["standard"], outcome["stress"]
    return np.array([min(net_relative(a, standard["full"]), net_relative(b, stressed["full"]))
                     - RISK * max(0., standard["full"]["maximum_drawdown"] - a["maximum_drawdown"],
                                  stressed["full"]["maximum_drawdown"] - b["maximum_drawdown"])
                     for a, b in zip(standard["groups"], stressed["groups"], strict=True)])


def features(record, replay):
    base = np.array(record["features"], dtype=float)
    if replay:
        return np.column_stack((base, np.asarray(record["prior"])))
    return base


def delta_features(record, replay):
    base = np.asarray(record["features"], dtype=float)
    context = base[:, -9:]
    signal = base[:, :-9]
    if replay:
        signal = np.column_stack((signal, np.asarray(record["prior"])))
    centered = signal - signal[record["full_action"]]
    state = np.column_stack((centered[:, [1, 3, 4, 19]], centered[:, -2])) if replay else centered[:, [1, 3, 4, 19]]
    interactions = (state[:, :, None] * context[:, None, :]).reshape(len(state), -1)
    return np.column_stack((centered, interactions))


def fit_ridge(books, replay):
    groups = [(delta_features(record, replay), credit(outcome)) for record, outcome in books]
    x = np.concatenate([matrix for matrix, _ in groups])
    y = np.concatenate([score for _, score in groups])
    weights = np.concatenate([np.full(len(matrix), 1. / len(matrix)) for matrix, _ in groups])
    scale = np.sqrt(np.average(x**2, axis=0, weights=weights))
    scale[scale < 1e-8] = 1.
    normalized = x / scale
    weighted = normalized.T * weights
    coef = np.linalg.solve(weighted @ normalized + RIDGE * np.eye(normalized.shape[1]), weighted @ y)
    return scale, coef


def ridge_values(model, record, replay):
    return delta_features(record, replay) / model[0] @ model[1]


def calibrate(books, year):
    errors = []
    for cal_year in (year - 2, year - 1):
        older = [(record, outcome) for record, outcome in books if record["year"] < cal_year]
        if len(older) < 4:
            continue
        ranker = fit_ridge(older, replay=True)
        for record, outcome in books:
            if record["year"] != cal_year:
                continue
            scores = ridge_values(ranker, record, True)
            index = int(scores.argmax())
            errors.append(float(scores[index] - credit(outcome)[index]))
    return max(0., float(np.quantile(errors, .75))) if len(errors) >= 4 else .005, len(errors)


def as_menu(record, replay):
    blocks = {int(count): indices for count, indices in record["blocks"].items()}
    return Menu([], tuple(), blocks, {}, features(record, replay), record["windows"])


def ppo_training(books, mode):
    replay, relative = MODES[mode]
    entries = []
    for record, outcome in books:
        values = ([{"active_log_return": value, "excess_drawdown": 0.} for value in credit(outcome)] if relative
                  else outcome["standard"]["groups"])
        entries.append((as_menu(record, replay), values))
    x = np.concatenate([menu.features for menu, _ in entries])
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.
    packing = (x.mean(axis=0), scale)
    runs = [train_policy(entries, packing, seed, 0. if relative else RISK) for seed in SEEDS]
    assert all(row["old_logp_max_error"] < 2e-5 and row["optimizer_steps"] > 0 for _, trace in runs for row in trace)
    return packing, [model for model, _ in runs], [trace for _, trace in runs]


def choices(record, ranks, ppo, floor):
    decision = {mode: [model.choose(menu_features(menu, packing), menu.blocks)[0] for model in models]
                for mode, (packing, models, _) in ppo.items() for menu in (as_menu(record, MODES[mode][0]),)}
    for mode, model in ranks.items():
        scores = ridge_values(model, record, mode == "ridge_replay")
        winner = int(scores.argmax())
        decision[mode] = [winner]
        if mode == "ridge_replay":
            decision["ridge_guarded"] = [winner if scores[winner] > floor else record["full_action"]]
    return decision


def baseline(outcome, name):
    if name == "full":
        return outcome["full"]
    return outcome["historical_ic"].get(name.removeprefix("ic"), outcome["full"])


def oracle(record, outcome, baseline_name):
    standard, stress = outcome["standard"], outcome["stress"]
    normal_base, stress_base = baseline(standard, baseline_name), baseline(stress, baseline_name)
    gain = [min(a["active_log_return"] - normal_base["active_log_return"], b["active_log_return"] - stress_base["active_log_return"])
            if a["maximum_drawdown"] >= normal_base["maximum_drawdown"] - RISK_TOLERANCE
            and b["maximum_drawdown"] >= stress_base["maximum_drawdown"] - RISK_TOLERANCE else None
            for a, b in zip(standard["groups"], stress["groups"], strict=True)]
    prior = np.asarray(record["prior"])[:, 0]
    after = [score["active_log_return"] for score in standard["groups"]]
    correlation = pd.Series(prior).rank().corr(pd.Series(after).rank()) if len(set(prior)) > 1 and len(set(after)) > 1 else None
    valid = [score for score in gain if score is not None]
    return dict(robust_opportunities=sum(score > 0 for score in valid), risk_eligible=len(valid), strongest_gain=max(valid, default=None),
                positive_net_alpha=sum(score["relative_excess"] > 0 for score in standard["groups"]),
                replay_to_forward_rank=float(correlation) if correlation is not None else None)


def assess(record, outcome, prediction, baseline_name):
    result = {}
    for fee, payoff in (("standard", outcome["standard"]), ("stress", outcome["stress"])):
        names = ("relative_excess", "maximum_drawdown", "active_log_return", "turnover", "fill_ratio", "excess_drawdown")
        result[fee] = {key: {metric: mean(payoff["groups"][index][metric] for index in chosen) for metric in names}
                       for key, chosen in prediction.items()}
        result[fee]["baseline"] = {metric: baseline(payoff, baseline_name)[metric] for metric in names}
        blocks = {int(count): idx for count, idx in record["blocks"].items()}
        for method, chosen in prediction.items():
            random = [[payoff["groups"][index] for index in blocks[len(record["groups"][action])]] for action in chosen]
            result[fee][f"random_same_count_{method}"] = {
                metric: mean(mean(row[metric] for row in draw) for draw in random) for metric in names
            }
    result["sizes"] = {key: [len(record["groups"][index]) for index in chosen] for key, chosen in prediction.items()}
    result["oracle"] = oracle(record, outcome, baseline_name)
    return result


def run_year(directory, year):
    torch.set_num_threads(1)
    books = []
    for past_year in range(FIRST_YEAR, year):
        for half in (1, 2):
            for pool in POOLS:
                record = inputs(directory, past_year, half, pool)
                assert record["outcome_calendar"]["end"] < f"{year}-01-01"
                books.append((record, realized(directory, record)))
    models = {mode: ppo_training(books, mode) for mode in MODES}
    ranks = {"ridge_summary": fit_ridge(books, False), "ridge_replay": fit_ridge(books, True)}
    floor, calibration_books = calibrate(books, year)
    h1 = {}
    for pool in POOLS:
        record = inputs(directory, year, 1, pool)
        decision = choices(record, ranks, models, floor)
        h1[pool] = record, decision, realized(directory, record)
    available = ["full", *(name for name in BASELINES[1:] if all(name.removeprefix("ic") in payout["standard"]["historical_ic"]
                                                               for _, _, payout in h1.values()))]
    best_baseline = max(available, key=lambda name: mean(objective(baseline(payout["standard"], name), RISK)
                                                        for _, _, payout in h1.values()))
    first_half = {pool: assess(record, payout, decision, best_baseline) for pool, (record, decision, payout) in h1.items()}
    lock = dict(year=year, count_books=len(books), baseline=best_baseline, calibration_margin=floor,
                calibration_books=calibration_books,
                affected_training=[record["id"] for record, _ in books])
    mining.save_torch(directory / "experiments" / f"{year}-weights.pt", {
        "lock": lock, "ppo": {name: {"scale": [torch.from_numpy(value) for value in scale],
                                      "weights": [model.state_dict() for model in versions]}
                              for name, (scale, versions, _) in models.items()},
        "ridge": {name: [torch.from_numpy(part) for part in weight] for name, weight in ranks.items()},
    })
    h2 = {pool: inputs(directory, year, 2, pool) for pool in POOLS}
    picked = {pool: choices(record, ranks, models, floor) for pool, record in h2.items()}
    mining.save_json(directory / "experiments" / f"{year}-decision-lock.json", {**lock, "selected": picked})
    second_half = {pool: assess(record, realized(directory, record), picked[pool], best_baseline) for pool, record in h2.items()}
    mining.save_json(directory / "experiments" / f"{year}.json", {
        "lock": lock, "first_half": first_half, "second_half": second_half,
        "ppo_traces": {name: traces for name, (_, _, traces) in models.items()},
    })
    print(year, len(books), best_baseline, "guard", round(floor, 4),
          {name: {key: round(scope["standard"][key]["relative_excess"], 4) for key in (*MODES, *ranks, "ridge_guarded", "baseline")}
           for name, scope in second_half.items()}, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--year", type=int, choices=range(FIRST_TEST, max(LAST_YEAR, 2026) + 1), required=True)
    args = parser.parse_args()
    run_year(args.directory, args.year)
