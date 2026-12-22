"""Test whether PPO fails because deployment discards its probability distribution."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from experiments.dual_ppo.upper.data.upper_bridge_ablation import unpack
from experiments.dual_ppo.upper.portfolio_book import BOOK, DOUBLE_COST, POOLS, History, menu_features, mining, read, rng_for
from experiments.dual_ppo.upper.portfolio.upper_factor_weight_trial import FactorTape, average, beats
from experiments.dual_ppo.upper.policy.upper_formula_ppo_trial import make_state
from experiments.dual_ppo.upper.policy.upper_marginal_credit_trial import FactorStructure
from experiments.dual_ppo.upper.rolling.upper_monthly_books import RecentHistory
from experiments.dual_ppo.upper.rolling.upper_rolling_books import LAST_YEAR
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import FIRST_TEST, baseline, inputs, realized

MODES = ("prior", "posterior", "shrink", "tempered")
N_RANDOM = 12


def allocation(probability, groups, size):
    result = np.zeros(size)
    for chosen, mass in zip(groups, probability, strict=True):
        result[chosen] += mass / len(chosen)
    if not np.isclose(result.sum(), 1.) or (result < 0.).any():
        raise ValueError("Policy allocation must conserve factor probability mass")
    return result


def score(tape, weight):
    signals = np.full(tape.shape, np.nan)
    for day in tape.days:
        signals[day - tape.first] = tape.combine(range(len(weight)), weight, day)
    return {tag: tape.backtest(signals, fees) for tag, fees in (("standard", BOOK), ("stress", DOUBLE_COST))}


def replay(tape, encoder, model, record, seed_actions):
    packing, policies, _ = model
    menu = make_state(encoder, record, "ppo_formula")
    state = menu_features(menu, packing)
    groups = [list(indices) for indices in record["groups"]]
    count = len(record["roster"])
    probabilities = []
    for model, expected in zip(policies, seed_actions, strict=True):
        if model.choose(state, menu.blocks)[0] != expected:
            raise ValueError("Restored stochastic policy differs from its hard-choice lock")
        probabilities.append(model.distribution(state)[0].probs.numpy())
    probabilities = np.asarray(probabilities, dtype=float)
    priors = np.zeros(len(groups))
    for block in menu.blocks.values():
        priors[block] = 1. / (len(menu.blocks) * len(block))
    prior = allocation(priors, groups, count)
    posterior = allocation(probabilities.mean(axis=0), groups, count)
    # Both smoothing arms keep all candidate weights nonnegative and sum to one.
    shrink = .5 * posterior + .5 / count
    moderated = priors * np.sqrt(np.maximum(probabilities.mean(axis=0) / priors, 0.))
    tempered = allocation(moderated / moderated.sum(), groups, count)
    weights = dict(zip(MODES, (prior, posterior, shrink, tempered), strict=True))
    generator = rng_for("upper_posterior_matched_weights", record["id"])
    random = {}
    for name, weight in weights.items():
        if name == "prior":
            continue
        controls = [score(tape, weight[generator.sample(range(count), count)]) for _ in range(N_RANDOM)]
        random[name] = {mode: average([result[mode] for result in controls]) for mode in ("standard", "stress")}
    result = {mode: score(tape, weight) for mode, weight in weights.items()}
    trace = dict(weights=weights, effective_count={name: float(1. / (weight @ weight)) for name, weight in weights.items()},
                 extreme_count_mass=[float(np.sum(row[[index for index, group in enumerate(groups)
                                                      if len(group) <= 2 or len(group) == count]]))
                                     for row in probabilities],
                 formula_count=count, unique_hard_choices=len(set(seed_actions)))
    return result, random, trace


@torch.inference_mode()
def run(source, output, checkpoint, start, end):
    torch.set_num_threads(1)
    cfg = torch.load(checkpoint, map_location="cpu", weights_only=True)["config"]
    grammar = mining.Grammar(**cfg["grammar"])
    encoder = FactorStructure(grammar)
    for year in range(start, end + 1):
        path = output / f"{year}.json"
        if path.is_file():
            continue
        experiments = source / "experiments"
        lock = read(experiments / f"{year}-formula-ppo-lock.json")
        stored = torch.load(experiments / f"{year}-formula-ppo-weights.pt", weights_only=True, map_location="cpu")
        if lock["books"] != stored["scope"]["books"] or any(int(book[:4]) >= year for book in lock["books"]):
            raise ValueError("Restored policy includes a book from the evaluation year")
        policy = unpack({"ppo_formula": stored["models"]["ppo_formula"]}, structure=True)["ppo_formula"]
        pools = {}
        for pool in POOLS:
            market = (RecentHistory(pool, cfg["lookback"], aligned=True) if year > LAST_YEAR
                      else History(pool, cfg["lookback"]))
            record = inputs(source, year, 2, pool)
            tape = FactorTape(market, grammar, record, estimate_weights=False)
            selected = lock["decisions"][pool]["ppo_formula"]
            result, random, trace = replay(tape, encoder, policy, record, selected)
            outcome = realized(source, record)
            simple = {tag: baseline(outcome[tag], lock["baseline"]) for tag in ("standard", "stress")}
            hard = {tag: average([outcome[tag]["groups"][index] for index in selected]) for tag in ("standard", "stress")}
            gate = {}
            for name, metrics in result.items():
                gate[name] = dict(locked_simple=beats(metrics, simple), hard_action=beats(metrics, hard),
                                  prior=beats(metrics, result["prior"]),
                                  matched_random=beats(metrics, random[name]) if name in random else None)
            pools[pool] = dict(period=record["outcome_calendar"], baseline=simple, hard=hard, results=result,
                               matched_random=random, gate=gate, trace=trace)
            print(year, pool, "extreme mass", np.round(trace["extreme_count_mass"], 2).tolist(),
                  {name: (round(100 * value["standard"]["relative_excess"], 2),
                          all(item is True for item in gate[name].values()))
                   for name, value in result.items()}, flush=True)
            del tape, market
        mining.save_json(path, dict(year=year, pools=pools, locked_simple=lock["baseline"]))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--start", type=int, default=FIRST_TEST)
    parser.add_argument("--end", type=int, default=LAST_YEAR + 1)
    args = parser.parse_args()
    run(args.source, args.output, args.checkpoint, args.start, args.end)
