"""Replay matched interventions on the upper and lower PPO layers."""
from argparse import ArgumentParser
import json
from pathlib import Path
import random
from statistics import mean

import numpy as np
import pandas as pd
import torch

from experiments.dual_ppo.evaluation.walk_forward_selector_trial import EDITS, K, POOLS, History, SelectionPool, accepted, mining, rng_for
from single_factor.hierarchical.generation.models import LowerTask
from single_factor.hierarchical.expressions.rpn import RPNKernel, TokenEdit
from single_factor.hierarchical.selection.evaluation import quality_score


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def spearman(first, second):
    pairs = pd.DataFrame({"x": first, "y": second}).replace([np.inf, -np.inf], np.nan).dropna()
    ranks = pairs.rank()
    if len(ranks) < 3 or (ranks.nunique() < 2).any():
        return None
    return float(ranks["x"].corr(ranks["y"]))


def score_group(pool, indices):
    summary = pool.finance(tuple(sorted(indices)))
    return {name: summary[name] for name in ("net_return", "relative_excess", "maximum_drawdown", "fill_ratio")}


def diagnose_upper(grammar, market, config, row, seed):
    first, last = market.bounds(row["calendar"]["start"], row["calendar"]["end"])
    evaluator, dates = market.make(grammar, config, first, last)
    if dates != row["windows"]:
        raise ValueError("The frozen upper windows changed")
    roster = []
    for item in row["roster"]:
        tree = grammar.parse(item["formula"])
        candidate, eligible = evaluator.assess(tree, item["id"])
        if not eligible or candidate.direction != item["direction"] or tree.id != item["id"]:
            raise ValueError("The frozen upper roster changed")
        roster.append(candidate)
    pool = SelectionPool(market, evaluator, roster, first, last)
    randomizer = rng_for("upper_cause", seed, market.name, row["calendar"]["start"])
    permutations = [randomizer.sample(range(len(roster)), len(roster)) for _ in range(20)]
    full = [evaluator.utility(roster, order)["utility"] for order in permutations]
    # The same random orders and same old reward, with only the number selected changed.
    groups = [tuple(sorted(order[:K])) for order in permutations]
    capped = [evaluator.utility(roster, group)["utility"] for group in groups]
    prior = [evaluator.utility(roster, group, "validation")["utility"] for group in groups]
    forward = [score_group(pool, group) for group in groups]
    previous = row["upper"]
    methods = {name: {key: values[key] for key in forward[0]}
               for name, values in previous.items()}
    methods["random_matched_20"] = {key: mean(item[key] for item in forward) for key in forward[0]}

    search = [candidate.search_metrics["rank_ic"] for candidate in roster]
    validation = [value[1] for value in pool.observation.features]
    persistent = np.minimum(search, validation)
    stable = sorted(range(len(roster)), key=lambda i: (-persistent[i], i))[:K]
    diversified = []
    for _ in range(K):
        def selection_key(i):
            redundancy = max((abs(pool.observation.correlations[i][j]) for j in diversified), default=0.)
            return persistent[i] - .05 * redundancy, -i
        diversified.append(max((i for i in range(len(roster)) if i not in diversified), key=selection_key))
    for name, picks in (("stable_rank_ic", stable), ("stable_diversified", diversified)):
        methods[name] = {**score_group(pool, picks), "selected": [roster[i].tree.id for i in picks]}
    SelectionPool.finance.cache_clear()
    return {"windows": dates, "n_candidates": len(roster), "n_orders": len(permutations),
            "n_distinct_subsets": len(set(groups)), "old_reward_spread_all": max(full) - min(full),
            "old_reward_spread_five": max(capped) - min(capped),
            "known_A_utility_vs_forward_net_excess_rank_correlation": spearman(prior, [item["relative_excess"] for item in forward]),
            "forward_IC_utility_vs_forward_net_excess_rank_correlation": spearman(capped, [item["relative_excess"] for item in forward]),
            "methods": methods}


def random_from(kernel, program, seed):
    rng = random.Random(seed)
    for _ in range(EDITS):
        path = rng.choice(kernel.edit_paths(program))
        program = kernel.apply(program, rng.choice(kernel.edits_at(program, path)))
    return kernel.to_node(program)


def model_from(editor, formula, start, evaluator, seed):
    task = LowerTask(start, (), (), 0., market=evaluator.lower_market)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return editor.sample(formula, remaining=EDITS, task=task, record=False, allow_stop=False)[0]


def grade(evaluator, tree):
    candidate, search_pass = evaluator.assess(tree, "matched_diagnostic")
    metrics = {stage: evaluator.directed_metrics(tree, stage, candidate.direction)
               for stage in ("validation", "feedback", "retest")}
    out = {stage: quality_score(result, evaluator.thresholds) for stage, result in metrics.items()}
    return {"id": tree.id, "signal": candidate.signal_hash, "search_quality": candidate.quality,
            "known_quality": out["validation"], "search_pass": bool(search_pass),
            "search_rank_ic": candidate.search_metrics["rank_ic"], "known_rank_ic": metrics["validation"]["rank_ic"],
            "forward_quality": min(out["feedback"], out["retest"]), "first_pass": accepted(metrics["feedback"]),
            "both_pass": accepted(metrics["feedback"]) and accepted(metrics["retest"])}


def local_candidate(kernel, root, seed):
    """Use the full edit count while preserving fields and the RPN tree shape."""
    rng = random.Random(seed)
    original = program = kernel.from_node(root)
    for _ in range(EDITS):
        options = []
        spans, positions = kernel.analyze(program)
        for path, node in kernel.positions(program).items():
            if kernel.symbols[node.tokens[-1]] in kernel.grammar.fields:
                continue
            span = spans[positions[path]]
            for substitute in kernel.raw_candidates(node):
                if substitute.tokens[:-1] != node.tokens[:-1] or substitute.tokens[-1] == node.tokens[-1]:
                    continue
                if kernel._legal_replacement(program, path, substitute):
                    after = kernel.apply(program, TokenEdit(path, span.start, span.stop, substitute))
                    if after != original:
                        options.append(after)
        if not options:
            break
        program = rng.choice(options)
    return kernel.to_node(program)


@torch.inference_mode()
def run_local(source, output, attempts):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    for year in (2023, 2024, 2025):
        fold = read(source / f"{year}-seed0.json")
        weights = torch.load(source / f"{year}-seed0.pt", map_location="cpu", weights_only=True)
        config = weights["config"]
        config["signal_cache_size"] = 25
        grammar = mining.Grammar(**config["grammar"])
        bank = [grammar.validate(mining.Node.from_dict(item)) for item in weights["seed_bank"]]
        kernel = RPNKernel(grammar)
        result = {}
        for name in POOLS:
            market = History(name, config["lookback"])
            row = fold["phases"]["validation"][name]
            first, last = market.bounds(row["calendar"]["start"], row["calendar"]["end"])
            evaluator, dates = market.make(grammar, config, first, last, lower_checks=True)
            if dates != row["windows"]:
                raise ValueError("The frozen lower windows changed")
            rng = rng_for("lower_cause", 0, name)
            trials = []
            for _ in range(attempts):
                root = rng.choice(bank)
                rng.randrange(2**31)  # Preserve the paired schedule's unused noise draw.
                tree = local_candidate(kernel, root, rng.randrange(2**31))
                trials.append({"root_id": root.id, "formula": tree.text(),
                               "direction": evaluator.direction(tree), **grade(evaluator, tree)})
            result[name] = trials
            print(year, name, "local", sum(item["both_pass"] and item["search_pass"] for item in trials), flush=True)
        mining.save_json(output / f"{year}-local.json", result)


def diagnose_lower(grammar, market, config, row, bank, editor, attempts, seed):
    first, last = market.bounds(row["calendar"]["start"], row["calendar"]["end"])
    evaluator, dates = market.make(grammar, config, first, last, lower_checks=True)
    if dates != row["windows"]:
        raise ValueError("The frozen lower windows changed")
    kernel = editor.edit_kernel
    rng = rng_for("lower_cause", seed, market.name)
    scores = {}
    bank_ids = {tree.id for tree in bank}
    for _ in range(attempts):
        root = rng.choice(bank)
        perturbation, edit_seed = rng.randrange(2**31), rng.randrange(2**31)
        program = kernel.from_node(root)
        noisy, _ = kernel.corrupt(program, EDITS, random.Random(perturbation))
        tree = kernel.to_node(noisy)
        versions = {"root": root, "noise_only": tree,
                    "random_noisy": random_from(kernel, noisy, edit_seed),
                    "random_direct": random_from(kernel, program, edit_seed),
                    "ppo_noisy": model_from(editor, tree, root, evaluator, edit_seed),
                    "ppo_direct": model_from(editor, root, root, evaluator, edit_seed)}
        graded = {name: grade(evaluator, formula) for name, formula in versions.items()}
        source, direct = graded["root"], graded["ppo_direct"]
        # An edited formula must clear G and improve both known windows before replacing its root.
        use_new = (direct["search_pass"] and direct["search_quality"] >= source["search_quality"]
                   and direct["known_quality"] > source["known_quality"] and direct["id"] not in bank_ids)
        graded["ppo_direct_guarded"] = direct if use_new else source
        for name, item in graded.items():
            scores.setdefault(name, []).append(item)
    aggregate = {}
    for name, rows in scores.items():
        distinct = {item["signal"] for item in rows if item["id"] not in bank_ids and item["search_pass"] and item["both_pass"]}
        aggregate[name] = dict(search_pass=sum(item["search_pass"] for item in rows),
                               future_both_pass=sum(item["both_pass"] for item in rows),
                               future_both_and_search_pass=sum(item["search_pass"] and item["both_pass"] for item in rows),
                               saved_novel_signals=len(distinct),
                               mean_search_quality=mean(item["search_quality"] for item in rows),
                               mean_future_quality=mean(item["forward_quality"] for item in rows),
                               mean_forward_delta_from_root=mean(item["forward_quality"] - root["forward_quality"]
                                                                 for item, root in zip(rows, scores["root"], strict=True)),
                               search_to_future_quality_rank_correlation=spearman(
                                   [item["search_quality"] for item in rows], [item["forward_quality"] for item in rows]),
                               known_rank_ic_to_future_quality_rank_correlation=spearman(
                                   [item["known_rank_ic"] for item in rows], [item["forward_quality"] for item in rows]),
                               saturated_search=sum(abs(item["search_quality"]) >= 1 - 1e-10 for item in rows))
    return {"windows": dates, "attempts_per_arm": attempts, "results": aggregate, "paired_attempts": scores}


@torch.inference_mode()
def run(source, output, attempts):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    for year in (2023, 2024, 2025):
        target = output / f"{year}.json"
        if target.is_file():
            completed = read(target)
            if any(item["lower"]["attempts_per_arm"] != attempts for item in completed["pools"].values()):
                raise ValueError("Use a new output folder when changing the experiment budget")
            continue
        fold = read(source / f"{year}-seed0.json")
        weights = torch.load(source / f"{year}-seed0.pt", map_location="cpu", weights_only=True)
        if not weights["frozen"] or weights["year"] != year or fold["short"]:
            raise ValueError("A frozen completed historical fold is required")
        config = weights["config"]
        config["signal_cache_size"] = 40
        grammar = mining.Grammar(**config["grammar"])
        bank = [grammar.validate(mining.Node.from_dict(item)) for item in weights["seed_bank"]]
        editor = mining.create_generator("diffusion_ppo", grammar, config).policy.editor
        editor.load_state_dict(weights["lower"])
        editor.eval()
        result = {"year": year, "seed": 0, "pools": {}}
        for name in POOLS:
            market = History(name, config["lookback"])
            upper = diagnose_upper(grammar, market, config, fold["phases"]["test"][name], 0)
            print(year, name, "upper", upper["old_reward_spread_all"], upper["old_reward_spread_five"], flush=True)
            lower = diagnose_lower(grammar, market, config, fold["phases"]["validation"][name], bank, editor, attempts, 0)
            print(year, name, "lower", {key: row["saved_novel_signals"] for key, row in lower["results"].items()}, flush=True)
            result["pools"][name] = {"upper": upper, "lower": lower}
        mining.save_json(target, result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--attempts", type=int, default=32)
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    if args.attempts < 1:
        parser.error("--attempts must be positive")
    target = run_local if args.local_only else run
    target(args.source, args.output, args.attempts)
