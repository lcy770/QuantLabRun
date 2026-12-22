"""Calibrate the sampled lower PPO continuation against its exact one-step target."""
from __future__ import annotations

import argparse
from collections import defaultdict
from random import Random
from time import perf_counter

import numpy as np
import torch

from experiments.dual_ppo.diagnostics.check_ppo_design import OUTPUT, LOWER_WINDOWS, evaluator_for, load_editor
from experiments.dual_ppo.common import POOLS
from single_factor.hierarchical.comparison.training import seed_number
from single_factor.hierarchical.runtime.io import save_json
from single_factor.hierarchical.generation.models import LowerTask
from single_factor.hierarchical.selection.evaluation import ContinuationQuality
from single_factor.hierarchical.selection.search import expected_edit_value, sampled_edit_value


BUDGETS = (2, 8, 32, 128, 512, 2048)
REPEATS = 256


def action_distribution(editor, tree, query):
    paths, positions, replacements, _ = editor._sampling_distributions(tree, 1, query)
    if len(positions.logits) != len(paths) + 1:
        raise ValueError("The archived policy must have STOP in its action space")
    return paths, positions.logits.double().softmax(0).numpy(), replacements


def alternative_edits(editor, tree, query, rng, count):
    """Compare distinct successor states drawn conditional on taking an edit."""
    paths, probabilities, replacements = action_distribution(editor, tree, query)
    edits = {}
    sampled_paths = {}
    for _ in range(32):
        index = rng.choices(range(len(paths)), weights=probabilities[:-1], k=1)[0]
        if index not in sampled_paths:
            choices, distribution = replacements(index)
            sampled_paths[index] = choices, distribution.logits.double().softmax(0).numpy()
        choices, weights = sampled_paths[index]
        action = rng.choices(choices, weights=weights, k=1)[0]
        after = editor.edit_kernel.apply(tree, action)
        if after != tree:
            edits[after] = None
        if len(edits) >= count:
            break
    return list(edits)


def exact_distribution(editor, tree, task, query, quality):
    started = perf_counter()
    paths, probabilities, replacements = action_distribution(editor, tree, query)
    stop = float(probabilities[-1])
    mass = float(probabilities[:-1].sum())
    combined = defaultdict(float)
    for pos in range(len(paths)):
        actions, distribution = replacements(pos)
        weights = distribution.logits.double().softmax(0).numpy()
        for action, probability in zip(actions, weights, strict=True):
            combined[editor.edit_kernel.apply(tree, action)] += float(probabilities[pos] * probability)
    states = [(t, 1, task) for t in combined]
    critic = np.concatenate([editor.state_values(states[i:i+256]).double().numpy() for i in range(0, len(states), 256)])
    weights = np.array(list(combined.values()))
    if not np.isclose(weights.sum(), mass, atol=1e-10) or not np.isfinite(critic).all():
        raise ValueError("The exact successor distribution is invalid")
    terminal = stop * quality(editor.as_node(tree))[0]
    return dict(exact=terminal + float(critic @ weights), critic=critic,
                probs=weights / mass, stop=stop, mass=mass, terminal=terminal,
                support=len(states), seconds=perf_counter() - started)


def sample_estimates(record, rng):
    values = rng.choice(record["critic"], (REPEATS, BUDGETS[-1]), p=record["probs"])
    sums = np.cumsum(values, axis=1)[:, np.array(BUDGETS) - 1]
    return record["terminal"] + record["mass"] * sums / np.array(BUDGETS)


def summaries(groups, selected):
    summary = []
    for index, n in enumerate(BUDGETS):
        errors, regret = [], []
        for group in selected:
            exact, estimations = groups[group]
            predicted = estimations[:, :, index]
            errors.extend(np.abs(predicted - exact).ravel())
            regret.extend(exact.max() - exact[predicted.argmax(axis=1)])
        summary.append(dict(samples=n, p90_abs_error=float(np.quantile(errors, .90)),
                            top_match=float(np.mean(np.array(regret) <= 1e-10)),
                            mean_selection_regret=float(np.mean(regret))))
    return summary


@torch.inference_mode()
def run(pool):
    config, grammar, editor, bank, checkpoint = load_editor(pool)
    if config["reward"]["kappa"] != 0.:
        raise ValueError("This calibration expects the B version with no timing penalty")
    formulae = sorted(bank, key=lambda t: (t.node_count, t.id))
    groups, details, timings = [], [], []
    for index in LOWER_WINDOWS:
        window = config["tasks"][index]
        evaluator = evaluator_for(window, config, grammar)
        base = ContinuationQuality(grammar, {name: evaluator.panels[name] for name in ("fit", "search")}, config)
        memo = {}

        def quality(tree):
            if tree.id not in memo:
                memo[tree.id] = base.quality(tree)
            return memo[tree.id], 0.

        seed = seed_number(pool, window["name"], "continuation_scale")
        rng = Random(seed)
        rng_np = np.random.default_rng(seed)
        cut = len(formulae) // 3
        starts = [rng.sample(group, 2) for group in (formulae[:cut], formulae[cut:2*cut], formulae[2*cut:])]
        reference_checked = False
        for group in starts:
            for depth, source in zip((0, 3), group, strict=True):
                task = LowerTask(source, (), (), 0., market=evaluator.lower_market)
                query = editor.task_embedding(task, editor.actor_encoder, editor.actor_task)
                tree = editor.edit_kernel.from_node(source)
                for _ in range(depth):
                    options = alternative_edits(editor, tree, query, rng, 1)
                    if options:
                        tree = options[0]
                successors = alternative_edits(editor, tree, query, rng, 3)
                if len(successors) < 2:
                    continue
                records = [exact_distribution(editor, t, task, query, quality) for t in successors]
                if not reference_checked:
                    counters = defaultdict(int)
                    direct = expected_edit_value(editor, quality, 0., counters)(successors[0], 1, task)
                    if not np.isclose(direct, records[0]["exact"], atol=2e-8, rtol=0.):
                        raise ValueError("The offline expectation differs from the production full enumeration")
                    for budget in BUDGETS:
                        counters = defaultdict(int)
                        started = perf_counter()
                        sampled_edit_value(editor, quality, 0., counters, budget, Random(seed))(successors[0], 1, task)
                        timings.append(dict(window=index, samples=budget, seconds=perf_counter() - started,
                                            distinct_successors=counters["critic_successors"]))
                    reference_checked = True
                exact = np.array([r["exact"] for r in records])
                draws = np.stack([sample_estimates(r, rng_np) for r in records], axis=1)
                groups.append((exact, draws))
                ordered = np.sort(exact)
                details.append(dict(window=window["name"], prefix_edits=depth, source=source.text(),
                                    gap=float(ordered[-1] - ordered[-2]), states=[{k: r[k] for k in (
                                        "exact", "stop", "support", "seconds")} for r in records]))
        print(pool, window["name"], len(groups), "comparisons", flush=True)
    if not groups:
        raise ValueError("No comparable actions were found")
    nearest = sorted(range(len(groups)), key=lambda i: details[i]["gap"])[:max(1, len(groups) // 2)]
    report = dict(pool=pool, checkpoint_joint_batches=checkpoint, repeats=REPEATS, groups=details,
                  all=summaries(groups, range(len(groups))), near_ties=summaries(groups, nearest), timings=timings)
    save_json(OUTPUT / f"{pool}_continuation_scale.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    torch.set_num_threads(2)
    run(parser.parse_args().pool)
