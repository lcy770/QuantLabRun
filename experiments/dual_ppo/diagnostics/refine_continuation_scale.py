"""Resolve the smallest draw count and measure the frozen critic against real endpoints."""
from __future__ import annotations

import argparse
from functools import lru_cache
from random import Random

import numpy as np
import torch

from experiments.dual_ppo.diagnostics.check_continuation_scale import action_distribution, alternative_edits, exact_distribution
from experiments.dual_ppo.diagnostics.check_ppo_design import LOWER_WINDOWS, OUTPUT, evaluator_for, load_editor
from experiments.dual_ppo.common import POOLS
from single_factor.hierarchical.comparison.training import seed_number
from single_factor.hierarchical.runtime.io import save_json
from single_factor.hierarchical.generation.models import LowerTask
from single_factor.hierarchical.selection.evaluation import ContinuationQuality


COUNTS = np.arange(32, 129)
TRIALS = (8192, 16384)
TARGET = .999
REAL_PATHS = 24
EDIT_CAP = 50


def best_action_hits(records, repeat, rng):
    reference = np.array([row["exact"] for row in records])
    acceptable = reference >= reference.max() - 1e-10
    closest = np.sort(reference)
    estimates = []
    for row in records:
        children = rng.choice(row["critic"], size=(repeat, COUNTS[-1]), p=row["probs"])
        totals = np.cumsum(children, axis=1)[:, COUNTS - 1]
        estimates.append(row["terminal"] + row["mass"] * totals / COUNTS)
    winners = np.array(estimates).argmax(0)
    return acceptable[winners].sum(axis=0), float(closest[-1] - closest[-2])


def describe(rows):
    summary = {}
    for mode in ("all", "near_ties"):
        groups = rows if mode == "all" else sorted(rows, key=lambda r: r["gap"])[:len(rows)//2]
        profile, confirm = (np.sum([g["matches"][i] for g in groups], axis=0) / (len(groups) * TRIALS[i])
                            for i in range(2))
        qualifying = COUNTS[(profile >= TARGET) & (confirm >= TARGET)]
        summary[mode] = dict(groups=len(groups), minimum=int(qualifying[0]) if len(qualifying) else None,
                             by_count=[dict(samples=int(n), pilot=float(a), repeat=float(b))
                                       for n, a, b in zip(COUNTS, profile, confirm, strict=True)])
    return summary


def calibration(pool, grammar, config, editor, bank, checkpoint):
    formulae = sorted(bank, key=lambda tree: (tree.node_count, tree.id))
    cut = len(formulae) // 3
    strata = (formulae[:cut], formulae[cut:2*cut], formulae[2*cut:])
    records, critic_states = {"original": [], "fresh": []}, []
    for index in LOWER_WINDOWS:
        task = config["tasks"][index]
        evaluator = evaluator_for(task, config, grammar)
        scout = ContinuationQuality(grammar, {name: evaluator.panels[name] for name in ("fit", "search")}, config)

        @lru_cache(maxsize=2048)
        def quality(tree):
            return scout.quality(tree), 0.

        for version, seed_pretext in (("original", "continuation_scale"), ("fresh", "continuation_scale_confirm")):
            seed = seed_number(pool, task["name"], seed_pretext)
            rng = Random(seed)
            trials = [np.random.default_rng(seed_number(seed, "ranking_grid", i)) for i in range(2)]
            starts = [rng.sample(stratum, 2) for stratum in strata]
            for size, pair in enumerate(starts):
                for depth, source in zip((0, 3), pair, strict=True):
                    problem = LowerTask(source, (), (), 0., market=evaluator.lower_market)
                    query = editor.task_embedding(problem, editor.actor_encoder, editor.actor_task)
                    state = editor.edit_kernel.from_node(source)
                    for _ in range(depth):
                        advance = alternative_edits(editor, state, query, rng, 1)
                        if advance:
                            state = advance[0]
                    successors = alternative_edits(editor, state, query, rng, 3)
                    if len(successors) < 2:
                        continue
                    exact = [exact_distribution(editor, child, problem, query, quality) for child in successors]
                    matches = [best_action_hits(exact, n, stream) for n, stream in zip(TRIALS, trials, strict=True)]
                    records[version].append(dict(window=task["name"], source=source.text(), depth=depth,
                                                 gap=matches[0][1], matches=[row[0].tolist() for row in matches]))
                    if version == "original" and size == 1:
                        critic_states.append((task, problem, successors[0], exact[0]["exact"], depth + 1))
        print(pool, task["name"], "integer grid complete", flush=True)
    report = dict(pool=pool, joint_checkpoint=checkpoint, target=TARGET, repeated_draw_counts=TRIALS,
                  calibration={name: describe(rows) for name, rows in records.items()}, groups=records)
    save_json(OUTPUT / f"{pool}_continuation_integer_grid.json", report)
    return critic_states


def measure_terminal(editor, tree, task, edits_used, scorer, seed):
    """Use actual endpoints for the continuing branch and the exact stop mixture."""
    query = editor.task_embedding(task, editor.actor_encoder, editor.actor_task)

    @lru_cache(maxsize=512)
    def choices(current):
        paths, p, replacement = action_distribution(editor, current, query)
        return p, lru_cache(maxsize=None)(replacement)

    rng = Random(seed)

    def choose_edit(state, pos, replacements):
        actions, conditional = replacements(pos)
        action = rng.choices(actions, weights=conditional.probs.double().numpy(), k=1)[0]
        return editor.edit_kernel.apply(state, action)

    first, select = choices(tree)
    stop_probability = first[-1]
    if not np.sum(first[:-1]):
        return float(scorer(editor.as_node(tree))), 0., 0, float(stop_probability)
    scores, cap_hits = [], 0
    for _ in range(REAL_PATHS):
        action = rng.choices(range(len(first) - 1), weights=first[:-1], k=1)[0]
        next_tree = choose_edit(tree, action, select)
        for depth in range(edits_used + 1, EDIT_CAP):
            probs, replacement = choices(next_tree)
            action = rng.choices(range(len(probs)), weights=probs, k=1)[0]
            if action == len(probs) - 1:
                break
            next_tree = choose_edit(next_tree, action, replacement)
        else:
            cap_hits += 1
        scores.append(scorer(editor.as_node(next_tree)))
    actual = stop_probability * scorer(editor.as_node(tree)) + (1. - stop_probability) * np.mean(scores)
    se = (1. - stop_probability) * np.std(scores, ddof=1) / np.sqrt(REAL_PATHS)
    return float(actual), float(se), cap_hits, float(stop_probability)


def check_critic(pool, grammar, config, editor, states):
    results = []
    old_window = None
    for task, problem, tree, exact, edits_used in states:
        if old_window != task["name"]:
            evaluator = evaluator_for(task, config, grammar)
            scorer = ContinuationQuality(grammar, {k: evaluator.panels[k] for k in ("fit", "search")}, config)
            score = lru_cache(maxsize=1024)(scorer.quality)
            old_window = task["name"]
        value = float(editor.state_values([(tree, 1, problem)])[0])
        reference, se, cap_hits, p_stop = measure_terminal(editor, tree, problem, edits_used, score,
                                                           seed_number(pool, old_window, len(results), "real_q"))
        results.append(dict(window=old_window, edits_used=edits_used, forecast=value, exact_one_step=exact,
                            realized_endpoint_mean=reference, endpoint_standard_error=se, missed_stop_count=cap_hits,
                            stop_probability=p_stop))
        print(pool, old_window, len(results), "critic endpoints checked", flush=True)
    save_json(OUTPUT / f"{pool}_critic_endpoint_probe.json", dict(pool=pool, rollouts=REAL_PATHS, max_edits=EDIT_CAP,
                                                                  states=results))


@torch.inference_mode()
def run(pool):
    config, grammar, editor, bank, checkpoint = load_editor(pool)
    if config["reward"]["kappa"] != 0.:
        raise ValueError("The comparison requires zero wall-time reward")
    states = calibration(pool, grammar, config, editor, bank, checkpoint)
    check_critic(pool, grammar, config, editor, states)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    torch.set_num_threads(2)
    run(parser.parse_args().pool)
