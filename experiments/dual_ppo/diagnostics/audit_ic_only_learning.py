"""Recheck the frozen PPO policies with shared candidates, starts, and dates."""
from __future__ import annotations

import argparse
from dataclasses import replace
from random import Random

import numpy as np
import torch

from experiments.dual_ppo.diagnostics.check_upper_ppo_design import FixedPool
from experiments.dual_ppo.lower.factor_search_policy import draw_members
from experiments.dual_ppo.joint.ic_only_per_pool_study import OUTPUT, StatisticalGenerator, check_marks, grammar_tree, outcome, summarize_draws
from experiments.dual_ppo.common import POOLS, read_json
from single_factor.hierarchical.expressions.ast import Grammar
from single_factor.hierarchical.comparison.selectors import create_selector
from single_factor.hierarchical.comparison.training import seed_number
from single_factor.hierarchical.runtime.io import save_json
from single_factor.hierarchical.generation.models import LowerTask
from single_factor.hierarchical.selection.search import proposal_rng


DRAWS = 128
STARTS = 48


def draw(policy, observation, actor, critic):
    members = ()
    while len(members) < observation.maximum:
        distribution, _ = policy.distribution(replace(observation, selected=members), actor, critic)
        members = (*members, int(distribution.sample()))
    return tuple(sorted(members))


def first_edit(editor, source, market, seed, *, uniform=False):
    tree = editor.edit_kernel.from_node(source)
    if uniform:
        rng = Random(seed)
        path = rng.choice(editor.edit_kernel.edit_paths(tree))
        action = rng.choice(editor.edit_kernel.edits_at(tree, path))
    else:
        task = LowerTask(source, (), (), 0., market=market)
        query = editor.task_embedding(task, editor.actor_encoder, editor.actor_task)
        with proposal_rng(torch.device("cpu"), seed):
            _, positions, replacements, _ = editor._sampling_distributions(tree, 0, query)
            actions, choices = replacements(int(positions.sample()))
            action = actions[int(choices.sample())]
    return editor.as_node(editor.edit_kernel.apply(tree, action))


def lower_probe(editor, fixture, schedule, *, uniform=False):
    evaluator = fixture.evaluator
    rows = []
    for source, seed in schedule:
        original, _ = evaluator.assess(source, "audit_start")
        formula = first_edit(editor, source, evaluator.lower_market, seed, uniform=uniform)
        edited, admitted = evaluator.assess(formula, "audit_edit")
        passed, _ = check_marks(evaluator, edited) if admitted and formula.id != source.id else (False, {})
        rows.append(dict(start=source.id, formula=formula.id, changed=formula.id != source.id,
                         gain=edited.quality - original.quality, admitted=admitted, passed=passed))
    return rows


def weight_movement(initial, final):
    result = {}
    for layer in ("generator", "selector"):
        changes = [float((final[layer][key] - value).square().sum()) for key, value in initial[layer].items()]
        result[layer] = dict(changed_tensors=sum(x > 0. for x in changes), tensor_count=len(changes),
                             l2=float(np.sqrt(sum(changes))))
    return result


@torch.inference_mode()
def run(pool):
    home = OUTPUT / pool / "rounds_20"
    root = home / "results"
    protocol = read_json(home / "protocol/protocol.json")
    archived = read_json(root / "convergence.json")
    config = dict(protocol["config"], device="cpu")
    torch.set_num_threads(2)
    grammar = Grammar(**config["grammar"])
    library = [grammar_tree(line) for line in (home / "library/formulas.jsonl").read_bytes().splitlines()]
    paths = sorted((root / "snapshots").glob("*.pt"))
    models = {key: torch.load(path, map_location="cpu", weights_only=True)
              for key, path in (("initial", paths[0]), ("final", paths[-1]))}
    generator = StatisticalGenerator(grammar, config)
    selector = create_selector("upper_ppo", grammar, config)
    report = dict(draws=DRAWS, starts=STARTS, movement=weight_movement(models["initial"], models["final"]), windows={})
    for task in protocol["heldout_tasks"]:
        fixture = FixedPool(task, config, grammar)
        original = archived["windows"][task["name"]]
        if original["candidate_ids"] != [candidate.tree.id for candidate in fixture.candidates]:
            raise ValueError("Frozen upper pool identity changed")
        observation = fixture.observation
        qualified = [check_marks(fixture.evaluator, c)[0] for c in fixture.candidates]
        cache = {}

        def score(members):
            if members not in cache:
                cache[members] = outcome(fixture, members, qualified)
            return cache[members]

        seed = seed_number(task["name"], "draw_audit")
        rng = Random(seed)
        uniform = [score(tuple(sorted(rng.sample(range(len(fixture.candidates)), observation.maximum)))) for _ in range(DRAWS)]
        rng = Random(seed_number(task["name"], "fixed_editor_starts"))
        schedule = [(tree, rng.randrange(2**31)) for tree in rng.sample(library, STARTS)]
        lower = {"uniform": lower_probe(generator.policy.editor, fixture, schedule, uniform=True)}
        upper = {"uniform": summarize_draws(uniform)}
        for name, state in models.items():
            generator.policy.load_state_dict(state["generator"])
            selector.policy.load_state_dict(state["selector"])
            greedy = score(draw_members(selector, observation, greedy=True))
            saved = original["checkpoints"][0 if name == "initial" else -1]["greedy"]
            if list(greedy["selected"]) != saved["selected"] or not np.isclose(greedy["rank_ic"], saved["rank_ic"]):
                raise ValueError("Greedy validation did not reproduce the saved result")
            actor = selector.policy.actor.encoder.encode([], roots=observation.trees)
            critic = selector.policy.critic.encoder.encode([], roots=observation.trees)
            with proposal_rng(torch.device("cpu"), seed):
                samples = [score(draw(selector.policy, observation, actor, critic)) for _ in range(DRAWS)]
            upper[name] = dict(greedy=greedy, sampled=summarize_draws(samples),
                               unique=len(set(row["selected"] for row in samples)))
            lower[name] = lower_probe(generator.policy.editor, fixture, schedule)
        report["windows"][task["name"]] = dict(upper=upper, lower=lower)
        save_json(root / "learning_audit.json", report)
        print(pool, task["name"], "learning audit complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    run(parser.parse_args().pool)
