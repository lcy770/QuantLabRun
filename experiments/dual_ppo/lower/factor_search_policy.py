"""Discovery rollouts and selection of complete factor portfolios."""
from __future__ import annotations

from dataclasses import replace
from random import Random

import numpy as np
import torch

from single_factor.hierarchical.runtime.io import check_budget
from single_factor.hierarchical.generation.models import LowerPolicy, LowerTask
from single_factor.hierarchical.selection.evaluation import quality_score


MAX_EDITS = 50
PORTFOLIO_DRAWS = 16


class SearchEditor(LowerPolicy):
    """Keep learned STOP after the first discovery action and replay that action exactly."""

    def _sampling_distributions(self, tree, step, query, legal_actions=None, *, allow_stop=True):
        # Step 0 records the first-action mask. The trained policy still uses time embedding 1.
        return super()._sampling_distributions(tree, 1, query, legal_actions,
                                               allow_stop=allow_stop and step != 0)

    def _sampling_value(self, tree, step, bias):
        return super()._sampling_value(tree, 1, bias)

    def replay_row(self, row):
        tree, task = row["tree"], row["task"]
        query = self.task_embedding(task, self.actor_encoder, self.actor_task)
        paths, positions, replacements, _ = self._sampling_distributions(tree, row["step"], query)
        position = row["position"]
        logp = positions.logits[position]
        entropy = positions.entropy()
        if position < len(paths):
            choices, conditional = replacements(position)
            index = row["replacement"]
            if choices[index] != row["action"]:
                raise ValueError("Legal edit ordering changed between collection and replay")
            logp = logp + conditional.logits[index]
            # Estimate conditional entropy on the sampled edit position.
            entropy = entropy + conditional.entropy()
        elif position != len(paths) or row["action"] is not None:
            raise ValueError("Recorded STOP is incompatible with the action mask")
        bias = self.task_embedding(task, self.critic_encoder, self.critic_task)
        return logp, self._sampling_value(tree, row["step"], bias), entropy

    def replay_logp(self, row):
        return self.replay_row(row)[0]

    def rows(self, rows):
        return [self.replay_row(row) for row in rows]

    @torch.no_grad()
    def discover(self, source, market, *, first_edit, record=False):
        task = LowerTask(source, (), (), 0., market=market)
        tree = self.edit_kernel.from_node(source)
        query = self.task_embedding(task, self.actor_encoder, self.actor_task)
        bias = self.task_embedding(task, self.critic_encoder, self.critic_task) if record else None
        rows, edits = [], 0
        for index in range(MAX_EDITS):
            check_budget()
            step = int(index != 0 or not first_edit)
            paths, locations, replacements, _ = self._sampling_distributions(tree, step, query)
            position = int(locations.sample())
            action, logp, after = None, locations.logits[position], tree
            chosen = None
            if position < len(paths):
                choices, distribution = replacements(position)
                chosen = int(distribution.sample())
                action, logp = choices[chosen], logp + distribution.logits[chosen]
                after = self.edit_kernel.apply(tree, action)
                edits += 1
            if record:
                rows.append(dict(tree=tree, after=after, step=step, task=task, action=action,
                                 logp=float(logp), value=float(self._sampling_value(tree, step, bias)),
                                 position=position, replacement=chosen))
            tree = after
            if action is None:
                break
        return self.as_node(tree), rows, edits


@torch.no_grad()
def draw_members(selector, observation, greedy=False):
    """Draw a complete unordered set with the pre-registered market-dependent count."""
    if not observation.fixed_count:
        raise ValueError("This portfolio comparison requires the same count for every selector")
    if observation.maximum >= len(observation.trees):
        return tuple(range(len(observation.trees)))
    selected = ()
    for _ in range(observation.maximum):
        action = selector.sample(replace(observation, selected=selected), deterministic=greedy)["index"]
        if action >= len(observation.trees) or action in selected:
            raise ValueError("Selector violated the fixed-count action mask")
        selected = (*selected, action)
    return tuple(sorted(selected))


def proposed_portfolios(selector, observation, seed):
    rng = Random(seed)
    n = len(observation.trees)
    count = min(observation.maximum, n)
    greedy = draw_members(selector, observation, greedy=True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        ppo = [greedy] + [draw_members(selector, observation) for _ in range(PORTFOLIO_DRAWS - 1)]
    uniform = [tuple(sorted(rng.sample(range(n), count))) for _ in range(PORTFOLIO_DRAWS)]
    return greedy, ppo, uniform


def portfolio_ranking(evaluator, candidates, indices):
    """Use confirmed data from A to rank the entire proposed portfolio after costs."""
    if not indices:
        return 0.
    members = [candidates[i] for i in indices]
    trading = evaluator.trade_feedback(members, np.full(len(members), 1. / len(members)), "validation")
    quality = np.mean([quality_score(evaluator.directed_metrics(row.tree, "validation", row.direction),
                                     evaluator.thresholds) for row in members])
    return trading["portfolio_reward"] + .25 * quality


def persistent_portfolio_ranking(evaluator, observation, candidates, indices):
    """Prefer portfolios with IC in both observed windows and low internal redundancy."""
    if not indices:
        return 0.
    stable_ic = min(evaluator.utility(candidates, indices, part)["ic"] for part in ("search", "validation"))
    correlations = np.asarray(observation.correlations)[np.ix_(indices, indices)]
    pairs = np.abs(correlations[np.triu_indices(len(indices), k=1)])
    redundancy = float(pairs.mean()) if len(pairs) else 0.
    return 20. * stable_ic - .5 * redundancy


def portfolio_menu(evaluator, candidates, selector, seed, *, compare_persistence=False):
    observation = evaluator.observation(candidates, evaluator.config["upper"]["max_members"])
    greedy, ppo, uniform = proposed_portfolios(selector, observation, seed)
    distinct = tuple(dict.fromkeys(ppo + uniform))
    scores = {indices: portfolio_ranking(evaluator, candidates, indices) for indices in distinct}
    menus = dict(ppo_greedy=[greedy], ppo_rerank=[max(ppo, key=scores.__getitem__)],
                 random_rerank=[max(uniform, key=scores.__getitem__)], random=uniform)
    if compare_persistence:
        stable = {indices: persistent_portfolio_ranking(evaluator, observation, candidates, indices)
                  for indices in distinct}
        menus.update(ppo_persistence=[max(ppo, key=stable.__getitem__)],
                     random_persistence=[max(uniform, key=stable.__getitem__)])
    return menus, dict(members=len(greedy), ppo_unique=len(set(ppo)), random_unique=len(set(uniform)))
