"""Check historical count rules on additional, separately dated feedback windows."""
from __future__ import annotations

import argparse
from random import Random

import numpy as np
import torch
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint

from experiments.dual_ppo.joint.calibrated_dual_per_pool_study import OUTPUT as CALIBRATED
from experiments.dual_ppo.diagnostics.check_ppo_design import evaluator_for
from experiments.dual_ppo.joint.count_aware_study import OUTPUT as AWARE, TEST_DRAWS, CountAwareSelector, draw, encode
from experiments.dual_ppo.history_run import CHECKPOINT, ROOT
from experiments.dual_ppo.lower.progressive_lower_study import independent_tasks
from experiments.dual_ppo.common import POOLS, read_json
from experiments.dual_ppo.joint.train_continuation_budget_trial import study_inputs
from experiments.dual_ppo.upper.count.upper_scale_study import COUNTS, measure, regime, roster_for
from single_factor.hierarchical.comparison.selectors import create_selector
from single_factor.hierarchical.comparison.training import seed_number
from single_factor.hierarchical.runtime.io import run_lock, save_json


OUTPUT = ROOT / "var/experiments/market_dual_csi_count_rule_validation_20261218"


def mean_scores(evaluator, candidates, groups):
    rows = [measure(evaluator, candidates, group) for group in groups]
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def historical_prior(calibration, state, count):
    global_values = [row["results"][str(count)]["ppo"]["utility"] for row in calibration]
    local = [row["results"][str(count)]["ppo"]["utility"] for row in calibration if row["regime"] == state]
    return float((sum(local) + 2.*np.mean(global_values)) / (len(local)+2.))


def gated_rule(earlier, additional):
    """Keep the established count where the larger count has insufficient support."""
    proposed = earlier["rule"]["regime_counts"]
    incumbent = (3,5,8)
    selected, evidence = [], []
    for state, candidate in enumerate(proposed):
        differences = []
        for row in earlier["holdout"]:
            if (row["regime"] == state and str(candidate) in row["results"]
                    and str(row["old_count"]) in row["results"]):
                scores = row["results"]
                differences.append(scores[str(candidate)]["ppo"]["utility"] -
                                   scores[str(row["old_count"])]["ppo"]["utility"])
        for row in additional["windows"].values():
            if row["regime"] == state and row["rules"]["historical_regime"]["count"] == candidate:
                scores = row["rules"]
                differences.append(scores["historical_regime"]["ppo"]["utility"] - scores["old_count"]["ppo"]["utility"])
        wins = sum(value > 0. for value in differences)
        use_new = len(differences) >= 2 and 2*wins > len(differences) and np.mean(differences) > 0.
        selected.append(candidate if use_new else incumbent[state])
        evidence.append(dict(regime=state, candidate=candidate, incumbent=incumbent[state], selected=selected[-1],
                             windows=len(differences), wins=wins, mean_gain=float(np.mean(differences)) if differences else None))
    return dict(regime_counts=selected, evidence=evidence)


def run(pool):
    torch.set_num_threads(2)
    config, grammar, _, bank, _, _, _ = study_inputs(pool)
    config = {**config, "device": "cpu", "signal_cache_size": 192}
    earlier = read_json(AWARE / pool / "comparison.json")
    aware = CountAwareSelector(grammar, config)
    aware.restore(torch.load(AWARE / pool / "selector.pt", map_location="cpu", weights_only=True))
    old = create_selector("upper_ppo", grammar, config)
    saved = load_checkpoint(CALIBRATED / pool / "rounds_1_cuda" / "results" / CHECKPOINT,
                       map_location="cpu")
    old.restore(saved["selector"])
    aware.policy.eval()
    old.policy.eval()
    root = OUTPUT / pool
    with run_lock(root):
        path = root / "comparison.json"
        report = read_json(path) if path.exists() else dict(pool=pool, historical_rule=earlier["rule"],
            draws=TEST_DRAWS, windows={})
        for task in independent_tasks(pool):
            name = task["name"]
            if name in report["windows"]:
                continue
            evaluator = evaluator_for(task, config, grammar)
            candidates, attempts = roster_for(evaluator, bank, task)
            obs = evaluator.observation(candidates, None)
            state = regime(evaluator.upper_market)
            device = torch.device("cpu")
            actor = encode(aware.policy, obs)
            original = encode(old.policy, obs)
            rng = Random(seed_number("count_rule_random", name))
            orders = [rng.sample(range(len(candidates)), len(candidates)) for _ in range(TEST_DRAWS)]
            supported = [k for k in COUNTS if k <= len(candidates)]
            old_count = obs.maximum
            supported = sorted(set((*supported, old_count)))
            groups = {}
            a_scores = {}
            for k in supported:
                groups[k] = [draw(aware.policy, obs, k, actor, device, seed_number(name, k, i, "rule_eval"))[0]
                             for i in range(TEST_DRAWS)]
                a_scores[k] = float(np.mean([evaluator.utility(candidates, g, "validation")["utility"]
                                             for g in groups[k]]))
            feasible_grid = [k for k in COUNTS if k in groups]
            if not feasible_grid:
                raise ValueError("The fixed candidate pool is empty")
            nearest = lambda k: min(feasible_grid, key=lambda n: (abs(n-k), n))
            historical = nearest(earlier["rule"]["regime_counts"][state])
            global_count = nearest(earlier["rule"]["global_count"])
            chosen = {
                "old_count": old_count,
                "historical_regime": historical,
                "historical_global": global_count,
                "observable_A": max(feasible_grid, key=lambda k: (a_scores[k], -k)),
                "A_plus_history": max(feasible_grid, key=lambda k: (
                    a_scores[k] + historical_prior(earlier["calibration"], state, k), -k)),
            }
            # Only after fixing the count do we consult the feedback label results.
            original_groups = [draw(old.policy, obs, old_count, original, device, seed_number(name, old_count, i, "rule_eval"))[0]
                               for i in range(TEST_DRAWS)]
            findings = {"original_ppo": dict(count=old_count, ppo=mean_scores(evaluator, candidates, original_groups))}
            for label, k in chosen.items():
                random = [tuple(sorted(order[:k])) for order in orders]
                findings[label] = dict(count=k, ppo=mean_scores(evaluator, candidates, groups[k]),
                                       random=mean_scores(evaluator, candidates, random))
            report["windows"][name] = dict(regime=state, candidates=len(candidates), screened=attempts,
                validation_scores=a_scores, feedback=task["feedback"], rules=findings)
            save_json(path, report)
            print(pool, name, {label:(row["count"], round(row["ppo"]["utility"],2)) for label,row in findings.items()}, flush=True)
        save_json(root / "validated_counts.json", gated_rule(earlier, report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    run(parser.parse_args().pool)
