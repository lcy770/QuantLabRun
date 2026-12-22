"""Diagnose trained PPO and test discovery and portfolio changes on later dates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter, sleep
from types import SimpleNamespace

import numpy as np
import torch
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint

from experiments.dual_ppo.diagnostics.check_ppo_design import evaluator_for, inputs, load_editor
from experiments.dual_ppo.diagnostics.check_upper_ppo_design import FixedPool, Settings, update_window
from experiments.dual_ppo.lower.factor_search_policy import (MAX_EDITS, PORTFOLIO_DRAWS, SearchEditor, draw_members, portfolio_menu,
                                  proposed_portfolios)
from experiments.dual_ppo.history_run import CHECKPOINT, ROOT
from experiments.dual_ppo.common import POOLS
from single_factor.hierarchical.comparison.selectors import create_selector
from single_factor.hierarchical.comparison.training import seed_all, seed_number
from single_factor.hierarchical.runtime.io import save_json
from single_factor.hierarchical.generation.models import LowerTask
from single_factor.hierarchical.learning.ppo import complete_returns, gae_targets, update
from single_factor.hierarchical.selection.evaluation import quality_score
from single_factor.hierarchical.selection.search import CandidatePool, proposal_rng


OUTPUT = ROOT / "var/experiments/market_dual_csi_search_repair_20261216"
TRAIN_WINDOWS = (44, 48, 52, 56)
PAIRS = ((60, 61), (64, 65), (67, 69))
PERSISTENCE_TRAIN = (40, 44, 48, 52)
PERSISTENCE_PAIRS = ((59, 60), (63, 64), (66, 68))
REWARD_TRAIN = (36, 40, 44, 48, 52, 56)
REWARD_PAIRS = ((61, 62), (65, 66), (66, 67))
TRAIN_BATCH = 12
TRAIN_REPEATS = 2
CHECK_THRESHOLDS = dict(ic=.03, rank_ic=.02, icir=.15, coverage=.85)
LOWER_ARMS = ("legacy", "required_edit", "required_edit_persistence")


def make_editor(grammar, config):
    return SearchEditor(grammar, config["width"], config["corpus"]["noise_steps"], use_task=True,
                        representation="rpn", edit_backend="rpn", learned_stop=True,
                        market_width=config["market_width"]).to(config["device"])


def search_schedule(bank, n, *parts):
    rng = Random(seed_number(*parts))
    return [(tree, rng.randrange(2**31)) for tree in rng.sample(bank, n)]


def locked_quality(evaluator, tree, use_persistence):
    candidate, _ = evaluator.assess(tree, "quality")
    if not use_persistence:
        return candidate.quality
    following = evaluator.directed_metrics(tree, "validation", candidate.direction)
    return (candidate.quality + quality_score(following, evaluator.thresholds)) / 2.


def teach_editor(editor, optimizer, mode, evaluator, schedule):
    force = mode != "legacy"
    persistence = mode == "required_edit_persistence"
    batch, lengths = [], []
    for source, seed in schedule:
        with proposal_rng(next(editor.parameters()).device, seed):
            final, rows, edits = editor.discover(source, evaluator.lower_market, first_edit=force, record=True)
        before = locked_quality(evaluator, source, persistence)
        after = locked_quality(evaluator, final, persistence)
        for row in rows:
            row["reward"] = -.002 if row["action"] is not None else 0.
        rows[-1]["reward"] += after - before
        complete_returns(rows)
        gae_targets(rows, 1.)
        batch.extend(rows)
        lengths.append(edits)
    metrics = update(editor, optimizer, batch, epochs=1, batch_size=16, target_kl=.02)
    return dict(zero_edits=lengths.count(0), mean_edits=float(np.mean(lengths)), **metrics)


def check_marks(evaluator, candidate):
    metrics = evaluator.directed_metrics(candidate.tree, "feedback", candidate.direction)
    passed = (not metrics.get("error") and not metrics["invalid_values"]
              and all(np.isfinite(metrics[key]) and metrics[key] >= cutoff for key, cutoff in CHECK_THRESHOLDS.items()))
    return bool(passed), {key: metrics[key] for key in CHECK_THRESHOLDS}


@torch.no_grad()
def lower_search(editor, mode, bank_ids, evaluator, schedule):
    candidate_pool = CandidatePool(evaluator.config["search"]["candidate_capacity"])
    attempts, edits, improved, escaped = [], [], 0, 0
    started = perf_counter()
    for index, (source, seed) in enumerate(schedule):
        with proposal_rng(next(editor.parameters()).device, seed):
            tree, _, count = editor.discover(source, evaluator.lower_market, first_edit=mode != "legacy")
        edits.append(count)
        if tree.id in bank_ids:
            continue
        escaped += 1
        candidate, eligible = evaluator.assess(tree, f"attempt_{index}")
        original, _ = evaluator.assess(source, "start")
        improved += candidate.quality > original.quality
        candidate_pool.add(dict(candidate=candidate, eligible=eligible))
        attempts.append(candidate.tree.id)
    return candidate_pool, dict(attempts=len(schedule), seconds=perf_counter() - started,
                               edits=sum(edits), zero_edits=edits.count(0), novel_attempts=escaped,
                               better_than_start=improved, distinct_novel=len(set(attempts)),
                               mining_qualified=len(candidate_pool.discoveries))


def calculate_returns(evaluator, candidates, selected):
    if selected:
        score = evaluator.utility(candidates, selected, "feedback")
        return {name: score[name] for name in ("portfolio_net_return", "portfolio_stress_return",
                                              "portfolio_benchmark_return", "portfolio_drawdown")}
    panel = evaluator.panels["feedback"]
    start = panel.panel.max_backtrack_days
    end = start + panel.panel.n_days + panel.horizon - 1
    benchmark = panel.benchmark_values
    return dict(portfolio_net_return=0., portfolio_stress_return=0., portfolio_drawdown=0.,
                portfolio_benchmark_return=float(benchmark[end] / benchmark[start] - 1.))


def evaluate_mode(candidates, mining, verification, trading, selector, seed, *, compare_persistence=False):
    # Selection sees only F/G/A. Later single-factor results never enter selection.
    methods, budget = portfolio_menu(mining, candidates.candidates, selector, seed,
                                     compare_persistence=compare_persistence)
    factors = {}
    for candidate in candidates.discoveries:
        passed, metrics = check_marks(verification, candidate)
        returns = calculate_returns(trading, [candidate], [0]) if passed else None
        factors[candidate.tree.id] = dict(formula=candidate.tree.text(), direction=candidate.direction,
                                          passed=passed, check=metrics, individual_backtest=returns)
    results = {}
    cached = {}
    for name, portfolios in methods.items():
        values = []
        for selected in portfolios:
            ids = [candidates.candidates[index].tree.id for index in selected]
            if selected not in cached:
                cached[selected] = calculate_returns(trading, candidates.candidates, selected)
            values.append(dict(selected=ids, selected_passed=sum(factors[key]["passed"] for key in ids),
                               **cached[selected]))
        results[name] = values
    return dict(menu=budget, verification_passed=sum(row["passed"] for row in factors.values()),
                factors=factors, portfolios=results)


def check_dates(last_train_label, task, verification, trading):
    verify = verification.panels["feedback"]
    trade = trading.panels["feedback"]
    if (last_train_label >= task["fit"]["start"] or verify.ends.max() >= trade.dates.min()
            or verification.panels["validation"].ends.max() >= verify.dates.min()):
        raise ValueError("Training, mining, factor verification and trading must be chronologically isolated")
    return str(verify.ends.max()), str(trade.ends.max())


def train_upper(grammar, config, training, model_seed):
    seed_all(model_seed)
    selector = create_selector("upper_ppo", grammar, config)
    rows = [update_window(selector, fixed, Settings(4, production_minibatches=True), model_seed) for fixed in training]
    return selector, rows


def fixed_upper_trial(pool, seeds, *, compare_persistence=False):
    _, _, config, grammar = inputs(pool)
    tasks = config["tasks"]
    train_windows = PERSISTENCE_TRAIN if compare_persistence else TRAIN_WINDOWS
    pairs = PERSISTENCE_PAIRS if compare_persistence else PAIRS
    training = [FixedPool(tasks[index], config, grammar) for index in train_windows]
    cutoff = str(training[-1].evaluator.panels["feedback"].ends.max())
    models = {seed: train_upper(grammar, config, training, seed)[0] for seed in seeds}
    results = {}
    for check_index, trade_index in pairs:
        fixed = FixedPool(tasks[check_index], config, grammar)
        trading = evaluator_for(tasks[trade_index], config, grammar)
        verify_end, trade_end = check_dates(cutoff, tasks[check_index], fixed.evaluator, trading)
        candidates = SimpleNamespace(candidates=fixed.candidates, discoveries=fixed.candidates)
        results[check_index] = dict(selection=tasks[check_index]["validation"],
                                    verification=tasks[check_index]["feedback"], verification_labels_end=verify_end,
                                    trade=tasks[trade_index]["feedback"], trade_labels_end=trade_end,
                                    seeds={seed: evaluate_mode(candidates, fixed.evaluator, fixed.evaluator, trading,
                                                              selector, seed_number(seed, check_index, "test"),
                                                              compare_persistence=compare_persistence)
                                           for seed, selector in models.items()})
        print(pool, check_index, "fixed-candidate portfolio comparison complete", flush=True)
    suffix = "persistence_upper" if compare_persistence else "fixed_upper"
    path = OUTPUT / f"{pool}_{suffix}.json"
    save_json(path, dict(last_training_label=cutoff, train_windows=train_windows, proposals=PORTFOLIO_DRAWS,
                         windows=results))
    return path


def trading_objective(score, settings):
    return score["portfolio_reward"]


def reward_models(grammar, config, training, seeds, pool):
    models, training_rows = {}, {}
    for seed in seeds:
        models[seed], training_rows[seed] = {}, {}
        for method in ("legacy", "trade_reward"):
            seed_all(seed)
            selector = create_selector("upper_ppo", grammar, config)
            kwargs = {"score_objective": trading_objective} if method == "trade_reward" else {}
            settings = Settings(PORTFOLIO_DRAWS, production_minibatches=True)
            training_rows[seed][method] = [update_window(selector, fixed, settings, seed, **kwargs) for fixed in training]
            models[seed][method] = selector
        print(pool, seed, "trade-reward upper policies trained", flush=True)
    return models, training_rows


def compare_reward_models(arms, candidates, mined, trading, valid, seed):
    summaries = {}
    observation = mined.observation(candidates, mined.config["upper"]["max_members"])
    cache = {}
    for method, selector in arms.items():
        greedy, sampled, random = proposed_portfolios(selector, observation, seed)
        observations = {}
        for kind, portfolios in (("greedy", [greedy]), ("proposals", sampled), ("random", random)):
            returns = []
            for group in portfolios:
                if group not in cache:
                    cache[group] = calculate_returns(trading, candidates, group)
                returns.append(cache[group])
            observations[kind] = dict(count=len(greedy), checked=float(np.mean([sum(valid[i] for i in group)
                                                                              for group in portfolios])),
                                      unique=len(set(portfolios)), **{field: float(np.mean([r[field] for r in returns]))
                                                                     for field in returns[0]})
        summaries[method] = observations
    return summaries


def wait_for_search(pool, attempts, seeds):
    path = OUTPUT / f"{pool}_equal_budget_{attempts}.json"
    deadline = perf_counter() + 900
    required = {str(check_index) for check_index, _ in PAIRS}
    print(pool, "waiting for all matched discovery folds", flush=True)
    while perf_counter() < deadline:
        if path.is_file():
            archive = json.loads(path.read_bytes())
            if all(required <= set(archive["seeds"].get(str(seed), {}).get("windows", {})) for seed in seeds):
                return archive
        sleep(5)
    raise TimeoutError(f"Missing discovery results in {path}")


def rebuilt_roster(arm, mining):
    candidates = CandidatePool(mining.config["search"]["candidate_capacity"])
    for identity, row in arm["factors"].items():
        tree = mining.grammar.parse(row["formula"])
        candidate, eligible = mining.assess(tree, "rebuilt")
        if not eligible or identity != tree.id or row["direction"] != candidate.direction:
            raise ValueError("A saved mining factor did not reproduce with its locked direction")
        candidates.add(dict(candidate=candidate, eligible=eligible))
    if len(candidates.discoveries) != arm["mining_qualified"]:
        raise ValueError("Rebuilt mining pool differs from the saved candidate set")
    return candidates.candidates, [arm["factors"][c.tree.id]["passed"] for c in candidates.candidates]


def reward_trial(pool, seeds, *, discovery_attempts=None):
    _, _, config, grammar = inputs(pool)
    tasks = config["tasks"]
    training = [FixedPool(tasks[index], config, grammar) for index in REWARD_TRAIN]
    cutoff = str(training[-1].evaluator.panels["feedback"].ends.max())
    models, training_rows = reward_models(grammar, config, training, seeds, pool)
    archive = wait_for_search(pool, discovery_attempts, seeds) if discovery_attempts is not None else None
    windows = {}
    for verify_index, trade_index in (PAIRS if archive else REWARD_PAIRS):
        if archive:
            mining = evaluator_for(tasks[verify_index], config, grammar)
        else:
            fixed = FixedPool(tasks[verify_index], config, grammar)
            mining = fixed.evaluator
        trading = evaluator_for(tasks[trade_index], config, grammar)
        verify_end, trade_end = check_dates(cutoff, tasks[verify_index], mining, trading)
        seeds_out = {}
        for seed, model_arms in models.items():
            schedule_seed = seed_number(seed, verify_index, "trade_reward")
            if archive:
                cohorts = archive["seeds"][str(seed)]["windows"][str(verify_index)]["arms"]
                summaries = {}
                for source, cohort in cohorts.items():
                    candidates, valid = rebuilt_roster(cohort, mining)
                    summaries[source] = compare_reward_models(model_arms, candidates, mining, trading, valid,
                                                              schedule_seed)
                seeds_out[seed] = summaries
            else:
                candidates = fixed.candidates
                valid = [check_marks(mining, c)[0] for c in candidates]
                seeds_out[seed] = compare_reward_models(model_arms, candidates, mining, trading, valid, schedule_seed)
        windows[verify_index] = dict(verification=tasks[verify_index]["feedback"], verification_labels_end=verify_end,
                                     trade=tasks[trade_index]["feedback"], trade_labels_end=trade_end, seeds=seeds_out)
        print(pool, verify_index, "trade-reward portfolios checked", flush=True)
    suffix = f"_{discovery_attempts}" if archive else ""
    path = OUTPUT / f"{pool}_trade_reward_upper{suffix}.json"
    save_json(path, dict(last_training_label=cutoff, train_windows=REWARD_TRAIN, proposals=PORTFOLIO_DRAWS,
                         training=training_rows, windows=windows))
    return path


def develop_trial(pool, attempts, seeds):
    _, _, config, grammar = inputs(pool)
    config.update(signal_cache_size=100)
    tasks = config["tasks"]
    prior_rng = Random(seed_number("search-repair-prior", pool))
    bank = []
    bank_ids = set()
    for _ in range(256):
        tree = grammar.sample(prior_rng, exclude=bank_ids)
        bank.append(tree)
        bank_ids.add(tree.id)
    training = [FixedPool(tasks[index], config, grammar) for index in TRAIN_WINDOWS]
    last_train_label = str(training[-1].evaluator.panels["feedback"].ends.max())
    output = dict(pool=pool, attempts_per_window_seed=attempts, registered_seeds=seeds, train_windows=TRAIN_WINDOWS,
                  last_training_label=last_train_label, checks=CHECK_THRESHOLDS, max_edits=MAX_EDITS,
                  portfolio_draws=PORTFOLIO_DRAWS, initial_formulas="unscreened grammar draw", seeds={})
    file = OUTPUT / f"{pool}_equal_budget_{attempts}.json"
    for model_seed in seeds:
        selector, upper_training = train_upper(grammar, config, training, model_seed)
        editors, learning = {}, {}
        for mode in LOWER_ARMS:
            seed_all(model_seed)
            editor = make_editor(grammar, config)
            optimizer = torch.optim.Adam(editor.parameters(), lr=config["lower"]["learning_rate"])
            reports = []
            for repeat in range(TRAIN_REPEATS):
                for index, fixed in zip(TRAIN_WINDOWS, training, strict=True):
                    schedule = search_schedule(bank, TRAIN_BATCH, model_seed, index, repeat, "train")
                    reports.append(teach_editor(editor, optimizer, mode, fixed.evaluator, schedule))
            editors[mode], learning[mode] = editor.eval(), reports
            print(pool, model_seed, mode, "training complete", flush=True)
        entry = dict(lower_training=learning, upper_training=upper_training, windows={})
        output["seeds"][model_seed] = entry
        for check_index, trade_index in PAIRS:
            task = tasks[check_index]
            verification = evaluator_for(task, config, grammar)
            trading = evaluator_for(tasks[trade_index], config, grammar)
            verify_end, trade_end = check_dates(last_train_label, task, verification, trading)
            task_seed = seed_number(model_seed, check_index, "test")
            schedule = search_schedule(bank, attempts, task_seed)
            report = dict(mining=task["search"], selection=task["validation"], verification=task["feedback"],
                          verification_labels_end=verify_end, trade=tasks[trade_index]["feedback"],
                          trade_labels_end=trade_end, arms={})
            for mode, editor in editors.items():
                candidates, effort = lower_search(editor, mode, bank_ids, verification, schedule)
                report["arms"][mode] = effort | evaluate_mode(candidates, verification, verification, trading,
                                                               selector, task_seed)
            entry["windows"][check_index] = report
            save_json(file, output)
            print(pool, model_seed, check_index, {name: (arm["zero_edits"], arm["mining_qualified"], arm["verification_passed"])
                                                 for name, arm in report["arms"].items()}, flush=True)
    return file


def unchanged_rewards(root, config):
    library = {row["id"]: row["expression"] for row in
               map(json.loads, Path(config["initial_library"]).read_bytes().splitlines())}
    directory = (root / "train_trade_results" / CHECKPOINT).parent
    history = json.loads((directory / "training_history.json").read_bytes())
    events = list(map(json.loads, (directory / "generation_attempts.jsonl").read_bytes().splitlines()))
    by_attempt = {row["proposal_id"]: row for row in events}
    if len(events) != len(by_attempt):
        raise ValueError("Training log contains duplicate attempt IDs")
    feedback = [row for record in history if record["stage"] == "lower" for row in record["feedback"]]
    paired = [(row, by_attempt[row["proposal_id"]]) for row in feedback if row["proposal_id"] in by_attempt]
    unchanged = [(row, event) for row, event in paired
                 if event.get("expression") and event["expression"] == library.get(event["source_id"])]
    return dict(attempts_with_feedback=len(feedback), matched=len(paired), unchanged=len(unchanged),
                unchanged_qualified=sum(event["eligible"] for _, event in unchanged),
                unchanged_positive_contribution=sum(row["contribution"] > 1e-8 for row, _ in unchanged))


@torch.no_grad()
def diagnose(pool):
    config, grammar, source_policy, bank, joint = load_editor(pool)
    root, _, _, _ = inputs(pool)
    checkpoint = load_checkpoint(root / "train_trade_results" / CHECKPOINT, map_location="cpu")
    selector = create_selector("upper_ppo", grammar, config)
    selector.restore(checkpoint["selector"])
    editor = make_editor(grammar, config)
    editor.load_state_dict(source_policy.state_dict())
    lower, upper = [], []
    for index in (20, 40, 60):
        task = config["tasks"][index]
        evaluator = evaluator_for(task, config, grammar)
        for source, seed in search_schedule(bank, 24, pool, index, "diagnosis"):
            program = editor.edit_kernel.from_node(source)
            observation = LowerTask(source, (), (), 0., market=evaluator.lower_market)
            query = editor.task_embedding(observation, editor.actor_encoder, editor.actor_task)
            _, choices, _, _ = editor._sampling_distributions(program, 1, query)
            with proposal_rng(torch.device("cpu"), seed):
                alternative, _, _ = editor.discover(source, evaluator.lower_market, first_edit=True)
            stopping = evaluator.assess(source, "stop")[0].quality
            changing = evaluator.assess(alternative, "edit")[0].quality
            lower.append(dict(window=index, stop_probability=float(choices.probs[-1]), stop_quality=stopping,
                              alternative_quality=changing))
    for index in (61, 65, 69):
        fixed = FixedPool(config["tasks"][index], config, grammar)
        greedy = draw_members(selector, fixed.observation, greedy=True)
        distribution, _ = selector.policy.distribution(fixed.observation)
        probabilities = distribution.probs[:-1].numpy()
        rng = Random(seed_number(index, "upper_diagnosis"))
        samples = {tuple(sorted(rng.sample(range(len(fixed.candidates)), len(greedy)))) for _ in range(32)} | {greedy}
        scores = [fixed.utility(fixed.candidates, selected) for selected in sorted(samples)]
        net = [row["portfolio_net_return"] for row in scores]
        reward = [row["utility"] for row in scores]
        trading_bonus = [config["reward"]["portfolio_weight"] * row["portfolio_reward"] for row in scores]
        upper.append(dict(window=index, first_choice_probability=float(max(probabilities)),
                          uniform_probability=1. / len(probabilities),
                          greedy_percentile=float(np.mean(np.array(net) <= fixed.utility(fixed.candidates, greedy)["portfolio_net_return"])),
                          samples=len(samples), reward_net_correlation=float(np.corrcoef(reward, net)[0, 1]),
                          prediction_std=float(np.std(np.array(reward) - trading_bonus)),
                          trading_bonus_std=float(np.std(trading_bonus))))
    report = dict(pool=pool, checkpoint_joint=joint, lower=lower, upper=upper,
                  unchanged_rewards=unchanged_rewards(root, config))
    return OUTPUT / f"{pool}_checkpoint_diagnosis.json", report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", choices=POOLS, required=True)
    parser.add_argument("--attempts", type=int, default=96)
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 29))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--diagnose", action="store_true")
    mode.add_argument("--upper-only", action="store_true")
    mode.add_argument("--upper-persistence", action="store_true")
    mode.add_argument("--upper-trade-reward", action="store_true")
    mode.add_argument("--upper-trade-on-discoveries", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.attempts <= 256 or len(set(args.seeds)) != len(args.seeds):
        parser.error("attempts must be between 1 and 256 and seeds must be distinct")
    torch.set_num_threads(2)
    if args.diagnose:
        path, report = diagnose(args.pool)
        save_json(path, report)
    elif args.upper_only or args.upper_persistence:
        path = fixed_upper_trial(args.pool, args.seeds, compare_persistence=args.upper_persistence)
    elif args.upper_trade_reward or args.upper_trade_on_discoveries:
        path = reward_trial(args.pool, args.seeds,
                            discovery_attempts=args.attempts if args.upper_trade_on_discoveries else None)
    else:
        path = develop_trial(args.pool, args.attempts, args.seeds)
    print(path, flush=True)
