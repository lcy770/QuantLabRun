"""Mine factors continuously with completed models on a paired, resumable protocol."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import random
import sqlite3
from time import perf_counter, sleep
import traceback

import torch
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint

from experiments.dual_ppo.history_run import CHECKPOINT, PRIOR, WORKSPACE, keep_computer_awake, read_json
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.comparison.generators import create_generator
from single_factor.hierarchical.evaluation.metrics import prediction_for, prediction_rank_ic
from single_factor.hierarchical.comparison.selectors import create_selector
from single_factor.hierarchical.comparison.training import seed_all, seed_number
from single_factor.hierarchical.runtime.io import clean, digest, event, run_lock, save_json, save_torch
from single_factor.hierarchical.selection.config import file_hash
from single_factor.hierarchical.selection.evaluation import SelectionEvaluator, load_selection_task
from single_factor.hierarchical.selection.search import StartBank, build_candidate_pool, select_members


ARMS = {"recent": (PRIOR, "long"), "history": (WORKSPACE, "long"), "smoke": (WORKSPACE, "smoke")}
MINING = WORKSPACE / "mining"
ATTEMPTS = 32


def mining_protocol():
    common = read_json(PRIOR / "long_protocol/protocol.json")
    config = common["config"]
    tasks = [task for task in config["tasks"] if task["fit"]["start"] >= "2026-01-01"]
    tasks.sort(key=lambda task: (task["fit"]["start"], task["pool"]))
    if {task["pool"] for task in tasks} != {"csi300", "csi500"}:
        raise ValueError("Paired mining requires common 2026 windows for both index pools")
    config.update(device="cpu", torch_threads=2)
    protocol = {"data_protocol": common["fingerprint"], "tasks": tasks, "attempts": ATTEMPTS,
                "candidate_capacity": config["search"]["candidate_capacity"],
                "seed_rule": "cycle plus task name", "evaluation": "common 2026 F/G/A/R windows",
                "independent_test": False, "thresholds": config["reward"]["thresholds"],
                "generation": {key: config["lower"][key] for key in (
                    "batch_formulas", "diffusion_steps", "perturbation_steps", "full_bank_size",
                    "shortlist_size", "start_exploration", "learned_stop")},
                "implementation_sha256": file_hash(Path(__file__))}
    protocol["fingerprint"] = digest(protocol)
    return config, protocol


def model_weights(arm, directory, status):
    original, prefix = ARMS[arm]
    results = original / f"{prefix}_results"
    checkpoint = results / CHECKPOINT
    frozen, manifest = directory / "frozen_policy.pt", directory / "model.json"
    if manifest.is_file():
        meta = read_json(manifest)
        if file_hash(frozen) != meta["frozen_sha256"]:
            raise ValueError("Mining policy contents differ from the frozen checkpoint")
        return torch.load(frozen, map_location="cpu", weights_only=True), meta
    while read_json(results / "progress.json").get("phase") != "complete":
        progress = read_json(results / "progress.json")
        status("waiting_for_completed_training", training_phase=progress.get("phase", "pending"),
               training_error=progress.get("error"))
        sleep(15)
    source = load_checkpoint(checkpoint, map_location="cpu")
    if source["state"]["phase"] != "complete":
        raise ValueError("Source trainer published completion without a complete checkpoint")
    weights = {key: source[key]["policy"] for key in ("generator", "selector")}
    save_torch(frozen, weights)
    settings = read_json(original / f"{prefix}_protocol/protocol.json")
    meta = {"arm": arm, "identity": source["identity"], "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": file_hash(checkpoint), "frozen_sha256": file_hash(frozen),
            "training_protocol": settings["fingerprint"], "grammar": settings["config"]["grammar"],
            "training_settings": {key: settings["config"][key] for key in ("width", "market_width")},
            "checkpoint_batches": {key: source["state"][key] for key in (
                "lower_iteration", "upper_iteration", "continuation_iteration")},
            "date_cutoff": settings["dates"]["training_label_cutoff"]}
    save_json(manifest, meta)
    return weights, meta


def open_store(path, protocol, model, arm):
    db = sqlite3.connect(path, timeout=15)
    db.execute("PRAGMA journal_mode=WAL")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS batches (
            batch INTEGER PRIMARY KEY, pool TEXT NOT NULL, task TEXT NOT NULL,
            seed INTEGER NOT NULL, attempts INTEGER NOT NULL, qualified INTEGER NOT NULL,
            duplicates INTEGER NOT NULL, members INTEGER NOT NULL, seconds REAL NOT NULL,
            utility REAL NOT NULL, ic REAL NOT NULL, rank_ic REAL NOT NULL, recorded_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS factors (
            factor_id TEXT PRIMARY KEY, formula TEXT NOT NULL, ast_json TEXT NOT NULL, first_batch INTEGER NOT NULL
        );
        CREATE TABLE IF NOT EXISTS observations (
            batch INTEGER NOT NULL, factor_id TEXT NOT NULL, direction INTEGER NOT NULL,
            signal_hash TEXT NOT NULL, search_metrics TEXT NOT NULL, selected INTEGER NOT NULL,
            feedback_metrics TEXT, PRIMARY KEY(batch, factor_id)
        );
        CREATE INDEX IF NOT EXISTS observations_factor ON observations(factor_id, batch);
    """)
    with db:
        for key, value in {"model": model["frozen_sha256"], "protocol": protocol["fingerprint"], "arm": arm}.items():
            db.execute("INSERT OR IGNORE INTO metadata VALUES (?,?)", (key, value))
            if db.execute("SELECT value FROM metadata WHERE key=?", (key,)).fetchone()[0] != value:
                raise ValueError(f"Run identity changed for {key}; keep a separate mining database")
    return db


@torch.inference_mode()
def search_batch(batch, task, seed, grammar, config, initial, library_ids, generator, selector):
    start = perf_counter()
    seed_all(seed)
    evaluator = SelectionEvaluator(grammar, load_selection_task(task, config, with_feedback=True), config)
    pool, _, report = build_candidate_pool(generator, evaluator, StartBank(initial), config, random.Random(seed),
                                            1.0, task, ATTEMPTS, f"mine_{batch}", None)
    observation = evaluator.observation(pool.candidates, config["upper"]["max_members"])
    _, selected, score, _ = select_members(selector, observation, evaluator, pool.candidates,
                                           deterministic=True, contribution_ids=())
    prediction = prediction_for(evaluator, pool.candidates, selected, "feedback")
    rank_ic = prediction_rank_ic(prediction, evaluator.panels["feedback"].target) if selected else 0.0
    selected_ids = {pool.candidates[i].tree.id for i in selected}
    discoveries, observations = [], []
    for candidate in pool.discoveries:
        tree = candidate.tree
        if tree.id in library_ids:
            continue
        chosen = tree.id in selected_ids
        outcome = evaluator.directed_metrics(tree, "feedback", candidate.direction) if chosen else None
        discoveries.append((tree.id, tree.text(), json.dumps(tree.to_dict()), batch))
        observations.append((batch, tree.id, candidate.direction, candidate.signal_hash,
                             json.dumps(clean(candidate.search_metrics), allow_nan=False), int(chosen),
                             json.dumps(clean(outcome), allow_nan=False) if chosen else None))
    counts = (batch, task["pool"], task["name"], seed, report["attempts"], len(discoveries),
              report["duplicate_count"], len(selected), perf_counter() - start, score["utility"],
              score["ic"], rank_ic, datetime.now().astimezone().isoformat())
    return counts, discoveries, observations


def mine(arm, maximum):
    keep_computer_awake()
    directory = MINING / arm
    with run_lock(directory):
        def status(phase, **kwargs):
            save_json(directory / "status.json", {"arm": arm, "pid": os.getpid(), "phase": phase,
                "updated": datetime.now().astimezone().isoformat(), **kwargs})

        weights, model = model_weights(arm, directory, status)
        config, protocol = mining_protocol()
        if (model["grammar"] != config["grammar"] or any(
                config[key] != value for key, value in model["training_settings"].items())):
            raise ValueError("Checkpoint architecture differs from the paired mining protocol")
        save_json(directory / "protocol.json", protocol)
        torch.set_num_threads(config["torch_threads"])
        grammar = Grammar(**config["grammar"])
        library = Path(config["initial_library"])
        initial = [grammar.validate(Node.from_dict(json.loads(line)["ast"])) for line in library.read_bytes().splitlines() if line]
        library_ids = {tree.id for tree in initial}
        if len(library_ids) != len(initial) or len(library_ids) != 3000:
            raise ValueError("Mining requires 3000 validated canonical initial formulas")
        generator = create_generator("diffusion_ppo", grammar, config)
        selector = create_selector("upper_ppo", grammar, config)
        generator.policy.load_state_dict(weights["generator"])
        selector.policy.load_state_dict(weights["selector"])
        generator.policy.eval()
        selector.policy.eval()
        db = open_store(directory / "factors.sqlite3", protocol, model, arm)
        with db:
            batch = db.execute("SELECT COALESCE(MAX(batch) + 1,0) FROM batches").fetchone()[0]
        tasks = protocol["tasks"]
        status("mining", completed_batches=batch)
        event("mining_started", arm=arm, model=model["identity"], resumed_batch=batch, tasks=len(tasks))
        failures = 0
        while maximum is None or batch < maximum:
            cycle, index = divmod(batch, len(tasks))
            task = tasks[index]
            seed = seed_number("paired_mining_v1", cycle, task["name"])
            try:
                row, factors, observations = search_batch(batch, task, seed, grammar, config, initial, library_ids,
                                                          generator, selector)
                with db:
                    db.execute("INSERT INTO batches VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", row)
                    db.executemany("INSERT OR IGNORE INTO factors VALUES (?,?,?,?)", factors)
                    db.executemany("INSERT INTO observations VALUES (?,?,?,?,?,?,?)", observations)
                unique = db.execute("SELECT COUNT(*) FROM factors").fetchone()[0]
                status("mining", completed_batches=batch + 1, unique_formulas=unique, latest_task=task["name"])
                event("mining_batch", arm=arm, batch=batch, window=task["name"], attempts=row[4],
                      qualified=row[5], unique=unique, selected=row[7], ic=row[10], rank_ic=row[11])
                batch += 1
                failures = 0
                if arm == "history" and (batch == 1 or batch % len(tasks) == 0):
                    save_json(MINING / "paired_comparison.json", compare())
                if maximum is None:
                    sleep(1)
            except Exception as error:
                failures += 1
                # If the database commit won a race with progress publication,
                # continue with the first uncommitted task.
                batch = db.execute("SELECT COALESCE(MAX(batch) + 1,0) FROM batches").fetchone()[0]
                status("retrying", completed_batches=batch, error=str(error), consecutive_failures=failures)
                traceback.print_exc()
                if maximum is not None:
                    raise
                sleep(min(60, 5 * failures))
        db.close()
        status("complete", completed_batches=batch)


def compare():
    """Use only the common paired prefix so one worker can run ahead."""
    databases = {arm: MINING / arm / "factors.sqlite3" for arm in ("recent", "history")}
    if not all(path.is_file() for path in databases.values()):
        return {"phase": "waiting_for_both_models",
                "workers": {arm: read_json(path.parent / "status.json") for arm, path in databases.items()}}
    connections = {arm: sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) for arm, path in databases.items()}
    try:
        for db in connections.values():
            db.row_factory = sqlite3.Row
            db.execute("BEGIN")
        signatures = [db.execute("SELECT value FROM metadata WHERE key='protocol'").fetchone()
                      for db in connections.values()]
        if any(row is None for row in signatures):
            return {"phase": "waiting_for_mining_catalogs"}
        signatures = [row[0] for row in signatures]
        if len(set(signatures)) != 1:
            raise ValueError("Mining protocol differs between arms")
        common = min(db.execute("SELECT COUNT(*) FROM batches").fetchone()[0] for db in connections.values())
        keys = [[tuple(row) for row in db.execute(
            "SELECT batch, task, seed, attempts FROM batches WHERE batch < ? ORDER BY batch", (common,))]
                for db in connections.values()]
        if keys[0] != keys[1]:
            raise ValueError("Shared mining batches have inconsistent pairing")
        summaries = {}
        for arm, db in connections.items():
            rows = db.execute("""
                SELECT b.pool, COUNT(*) AS batches, SUM(b.attempts) AS attempts,
                       SUM(b.qualified) AS qualifying_observations, SUM(b.members) AS selected_members,
                       AVG(b.ic) AS mean_ic, AVG(b.rank_ic) AS mean_rank_ic, AVG(b.utility) AS mean_utility,
                       SUM(b.seconds) AS elapsed_seconds,
                       (SELECT COUNT(DISTINCT o.factor_id) FROM observations o JOIN batches x USING(batch)
                        WHERE x.pool=b.pool AND o.batch < ?) AS unique_formulas
                FROM batches b WHERE b.batch < ? GROUP BY b.pool
            """, (common, common)).fetchall()
            summaries[arm] = [dict(row) for row in rows]
        return {"phase": "paired", "shared_batches_per_model": common, "independent_test": False,
                "updated": datetime.now().astimezone().isoformat(), "models": summaries}
    finally:
        for db in connections.values():
            db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--batches", type=int)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.compare:
        print(json.dumps(compare(), ensure_ascii=False, indent=2))
    elif args.arm:
        mine(args.arm, args.batches)
    else:
        parser.error("Require --arm or --compare")
