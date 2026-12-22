"""Smoke-test the historical caches and hand the GPU to a deadline-aware dual PPO run."""
from __future__ import annotations

# Allow direct script execution from any working directory by adding the repo root.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
from datetime import datetime
import json
from experiments.dual_ppo.common import read_json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep, time

import numpy as np

from experiments.dual_ppo.market_study import HORIZON, NODE, POOLS, ROOT
from single_factor import data
from single_factor.hierarchical.comparison import training as comparison_training
from single_factor.hierarchical.selection import config as selection_config
from single_factor.hierarchical.comparison_cli import run_study
from single_factor.hierarchical.comparison.data import design_tasks
from single_factor.hierarchical.runtime.io import digest, event, run_lock, save_json
from single_factor.hierarchical.selection.config import file_hash, load_selection_config
from single_factor.hierarchical.generation.evaluation import Slice
from single_factor.hierarchical.selection.evaluation import load_selection_task


PRIOR = ROOT / "var/experiments/market_dual_csi_20261128"
CHECKPOINT = Path("seed_0/nodes") / NODE / "checkpoint.pt"
WORKSPACE = ROOT / "var/experiments/market_dual_csi_history_20261130"
PHASES = (("lower", "generator_training", 0.34), ("upper", "selector_training", 0.20),
          ("continuation", "continuation", 0.46))
TEMPORAL_OPERATORS = {"abs", "sign", "reverse", "log", "add", "sub", "mul", "div", "max", "min",
                      "ts_mean", "ts_std", "ts_var", "delay", "delta", "ts_corr", "ts_covariance", "ts_rank"}



def keep_computer_awake():
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def prepare(workspace, output, *, smoke, stage_budgets=None, wall_end=None):
    path = output / "protocol.json"
    if path.is_file():
        protocol = read_json(path)
        if protocol["profile"] != ("history_smoke" if smoke else "history_deadline"):
            raise ValueError(f"Unexpected existing protocol in {output}")
        return path
    old = read_json(PRIOR / "long_protocol/protocol.json")
    config = read_json(PRIOR / "long_protocol/config.json")
    if set(config["grammar"]["operators"]) - TEMPORAL_OPERATORS:
        raise ValueError("Task-level compaction requires temporally separable expressions")
    tasks = []
    stats = {}
    for pool in POOLS:
        cache = workspace / "panels" / pool
        dates = np.load(cache / "dates.npy", allow_pickle=False)
        rows, stats[pool] = design_tasks(cache, test_cutoff="2025-12-31", stride=40,
                                         horizon=HORIZON, sessions=dates)
        # Use the earliest row of each pool to exercise thin early data in the smoke run.
        tasks.extend(dict(row, name=f"{pool}_{row['name']}", pool=pool) for row in (rows[:1] if smoke else rows))
    config.update(tasks=tasks, device="cpu" if smoke else "cuda",
                  torch_threads=2 if smoke else 6, signal_cache_size=20, rollout_workers=1)
    config["lower"].update(batch_formulas=4 if smoke else 6, diffusion_steps=2, perturbation_steps=2,
                           continuation_samples=2, shortlist_size=None)
    config["upper"].update(pool_attempts=8 if smoke else 16, episodes_per_batch=2 if smoke else 4,
                           seed_screen_limit=24 if smoke else 40, seed_target=4 if smoke else 8)
    config["lower"]["ppo"]["epochs"] = config["upper"]["ppo"]["epochs"] = 1 if smoke else 2
    config["search"]["candidate_capacity"] = 16 if smoke else 32
    settings = dict(old["settings"], pretrain_epochs=0 if smoke else 1,
                    batch_formulas=config["lower"]["batch_formulas"], pool_attempts=config["upper"]["pool_attempts"],
                    episodes_per_batch=config["upper"]["episodes_per_batch"],
                    candidate_capacity=config["search"]["candidate_capacity"],
                    ppo_epochs=config["lower"]["ppo"]["epochs"])
    for phase, _, _ in PHASES:
        settings[f"{phase}_iterations"] = 1 if smoke else 1_000_000
        settings[f"{phase}_seconds"] = 600 if smoke else stage_budgets[phase]
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "config.json", config)
    resolved = load_selection_config(output / "config.json")
    # Validate every task once, including four isolated score intervals and all
    # known label maturity dates before the experiment can start.
    boundary = []
    for task in resolved["tasks"]:
        panes = load_selection_task(task, resolved, with_feedback=True)
        for name, panel in panes.items():
            if (not (panel.membership.sum(1) == int(task["pool"][-3:])).all()
                    or panel.mask[~panel.membership].any()
                    or not (np.isfinite(panel.market_before).all() and np.isfinite(panel.market_end).all())):
                raise ValueError(f"Invalid score/membership alignment in {task['name']}/{name}")
        boundary.append({"task": task["name"], "pool": task["pool"],
                         "first_scoring_date": str(panes["fit"].dates[0]),
                         "latest_label_date": str(panes["feedback"].ends[-1]),
                         "active_days": {key: int(panel.active.sum()) for key, panel in panes.items()}})
    save_json(output / "market_boundaries.json", boundary)
    summary = dict(stats[POOLS[0]], training_tasks=len(tasks), comparison_tasks=len(tasks),
                   screening_labels_overlap=True, library_cutoff=old["dates"]["library_cutoff"],
                   pool_windows={p: sum(t["pool"] == p for t in tasks) for p in POOLS})
    protocol = {"schema_version": 1, "profile": "history_smoke" if smoke else "history_deadline",
                "settings": settings, "dates": summary, "config": resolved,
                "nodes": {NODE: dict(old["nodes"][NODE], syntax=not smoke)},
                "training_seeds": [0], "quantity_penalty": False, "coverage": {
                    "implementation": file_hash(Path(__file__)),
                    "phase_wall_end_epoch": wall_end or {},
                    "panels": {p: str(workspace / "panels" / p) for p in POOLS},
                }}
    protocol["fingerprint"] = digest(protocol)
    save_json(path, protocol)
    event("historical_protocol_ready", smoke=smoke, settings=settings, dates=summary, path=path)
    return path


def compact_task(task, config, with_feedback=False, with_future=False):
    """Drop securities outside the union of this task's scoring memberships."""
    panels = load_selection_task(task, config, with_feedback=with_feedback, with_future=with_future)
    eligible = np.logical_or.reduce([panel.membership.any(axis=0) for panel in panels.values()])
    columns = np.flatnonzero(eligible)
    compact = {}
    for name, previous in panels.items():
        source = previous.panel
        stock_ids = [source.stock_ids[i] for i in columns]
        features = {name: np.ascontiguousarray(values[:, columns]) for name, values in source._arrays.items()}
        panel = data.PanelData(features, source.dates, stock_ids, source.max_backtrack_days, source.max_future_days)
        compact[name] = Slice(panel, previous.horizon, previous.target[:, columns], previous.membership[:, columns],
                              previous.market_before, previous.market_end, previous.benchmark_values)
    return compact


class DeadlineRunner(comparison_training.NodeRunner):
    def __init__(self, study, name, seed):
        super().__init__(study, name, seed)
        self.study.profile = self.study.profile.copy()
        self._respect_wall_budget()

    def _respect_wall_budget(self):
        ends = self.study.protocol["coverage"]["phase_wall_end_epoch"]
        phase = self.state["phase"]
        # Always allow the first complete update in a phase. Advance at a
        # consistent checkpoint if an update has crossed its wall deadline.
        for key, clock, _ in PHASES:
            if key == phase and key in ends and time() >= ends[key] and self.state[f"{key}_iteration"]:
                self.study.profile[f"{key}_seconds"] = self.state["costs"][clock]

    def commit(self):
        # Keep progress readers from causing a one-off Windows sharing error.
        for retry in range(4):
            try:
                super().commit()
                break
            except PermissionError:
                if retry == 3:
                    raise
                sleep(0.25 * (retry + 1))
        self._respect_wall_budget()


def train(protocol, output):
    comparison_training.NodeRunner = DeadlineRunner
    comparison_training.load_selection_task = compact_task
    run_study(protocol, output, [0], [NODE], train_only=True)


class HandoffRequested(Exception):
    pass


def cpu_headstart(protocol, output, release, *, threads=4):
    """Use the idle CPU until the available CUDA device can take the next batch."""
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    original_config_loader = selection_config.load_selection_config

    def cpu_config(path):
        # Preserve the experiment fingerprint and change the local execution
        # device only. The serialized optimizer state is mapped on resumption.
        config = original_config_loader(path)
        return dict(config, device="cpu", torch_threads=threads)

    class HeadstartRunner(DeadlineRunner):
        def commit(self):
            super().commit()
            if self.state["phase"] != "complete" and release.is_file():
                raise HandoffRequested()

    comparison_training.load_selection_task = compact_task
    with run_lock(output):
        selection_config.load_selection_config = cpu_config
        try:
            study = comparison_training.Study(protocol, output)
        finally:
            selection_config.load_selection_config = original_config_loader
        progress = output / "progress.json"
        save_json(progress, {"phase": "running", "node": NODE, "runtime_device": "cpu",
                             "evaluation_deferred": True})
        with run_lock(study.node_path(NODE, 0)):
            try:
                HeadstartRunner(study, NODE, 0).run()
            except HandoffRequested:
                event("historical_cpu_checkpoint_released", checkpoint=output / CHECKPOINT)
                return
        # In a long wait the CPU can finish every phase. The standard runner
        # will publish the final execution and completion with the same state.
        save_json(progress, {"phase": "running", "node": NODE, "runtime_device": "cpu",
                             "final_model_written": True, "evaluation_deferred": True})


def free_gpu_mib():
    result = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True, timeout=12, check=True)
    return int(result.stdout.splitlines()[0].strip())


def coordinate(workspace, due):
    keep_computer_awake()
    status = workspace / "orchestration.json"

    def write(phase, **values):
        existing = read_json(status)
        payload = {"pid": os.getpid(), "phase": phase, "deadline": due.isoformat(), **values}
        if any(existing.get(key) != value for key, value in payload.items()):
            event("historical_pipeline", **payload)
        save_json(status, {**payload, "updated": datetime.now().astimezone().isoformat()})

    def launch(protocol, output, *, release=None):
        command = [sys.executable, "-u", __file__, "--train", str(protocol), "--output", str(output)]
        log_name = "cpu_headstart" if release else output.name
        if release:
            command.extend(["--cpu-until", str(release)])
        with (output.parent / f"{log_name}.out.log").open("ab") as stdout, (
                output.parent / f"{log_name}.err.log").open("ab") as stderr:
            process = subprocess.Popen(command, stdout=stdout, stderr=stderr, cwd=ROOT)
            phase = "cpu_headstart" if release else "smoke_training" if output.name.startswith("smoke") else "cuda_training"
            write(phase,
                  training_pid=process.pid, protocol=str(protocol), results=str(output))
            return process

    def gpu_available():
        prior = read_json(PRIOR / "long_results/progress.json")
        if prior.get("phase") != "complete":
            return False
        try:
            return free_gpu_mib() >= 5800
        except (OSError, ValueError, subprocess.SubprocessError):
            return False

    with run_lock(workspace / "orchestration_lock"):
        try:
            write("waiting_for_historical_panels")
            while not all((workspace / "panels" / p / "manifest.json").is_file() for p in POOLS):
                if time() >= due.timestamp() - 3600:
                    raise TimeoutError("Historical data was not ready before the last hour")
                sleep(15)
            if read_json(workspace / "smoke_results/progress.json").get("phase") != "complete":
                write("validating_historical_panels")
                smoke = prepare(workspace, workspace / "smoke_protocol", smoke=True)
                if launch(smoke, workspace / "smoke_results").wait() != 0:
                    raise RuntimeError("Historical end-to-end smoke run failed; see smoke_results.err.log")
            write("preparing_full_protocol")
            now = time()
            available = min(9.75 * 3600, due.timestamp() - now - 35 * 60)
            if available < 1800:
                raise TimeoutError("Too little time left for a complete three-stage run")
            allocations = {key: int(available * ratio) for key, _, ratio in PHASES}
            stage_end, elapsed = {}, 0
            for key, _, _ in PHASES:
                elapsed += allocations[key]
                stage_end[key] = now + elapsed
            protocol = prepare(workspace, workspace / "long_protocol", smoke=False,
                               stage_budgets=allocations, wall_end=stage_end)
            results = workspace / "long_results"
            release = workspace / "allow_cuda_handoff"
            if read_json(results / "progress.json").get("phase") != "complete" and not gpu_available():
                release.unlink(missing_ok=True)
                child = launch(protocol, results, release=release)
                while child.poll() is None:
                    if gpu_available():
                        release.touch()
                        write("waiting_for_cpu_batch_commit", training_pid=child.pid, results=str(results))
                        break
                    sleep(15)
                if child.wait() != 0:
                    event("historical_cpu_failed", exit_code=child.returncode)
                elif not release.is_file():
                    state = read_json(results / "progress.json")
                    if state.get("final_model_written"):
                        save_json(results / "progress.json", {"phase": "complete", "completed_nodes": [NODE],
                                  "training_seeds": [0], "evaluation_deferred": True, "runtime_device": "cpu"})
            if read_json(results / "progress.json").get("phase") != "complete" and not gpu_available():
                raise RuntimeError("Historical CPU training failed before CUDA was available; see cpu_headstart.err.log")
            if read_json(results / "progress.json").get("phase") != "complete":
                for attempt in range(2):
                    code = launch(protocol, results).wait()
                    if code == 0:
                        break
                    state = read_json(results / "progress.json")
                    if attempt or state.get("error_type") not in {"PermissionError", "OSError", "OutOfMemoryError"}:
                        raise RuntimeError(f"Historical CUDA run failed ({code}): {state.get('error', '')}")
                    sleep(12)
            write("complete", checkpoint=str(results / CHECKPOINT))
        except BaseException as exc:
            write("failed", error=f"{type(exc).__name__}: {exc}")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=WORKSPACE)
    parser.add_argument("--due", type=datetime.fromisoformat)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cpu-until", type=Path)
    args = parser.parse_args()
    if args.train and args.output:
        if args.cpu_until:
            cpu_headstart(args.train, args.output, args.cpu_until)
        else:
            train(args.train, args.output)
    elif args.due and args.due.tzinfo:
        coordinate(args.workspace.resolve(), args.due)
    else:
        parser.error("Require --train and --output or a timezone-aware --due")
