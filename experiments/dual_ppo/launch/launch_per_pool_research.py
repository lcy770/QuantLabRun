"""Start separate CPU checkpoints and hand each pool to CUDA when the current study releases it."""
from experiments.dual_ppo.paths import experiment_source
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime
from time import sleep

from experiments.dual_ppo.history_run import CHECKPOINT, free_gpu_mib, keep_computer_awake
from experiments.dual_ppo.joint.per_pool_research_study import OUTPUT
from experiments.dual_ppo.coverage_studies.strict_coverage_study import DEFAULT as LEGACY, POOLS, ROOT, read_json
from single_factor.hierarchical.runtime.io import run_lock, save_json


def gpu_available():
    try:
        with run_lock(LEGACY / "train_trade_results"):
            return free_gpu_mib() >= 5800
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError):
        return False


def launch(pool, release=None, *, cuda_memory_fraction=None):
    root = OUTPUT / pool
    command = [sys.executable, "-u", "-m", "experiments.dual_ppo.joint.per_pool_research_study",
               "--pool", pool, "--mode", "train", "--device", "cuda"]
    label = "train_cuda"
    if release:
        label = "train_cpu"
        command.extend(["--cpu-until", str(release)])
    if cuda_memory_fraction is not None:
        command.extend(["--cuda-memory-fraction", str(cuda_memory_fraction)])
    with (root / f"{label}.out.log").open("ab") as stdout, (root / f"{label}.err.log").open("ab") as stderr:
        return subprocess.Popen(command, cwd=ROOT, stdout=stdout, stderr=stderr,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def archive_uncommitted_attempts(checkpoint, progress):
    """Keep the attempts from an interrupted batch separate from its replay on CUDA."""
    if progress.get("phase") != "continuation":
        return 0
    attempts = checkpoint.with_name("generation_attempts.jsonl")
    if not attempts.is_file():
        return 0
    pattern = re.compile(r"^(?:frozen_)?continuation_(?:lower|upper|fresh)_(\d+)(?:_|$)")
    committed = progress["continuation_iteration"]
    payload = attempts.read_bytes()
    retained = []
    archived = 0
    for line in payload.splitlines(keepends=True):
        try:
            match = pattern.match(json.loads(line).get("tag", ""))
        except json.JSONDecodeError:
            archived += 1
            continue
        if match and int(match[1]) >= committed:
            archived += 1
        else:
            retained.append(line)
    if archived:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        attempts.with_name(f"generation_attempts.pre_cuda_{stamp}.jsonl").write_bytes(payload)
        temporary = attempts.with_suffix(".cuda.tmp")
        temporary.write_bytes(b"".join(retained))
        temporary.replace(attempts)
    return archived


def resume_on_gpu(cuda_memory_fraction):
    """Adopt durable pool checkpoints after the previous trainer releases each run lock."""
    keep_computer_awake()
    with run_lock(OUTPUT / "launcher_lock"):
        status = {pool: {"phase": "waiting_for_cpu_checkpoint", "next_device": "cuda"} for pool in POOLS}
        children = {}

        def publish():
            save_json(OUTPUT / "trainer_status.json", dict(pid=os.getpid(), pools=status,
                      updated=datetime.now().astimezone().isoformat()))

        publish()
        while True:
            for pool in POOLS:
                results = OUTPUT / pool / "train_trade_results"
                phase = status[pool]["phase"]
                if phase == "cuda_training":
                    child = children[pool]
                    code = child.poll()
                    if code is None:
                        continue
                    complete = code == 0 and read_json(results / "progress.json").get("phase") == "complete"
                    status[pool] = dict(phase="complete" if complete else "failed", device="cuda", exit_code=code)
                    publish()
                if phase != "waiting_for_cpu_checkpoint":
                    continue
                try:
                    with run_lock(results):
                        checkpoint = results / CHECKPOINT
                        if not checkpoint.is_file():
                            raise FileNotFoundError(checkpoint)
                        progress = read_json(checkpoint.with_name("progress.json"))
                        archived = archive_uncommitted_attempts(checkpoint, progress)
                except RuntimeError:
                    continue
                child = launch(pool, cuda_memory_fraction=cuda_memory_fraction)
                children[pool] = child
                status[pool] = dict(phase="cuda_training", device="cuda", pid=child.pid,
                                    resumed_joint_batches=progress.get("continuation_iteration"),
                                    archived_uncommitted_attempts=archived)
                publish()
            if all(item["phase"] in {"complete", "failed"} for item in status.values()):
                return int(any(item["phase"] == "failed" for item in status.values()))
            sleep(5)


def main():
    keep_computer_awake()
    for pool in POOLS:
        smoke = OUTPUT / pool / "smoke_trade_results" / "progress.json"
        if read_json(smoke).get("phase") != "complete":
            raise RuntimeError(f"{pool} smoke training has not completed")
    with run_lock(OUTPUT / "launcher_lock"):
        children, status, flags = {}, {}, {}
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

        def update(pool, phase, **details):
            status[pool] = dict(phase=phase, **details)
            save_json(OUTPUT / "trainer_status.json", dict(pid=os.getpid(), pools=status,
                      updated=datetime.now().astimezone().isoformat()))

        def result_status(pool):
            return read_json(OUTPUT / pool / "train_trade_results" / "progress.json")

        for pool in POOLS:
            if result_status(pool).get("phase") == "complete":
                update(pool, "complete")
                continue
            flags[pool] = OUTPUT / pool / f"release_cpu_{stamp}.flag"
            children[pool] = launch(pool, flags[pool])
            update(pool, "cpu_training", pid=children[pool].pid, next_device="cuda")

        for pool, child in children.items():
            while child.poll() is None and not gpu_available():
                sleep(15)
            if child.poll() is None:
                flags[pool].touch()
                update(pool, "committing_cpu_checkpoint", pid=child.pid)
            code = child.wait()
            if code != 0:
                update(pool, "failed", exit_code=code, stage="cpu_training")
                continue
            checkpoint = OUTPUT / pool / "train_trade_results" / CHECKPOINT
            if not checkpoint.is_file():
                update(pool, "failed", stage="checkpoint_missing")
                continue
            while not gpu_available():
                sleep(15)
            child = launch(pool)
            update(pool, "cuda_training", pid=child.pid)
            code = child.wait()
            complete = code == 0 and result_status(pool).get("phase") == "complete"
            update(pool, "complete" if complete else "failed", exit_code=code, stage="cuda_training")

        if any(item["phase"] == "failed" for item in status.values()):
            sys.exit(1)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--resume-on-gpu", action="store_true")
    parser.add_argument("--cuda-memory-fraction", type=float, default=.15)
    args = parser.parse_args()
    if not 0 < args.cuda_memory_fraction <= 1:
        parser.error("--cuda-memory-fraction must be in (0, 1]")
    if args.resume_on_gpu:
        sys.exit(resume_on_gpu(args.cuda_memory_fraction))
    main()
