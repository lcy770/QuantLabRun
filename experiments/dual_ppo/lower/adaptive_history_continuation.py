"""Continue a historical experiment from its last committed checkpoint."""

import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import shutil

import numpy as np
import torch
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint

from experiments.dual_ppo.lower.adaptive_bank_study import (AdaptiveRunner, AdaptiveStartBank, DEFAULT_CAPACITY, DEFAULT_LOW_USAGE_RATE,
                                 DEFAULT_MINIMUM_EXPOSURES, expand_generator, prepare, train)
from experiments.dual_ppo.history_run import CHECKPOINT, DeadlineRunner, compact_task, keep_computer_awake
from experiments.dual_ppo.market_study import NODE
from single_factor.hierarchical.expressions.ast import Grammar
from single_factor.hierarchical.comparison.generators import create_generator
from single_factor.hierarchical.comparison.training import seed_all, seed_number
from single_factor.hierarchical.runtime.io import digest, run_lock, save_json, save_torch
from single_factor.hierarchical.selection.config import file_hash


@contextmanager
def committed_file(path):
    """Read the committed file on Windows while allowing the writer to replace its path."""
    if os.name != "nt":
        with path.open("rb") as handle:
            yield handle
        return
    import ctypes
    from ctypes import wintypes
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.restype = wintypes.HANDLE
    create.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                       wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = create(str(path.resolve()), 0x80000000, 7, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except OSError:
        kernel.CloseHandle(handle)
        raise
    with os.fdopen(fd, "rb") as file:
        yield file


def restore_generator(config, grammar, original, capacity):
    """Transfer Adam moments by parameter name so new encoder parameters start clean."""
    seed_all(seed_number(0, "adaptive_history_encoder"))
    backend = create_generator("diffusion_ppo", grammar, config)
    backend.restore(original)
    old_names = [name for name, _ in backend.policy.named_parameters()]
    old_optimizer = backend.optimizer.state_dict()
    backend = expand_generator(backend, grammar, config, capacity)
    current = backend.checkpoint()
    new_names = [name for name, _ in backend.policy.named_parameters()]
    groups = old_optimizer["param_groups"]
    if len(groups) != 1 or len(current["optimizer"]["param_groups"]) != 1:
        raise ValueError("Optimizer migration expects a single Adam parameter group")
    old_ids = dict(zip(old_names, groups[0]["params"], strict=True))
    new_ids = dict(zip(new_names, current["optimizer"]["param_groups"][0]["params"], strict=True))
    if not set(old_ids) <= set(new_ids):
        raise ValueError("The adaptive model lost source optimizer parameters")
    current["optimizer"] = {"param_groups": [dict(groups[0], params=list(new_ids.values()))],
                            "state": {new_ids[name]: old_optimizer["state"][old]
                                      for name, old in old_ids.items() if old in old_optimizer["state"]}}
    for name, value in original["policy"].items():
        if not torch.equal(current["policy"][name], value):
            raise ValueError(f"Checkpoint conversion changed weight {name}")
    return current, len(current["optimizer"]["state"])


def migrate_banks(saved, config, max_additions):
    days = {}
    adaptive = {}
    for task in config["tasks"]:
        name = task["name"]
        original = saved["banks"].get(name)
        frozen = saved["pools"].get(name)
        if original is None or frozen is None:
            continue
        spec = task["search"]
        cache = Path(spec["cache"])
        if cache not in days:
            days[cache] = np.load(cache / "dates.npy", allow_pickle=False).astype("datetime64[D]")
        calendar = days[cache]
        end = np.datetime64(spec["end"])
        index = int(np.searchsorted(calendar, end))
        if index + config["target_horizon"] >= len(calendar) or calendar[index] != end:
            raise ValueError(f"Source search segment is missing its mature return for {name}")
        mature = date.fromisoformat(str(calendar[index + config["target_horizon"]]))
        bank = AdaptiveStartBank((row["tree"] for row in original.entries.values()), task["pool"],
                                 date.fromisoformat(spec["start"]), mature, max_additions)
        bank.entries = original.entries
        bank.new = original.new
        bank.drawn = Counter({key: row["attempts"] for key, row in bank.entries.items() if row["attempts"]})
        bank.produced_qualified = {key for key, row in bank.entries.items() if row["qualified"]}
        bank.total_draws = bank.drawn.total() + bank.new["attempts"]
        distinct, signals = {}, set()
        for candidate in sorted(frozen["candidates"], key=lambda item: (-item.quality, item.tree.id)):
            if candidate.tree.id not in bank.entries and candidate.signal_hash not in signals:
                distinct[candidate.tree.id] = candidate
                signals.add(candidate.signal_hash)
        bank.discoveries = tuple(distinct.values())[:max_additions]
        adaptive[name] = bank
    return adaptive


class AdaptiveHistoryRunner(AdaptiveRunner, DeadlineRunner):
    def task_for(self, phase, iteration):
        validation = self.study.protocol["continuation_lineage"].get("validation_task")
        if validation is not None and phase == "continuation":
            return next(task for task in self.study.training_tasks if task["name"] == validation)
        return super().task_for(phase, iteration)


def create_branch(source_protocol, source_results, output, short_test, device):
    source = json.loads(source_protocol.read_bytes())
    origin = source_results / CHECKPOINT
    with committed_file(origin) as handle:
        saved_bytes = handle.read()
        file_time = datetime.fromtimestamp(os.fstat(handle.fileno()).st_mtime).astimezone().isoformat()
    saved = load_checkpoint(io.BytesIO(saved_bytes), map_location="cpu")
    state = saved["state"]
    if saved["identity"] != digest([source["fingerprint"], NODE, 0, {}]) or state["phase"] != "continuation":
        raise ValueError("Expected a committed historical joint-training checkpoint")
    options = dict(max_additions=128, recent_days=180, low_usage_rate=DEFAULT_LOW_USAGE_RATE,
                   minimum_exposures=1 if short_test else DEFAULT_MINIMUM_EXPOSURES,
                   active_capacity=3002 if short_test else DEFAULT_CAPACITY)
    lineage = {"checkpoint": str(origin), "checkpoint_sha256": sha256(saved_bytes).hexdigest(),
               "checkpoint_written": file_time, "parent_joint_batches": state["continuation_iteration"],
               "parent_lower_batches": state["lower_iteration"], "parent_upper_batches": state["upper_iteration"],
               "device": device,
               "migration_source_sha256": file_hash(Path(__file__))}
    if short_test:
        validation_tasks = [task for task in source["config"]["tasks"] if task["pool"] == "csi500"]
        latest = max(validation_tasks, key=lambda task: task["search"]["start"])
        lineage["validation_task"] = latest["name"]
    protocol = prepare(source_protocol, output / "protocol", smoke=False, continuation=lineage, **options)
    resolved = json.loads(protocol.read_bytes())
    config = resolved["config"]
    torch.set_num_threads(config["torch_threads"])
    updated, optimizer_states = restore_generator(dict(config, device="cpu"), Grammar(**config["grammar"]), saved["generator"],
                                                   options["active_capacity"])
    banks = migrate_banks(saved, config, options["max_additions"])
    if short_test:
        test_bank = banks[lineage["validation_task"]]
        test_bank.refresh(banks.values(), options["recent_days"], options["minimum_exposures"],
                          options["active_capacity"], options["low_usage_rate"])
        if len(test_bank.entries) - len(test_bank.retired_ids) + len(test_bank.active) != options["active_capacity"]:
            raise ValueError("Short test needs enough real mature candidates to fill the active bank")
        if not test_bank.last_pruned:
            raise ValueError("Short test must exercise removal after reaching the capacity")
        lineage["short_test_retired"] = list(test_bank.last_pruned)
    results = output / "results"
    calibration = results / "seed_0/calibration.json"
    calibration.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_results / "seed_0/calibration.json", calibration)
    migrated = dict(saved, generator=updated, banks=banks, cuda_rng=saved["cuda_rng"] if device == "cuda" else [],
                    identity=digest([resolved["fingerprint"], NODE, 0, {}]))
    save_torch(results / CHECKPOINT, migrated)
    save_json(output / "migration.json", {
        **lineage, "migrated_adam_states": optimizer_states, "migrated_bank_tasks": len(banks),
        "migrated_discoveries": sum(len(bank.discoveries) for bank in banks.values()), **options,
    })
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_protocol", type=Path)
    parser.add_argument("source_results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--short-test", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.device == "cpu" or args.prepare_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    root = args.output.resolve()
    keep_computer_awake()
    with run_lock(root):
        protocol = root / "protocol/protocol.json"
        results = root / "results"
        if not (results / CHECKPOINT).exists():
            protocol = create_branch(args.source_protocol.resolve(), args.source_results.resolve(), root, args.short_test, args.device)
        else:
            saved = json.loads(protocol.read_bytes())["continuation_lineage"]
            if bool(saved.get("validation_task")) != args.short_test or saved.get("device", "cpu") != args.device:
                raise ValueError("Existing output belongs to a different continuation profile")
        if args.prepare_only:
            print(protocol, flush=True)
            return
        outcome = train(protocol, results, runner=AdaptiveHistoryRunner, task_loader=compact_task)
        if args.short_test:
            spec = json.loads(protocol.read_bytes())["continuation_lineage"]
            progress = json.loads((results / CHECKPOINT.with_name("progress.json")).read_bytes())
            if progress["phase"] != "complete" or progress["continuation_iteration"] != spec["parent_joint_batches"] + 1:
                raise ValueError("Short test did not complete one inherited downstream joint update")
        print(json.dumps(outcome, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
