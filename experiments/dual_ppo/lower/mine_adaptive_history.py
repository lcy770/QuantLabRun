"""Use the completed CUDA adaptive checkpoint in the existing historical mining arm."""

import argparse
from datetime import date
import json
from pathlib import Path
from time import sleep

import numpy as np
import torch
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint

from experiments.dual_ppo.lower.adaptive_bank_study import AdaptiveStartBank, expand_generator
from experiments.dual_ppo.history_run import CHECKPOINT, read_json
import experiments.dual_ppo.lower.mine_models as mining
from single_factor.hierarchical.runtime.io import save_json, save_torch
from single_factor.hierarchical.selection.config import file_hash


def publish_mining_json(path, value):
    """Allow a later progress write to catch up to a committed mining batch."""
    try:
        save_json(path, value)
    except OSError as error:
        if Path(path).name != "status.json" or getattr(error, "winerror", None) not in (5, 32, 33):
            raise
        mining.event("mining_status_write_delayed", phase=value.get("phase"),
                     completed_batches=value.get("completed_batches"), winerror=error.winerror)


def configure(source):
    original_factory = mining.create_generator
    original_search = mining.search_batch
    archive = {}
    training_settings = {}

    def weights(arm, directory, status):
        if arm != "history":
            raise ValueError("The adaptive miner is reserved for the historical arm")
        results = source / "results"
        checkpoint = results / CHECKPOINT
        while True:
            current = read_json(results / "progress.json")
            if current.get("phase") == "complete":
                break
            status("waiting_for_completed_training", training_phase=current.get("phase", "pending"),
                   training_error=current.get("error"), source=str(checkpoint))
            sleep(15)
        protocol = json.loads((source / "protocol/protocol.json").read_bytes())
        state = load_checkpoint(checkpoint, map_location="cpu")
        if state["state"]["phase"] != "complete":
            raise ValueError("Adaptive miner requires a completed checkpoint")
        archive.update(state["banks"])
        training_settings.update(protocol["adaptive_bank"])
        policies = {key: state[key]["policy"] for key in ("generator", "selector")}
        frozen = directory / "frozen_policy.pt"
        manifest = directory / "model.json"
        checksum = file_hash(checkpoint)
        if manifest.is_file():
            meta = read_json(manifest)
            if meta["checkpoint_sha256"] != checksum or file_hash(frozen) != meta["frozen_sha256"]:
                raise ValueError("Historical mining output is already bound to a different model")
        else:
            save_torch(frozen, policies)
            config = protocol["config"]
            meta = {"arm": arm, "identity": state["identity"], "checkpoint_path": str(checkpoint),
                    "checkpoint_sha256": checksum, "frozen_sha256": file_hash(frozen),
                    "training_protocol": protocol["fingerprint"], "grammar": config["grammar"],
                    "training_settings": {key: config[key] for key in ("width", "market_width")},
                    "checkpoint_batches": {key: state["state"][key] for key in
                                           ("lower_iteration", "upper_iteration", "continuation_iteration")},
                    "date_cutoff": protocol["dates"]["training_label_cutoff"],
                    "adaptive_bank": training_settings,
                    "mining_implementation": file_hash(Path(__file__))}
            save_json(manifest, meta)
        return policies, meta

    def factory(method, grammar, config):
        backend = original_factory(method, grammar, config)
        return expand_generator(backend, grammar, config, training_settings["active_capacity"])

    def search(batch, task, seed, grammar, config, initial, library_ids, generator, selector):
        spec = task["search"]
        dates = np.load(Path(spec["cache"]) / "dates.npy", allow_pickle=False).astype("datetime64[D]")
        last = int(np.searchsorted(dates, np.datetime64(spec["end"])))
        maturity = date.fromisoformat(str(dates[last + config["target_horizon"]]))
        bank = AdaptiveStartBank(initial, task["pool"], date.fromisoformat(spec["start"]), maturity,
                                 training_settings["max_additions"])
        bank.refresh(archive.values(), training_settings["recent_label_days"], training_settings["minimum_exposures"],
                     training_settings["active_capacity"], training_settings["low_usage_rate"])
        known = set(library_ids) | {record.tree.id for record, _ in bank.active}
        original_bank = mining.StartBank
        mining.StartBank = lambda _: bank
        try:
            return original_search(batch, task, seed, grammar, config, initial, known, generator, selector)
        finally:
            mining.StartBank = original_bank

    mining.model_weights = weights
    mining.create_generator = factory
    mining.search_batch = search
    mining.save_json = publish_mining_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=mining.MINING)
    parser.add_argument("--max-batches", type=int)
    args = parser.parse_args()
    mining.MINING = args.output.resolve()
    configure(args.source.resolve())
    mining.mine("history", args.max_batches)
