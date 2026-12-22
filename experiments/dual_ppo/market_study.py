"""Prepare the two point-in-time CSI panels and a market-conditioned PPO protocol."""
from __future__ import annotations

# Allow direct script execution from any working directory by adding the repo root.
if __package__ in (None, ""):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiments.dual_ppo.paths import ROOT

from single_factor.hierarchical.comparison.data import design_tasks
from single_factor.hierarchical.runtime.io import digest, save_json
from single_factor.hierarchical.selection.config import file_hash, load_selection_config
from single_factor.hierarchical.selection.evaluation import load_selection_task

POOLS = ("csi300", "csi500")
LIBRARY = ROOT / "var/experiments/csi_seed_library_2025_2026/expanded"
NODE = "market_dual_ppo"
START = "2025-01-02"
HORIZON = 20
MARKET_NAMES = (
    *(f"{pool}_{feature}" for pool in POOLS for feature in ("trend20", "volatility20", "drawdown60")),
    "csi300_minus_csi500_trend20", "pool_is_csi300", "pool_is_csi500",
)


def market_features(closes):
    """Close-only trailing transforms with fixed scales and no fitted future statistics."""
    columns = {}
    trends = {}
    for pool in POOLS:
        price = closes[pool]
        log_price = np.log(price)
        trends[pool] = log_price.diff(20)
        annual_vol = log_price.diff().rolling(20).std(ddof=0) * np.sqrt(252)
        columns[f"{pool}_trend20"] = trends[pool] / 0.10
        columns[f"{pool}_volatility20"] = np.log1p(annual_vol / 0.20)
        columns[f"{pool}_drawdown60"] = (price / price.rolling(60).max() - 1) / 0.20
    columns["csi300_minus_csi500_trend20"] = (trends["csi300"] - trends["csi500"]) / 0.10
    return pd.DataFrame(columns).clip(-4, 4)


def prepare_panels(root, grammar):
    data_path = LIBRARY / "panel.npz"
    source = json.loads((LIBRARY / "panel_manifest.json").read_bytes())
    panel = dict(np.load(data_path))
    dates = panel["dates"].astype("datetime64[D]")
    benchmark = {}
    for pool in POOLS:
        path = ROOT / "var" / pool / "benchmark/price_official.parquet"
        p = pd.read_parquet(path, columns=["trade_date", "close"])
        index = pd.DatetimeIndex(pd.to_datetime(p.trade_date))
        if not index.is_unique or not index.is_monotonic_increasing or (p.close <= 0).any():
            raise ValueError(f"{pool} has invalid market closes")
        benchmark[pool] = (pd.Series(p.close.to_numpy(dtype=float), index=index), path)
    closes = pd.concat({pool: x[0] for pool, x in benchmark.items()}, axis=1)
    if closes.isna().any().any():
        raise ValueError("official benchmarks disagree on exchange sessions")
    if not np.array_equal(closes.loc[str(dates[0]):str(dates[-1])].index.values.astype("datetime64[D]"), dates):
        raise ValueError("market and security panels disagree on exchange sessions")
    context = market_features(closes).loc[pd.to_datetime(dates)].to_numpy()
    if not np.isfinite(context).all():
        raise ValueError("market history is insufficient for the predictors")

    hashes = {str(path.relative_to(ROOT)): file_hash(path) for _, path in benchmark.values()}
    hashes[str(data_path.relative_to(ROOT))] = file_hash(data_path)
    identities = [str(x) for x in panel["identities"]]
    manifest = {"date_start": str(dates[0]), "date_end": str(dates[-1]), "fields": grammar["fields"],
                "label_file": "label_h20.npy", "label_horizon": HORIZON, "membership_file": "membership.npy",
                "market_file": "market_state.npy", "market_width": len(MARKET_NAMES), "market_features": MARKET_NAMES,
                "source_sha256": hashes, "stock_id_kind": "persistent_security_id",
                "field_coverage": source["feature_coverage"], "data_conventions_verified": True,
                "experiment_training_start": START,
                "label": "close / preceding close reference, compounded over the next 20 sessions"}
    caches = {}
    shape = (len(dates), len(identities))
    assert len(identities) == len(set(identities)) and panel["target"].shape == shape
    for pool in POOLS:
        cache = root / pool
        caches[pool] = cache
        membership = panel[pool]
        actual = membership[dates >= np.datetime64(START)]
        if membership.dtype != bool or membership.shape != shape or not (actual.sum(1) == int(pool[-3:])).all():
            raise ValueError(f"{pool} membership count or shape is invalid")
        other = POOLS[1 - POOLS.index(pool)]
        if (membership & panel[other]).any():
            raise ValueError("the two point-in-time panels overlap")
        meta = dict(manifest, pool=pool)
        if (cache / "manifest.json").exists():
            expected = digest(meta)
            if digest(json.loads((cache / "manifest.json").read_bytes())) != expected:
                raise ValueError(f"{cache} is frozen with different source data")
            continue
        cache.mkdir(parents=True, exist_ok=True)
        for field in grammar["fields"]:
            if panel[field].shape != shape or np.isinf(panel[field]).any():
                raise ValueError(f"invalid input field {field}")
            np.save(cache / f"{field}.npy", panel[field], allow_pickle=False)
        np.save(cache / "dates.npy", dates, allow_pickle=False)
        np.save(cache / "membership.npy", membership, allow_pickle=False)
        np.save(cache / "label_h20.npy", np.where(membership, panel["target"], np.nan), allow_pickle=False)
        flags = np.tile([float(pool == p) for p in POOLS], (len(dates), 1))
        np.save(cache / "market_state.npy", np.column_stack((context, flags)).astype(np.float32), allow_pickle=False)
        save_json(cache / "codes.json", identities)
        save_json(cache / "manifest.json", meta)
    return dates, caches


def prepare(output, mode, width):
    library = json.loads((LIBRARY / "library_manifest.json").read_bytes())
    if library["library_size"] != 3000 or not library["complete"]:
        raise ValueError("the complete 3,000-factor library is required")
    grammar = library["grammar"]
    dates, caches = prepare_panels(output / "panels", grammar)
    tasks = []
    for pool, cache in caches.items():
        rows, summary = design_tasks(cache, start=START, horizon=HORIZON, sessions=dates)
        if mode == "smoke":
            rows = [rows[0], rows[-1]]
        tasks.extend(dict(task, name=f"{pool}_{task['name']}", pool=pool) for task in rows)

    config = json.loads((ROOT / "experiments/dual_ppo/base.json").read_bytes())
    config.update(tasks=tasks, grammar=grammar, target_horizon=HORIZON, lookback=100, future_days=HORIZON,
                  initial_library=str(LIBRARY / "library.jsonl"), data_mode="exploratory",
                  library_screening_mode="overlapping_development", market_width=len(MARKET_NAMES),
                  torch_threads=4, device="cuda", width=width, rollout_workers=1,
                  signal_cache_size=28, record_rollouts=False)
    smoke = mode == "smoke"
    profiles = json.loads((ROOT / "experiments/dual_ppo/profiles.json").read_bytes())
    settings = profiles["smoke" if smoke else "long"]
    settings.update(pretrain_epochs=0 if smoke else 1, lower_seconds=300 if smoke else 12 * 3600,
                    upper_seconds=300 if smoke else 12 * 3600, continuation_seconds=300 if smoke else 24 * 3600,
                    lower_iterations=2 if smoke else 1_000_000, upper_iterations=2 if smoke else 1_000_000,
                    continuation_iterations=1 if smoke else 1_000_000, width=width)
    config["lower"].update(full_bank_size=3000, shortlist_size=None, start_exploration=0.10,
                           learned_stop=True, quality_delta_reward=True, continuation_samples=2 if smoke else 4,
                           batch_formulas=4 if smoke else 12, diffusion_steps=3, perturbation_steps=3)
    config["upper"].update(pool_attempts=8 if smoke else 48, seed_screen_limit=96,
                           seed_target=10, episodes_per_batch=5 if smoke else 8)
    config["search"]["candidate_capacity"] = 24 if smoke else 64
    config["reward"].update(kappa=0.05, eta=1.0, member_segment="feedback", calibration_samples=6)
    config["corpus"].update(count=72, noise_steps=4, seed=0)
    for layer in ("lower", "upper"):
        config[layer]["ppo"]["epochs"] = 1 if smoke else 4
    if not smoke:
        config["lower"]["ppo"]["batch_size"] = 8
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "config.json", config)
    resolved = load_selection_config(output / "config.json")
    boundaries = []
    for t in resolved["tasks"]:
        panels = load_selection_task(t, resolved, with_feedback=True)
        for section, p in panels.items():
            expected = int(t["pool"][-3:])
            assert (p.membership.sum(1) == expected).all() and not p.mask[~p.membership].any()
            assert np.isfinite(p.market_before).all() and np.isfinite(p.market_end).all()
            assert p.active.all(), (t["name"], section)
        lower_day = dates[np.searchsorted(dates, panels["search"].dates[0]) - 1]
        a = panels["validation"]
        boundaries.append({"task": t["name"], "pool": t["pool"], "market_lower_as_of": str(lower_day),
                           "market_upper_as_of": str(a.dates[-1]), "feedback_label_end": str(panels["feedback"].ends[-1]),
                           "lower_market": panels["search"].market_before, "upper_market": a.market_end})
    save_json(output / "market_boundaries.json", boundaries)
    summary.update(training_tasks=len(tasks), comparison_tasks=len(tasks),
                   screening_labels_overlap=True, library_cutoff=library["latest_screening_label"])
    protocol = {"schema_version": 1, "profile": mode, "settings": settings, "dates": summary,
                "coverage": {"panels": {k: str(v) for k, v in caches.items()}, "market": MARKET_NAMES},
                "config": resolved, "nodes": {NODE: {"group": "market", "generator": "diffusion_ppo",
                    "selector": "upper_ppo", "syntax": not smoke, "lower": True, "upper": True,
                    "continuation": "alternating", "lazy_pool": True}},
                "training_seeds": [0], "quantity_penalty": False}
    protocol["fingerprint"] = digest(protocol)
    save_json(output / "protocol.json", protocol)
    print(json.dumps({"mode": mode, "tasks": len(tasks), "fields": len(grammar["fields"]),
                      "market_inputs": len(MARKET_NAMES), "library": 3000, "protocol": str(output / "protocol.json")}),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=("smoke", "long"), required=True)
    parser.add_argument("--width", type=int, default=128)
    args = parser.parse_args()
    prepare(args.output.resolve(), args.mode, args.width)
