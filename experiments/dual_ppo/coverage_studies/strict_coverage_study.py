"""Train on predictors available on every applicable CSI constituent day."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiments.dual_ppo.paths import ROOT
from experiments.dual_ppo.history_run import NODE, PRIOR, read_json, train
from experiments.dual_ppo.upper.rolling.upper_monthly_books import RecentHistory
from experiments.dual_ppo.evaluation.walk_forward_selector_trial import History
from single_factor.hierarchical.expressions.ast import Grammar, Node, walk
from single_factor.hierarchical.comparison.data import design_tasks
from single_factor.hierarchical.runtime.io import digest, save_json
from single_factor.hierarchical.selection.config import file_hash, load_selection_config
from single_factor.prepare_budget_study import forward_labels

from experiments.dual_ppo.common import POOLS
START, END = "2015-01-01", "2026-11-25"
LIBRARY = ROOT / "var/experiments/csi_seed_library_2025_2026/expanded/library.jsonl"
DEFAULT = ROOT / "var/experiments/market_dual_csi_complete_fields_20261214"
FLAGS = ("Ifsuspend", "if_up", "if_down")
HORIZON = 20


def source_slices(pool):
    old = History(pool, 100)
    recent = RecentHistory(pool, 100, aligned=True)
    split = recent.dates.searchsorted(np.datetime64("2026-01-01"))
    if len(old.dates) == 0 or str(old.dates[-1]) != "2025-12-31" or str(recent.dates[-1]) != END:
        raise ValueError("Unexpected historical or continuation source boundary")
    return ((old, slice(None)), (recent, slice(split, None)))


def remove_non_applicable(pool, market, subset):
    """Keep membership history intact and exclude confirmed post-merger no-trade records from scoring."""
    dates = market.dates[subset]
    member = np.array(market.member[subset], copy=True)
    active = member.copy()
    absent = member & ~np.isfinite(market.panel._arrays["close"][subset])
    days, securities = np.nonzero(absent)
    exceptions = []
    for i, j in zip(days, securities, strict=True):
        if dates[i] < np.datetime64(START):
            continue
        date, security = str(dates[i]), market.panel.stock_ids[j]
        frame = pd.read_parquet(ROOT / "var" / pool / "daily" / f"{date[:4]}.parquet",
                                columns=["trade_date", "security_id", "code", "quote_status", "quote_status_evidence"],
                                filters=[("trade_date", "==", pd.Timestamp(date).date())])
        matched = frame[frame.security_id.astype(str).eq(security)]
        if len(matched) == 1 and matched.iloc[0].quote_status == "confirmed_delisted_merger":
            active[i, j] = False
            row = matched.iloc[0]
            exceptions.append(dict(pool=pool, date=date, security_id=security, code=row.code,
                                   status=row.quote_status, evidence=row.quote_status_evidence))
    return member, active, exceptions


def audit_fields(pool, pieces, grammar_fields):
    audits, exceptions, masks = {}, [], []
    for market, portion in pieces:
        official, active, excluded = remove_non_applicable(pool, market, portion)
        dates = market.dates[portion]
        eligible = active & (dates >= np.datetime64(START))[:, None]
        rows = {}
        for field in grammar_fields:
            values = market.panel._arrays[field][portion]
            missing = (eligible & ~np.isfinite(values)).sum(1)
            rows[field] = dict(missing=int(missing.sum()), affected_sessions=int(np.count_nonzero(missing)),
                               first_missing=str(dates[np.flatnonzero(missing)[0]]) if missing.any() else None)
        audits[str(dates[-1])] = dict(fields=rows, applicable_rows=int(eligible.sum()))
        exceptions.extend(excluded)
        masks.append((official, active))
    return audits, exceptions, masks


def clean_library(output, grammar_config):
    original = Grammar(**read_json(LIBRARY.with_name("library_manifest.json"))["grammar"])
    grammar = Grammar(**grammar_config)
    allowed = set(grammar.fields)
    kept, removed, ids = [], [], set()
    for line in LIBRARY.read_bytes().splitlines():
        row = json.loads(line)
        tree = original.validate(Node.from_dict(row["ast"]))
        fields = {node.symbol for _, node in walk(tree) if node.symbol in original.fields}
        if tree.id != row["id"] or tree.id in ids:
            raise ValueError("Original factor identity or uniqueness check failed")
        ids.add(tree.id)
        if rejected := fields - allowed:
            removed.append(dict(id=tree.id, formula=row["expression"], removed_fields=sorted(rejected)))
        else:
            grammar.validate(tree)
            kept.append(row)
    if len(ids) != 3000 or not kept:
        raise ValueError("Expected 3,000 original factors and a nonempty filtered bank")
    folder = output / "library"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "library.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in kept:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    parent = read_json(LIBRARY.with_name("library_manifest.json"))
    save_json(folder / "library_manifest.json", dict(grammar=grammar_config, library_size=len(kept), complete=True,
              latest_screening_label=parent["latest_screening_label"], parent_sha256=file_hash(LIBRARY),
              removed_count=len(removed), surviving_families=dict(Counter(item["family"] for item in kept)),
              filter="all AST fields must be approved"))
    save_json(folder / "removed_formulas.json", removed)
    return path, len(kept)


def write_panel(path, pool, parts, masks, fields):
    if (path / "manifest.json").is_file():
        return
    path.mkdir(parents=True, exist_ok=True)
    dates = np.concatenate([market.dates[part] for market, part in parts])
    ids = sorted(set().union(*(market.panel.stock_ids for market, _ in parts)), key=int)
    index = {value: col for col, value in enumerate(ids)}
    shape = len(dates), len(ids)
    spans = []
    start = 0
    for (market, part), (official, active) in zip(parts, masks, strict=True):
        stop = start + len(official)
        cols = [index[key] for key in market.panel.stock_ids]
        spans.append((market, part, slice(start, stop), cols, official, active))
        start = stop
    np.save(path / "dates.npy", dates, allow_pickle=False)
    save_json(path / "codes.json", ids)
    for label, position in (("official_membership", 4), ("membership", 5)):
        output = np.lib.format.open_memmap(path / f"{label}.npy", mode="w+", dtype=bool, shape=shape)
        output[:] = False
        for span in spans:
            output[span[2], span[3]] = span[position]
        del output
    context = np.concatenate([market.market[part] for market, part in parts])
    np.save(path / "market_state.npy", context, allow_pickle=False)
    active = np.load(path / "membership.npy", mmap_mode="r")
    normal_days = dates >= np.datetime64(START)
    for field in fields:
        output = np.lib.format.open_memmap(path / f"{field}.npy", mode="w+", dtype="float32", shape=shape)
        output[:] = np.nan
        for market, part, target, cols, _, _ in spans:
            output[target, cols] = market.panel._arrays[field][part]
        if (active[normal_days] & ~np.isfinite(output[normal_days])).any():
            raise ValueError(f"{pool}/{field} lost coverage during the merge")
        del output
    # Opening availability stays outside the grammar and is used by the trade simulator only.
    flags = {name: np.lib.format.open_memmap(path / f"{name}.npy", mode="w+", dtype=bool, shape=shape)
             for name in FLAGS}
    for matrix in flags.values():
        matrix[:] = True
    for market, _, target, cols, _, _ in spans:
        selected = dates[target]
        for year in range(max(2015, int(str(selected[0])[:4])), int(str(selected[-1])[:4]) + 1):
            first, last = market.bounds(f"{year}-01-01", f"{year}-12-31")
            execution, _ = market.execution(first, last, opening_only=True)
            dest = slice(dates.searchsorted(market.dates[first]), dates.searchsorted(market.dates[last]) + 1)
            for name, matrix in flags.items():
                matrix[dest, cols] = execution.panel._arrays[name]
    for matrix in flags.values():
        matrix.flush()
    for name in FLAGS:
        del flags[name]
    returns = np.load(path / "daily_return.npy", mmap_mode="r")
    target = np.lib.format.open_memmap(path / "label_h20.npy", mode="w+", dtype="float32", shape=shape)
    for first in range(0, len(ids), 64):
        cols = slice(first, first + 64)
        target[:, cols] = np.where(active[:, cols], forward_labels(returns[:, cols], HORIZON), np.nan)
    del target
    raw = pd.read_parquet(ROOT / "var" / pool / "benchmark/total_return_official.parquet", columns=["trade_date", "close"])
    index = raw.set_index(pd.to_datetime(raw.trade_date)).close.astype(float).reindex(pd.to_datetime(dates))
    if index[normal_days].isna().any() or (index[normal_days] <= 0).any():
        raise ValueError("Official total-return series is incomplete on scoring dates")
    np.save(path / "benchmark.npy", index.to_numpy(), allow_pickle=False)
    save_json(path / "manifest.json", dict(pool=pool, date_start=str(dates[0]), date_end=str(dates[-1]),
              fields=[*fields, *FLAGS], predictor_fields=fields, stock_id_kind="persistent_security_id",
              experiment_training_start=START, data_conventions_verified=True, label_file="label_h20.npy",
              label_horizon=HORIZON, membership_file="membership.npy", official_membership_file="official_membership.npy",
              market_width=context.shape[1], market_file="market_state.npy", benchmark_file="benchmark.npy"))
    print(pool, "merged", shape, "training predictors", len(fields), flush=True)


def prepare_data(output):
    protocol = read_json(PRIOR / "long_protocol/protocol.json")
    source_fields = protocol["config"]["grammar"]["fields"]
    snapshots = {pool: source_slices(pool) for pool in POOLS}
    audits = {pool: audit_fields(pool, parts, source_fields) for pool, parts in snapshots.items()}
    kept = [field for field in source_fields if not any(period["fields"][field]["missing"]
            for summary, _, _ in audits.values() for period in summary.values())]
    if not kept or not {"open", "close", "volume", "daily_return"} <= set(kept):
        raise ValueError("No verified model inputs or required trading inputs survived the coverage audit")
    save_json(output / "field_audit.json", dict(start=START, end=END, kept=kept,
              removed=[name for name in source_fields if name not in kept],
              pools={p: summary for p, (summary, _, _) in audits.items()},
              non_applicable_constituent_days=[row for _, exceptions, _ in audits.values() for row in exceptions]))
    grammar = dict(protocol["config"]["grammar"], fields=kept)
    clean_library(output, grammar)
    for pool, parts in snapshots.items():
        write_panel(output / "panels" / pool, pool, parts, audits[pool][2], kept)


def prepare_protocol(root, mode, reward, device, *, pools=POOLS):
    path = root / f"{mode}_{reward}_protocol"
    original = read_json(PRIOR / "long_protocol/protocol.json")
    library = root / "library" / "library.jsonl"
    library_meta = read_json(library.with_name("library_manifest.json"))
    tasks = []
    for pool in pools:
        cache = root / "panels" / pool
        rows, summary = design_tasks(cache, start=START, test_cutoff=END, stride=40, horizon=HORIZON,
                                     sessions=np.load(cache / "dates.npy"))
        if mode == "smoke":
            rows = [rows[0], rows[-1]]
        for row in rows:
            tasks.append(dict(row, pool=pool, name=f"{pool}_{row['name']}"))
    config = dict(original["config"], initial_library=str(library), grammar=library_meta["grammar"], tasks=tasks,
                  device=device, torch_threads=2, signal_cache_size=18, rollout_workers=1, width=48)
    config["lower"].update(full_bank_size=library_meta["library_size"], shortlist_size=None, perturbation_steps=0,
                           diffusion_steps=2, continuation_samples=2, batch_formulas=4 if mode == "smoke" else 8)
    config["upper"].update(dynamic_fixed_counts=[3, 5, 8], max_members=None, pool_attempts=12 if mode == "smoke" else 24,
                           episodes_per_batch=2 if mode == "smoke" else 4, seed_screen_limit=56, seed_target=10)
    config["search"]["candidate_capacity"] = 32
    config["reward"].update(kappa=0., portfolio_weight=.5 if reward == "trade" else 0.,
                            trading_rebalance_days=10)
    for layer in ("upper", "lower"):
        config[layer]["ppo"]["epochs"] = 1 if mode == "smoke" else 2
    settings = dict(original["settings"], pretrain_epochs=0, width=48)
    for stage in ("lower", "upper", "continuation"):
        settings[f"{stage}_iterations"] = len(tasks)
        settings[f"{stage}_seconds"] = 1e9
    path.mkdir(parents=True, exist_ok=True)
    save_json(path / "config.json", config)
    resolved = load_selection_config(path / "config.json")
    protocol = dict(schema_version=1, profile=f"strict_{mode}", settings=settings, config=resolved,
                    dates=dict(summary, training_tasks=len(tasks), comparison_tasks=len(tasks), screening_labels_overlap=True),
                    coverage=dict(field_audit=str(root / "field_audit.json"), phase_wall_end_epoch={}),
                    nodes={NODE: dict(original["nodes"][NODE], syntax=False)}, training_seeds=[0], quantity_penalty=False)
    protocol["fingerprint"] = digest(protocol)
    save_json(path / "protocol.json", protocol)
    return path / "protocol.json"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--mode", choices=("prepare", "smoke", "train"), default="prepare")
    parser.add_argument("--reward", choices=("ic", "trade"), default="trade")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    root = args.output.resolve()
    if not all((root / "panels" / pool / "manifest.json").is_file() for pool in POOLS):
        prepare_data(root)
    for pool in POOLS:
        cache = root / "panels" / pool
        manifest = read_json(cache / "manifest.json")
        if "benchmark_file" not in manifest and (cache / "benchmark.npy").is_file():
            save_json(cache / "manifest.json", dict(manifest, benchmark_file="benchmark.npy"))
    if args.mode != "prepare":
        protocol = prepare_protocol(root, args.mode, args.reward, args.device)
        train(protocol, root / f"{args.mode}_{args.reward}_results")


if __name__ == "__main__":
    main()
