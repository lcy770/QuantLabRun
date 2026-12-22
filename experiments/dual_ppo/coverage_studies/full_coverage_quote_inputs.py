"""Qualify complete quote fields outside the original CSI training vocabulary."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.dual_ppo.coverage_studies.strict_coverage_study import (
    DEFAULT, END, POOLS, ROOT, START, clean_library, prepare_protocol, read_json, train,
)
from single_factor.hierarchical.expressions.ast import Grammar
from single_factor.hierarchical.runtime.io import save_json
from single_factor.hierarchical.selection.config import file_hash

ADDED_FIELDS = ("ycp", "trade_count")
OUTPUT = ROOT / "var/experiments/market_dual_csi_complete_quotes_20261215"
SHARDS = ROOT / "var/csi_history_audit/company/shards"
KEYS = ["trade_date", "security_id"]


def deal_series(path, revisions):
    raw = pd.read_parquet(path, columns=["InnerCode", "TradingDay", "TurnoverDeals", *revisions])
    trading_day = raw.TradingDay
    if pd.api.types.is_integer_dtype(trading_day.dtype):
        trading_day = pd.to_datetime(trading_day, unit="D")
    else:
        trading_day = pd.to_datetime(trading_day, utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    raw["trade_date"] = trading_day.dt.normalize()
    raw["security_id"] = pd.to_numeric(raw.InnerCode, errors="coerce").astype("Int64")
    raw["TurnoverDeals"] = pd.to_numeric(raw.TurnoverDeals, errors="coerce")
    return raw.dropna(subset=KEYS).sort_values(revisions).drop_duplicates(KEYS, keep="last").set_index(KEYS)["TurnoverDeals"]


def quote_deals(year, cache_inputs):
    """Match the daily-table source priority and choose the latest revision per key."""
    cdr_path = SHARDS / "cdr" / f"{year}.parquet"
    common_path = SHARDS / "quote" / f"{year}.parquet"
    for path in (cdr_path, common_path):
        key = str(path.relative_to(ROOT))
        if key not in cache_inputs:
            cache_inputs[key] = file_hash(path)
    cdr = deal_series(cdr_path, ["UpdateTime", "JSID"])
    common = deal_series(common_path, ["XGRQ"])
    return cdr.combine_first(common).rename("trade_count").reset_index()


def enrich_panel(source, destination, pool, cache_inputs):
    destination.mkdir(parents=True)
    manifest = read_json(source / "manifest.json")
    for file in source.iterdir():
        if file.is_file() and file.name != "manifest.json":
            copy2(file, destination / file.name)
    dates = pd.DatetimeIndex(np.load(source / "dates.npy"))
    ids = pd.Index(read_json(source / "codes.json"), dtype="int64")
    eligible = np.load(source / manifest["membership_file"], mmap_mode="r")
    close = np.load(source / "close.npy", mmap_mode="r")
    returns = np.load(source / "daily_return.npy", mmap_mode="r")
    volume = np.load(source / "volume.npy", mmap_mode="r")
    reference = np.full(close.shape, np.nan, dtype=np.float32)
    valid_price = np.isfinite(close) & (close > 0) & np.isfinite(returns) & (returns > -1)
    # ycp has price units in the expression grammar. Use the same causal price basis as close.
    np.divide(close, 1. + returns, out=reference, where=valid_price)
    deals = np.full(close.shape, np.nan, dtype=np.float32)
    largest_return_difference = 0.
    audited_member_rows = 0
    for year in sorted(dates.year.unique()):
        raw = quote_deals(year, cache_inputs)
        days = dates.get_indexer(raw.trade_date)
        stocks = ids.get_indexer(raw.security_id)
        counts = raw.trade_count.to_numpy(dtype=float, na_value=np.nan)
        valid = (days >= 0) & (stocks >= 0) & np.isfinite(counts) & (counts >= 0) & (counts == np.floor(counts))
        deals[days[valid], stocks[valid]] = counts[valid]
        if year < int(START[:4]):
            continue
        path = ROOT / "var" / pool / "daily" / f"{year}.parquet"
        frame = pd.read_parquet(path, columns=[*KEYS, "prev_close", "close", "trade_count"])
        i = dates.get_indexer(pd.to_datetime(frame.trade_date))
        j = ids.get_indexer(frame.security_id)
        if (i < 0).any() or (j < 0).any() or frame.duplicated(KEYS).any():
            raise ValueError(f"Invalid daily-table keys for {pool} in {year}")
        use = eligible[i, j]
        i, j = i[use], j[use]
        prev = frame.prev_close.to_numpy(dtype=float, na_value=np.nan)[use]
        current = frame.close.to_numpy(dtype=float, na_value=np.nan)[use]
        count = frame.trade_count.to_numpy(dtype=float, na_value=np.nan)[use]
        if not (np.isfinite(prev) & (prev > 0) & np.isfinite(current) & (current > 0)).all():
            raise ValueError(f"Incomplete reference prices for {pool} in {year}")
        difference = np.abs(returns[i, j] - (current / prev - 1.))
        if not np.isfinite(difference).all() or (difference > 1e-6).any():
            raise ValueError(f"Inconsistent daily reference price basis for {pool} in {year}")
        if not np.array_equal(deals[i, j], count):
            raise ValueError(f"Master daily trade counts disagree with equity quotes for {pool} in {year}")
        largest_return_difference = max(largest_return_difference, float(difference.max(initial=0.)))
        audited_member_rows += len(i)
        cache_inputs[str(path.relative_to(ROOT))] = file_hash(path)
    scoring_days = (dates >= START) & (dates <= END)
    applicable = eligible & scoring_days[:, None]
    missing = {name: int(np.count_nonzero(applicable & ~np.isfinite(values)))
               for name, values in zip(ADDED_FIELDS, (reference, deals), strict=True)}
    if audited_member_rows != int(applicable.sum()) or any(missing.values()):
        raise ValueError(f"Incomplete expanded predictors for {pool}: {missing}")
    if np.any(applicable & (volume > 0) & (deals <= 0)):
        raise ValueError(f"Positive traded volume with zero deals for {pool}")
    for name, values in zip(ADDED_FIELDS, (reference, deals), strict=True):
        np.save(destination / f"{name}.npy", values, allow_pickle=False)
    manifest["fields"].extend(ADDED_FIELDS)
    manifest["predictor_fields"].extend(ADDED_FIELDS)
    save_json(destination / "manifest.json", manifest)
    return dict(rows=audited_member_rows, sessions=int(scoring_days.sum()), missing=missing,
                largest_reference_return_difference=largest_return_difference)


def prepare(source, output):
    if output == source or source in output.parents:
        raise ValueError("Expanded data needs its own experiment directory")
    if (output / "field_audit.json").is_file():
        return
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    cache_inputs = {}
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / output.name
        field_audit = read_json(source / "field_audit.json")
        field_audit["kept"].extend(ADDED_FIELDS)
        field_audit["additional_quote_fields"] = {
            pool: enrich_panel(source / "panels" / pool, stage / "panels" / pool, pool, cache_inputs)
            for pool in POOLS
        }
        field_audit["additional_quote_field_sources"] = cache_inputs
        field_audit["additional_quote_field_definitions"] = {
            "ycp": "Previous reference close on the same causal basis as the existing close field",
            "trade_count": "Exchange deals from point-in-time equity quotes, keyed by date and persistent security ID",
        }
        grammar = read_json(source / "library/library_manifest.json")["grammar"]
        grammar["fields"] = field_audit["kept"]
        validator = Grammar(**grammar)
        validator.parse("div(close,ycp)")
        validator.parse("ts_mean(trade_count,5)")
        clean_library(stage, grammar)
        save_json(stage / "field_audit.json", field_audit)
        stage.replace(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--mode", choices=("prepare", "smoke", "train"), default="prepare")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    output = args.output.resolve()
    prepare(args.source.resolve(), output)
    if args.mode != "prepare":
        device = args.device or ("cpu" if args.mode == "smoke" else "cuda")
        protocol = prepare_protocol(output, args.mode, "trade", device)
        train(protocol, output / f"{args.mode}_trade_results")


if __name__ == "__main__":
    main()
