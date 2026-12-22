"""Build the 2015–2025 point-in-time CSI PPO training cache from local source shards."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiments.dual_ppo.market_study import HORIZON, LIBRARY, MARKET_NAMES, POOLS, ROOT, market_features
from single_factor.hierarchical.runtime.io import save_json
from single_factor.hierarchical.selection.config import file_hash
from single_factor.prepare_budget_study import forward_labels, missing_turnover, reference_panel

sys.path[:0] = [str(ROOT / "experiments/tools" / name) for name in ("csi_factor_library",)]
from screen import BASE_FIELDS, EXTENDED_FIELDS, STORE, equity_quotes, extra_values, panel_quotes, path_for


START = "2015-01-01"
END = "2025-12-31"
KEYS = ["trade_date", "security_id"]
MEMBER_COLUMNS = [*KEYS, "company_id", "code"]


def memberships():
    pools, sources = {}, []
    for pool in POOLS:
        files = [ROOT / "var" / pool / "membership" / f"{year}.parquet" for year in range(2015, 2026)]
        sources.extend(files)
        frame = pd.concat([pd.read_parquet(path, columns=MEMBER_COLUMNS) for path in files], ignore_index=True)
        frame["trade_date"] = pd.to_datetime(frame["trade_date"]).dt.normalize()
        frame["security_id"] = frame["security_id"].astype("int64")
        frame["code"] = frame["code"].astype("string").str.zfill(6)
        if frame.duplicated(KEYS).any():
            raise ValueError(f"Duplicate historical security ID in {pool}")
        pools[pool] = frame
    return pools, sources


def quote_frame(year, dates, ids, aliases, dated_aliases):
    names = [*BASE_FIELDS, "prev_close"]
    dws, _ = panel_quotes(year)
    primary = dws.merge(aliases, on="code", validate="many_to_one")
    if len(dated_aliases):
        primary = pd.concat([primary, dws.merge(dated_aliases, on=["trade_date", "code"],
                                              validate="one_to_one")], ignore_index=True)
    primary = primary.loc[primary.close.gt(0), [*KEYS, *names]].drop_duplicates()
    # Competing aliases on the same day are resolved by the internal-ID source.
    primary = primary.drop_duplicates(KEYS, keep=False).set_index(KEYS)
    fallback = []
    for name in ("cdr", "quote"):
        frame = equity_quotes(year, name)
        frame = frame[frame.security_id.isin(ids)].set_index(KEYS).reindex(columns=names)
        fallback.append(frame)
    result = primary.combine_first(fallback[0].combine_first(fallback[1])).reset_index()
    result = result[result.trade_date.isin(dates) & result.close.gt(0)]
    if result.empty or result.duplicated(KEYS).any():
        raise ValueError(f"Invalid historical quote keys for {year}")
    return result


def market_context(dates, sources):
    closes = {}
    for pool in POOLS:
        path = ROOT / "var" / pool / "benchmark/price_official.parquet"
        sources.append(path)
        frame = pd.read_parquet(path, columns=["trade_date", "close"])
        day = pd.DatetimeIndex(pd.to_datetime(frame.trade_date))
        if not day.is_unique or not day.is_monotonic_increasing or (frame.close <= 0).any():
            raise ValueError(f"Invalid official benchmark for {pool}")
        closes[pool] = pd.Series(frame.close.to_numpy(dtype=float), index=day)
    context = market_features(pd.concat(closes, axis=1)).reindex(dates).to_numpy(dtype="float32")
    # The initial cache-only warmup needs no market observation from the PPO.
    first_state = dates.searchsorted(pd.Timestamp(START)) - 1
    if not np.isfinite(context[first_state:]).all():
        raise ValueError("Missing official market context in the training interval")
    return context


def run(output):
    if all((output / pool / "manifest.json").is_file() for pool in POOLS):
        return
    import json
    fields = json.loads((LIBRARY / "library_manifest.json").read_bytes())["grammar"]["fields"]
    pools, sources = memberships()
    members = pd.concat(pools.values(), ignore_index=True)
    if members.duplicated(KEYS).any():
        raise ValueError("Historical CSI memberships intersect")
    ids = np.sort(members.security_id.unique())
    owners = members[["security_id", "company_id"]].drop_duplicates()
    if not owners.security_id.is_unique:
        # Unknown companies are excluded from the source joins only when a known
        # company is available for this same persistent security.
        owners = owners.sort_values("company_id", na_position="last")
        known = owners.dropna(subset=["company_id"])
        if not known.security_id.is_unique:
            raise ValueError("Conflicting historical security-to-company mappings")
        owners = owners.drop_duplicates("security_id", keep="first")
    aliases = members[["code", "security_id"]].drop_duplicates()
    ambiguous = aliases.loc[aliases.code.duplicated(keep=False), "code"]
    aliases = aliases[~aliases.code.isin(ambiguous)]
    dated_aliases = members.loc[members.code.isin(ambiguous), ["trade_date", "code", "security_id"]]
    if dated_aliases.duplicated(["trade_date", "code"]).any():
        raise ValueError("Concurrent reuse of a historical six-digit code")

    calendar = STORE / "calendar_daily.parquet"
    sources.append(calendar)
    dates = pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(calendar).trade_date)).sort_values()
    dates = dates[(dates >= "2014-01-01") & (dates <= END)]
    first = dates.searchsorted(pd.Timestamp(START))
    if not dates.is_unique or first < 100 or str(dates[-1].date()) != END:
        raise ValueError("Incomplete or invalid official trading calendar")
    shape = (len(dates), len(ids))

    def fill(target, frame, name):
        i = dates.get_indexer(frame.trade_date)
        j = np.searchsorted(ids, frame.security_id.to_numpy(dtype="int64"))
        if (i < 0).any() or (j >= len(ids)).any() or not np.array_equal(ids[j], frame.security_id):
            raise ValueError(f"Unmapped observation in {name}")
        target[i, j] = True if name is None else pd.to_numeric(frame[name], errors="coerce")

    masks = {}
    for pool, frame in pools.items():
        mask = np.zeros(shape, dtype=bool)
        fill(mask, frame, None)
        if not np.all(mask[first:].sum(1) == int(pool[-3:])):
            raise ValueError(f"{pool} has a historical membership gap")
        masks[pool] = mask
    union = masks[POOLS[0]] | masks[POOLS[1]]
    context = market_context(dates, sources)
    print(f"Validated {len(dates) - first} sessions and {len(ids)} security IDs", flush=True)
    raw = {name: np.full(shape, np.nan, dtype="float32") for name in BASE_FIELDS}
    reference = np.full(shape, np.nan, dtype="float32")
    extras = {name: np.full(shape, np.nan, dtype="float32") for name in EXTENDED_FIELDS}
    output.mkdir(parents=True, exist_ok=True)
    # A finished annual shard is restartable. Its fingerprint binds the historical
    # calendar, security mapping, benchmark and all inputs to this exact cache.
    for name in ("valuation", "valuation_legacy", "income", "balance", "cashflow", "free_float"):
        parts = ("all", "focused", "recent", "target", *range(2014, 2026))
        sources.extend(path for part in parts if (path := path_for(name, part)).is_file())
    for year in sorted(set(dates.year)):
        sources.extend(path_for(name, year) for name in ("dws", "quote", "cdr") if path_for(name, year).is_file())
    hashes = {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(set(sources))}
    from single_factor.hierarchical.runtime.io import digest
    revision = digest([hashes, file_hash(Path(__file__)), fields])
    staging = output / "annual" / revision[:16]
    staging.mkdir(parents=True, exist_ok=True)
    for year in sorted(set(dates.year)):
        year_days = dates.year == year
        shard = staging / f"{year}.npz"
        if not shard.is_file():
            frame = quote_frame(year, dates[year_days], ids, aliases,
                                dated_aliases[dated_aliases.trade_date.dt.year.eq(year)])
            supplement = extra_values(frame, owners)
            for name, matrix in raw.items():
                fill(matrix, frame, name)
            fill(reference, frame, "prev_close")
            for name, matrix in extras.items():
                fill(matrix, supplement, name)
            temp = shard.with_suffix(".tmp.npz")
            np.savez(temp, **{k: v[year_days] for k, v in {**raw, **extras, "prev_close": reference}.items()})
            temp.replace(shard)
        else:
            with np.load(shard, allow_pickle=False) as saved:
                for name, matrix in {**raw, **extras, "prev_close": reference}.items():
                    matrix[year_days] = saved[name]
        print(f"Historical cache {year} complete", flush=True)
    raw["TurnoverRate"], _ = missing_turnover(raw["TurnoverRate"], raw["volume"])
    adjusted, returns, adjustment = reference_panel(raw, reference)
    # Process labels in column blocks so the sliding reduction fits alongside
    # the earlier experiment on a 16 GiB machine.
    labels = np.full(shape, np.nan, dtype="float32")
    for left in range(0, len(ids), 64):
        columns = slice(left, left + 64)
        labels[:, columns] = forward_labels(returns[:, columns], HORIZON)
    del raw, reference, returns, adjustment
    data = {**adjusted, **extras}
    data["free_cashflow_to_assets"] = data["operating_cash_to_assets"] - data["capex_to_assets"]
    coverage = {pool: {} for pool in POOLS}
    caches = {pool: output / pool for pool in POOLS}
    for cache in caches.values():
        cache.mkdir(parents=True, exist_ok=True)
    for field in fields:
        if field.startswith("pct_"):
            eligible = np.where(union, data[field[4:]], np.nan)
            matrix = pd.DataFrame(eligible).rank(axis=1, pct=True, method="average").to_numpy(dtype="float32")
        else:
            matrix = np.asarray(data[field], dtype="float32")
        if matrix.shape != shape or np.isinf(matrix).any():
            raise ValueError(f"Invalid feature {field}")
        original = caches[POOLS[0]] / f"{field}.npy"
        shared = caches[POOLS[1]] / original.name
        if shared.exists():
            shared.unlink()
        np.save(original, matrix, allow_pickle=False)
        os.link(original, shared)
        for pool, mask in masks.items():
            coverage[pool][field] = float(np.count_nonzero(np.isfinite(matrix) & mask) / mask.sum())
    for pool, cache in caches.items():
        mask = masks[pool]
        flags = np.tile([float(pool == p) for p in POOLS], (len(dates), 1))
        np.save(cache / "dates.npy", dates.to_numpy(dtype="datetime64[D]"), allow_pickle=False)
        np.save(cache / "membership.npy", mask, allow_pickle=False)
        np.save(cache / "label_h20.npy", np.where(mask, labels, np.nan), allow_pickle=False)
        np.save(cache / "market_state.npy", np.column_stack((context, flags)).astype("float32"), allow_pickle=False)
        save_json(cache / "codes.json", [str(x) for x in ids])
        save_json(cache / "manifest.json", {
            "pool": pool, "date_start": str(dates[0].date()), "date_end": END, "fields": fields,
            "experiment_training_start": START, "label_horizon": HORIZON, "label_file": "label_h20.npy",
            "membership_file": "membership.npy", "market_file": "market_state.npy", "market_width": len(MARKET_NAMES),
            "market_features": MARKET_NAMES, "data_conventions_verified": True, "stock_id_kind": "persistent_security_id",
            "label": "Causal reference returns compounded on (t,t+20], ending by 2025-12-31",
            "source_sha256": hashes, "cache_revision": revision, "field_coverage": coverage[pool],
            "usable_labels": int(np.count_nonzero(mask & np.isfinite(labels))),
            "last_scoring_session": str(dates[-HORIZON - 1].date()),
        })
    print(f"Historical panel complete: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output.resolve())
