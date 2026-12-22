"""Train independent CSI PPO models with time-aligned, partially observed predictors."""
from argparse import ArgumentParser
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.dual_ppo.coverage_studies.full_coverage_quote_inputs import OUTPUT as BASE
from experiments.dual_ppo.history_run import cpu_headstart
from experiments.dual_ppo.coverage_studies.strict_coverage_study import (
    END, POOLS, ROOT, START, clean_library, prepare_protocol, read_json, source_slices, train,
)
from single_factor.hierarchical.runtime.io import save_json


OUTPUT = ROOT / "var/experiments/market_dual_csi_research_by_pool_20261215"
MIN_COVERAGE = .88
MIN_ANNUAL_COVERAGE = .80
MAX_REPORT_AGE_DAYS = 450
KEYS = ["trade_date", "security_id"]
FINANCIAL_LEVELS = {
    "revenue_reported": "income_OperatingRevenue",
    "operating_cost_reported": "income_OperatingCost",
    "net_profit_reported": "income_NetProfit",
    "total_assets_reported": "balance_TotalAssets",
    "total_liabilities_reported": "balance_TotalLiability",
    "shareholder_equity_reported": "balance_TotalShareholderEquity",
    "cash_reported": "balance_CashEquivalents",
    "inventory_reported": "balance_Inventories",
    "receivables_reported": "balance_AccountReceivable",
    "net_operating_cashflow": "cashflow_NetOperateCashFlow",
    "net_investing_cashflow": "cashflow_NetInvestCashFlow",
    "net_financing_cashflow": "cashflow_NetFinanceCashFlow",
    "net_debt_reported": "fundamental_derived_NetDebt",
    "revenue_ttm": "fundamental_derived_OperatingRevenueTTM",
    "net_profit_ttm": "fundamental_derived_NetProfitTTM",
    "net_parent_profit_ttm": "fundamental_derived_NPParentCompanyOwnersTTM",
    "operating_cashflow_ttm": "fundamental_derived_NetOperateCashFlowTTM",
}
EXTRA_RAW = (
    "open", "close", "high", "low", "volume", "vwap", "trade_count", "volume_ratio_5d",
    "pe_lyr", "pe_ttm_excl", "ps_ttm", "pcf_ttm", "free_float_shares", "is_suspended",
    "income_OperatingProfit", "fundamental_derived_GrossProfitTTM",
    "forecast_EGrowthRateFloor", "forecast_EGrowthRateCeiling", "forecast_report_period",
)
REPORT_GROUPS = ("fundamental_derived", "income", "balance", "cashflow", "forecast")


def read_listing_dates(ids):
    root = ROOT / "var/csi_history_audit/company"
    rows = pd.concat([pd.read_parquet(root / f"security_{name}.parquet", columns=["InnerCode", "ListedDate"])
                      for name in ("dimension", "recent", "missing", "versions")], ignore_index=True)
    rows["security_id"] = pd.to_numeric(rows.InnerCode, errors="coerce").astype("Int64")
    rows["listed"] = pd.to_datetime(rows.ListedDate, errors="coerce").dt.normalize()
    rows = rows.loc[rows.listed.ge("1980-01-01"), ["security_id", "listed"]].drop_duplicates().dropna()
    return rows.drop_duplicates("security_id", keep=False).set_index("security_id").listed.reindex(ids).to_numpy(dtype="datetime64[D]")


def ratio(numerator, denominator, *, positive=True):
    valid = np.isfinite(numerator) & np.isfinite(denominator)
    valid &= (denominator > 0) if positive else (denominator != 0)
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=valid)


def daily_observations(year):
    groups = {name: f"{name}_disclosure_date" for name in REPORT_GROUPS}
    columns = list(dict.fromkeys([*KEYS, *EXTRA_RAW, *FINANCIAL_LEVELS.values(), *groups.values()]))
    table = pd.concat([pd.read_parquet(ROOT / "var" / pool / "daily" / f"{year}.parquet", columns=columns)
                       for pool in POOLS], ignore_index=True)
    if table.duplicated(KEYS).any():
        raise ValueError(f"Duplicate daily observations in {year}")
    day = pd.to_datetime(table.trade_date)
    values = {c: table[c].to_numpy(dtype=float, na_value=np.nan, copy=True) for c in columns
              if c not in {*KEYS, *groups.values(), "forecast_report_period"}}
    for name, date in groups.items():
        age = (day - pd.to_datetime(table[date])).dt.days
        valid = age.between(1, MAX_REPORT_AGE_DAYS).to_numpy()
        if name == "forecast":
            valid = valid & day.le(pd.to_datetime(table.forecast_report_period)).to_numpy()
        for field, array in values.items():
            if field.startswith(f"{name}_"):
                array[~valid] = np.nan
    one = np.ones(len(table))
    o, h, l, c = (values[name] for name in ("open", "high", "low", "close"))
    close_position = ratio(c - l, h - l)
    flat = (h == l) & (l == c) & (c > 0)
    close_position[flat] = .5
    assets = values["balance_TotalAssets"]
    fields = dict(
        close_position=close_position,
        relative_vwap=ratio(values["vwap"], c) - 1,
        intraday_return=ratio(c, o) - 1,
        volume_ratio_5d=values["volume_ratio_5d"],
        shares_per_trade=ratio(values["volume"], values["trade_count"]),
        earnings_yield_lyr=ratio(one, values["pe_lyr"], positive=False),
        earnings_yield_ttm_excl=ratio(one, values["pe_ttm_excl"], positive=False),
        sales_yield_ttm=ratio(one, values["ps_ttm"], positive=False),
        operating_cash_yield_ttm=ratio(one, values["pcf_ttm"], positive=False),
        free_float_share_log=np.log1p(np.where(values["free_float_shares"] >= 0, values["free_float_shares"], np.nan)),
        suspension_observed=values["is_suspended"],
        gross_margin_ttm=ratio(values["fundamental_derived_GrossProfitTTM"], values["fundamental_derived_OperatingRevenueTTM"]),
        net_margin_reported=ratio(values["income_NetProfit"], values["income_OperatingRevenue"]),
        inventory_to_assets=ratio(values["balance_Inventories"], assets),
        receivables_to_assets=ratio(values["balance_AccountReceivable"], assets),
        net_debt_to_assets=ratio(values["fundamental_derived_NetDebt"], assets),
        operating_cash_ttm_to_assets=ratio(values["fundamental_derived_NetOperateCashFlowTTM"], assets),
        forecast_growth_floor=values["forecast_EGrowthRateFloor"],
        forecast_growth_ceiling=values["forecast_EGrowthRateCeiling"],
    )
    fields.update({key: np.sign(values[source]) * np.log1p(np.abs(values[source]))
                   for key, source in FINANCIAL_LEVELS.items()})
    return day, table.security_id, fields


def coverage_stats(values, membership, dates):
    valid = np.isfinite(values)
    periods = {}
    for year in sorted(dates.year.unique()):
        selected = (dates.year == year) & (dates >= START) & (dates <= END)
        rows = int(membership[selected].sum())
        if rows:
            periods[str(year)] = (int(np.count_nonzero(membership[selected] & valid[selected])), rows)
    counts = sum(item[0] for item in periods.values()), sum(item[1] for item in periods.values())
    annual = {year: n / total for year, (n, total) in periods.items()}
    return dict(coverage=counts[0] / counts[1], minimum_annual=min(annual.values()),
                annual=annual, observed_rows=counts[0], eligible_rows=counts[1])


def build_pool(pool, stage):
    base = BASE / "panels" / pool
    panel = stage / "panels" / pool
    panel.mkdir(parents=True)
    for item in base.iterdir():
        if item.is_file() and item.name != "manifest.json":
            copy2(item, panel / item.name)
    manifest = read_json(base / "manifest.json")
    grammar = read_json(BASE / "library/library_manifest.json")["grammar"]
    dates = pd.DatetimeIndex(np.load(panel / "dates.npy"))
    ids = pd.Index(read_json(panel / "codes.json"), dtype="int64")
    active = np.load(base / manifest["membership_file"], mmap_mode="r")
    retained = list(manifest["predictor_fields"])
    declared_fields = manifest["fields"]
    fields_audit = {}

    def qualify(name, values, origin):
        audit = coverage_stats(values, active, dates)
        kept = audit["coverage"] >= MIN_COVERAGE and audit["minimum_annual"] >= MIN_ANNUAL_COVERAGE
        fields_audit[name] = dict(**audit, admitted=kept, origin=origin)
        if kept:
            retained.append(name)
            declared_fields.append(name)
            np.save(panel / f"{name}.npy", values, allow_pickle=False)

    for name in retained:
        fields_audit[name] = dict(**coverage_stats(np.load(panel / f"{name}.npy", mmap_mode="r"), active, dates),
                                  admitted=True, origin="verified quote panel")
    slices = source_slices(pool)
    original_grammar = read_json(BASE / "field_audit.json")
    joined_positions = [(market, part, dates.get_indexer(market.dates[part]), ids.get_indexer(pd.Index(market.panel.stock_ids, dtype="int64")))
                        for market, part in slices]
    for name in original_grammar["removed"]:
        values = np.full(active.shape, np.nan, dtype=np.float32)
        for market, part, i, j in joined_positions:
            if (i < 0).any() or (j < 0).any():
                raise ValueError("Legacy training grids do not align")
            values[np.ix_(i, j)] = market.panel._arrays[name][part]
        qualify(name, values, "original point-in-time predictor")
    del joined_positions, slices

    listed = read_listing_dates(ids)
    listing_age = (dates.to_numpy(dtype="datetime64[D]")[:, None] - listed).astype(float)
    listing_age[(listing_age < 0) | np.isnat(listed)[None, :]] = np.nan
    qualify("days_since_listing", listing_age.astype(np.float32), "verified security listing dates")

    annual_arrays = {}
    with TemporaryDirectory(dir=stage) as cache:
        for year in range(int(START[:4]), int(END[:4]) + 1):
            day, security, features = daily_observations(year)
            i, j = dates.get_indexer(day), ids.get_indexer(security)
            valid = (i >= 0) & (j >= 0)
            for name, values in features.items():
                if name not in annual_arrays:
                    matrix = np.lib.format.open_memmap(Path(cache) / f"{name}.npy", mode="w+", dtype="float32", shape=active.shape)
                    matrix[:] = np.nan
                    annual_arrays[name] = matrix
                    del matrix
                annual_arrays[name][i[valid], j[valid]] = values[valid]
        for name in list(annual_arrays):
            values = annual_arrays.pop(name)
            qualify(name, values, "joined daily quotes or previously disclosed financial data")
            del values

    manifest["predictor_fields"] = retained
    grammar["fields"] = retained
    save_json(panel / "manifest.json", manifest)
    _, seeds = clean_library(stage, grammar)
    save_json(stage / "field_audit.json", dict(pool=pool, start=START, end=END,
              coverage_policy=dict(overall=MIN_COVERAGE, every_year=MIN_ANNUAL_COVERAGE,
                                   max_age_for_new_report_inputs_days=MAX_REPORT_AGE_DAYS,
                                   missing="NaN, measured on applicable stock days, without imputation"),
              fields=fields_audit, kept=retained, starting_factors=seeds))
    print(pool, "predictors", len(retained), "starting factors", seeds, flush=True)


def configure_cuda_memory(fraction):
    """Bound formula encoder workspaces without changing PPO update batches."""
    import torch
    from torch.utils.checkpoint import checkpoint
    from single_factor.hierarchical.selection.models import GeneratorPolicy

    torch.cuda.set_per_process_memory_fraction(fraction)
    original_forward = torch.nn.GRU.forward
    original_rows = GeneratorPolicy.rows

    def forward(gru, inputs, hx=None):
        if (not isinstance(inputs, torch.Tensor) or not inputs.is_cuda or inputs.ndim != 3
                or not gru.batch_first or inputs.shape[0] <= 512 or hx is not None):
            return original_forward(gru, inputs, hx)

        def encode(batch):
            return original_forward(gru, batch)

        outputs, hidden = [], []
        for batch in inputs.split(512):
            # Replay is already no-grad. Training recomputes one workspace at a time.
            if torch.is_grad_enabled():
                encoded, state = checkpoint(encode, batch, use_reentrant=False)
            else:
                encoded, state = encode(batch)
            outputs.append(encoded)
            hidden.append(state)
        return torch.cat(outputs), torch.cat(hidden, dim=1)

    torch.nn.GRU.forward = forward

    def replay_rows(policy, rows):
        if len(rows) <= 2:
            return original_rows(policy, rows)
        results = []
        for offset in range(0, len(rows), 2):
            group = rows[offset:offset + 2]
            if torch.is_grad_enabled():
                results.extend(checkpoint(original_rows, policy, group, use_reentrant=False))
            else:
                results.extend(original_rows(policy, group))
        return results

    GeneratorPolicy.rows = replay_rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True, choices=POOLS)
    parser.add_argument("--mode", default="prepare", choices=("prepare", "smoke", "train"))
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--cpu-until", type=Path)
    parser.add_argument("--cuda-memory-fraction", type=float)
    args = parser.parse_args()
    if args.cuda_memory_fraction is not None and not (
        args.mode == "train" and args.device == "cuda" and not args.cpu_until and 0 < args.cuda_memory_fraction <= 1
    ):
        parser.error("--cuda-memory-fraction requires CUDA training and a fraction in (0, 1]")
    output = OUTPUT / args.pool
    if not (output / "field_audit.json").is_file():
        OUTPUT.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=OUTPUT) as cache:
            stage = Path(cache) / args.pool
            build_pool(args.pool, stage)
            stage.replace(output)
    if args.mode != "prepare":
        device = args.device or ("cpu" if args.mode == "smoke" else "cuda")
        protocol = output / f"{args.mode}_trade_protocol" / "protocol.json"
        if protocol.is_file():
            frozen = read_json(protocol)["config"]
            if frozen["device"] != device or {task["pool"] for task in frozen["tasks"]} != {args.pool}:
                raise ValueError("Requested device or pool differs from the existing experiment protocol")
        else:
            protocol = prepare_protocol(output, args.mode, "trade", device, pools=(args.pool,))
        results = output / f"{args.mode}_trade_results"
        if args.cpu_until:
            cpu_headstart(protocol, results, args.cpu_until, threads=2)
        else:
            if args.cuda_memory_fraction is not None:
                configure_cuda_memory(args.cuda_memory_fraction)
            train(protocol, results)


if __name__ == "__main__":
    main()
