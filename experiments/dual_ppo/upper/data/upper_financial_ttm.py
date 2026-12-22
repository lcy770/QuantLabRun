"""Rebuild dated TTM indicators from archived consolidated cumulative statements."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from experiments.dual_ppo.upper.portfolio_book import POOLS, mining
from experiments.dual_ppo.evaluation.walk_forward_selector_trial import ROOT

sys.path[:0] = [str(ROOT / "experiments/tools" / name) for name in ("csi_history",)]
from assemble import read as read_company

STATEMENTS = {
    "income": ("OperatingRevenue", "OperatingCost", "NPParentCompanyOwners"),
    "cashflow": ("NetOperateCashFlow", "FixIntanOtherAssetAcquiCash"),
}
TARGET_DATE = pd.Timestamp("2026-11-25")
OUTPUT = ROOT / "var/reports/upper_fresh_financials_20261211"
CALENDAR = ROOT / "var/csi_history_audit/company/calendar_daily.parquet"
VERSION = ("InsertTime", "UpdateTime", "ID")


def first_versions(name, fields, sessions):
    date_columns = ("EndDate", "InfoPublDate", "InsertTime", "UpdateTime")
    raw = read_company(name, "all", ["CompanyCode", *date_columns, "IfMerged", "IfAdjusted",
                       "AccountingStandards", "BulletinType", "ID", *fields], date_columns)
    numeric = ("IfMerged", "IfAdjusted", "AccountingStandards", "BulletinType", "CompanyCode", *fields)
    raw[list(numeric)] = raw[list(numeric)].apply(pd.to_numeric, errors="coerce")
    period = raw.EndDate.dt.normalize()
    published = raw.InfoPublDate.dt.normalize()
    # IfAdjusted 1 and 2 are the same cumulative period comparable and current values.
    # Codes 4 and 5 represent single-quarter figures and cannot enter cumulative TTM.
    eligible = (raw.IfMerged.eq(1) & raw.IfAdjusted.isin((1, 2)) & raw.AccountingStandards.eq(1)
                & raw.BulletinType.eq(20) & period.dt.is_quarter_end & published.ge(period)
                & published.between("2011-01-01", TARGET_DATE) & raw.CompanyCode.notna())
    source = raw.loc[eligible].copy()
    source["period"], source["published"] = period[eligible], published[eligible]
    source["recorded"] = source.InsertTime.dt.normalize()
    source["observed"] = source[["published", "recorded"]].max(axis=1)
    rows = ["CompanyCode", "period", "published", "IfAdjusted"]
    source = source.sort_values([*rows, *VERSION], na_position="last").drop_duplicates(rows)
    available = sessions.searchsorted(source.observed.to_numpy(), side="right")
    keep = available < len(sessions)
    source = source.loc[keep].copy()
    source["available_trade_date"] = sessions[available[keep]]
    source["company_id"] = source.CompanyCode.astype("int64")
    return source.sort_values(["company_id", "available_trade_date", "published", "IfAdjusted", *VERSION])


def build_events(source, fields):
    output = []
    for company, history in source.groupby("company_id", sort=False):
        released = {}
        latest = None
        columns = ["available_trade_date", "period", "published", "ID", "IfAdjusted", *fields]
        for day, batch in history[columns].groupby("available_trade_date", sort=False):
            for _, period, published, identity, kind, *values in batch.itertuples(index=False, name=None):
                version = published, kind
                prior = released.get(period)
                if prior is None or version >= prior[0]:
                    released[period] = (version, str(identity), np.array(values, dtype=float))
                # A comparative can fill a prior term but can never create a new current reporting period.
                if kind == 2:
                    latest = period if latest is None else max(latest, period)
            if latest is None:
                continue
            current = released[latest]
            if latest.month == 12:
                values = current[2]
                references = [current[1]]
            else:
                annual = released.get(pd.Timestamp(latest.year - 1, 12, 31))
                previous = released.get(latest - pd.offsets.QuarterEnd(4))
                if annual is None or previous is None:
                    # Leave the new observation empty when its prior-year inputs are absent.
                    values = np.full(len(fields), np.nan)
                    references = [current[1]]
                else:
                    values = current[2] + annual[2] - previous[2]
                    references = [current[1], annual[1], previous[1]]
            output.append(dict(company_id=company, available_trade_date=day, latest_report_period=latest,
                               latest_report_disclosure=current[0][0], source_ids=references,
                               **dict(zip(fields, values, strict=True))))
    frame = pd.DataFrame(output).sort_values(["available_trade_date", "company_id"])
    if frame.duplicated(["company_id", "available_trade_date"]).any():
        raise ValueError("Duplicate TTM event for one company and time")
    return frame


def attach(stocks, events, name):
    fields = STATEMENTS[name]
    columns = ["available_trade_date", "company_id", "latest_report_period", "latest_report_disclosure", *fields]
    cleaned = stocks.dropna(subset=["company_id"]).copy()
    cleaned["company_id"] = cleaned.company_id.astype("int64")
    cleaned["trade_date"] = pd.to_datetime(cleaned.trade_date).astype("datetime64[ns]")
    dated = events[columns].assign(available_trade_date=events.available_trade_date.astype("datetime64[ns]"))
    out = pd.merge_asof(cleaned.sort_values(["trade_date", "company_id"]), dated,
                        left_on="trade_date", right_on="available_trade_date", by="company_id", direction="backward")
    if (out.latest_report_disclosure >= out.trade_date).any():
        raise ValueError("A reporting period leaked beyond its signal date")
    return out.rename(columns={column: name + "_" + column for column in columns if column != "company_id"})


def run(output):
    sessions = pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(CALENDAR, columns=["trade_date"]).trade_date)).sort_values()
    sessions = sessions[sessions <= TARGET_DATE]
    output.mkdir(parents=True, exist_ok=True)
    events = {}
    ledger = {"target_date": str(TARGET_DATE.date()), "stocks": {}}
    for name, fields in STATEMENTS.items():
        source = first_versions(name, fields, sessions)
        events[name] = build_events(source, fields)
        events[name].to_parquet(output / f"{name}-ttm-events.parquet", index=False)
        print(name, "TTM updates", len(events[name]), "last published", source.published.max().date(), flush=True)
    statistics = {
        "income_OperatingRevenue": "fundamental_derived_OperatingRevenueTTM",
        "income_NPParentCompanyOwners": "fundamental_derived_NPParentCompanyOwnersTTM",
        "cashflow_NetOperateCashFlow": "fundamental_derived_NetOperateCashFlowTTM",
    }
    for pool in POOLS:
        rows = {}
        for year in range(2016, 2027):
            path = ROOT / "var" / pool / "daily" / f"{year}.parquet"
            fields = ["company_id", "security_id", "trade_date", "balance_TotalAssets", "fundamental_derived_disclosure_date",
                      "forecast_disclosure_date", *statistics.values()]
            data = pd.read_parquet(path, columns=fields)
            data["trade_date"] = pd.to_datetime(data.trade_date)
            latest = data[data.trade_date == data.trade_date.max()]
            year_end = latest.copy()
            for name, table in events.items():
                year_end = attach(year_end, table, name)
            row = dict(day=str(pd.Timestamp(latest.trade_date.max()).date()), constituents=len(latest))
            for name, legacy in statistics.items():
                part = name.split("_", 1)[0]
                date = year_end[part + "_latest_report_disclosure"]
                recent = date.notna() & ((year_end.trade_date - date).dt.days <= 135)
                comparable = recent & year_end[name].notna() & year_end[legacy].notna()
                pair = year_end.loc[comparable, [name, legacy]].rank()
                rho = pair[name].corr(pair[legacy]) if len(pair) > 2 else np.nan
                row[name] = dict(rebuilt_present=int(year_end[name].notna().sum()), rebuilt_recent=int((recent & year_end[name].notna()).sum()),
                                 latest_disclosure=(str(date.max().date()) if date.notna().any() else None),
                                 comparable=int(comparable.sum()), legacy_rank_correlation=float(rho) if np.isfinite(rho) else None)
            for field in ("fundamental_derived_disclosure_date", "forecast_disclosure_date"):
                disclosed = pd.to_datetime(latest[field])
                row[field] = dict(latest=str(disclosed.max().date()), latest_135d=int(((latest.trade_date - disclosed).dt.days <= 135).sum()))
            rows[year] = row
        ledger["stocks"][pool] = rows
        print(pool, "target date", rows[2026], flush=True)
    mining.save_json(output / "coverage.json", ledger)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, default=OUTPUT, nargs="?")
    run(parser.parse_args().output)
