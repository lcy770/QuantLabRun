"""Export dated source shards and research tables from ClickHouse as Parquet."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
import json
from pathlib import Path
import re

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from company import AUDIT, VAR, client, identifier, literal, redacted
from official import save_json

TARGET = date(2026, 11, 25)
WARMUP = date(2014, 1, 1)
STORE = AUDIT / "company"
PRICES = {
    "dws": ("dws.ll_stock_daily_sharing", "timestamps", "code",
            "category='stock'", "market_code,category,code,timestamps,open,high,low,close,ycp,vol,amount,"
            "ChangePCT,RangePCT,TurnoverRate,Ifsuspend,SurgedLimit,DeclineLimit"),
    "quote": ("dwd.dailyquote", "TradingDay", "InnerCode", "1",
              "InnerCode,TradingDay,PrevClosePrice,OpenPrice,HighPrice,LowPrice,ClosePrice,"
              "TurnoverVolume,TurnoverValue,TurnoverDeals,XGRQ"),
    "cdr": ("ods_dps_target.lc_stibdailyquote", "TradingDay", "InnerCode",
            "InnerCode=226037", "*"),
}
# The dates serve different purposes. Disclosure and revision columns remain in the raw rows.
RESEARCH = {
    "valuation": ("dws.f10_finance_index_fd", "data_time", "SecuCode", "code"),
    "valuation_legacy": ("ods_dps_target.lc_dindicesforvaluation", "TradingDay", "InnerCode", "security_id"),
    "adjusting_factor": ("ods_dps_target.qt_adjustingfactor", "ExDiviDate", "InnerCode", "security_id"),
    "cdr_adjusting_factor": ("ods_dps_target.lc_stibadjustingfactor", "ExDiviDate", "InnerCode", "security_id"),
    "dividend": ("ods_dps_target.lc_dividend", "ExDiviDate", "InnerCode", "security_id"),
    "dividend_progress": ("ods_dps_target.lc_dividendprogress", "InfoPubDate", "InnerCode", "security_id"),
    "share_capital": ("ods_dps_target.lc_sharestru", "EndDate", "CompanyCode", "company_id"),
    "income": ("ods_dps_target.lc_incomestatementall", "InfoPublDate", "CompanyCode", "company_id"),
    "balance": ("ods_dps_target.lc_balancesheetall", "InfoPublDate", "CompanyCode", "company_id"),
    "cashflow": ("ods_dps_target.lc_cashflowstatementall", "InfoPublDate", "CompanyCode", "company_id"),
    "fundamental_main": ("ods_dps_target.lc_maindatanew", "InfoPublDate", "CompanyCode", "company_id"),
    "fundamental_derived": ("ods_dps_target.lc_fsderiveddata", "InfoPublDate", "CompanyCode", "company_id"),
    "fundamental_aggregated": ("dws.f10_derivative_index_fd", "EndDate", "SecuCode", "code"),
    "capital_flow_orders": ("ods_dps_target.qt_tradingcapitalflow", "TradingDate", "InnerCode", "security_id"),
    "capital_flow_intraday": ("dws.kafka_accu_capital_flow", "trade_date", "securityId", "code"),
    "margin_stock": ("ods_dps_target.mt_tradingdetail", "TradingDay", "InnerCode", "security_id"),
    "margin_eligible": ("ods_dps_target.mt_targetsecurities", "InDate", "InnerCode", "security_id"),
    "shareholder": ("dws.f10_shareholder_fq", "data_time", "SecuCode", "code"),
    "unlock": ("ods_dps_target.lc_restrictedtofloats", "InfoPublDate", "CompanyCode", "company_id"),
    "forecast": ("ods_dps_target.lc_performanceforecast", "InfoPublDate", "CompanyCode", "company_id"),
    "industry_csi": ("ods_dps_target.lc_csiindustry", "EndDate", "InnerCode", "security_id"),
    "industry_exchange": ("ods_dps_target.lc_exgindustry", "InfoPublDate", "CompanyCode", "company_id"),
    "suspension": ("ods_dps_target.lc_suspendresumption", "SuspendDate", "InnerCode", "security_id"),
    "st_events": ("ods_dps_target.lc_specialtrade", "InfoPublDate", "InnerCode", "security_id"),
    "st_notices": ("ods_dps_target.lc_specialnotice", "InfoPublDate", "InnerCode", "security_id"),
    "price_limits": ("ods_dps_target.qt_pricelimit", "TradingDay", "InnerCode", "security_id"),
    "security_changes": ("ods_dps_target.lc_secuchange", "ChangeDate", "InnerCode", "security_id"),
    "security_lifecycle": ("ods_dps_target.secumainall", "ListedDate", "InnerCode", "security_id"),
    "research_holdings": ("ods_dps_target.lc_stibcdrholder", "InfoPublDate", "CompanyCode", "company_id"),
    "institution_holdings": ("ods_dps_target.lc_stockholdingst", "StatDate", "InnerCode", "security_id"),
    "institution_holdings_star": ("ods_dps_target.lc_stibstockholdingst", "StatDate", "InnerCode", "security_id"),
    "major_shareholders": ("ods_dps_target.lc_mshareholder", "InfoPublDate", "CompanyCode", "company_id"),
    "free_float": ("ods_dps_target.lc_freefloat", "ChangeDate", "InnerCode", "security_id"),
    "public_fund_holdings": ("ods_dps_target.mf_keystockportfolio", "InfoPublDate", "StockInnerCode", "security_id"),
    "public_fund_holdings_backup": ("ods_jydb.mf_keystockportfolio", "InfoPublDate", "StockInnerCode", "security_id"),
    "security_holders": ("ods_dps_target.lc_secuholder", "InfoPublDate", "InnerCode", "security_id"),
    "market_events": ("dwd.stock_events", "publish_time", "stocks", "code"),
    "company_events": ("ods_dps_target.lc_greatevents", "InfoPublDate", "CompanyCode", "company_id"),
    "sector_membership_snapshot": ("dwd.stock_section_components", "publish_time", "code", "code"),
    "observed_limit_down": ("stock_limit.limit_down_events", "trade_date", "stock_code", "code"),
}

FUNDAMENTAL_COLUMNS = {
    "income": """TotalOperatingRevenue OperatingRevenue OperatingProfit TotalProfit NetProfit
                    NPParentCompanyOwners NetProfitCut MinorityProfit OperatingCost TotalOperatingCost""",
    "balance": """TotalAssets TotalLiability TotalShareholderEquity SECParentCompanyOwners
                     CashEquivalents Inventories AccountReceivable TotalCurrentAssets TotalCurrentLiability
                     ShortTermLoan LongtermLoan BondsPayable""",
    "cashflow": """NetOperateCashFlow NetInvestCashFlow NetFinanceCashFlow FixIntanOtherAssetAcquiCash
                      FixIntanOtherAssetDispoCash EndPeriodCashEquivalent CashEquivalentIncrease""",
    "fundamental_main": """OperatingReenue OperatingRevenue OperatingProfit TotalProfit NetProfit
                              NPFromParentCompanyOwners NetProfitCut ROE ROEByReport ROECut TotalAssets
                              TotalLiability TotalShareholderEquity CashEquialents AccountReceivables Inventories
                              NetOperateCashFlow NetInvestCashFlow NetFinanceCashFlow TotalShares GrossIncomeRatio""",
    "fundamental_derived": """InterestBearDebt NetDebt NonRecurringProfitLoss GrossProfit TotalOperatingRevenueTTM
                                 OperatingRevenueTTM GrossProfitTTM OperatingProfitTTM TotalProfitTTM NetProfitTTM
                                 NPParentCompanyOwnersTTM NPDeductNonRecurringPL NetOperateCashFlowTTM NetInvestCashFlowTTM
                                 NetFinanceCashFlowTTM NetCashFlowTTM""",
}
FUNDAMENTAL_IDENTITY = """ID CompanyCode InfoPublDate EndDate IssueTime PublishTime ReportDate IfAdjusted IfMerged
                            Mark InfoSource InfoSourceCode BulletinType AccountingStandards UpdateTime InsertTime
                            XGRQ JSID""".split()


def research_columns(name, column_names):
    if name in FUNDAMENTAL_COLUMNS:
        wanted = FUNDAMENTAL_IDENTITY + FUNDAMENTAL_COLUMNS[name].split()
        return ",".join(identifier(x) for x in dict.fromkeys(wanted) if x in column_names)
    if name == "fundamental_aggregated":
        wanted = """EndDate SecuCode InnerCode CompanyCode SecuMarket ROEAvg ROEWeighted ROETTM
                     GrossIncomeRatio GrossIncomeRatioTTM EPSTTM NPParentCompanyOwners NetProfitCut
                     TotalOperatingRevenue TotalAssets TotalLiability NetOperateCashFlow""".split()
        return ",".join(identifier(x) for x in wanted if x in column_names)
    if name == "observed_limit_down":
        return ("trade_date,stock_code,event_id,market_code,latest_price,limit_down_price,limit_down_price_source,"
                "limit_down_price_quality,limit_rule_version,first_touch_time,close_status")
    if name == "company_events":
        return "ID,CompanyCode,InfoPublDate,InfoSource,InvolvedType,RecordDate,UpdateTime,JSID"
    if name == "major_shareholders":
        return ("ID,CompanyCode,InfoPublDate,InfoSource,EndDate,MSHName,MSHPercentage,MSHNumber,"
                "GetMethod,EconomicNature,IfExisted,XGRQ,JSID,BulletinType,GDID,SHAttribute")
    if name == "institution_holdings":
        return ("ID,InnerCode,CompanyCode,EndDate,StatDate,InfoSource,InstitutionsHoldings,FundsHoldings,"
                "SecuritiesCorpsHoldings,FinancingProductsHoldings,QFIIHoldings,InsuranceCorpsHoldings,"
                "SocialSecurityFundHold,InstitutionsHoldProp,FundsHoldProp,InstitutionsHoldingsA,UpdateTime")
    if name.startswith("valuation"):
        wanted = """ID InnerCode SecuCode CompanyCode TradingDay data_time PE PELYR PETTM PETTMCut PB PS PSTTM
                     PCF PCFTTM DividendRatio DividendRatio2 TotalMV NegotiableMV FreeFloatMV FreeFloatShares
                     FloatMVA MVA TotalMV2 TotalASMV UpdateTime InsertTime JSID""".split()
        return ",".join(identifier(x) for x in wanted if x in column_names)
    if name == "st_notices":
        wanted = """ID InnerCode InfoPublDate NoticeStartDate NoticeEndDate NoticeType EventType EventTypeName
                     BulletinTypeName Content XGRQ InsertTime JSID""".split()
        return ",".join(identifier(x) for x in wanted if x in column_names)
    return "*"


def universe():
    paths = sorted((VAR / "csi300" / "membership").glob("*.parquet"))
    paths += sorted((VAR / "csi500" / "membership").glob("*.parquet"))
    if len(paths) != 24:
        raise ValueError("Build all membership partitions first")
    unique = {key:set() for key in ("code","security_id","company_id")}
    for path in paths:
        t = pd.read_parquet(path, columns=list(unique))
        for key in unique:
            unique[key].update(t[key].dropna().astype(str))
    unique["code"].update({"300114","302132","689009"})
    unique["security_id"].update({"11219","226037"})
    return unique


def schema():
    doc = json.loads((AUDIT / "database_inventory.json").read_bytes())
    result = {}
    for db, item in doc["clickhouse"]["schemas"].items():
        for c in item["columns"].get("rows", []):
            result.setdefault(f"{db}.{c['table']}", {})[c["name"]] = c["type"]
    return result


def filter_range(column, datatype, start, end):
    key = identifier(column)
    if "String" in datatype:
        return f"{key}>='{start}' AND {key}<'{end}'"
    return f"{key}>='{start} 00:00:00' AND {key}<'{end} 00:00:00'" if "DateTime" in datatype else (
        f"{key}>='{start}' AND {key}<'{end}'")


def array_value(values, datatype):
    if "String" in datatype:
        return ",".join(literal(v) for v in sorted(values))
    return ",".join(str(v) for v in sorted(int(x) for x in values if re.fullmatch(r"[0-9]+", x)))


def window(year):
    return date(year,1,1), min(date(year+1,1,1),date(2026,11,26))


def market_times(column):
    if pa.types.is_uint16(column.type) or pa.types.is_int32(column.type):
        return pd.to_datetime(column.to_pandas(), unit="D", origin="unix", errors="coerce")
    if pa.types.is_uint32(column.type):
        return (pd.to_datetime(column.to_pandas(),unit="s",utc=True,errors="coerce")
                .dt.tz_convert("Asia/Shanghai").dt.tz_localize(None))
    values = pd.to_datetime(column.to_pandas(), errors="coerce")
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        values = values.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    return values.astype("datetime64[ns]")


def dates_summary(f, time_col):
    dates = [market_times(batch.column(0)) for batch in f.iter_batches(columns=[time_col])]
    values = pd.concat(dates).dropna() if dates else pd.Series(dtype="datetime64[ns]")
    values = values[values.dt.year >= 1980]
    return {"first": str(values.min()) if len(values) else None,
            "last": str(values.max()) if len(values) else None,
            "target_rows": int(values.dt.date.eq(TARGET).sum()) if len(values) else 0}


def write_shard(name, part, source, statement, time_col, ch):
    folder = STORE / "shards" / name
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{part}.parquet"
    catalog = folder / f"{part}.json"
    try:
        if catalog.exists() and dest.exists():
            current = json.loads(catalog.read_bytes())
            if current.get("sql") == statement and pq.read_metadata(dest).num_rows == current.get("rows"):
                if current.get("date_decoding") != 2:
                    with pq.ParquetFile(dest) as f:
                        current.update(dates_summary(f, time_col), date_decoding=2)
                    save_json(catalog, current)
                return current
        staging = dest.with_suffix(".building")
        ch.query_to_file(statement, staging, timeout=135, max_execution_time=120)
        f = pq.ParquetFile(staging)
        if time_col not in f.schema_arrow.names:
            raise ValueError(f"Parquet missing date field {time_col}")
        result = {"source": source, "sql": statement, "file": str(dest.relative_to(AUDIT)),
                  "rows": f.metadata.num_rows, "date_column": time_col,
                  **dates_summary(f, time_col), "date_decoding": 2}
        f.close()
        staging.replace(dest)
        save_json(catalog, result)
        return result
    except Exception as exc:
        return {"source": source, "sql": statement, "error": redacted(exc)}


def legacy_years(end_year=2023):
    """Pull the earlier dated valuation archive one member universe and year at a time."""
    name = "valuation_legacy"
    source,day,key,role = RESEARCH[name]
    fields = schema()[source]
    cols = """ID InnerCode TradingDay PE PELYR PETTMCut PB PS PSTTM PCF PCFTTM DividendRatio
              TotalMV NegotiableMV TotalMV2 UpdateTime JSID""".split()
    selected = ",".join(identifier(c) for c in cols if c in fields)
    jobs = []
    for year in range(end_year,2014,-1):
        ids = set()
        for pool in ("csi300","csi500"):
            frame = pd.read_parquet(VAR/pool/"membership"/f"{year}.parquet",columns=[role])
            ids.update(frame[role].dropna().astype(str))
        clause = f"{key} IN ({array_value(ids,fields[key])})"
        dates = filter_range(day,fields[day],*window(year))
        sql = (f"SELECT DISTINCT {selected} FROM {source} WHERE {clause} AND {dates} "
               "SETTINGS max_threads=2, max_block_size=8192, output_format_parquet_compression_method='zstd'")
        jobs.append((name,year,source,sql,day))
    ch = client()
    results = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {pool.submit(write_shard,*item,ch):item[1] for item in jobs}
        for f in as_completed(futures):
            year = futures[f]
            results[f"{name}/{year}"] = row = f.result()
            save_json(STORE/"research_annual_manifest.json",results)
            print(name,year,{k:row.get(k) for k in ("rows","last","error")},flush=True)


def run(mode, selected=None):
    types = schema()
    ids = universe()
    ch = client()
    jobs = []
    preflight_errors = {}
    if mode == "quotes":
        for name, (table, day, key, extra, fields) in PRICES.items():
            role = "code" if key=="code" else "security_id"
            clause = f"{identifier(key)} IN ({array_value(ids[role], types[table][key])})"
            for year in reversed(range(2014,2027)):
                limit = filter_range(day, types[table][day], *window(year))
                stmt = f"SELECT {fields} FROM {table} WHERE {extra} AND {clause} AND {limit}"
                jobs.append((name, year, table, stmt, day))
        table, day, key = "dwd.dailyquote", "TradingDay", "InnerCode"
        stmt = (f"SELECT * FROM {table} WHERE {key} IN ('3145','4978','9829','17994') AND "
                + filter_range(day, types[table][day], WARMUP, date(2026,11,26)))
        jobs.insert(0, ("benchmark_price", "all", table, stmt, day))
    else:
        for name,(table,day,key,role) in RESEARCH.items():
            if selected and name not in selected:
                continue
            if day not in types.get(table,{}) or key not in types[table]:
                preflight_errors[name] = {"source":table,"error":{"type":"SchemaMismatch",
                                           "message":f"Missing selected key {key} or date {day}"}}
                continue
            clause = f"{identifier(key)} IN ({array_value(ids[role], types[table][key])})"
            # Corporate actions and states may start long before the sample or lack an effective date.
            start = TARGET if mode=="research_target" else date(2025,1,1) if mode=="research_recent" else WARMUP
            limit = "" if mode=="research" and name in {"adjusting_factor","cdr_adjusting_factor","share_capital","dividend",
                                   "dividend_progress","margin_eligible","industry_exchange","suspension",
                                   "st_events","security_changes","security_lifecycle"} else (
                " AND " + filter_range(day,types[table][day],start,date(2026,11,26)))
            fields = research_columns(name,types[table])
            settings = "max_threads=2, max_block_size=8192"
            if name in {"company_events","major_shareholders","institution_holdings"}:
                settings += ", output_format_parquet_compression_method='zstd'"
            stmt = f"SELECT {fields} FROM {table} WHERE {clause}{limit} SETTINGS {settings}"
            part = {"research_recent":"recent","research_target":"target","research_focus":"focused"}.get(mode,"all")
            jobs.append((name,part,table,stmt,day))
    manifest_path = STORE / f"{mode}_manifest.json"
    status = json.loads(manifest_path.read_bytes()) if manifest_path.exists() else {}
    status.update(preflight_errors)
    for name,row in preflight_errors.items():
        print(name, row["error"]["message"], flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(write_shard,*job,ch):(job[0],job[1]) for job in jobs}
        for f in as_completed(futures):
            name,part = futures[f]
            row = f.result()
            status[f"{name}/{part}"] = row
            save_json(manifest_path, status)
            print(name,part,{k:row.get(k) for k in ("rows","last","target_rows","error")},flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["quotes","research","research_recent","research_target","research_focus","research_annual"])
    p.add_argument("only",nargs="*")
    args=p.parse_args()
    if args.mode=="research_annual":
        legacy_years()
    else:
        run(args.mode,set(args.only))
