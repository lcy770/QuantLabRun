"""Join actual membership days to raw quotes and selected research fields, and audit the results."""
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from extract import AUDIT, STORE, TARGET, VAR, dates_summary, market_times
from official import save_json

RAWS = STORE / "shards"
PRICES = ["open","high","low","close","prev_close","volume","amount"]
QUOTE_COLUMNS = {
    "OpenPrice":"open", "HighPrice":"high", "LowPrice":"low", "ClosePrice":"close",
    "PrevClosePrice":"prev_close", "TurnoverVolume":"volume", "TurnoverValue":"amount",
}
MERGER_GAPS = {
    "601299": ("2015-05-20", "2015-05-20", "https://www.hkexnews.hk/listedco/listconews/sehk/2015/0517/ltn20150517011_c.pdf"),
    "600270": ("2018-12-28", "2019-01-17", "https://www.sse.com.cn/disclosure/announcement/general/c/c_20181225_4698811.shtml"),
    "600068": ("2021-09-13", "2021-09-27", "https://www1.hkexnews.hk/listedco/listconews/sehk/2021/0909/2021090901368_c.pdf"),
}
RESEARCH_FIELDS = {
    "valuation": ("InnerCode", "data_time", {
        "PE":"pe", "PELYR":"pe_lyr", "PETTMCut":"pe_ttm_excl", "PB":"pb", "PS":"ps",
        "PSTTM":"ps_ttm", "PCF":"pcf", "PCFTTM":"pcf_ttm", "DividendRatio":"dividend_yield_raw",
        "TotalMV":"total_mv_raw", "NegotiableMV":"float_mv_raw", "FreeFloatMV":"free_float_mv_raw",
    }),
    "valuation_legacy": ("InnerCode", "TradingDay", {
        "PE":"pe", "PELYR":"pe_lyr", "PETTMCut":"pe_ttm_excl", "PB":"pb", "PS":"ps",
        "PSTTM":"ps_ttm", "PCF":"pcf", "PCFTTM":"pcf_ttm", "DividendRatio":"dividend_yield_raw",
        "TotalMV":"total_mv_raw", "NegotiableMV":"float_mv_raw", "FreeFloatMV":"free_float_mv_raw",
    }),
    "price_limits": ("InnerCode", "TradingDay", {"PriceCeiling":"limit_up_price","PriceFloor":"limit_down_price"}),
}


def path_for(name, part="all"):
    return RAWS / name / f"{part}.parquet"


def read(name, part, columns, dates, year=None):
    file = path_for(name, part)
    if part == "all" and not file.exists():
        choices = ((year,) if year else ()) + ("focused","recent","target")
        file = next((path_for(name,p) for p in choices if path_for(name,p).exists()),file)
    if not file.exists():
        return pd.DataFrame(columns=columns)
    with pq.ParquetFile(file) as f:
        available = f.schema_arrow.names
        take = [col for col in columns if col in available]
        frames = []
        for batch in f.iter_batches(columns=take):
            if year is not None:
                day_col = batch.column(batch.schema.get_field_index(dates[0]))
                mask = market_times(day_col).dt.year.eq(year)
                if not mask.any():
                    continue
                batch = batch.filter(pa.array(mask))
            d = batch.to_pandas()
            for col in dates:
                if col in d:
                    d[col] = market_times(batch.column(batch.schema.get_field_index(col)))
            frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=take)


def file_date(name, part):
    row = path_for(name,part).with_suffix(".json")
    if not row.exists():
        return None
    item = json.loads(row.read_bytes())
    with pq.ParquetFile(path_for(name,part)) as f:
        summary = dates_summary(f, item["date_column"])
    return date.fromisoformat(summary["last"][:10]) if summary["last"] else None


def number(frame, columns):
    for key in columns:
        if key in frame:
            frame[key] = pd.to_numeric(frame[key], errors="coerce")
        else:
            frame[key] = np.nan


def equity_quotes(year, name="quote"):
    cols = ["InnerCode","TradingDay","XGRQ","UpdateTime","JSID","TurnoverDeals",*QUOTE_COLUMNS]
    q = read(name, year, cols, ["TradingDay","XGRQ","UpdateTime"])
    q["security_id"] = pd.to_numeric(q["InnerCode"],errors="coerce").astype("Int64")
    q["trade_date"] = q["TradingDay"].dt.normalize() if len(q) else pd.Series(dtype="datetime64[ns]")
    q = q.rename(columns=QUOTE_COLUMNS)
    number(q, [*PRICES,"TurnoverDeals"])
    # Revisions are selected by the source update field. Material duplicates stay in the raw file.
    ordering = [x for x in ("XGRQ","UpdateTime","JSID") if x in q]
    q = q.sort_values(ordering) if ordering else q
    keys = ["trade_date","security_id"]
    q = q.dropna(subset=keys).drop_duplicates(keys,keep="last")
    return q[[*keys,*PRICES,"TurnoverDeals"]]


def panel_quotes(year):
    rawcols = ["timestamps","code","market_code","open","high","low","close","ycp","vol","amount",
               "ChangePCT","RangePCT","TurnoverRate","Ifsuspend","SurgedLimit","DeclineLimit"]
    p = read("dws",year,rawcols,["timestamps"])
    p["trade_date"] = p["timestamps"].dt.normalize() if len(p) else pd.Series(dtype="datetime64[ns]")
    p["code"] = p["code"].astype("string")
    p = p.rename(columns={"ycp":"prev_close","vol":"volume"})
    number(p,[*PRICES,"ChangePCT","RangePCT","TurnoverRate"])
    keep = ["trade_date","code",*PRICES,"ChangePCT","RangePCT","TurnoverRate","Ifsuspend","SurgedLimit","DeclineLimit"]
    p = p.reindex(columns=keep).drop_duplicates()
    keys = ["trade_date","code"]
    conflicts = p[p.duplicated(keys,keep=False)][keys].drop_duplicates().assign(primary_quote_conflict=True)
    return p.drop_duplicates(keys,keep=False), conflicts


def session_volume_ratio(quotes, prior, sessions, year):
    first = pd.Timestamp(year,1,1)
    opening = sessions.index.searchsorted(first)
    recent = prior[prior.trade_date.ge(sessions.index[max(0,opening-5)])]
    current = quotes[["trade_date","security_id","volume"]]
    history = pd.concat([recent,current],ignore_index=True)
    history["session_number"] = history.trade_date.map(sessions)
    history = history.dropna(subset=["session_number"]).sort_values(["security_id","session_number"])
    by_security = history.groupby("security_id",sort=False)
    mean_volume = by_security.volume.transform(lambda v:v.shift().rolling(5).mean())
    complete_window = history.session_number.sub(by_security.session_number.shift(5)).eq(5)
    history["volume_ratio_5d"] = (history.volume / mean_volume.where(mean_volume.gt(0))).where(complete_window)
    return history.loc[history.trade_date.ge(first),["trade_date","security_id","volume_ratio_5d"]]


def raw_panel(base, year, prior, sessions):
    primary, conflicts = panel_quotes(year)
    q = equity_quotes(year)
    cdr = equity_quotes(year,"cdr")
    for col in ("TurnoverDeals",):
        cdr[col] = cdr[col].astype(float)
    joined = base.merge(primary, how="left", on=["trade_date","code"],validate="one_to_one")
    joined = joined.merge(conflicts,how="left",on=["trade_date","code"],validate="one_to_one")
    joined["primary_quote_conflict"] = joined["primary_quote_conflict"].eq(True)
    observed = joined["close"].gt(0)
    joined["quote_source"] = pd.Series(pd.NA,index=joined.index,dtype="string")
    joined.loc[observed,"quote_source"] = "dws.ll_stock_daily_sharing"
    fallback = (cdr.set_index(["trade_date","security_id"]).combine_first(
        q.set_index(["trade_date","security_id"]))).reset_index()
    volume_ratio = session_volume_ratio(fallback,prior,sessions,year)
    # Source is tied to the row that supplied OHLC, including the separate CDR feed.
    joined = joined.merge(fallback,how="left",on=["trade_date","security_id"],suffixes=("","_fallback"),
                          validate="many_to_one")
    override = ~observed & joined["close_fallback"].gt(0)
    cdr_index = pd.MultiIndex.from_frame(cdr[["trade_date","security_id"]])
    use_cdr = pd.MultiIndex.from_frame(joined[["trade_date","security_id"]]).isin(cdr_index)
    joined.loc[override,"quote_source"] = "dwd.dailyquote"
    joined.loc[override & use_cdr,"quote_source"] = "ods_dps_target.lc_stibdailyquote"
    for key in PRICES:
        joined.loc[override,key] = joined.loc[override,f"{key}_fallback"]
    joined = joined.drop(columns=[f"{key}_fallback" for key in PRICES])
    joined = joined.rename(columns={"TurnoverDeals":"trade_count","Ifsuspend":"suspend_vendor_code",
        "ChangePCT":"change_percent","RangePCT":"range_percent","TurnoverRate":"turnover_percent",
        "SurgedLimit":"limit_up_vendor_flag","DeclineLimit":"limit_down_vendor_flag"})
    suspended = joined["suspend_vendor_code"].astype("string").str.strip().eq("1").fillna(False)
    joined["is_suspended"] = joined.suspend_vendor_code.astype("string").str.strip().map({"1":True,"0":False}).astype("boolean")
    joined["quote_status"] = "matched"
    missing = joined["quote_source"].isna()
    latest = [t for s in ("dws","quote","cdr") if (t:=file_date(s,year))]
    joined.loc[missing,"quote_status"] = "source_no_record"
    if latest:
        joined.loc[missing & joined.trade_date.dt.date.gt(max(latest)), "quote_status"] = "source_not_updated"
    if not path_for("dws",year).exists() or not path_for("quote",year).exists():
        joined.loc[missing,"quote_status"] = "query_failed_or_partition_missing"
    joined.loc[missing & joined["security_id"].isna(), "quote_status"] = "unmapped_security_id"
    joined.loc[missing & joined["primary_quote_conflict"], "quote_status"] = "conflicting_source_rows"
    joined.loc[suspended, "quote_status"] = "confirmed_suspended"
    joined["quote_status_evidence"] = pd.Series(pd.NA,index=joined.index,dtype="string")
    for code,(first,last,url) in MERGER_GAPS.items():
        merger = missing & joined.code.eq(code) & joined.trade_date.between(first,last)
        joined.loc[merger,"quote_status"] = "confirmed_delisted_merger"
        joined.loc[merger,"quote_status_evidence"] = url
    for name, raw in (("change_ratio","change_percent"),("range_ratio","range_percent"),
                      ("turnover_ratio","turnover_percent")):
        joined[name] = joined[raw] / 100
    reference = joined.prev_close.where(joined.prev_close.gt(0))
    joined["change_ratio"] = joined["change_ratio"].fillna(joined.close / reference - 1)
    joined["range_ratio"] = joined["range_ratio"].fillna((joined.high-joined.low) / reference)
    joined["vwap"] = joined.amount / joined.volume.where(joined.volume.gt(0))
    joined = joined.merge(volume_ratio,how="left",on=["trade_date","security_id"],validate="one_to_one")
    end = sessions.index.searchsorted(pd.Timestamp(year+1,1,1))
    tail_start = sessions.index[max(0,end-5)]
    tail = fallback.loc[fallback.trade_date.ge(tail_start),["trade_date","security_id","volume"]]
    return joined, tail


def attach_by_date(panel, name, year):
    key, day, fields = RESEARCH_FIELDS[name]
    cols = [key,day,"UpdateTime","JSID",*fields]
    part = year if name == "valuation_legacy" and path_for(name,year).exists() else "all"
    raw = read(name,part,cols,[day,"UpdateTime"],year=year)
    raw["security_id"] = pd.to_numeric(raw[key],errors="coerce").astype("Int64")
    raw["trade_date"] = raw[day].dt.normalize() if len(raw) else pd.Series(dtype="datetime64[ns]")
    raw = raw.rename(columns=fields)
    number(raw,fields.values())
    keys = ["trade_date","security_id"]
    version = [x for x in ("UpdateTime","JSID") if x in raw]
    raw = raw.dropna(subset=keys)
    if version:
        raw = raw.sort_values(version).drop_duplicates(keys,keep="last")
    else:
        raw = raw[[*keys,*fields.values()]].drop_duplicates().drop_duplicates(keys,keep=False)
    raw = raw[[*keys,*fields.values()]]
    raw[name+"_trading_date"] = raw["trade_date"]
    if name == "valuation_legacy":
        original = [x for x in fields.values() if x in panel]
        panel = panel.merge(raw,how="left",on=keys,suffixes=("","_legacy"),validate="many_to_one")
        for x in original:
            panel[x] = panel[x].combine_first(panel.pop(x+"_legacy"))
        return panel
    return panel.merge(raw,how="left",on=keys,validate="many_to_one")


def asof_values(panel, right, key, day, fields):
    left = panel[["trade_date",key]].dropna(subset=[key]).copy()
    left["panel_row"] = left.index
    if right.empty or left.empty:
        return pd.DataFrame(index=panel.index,columns=fields)
    left[key] = left[key].astype("int64")
    right = right[[key,day,*fields]].dropna(subset=[key,day]).copy()
    right[key] = right[key].astype("int64")
    merged = pd.merge_asof(left.sort_values("trade_date"),right.sort_values(day),
                          left_on="trade_date",right_on=day,by=key,direction="backward")
    return merged.set_index("panel_row")[fields].reindex(panel.index)


def load_adjustments():
    out = []
    for name in ("adjusting_factor","cdr_adjusting_factor"):
        raw = read(name,"all",["InnerCode","ExDiviDate","RatioAdjustingFactor","XGRQ","UpdateTime","JSID"],
                   ["ExDiviDate","XGRQ","UpdateTime"])
        if raw.empty:
            continue
        raw = raw.rename(columns={"InnerCode":"security_id","ExDiviDate":"factor_effective_date",
                                  "RatioAdjustingFactor":"adjustment_factor"})
        number(raw,["adjustment_factor"])
        dates = raw.factor_effective_date.dt.normalize()
        raw["factor_effective_date"] = dates
        raw = raw[dates.dt.year.ge(1980) & raw.adjustment_factor.gt(0)]
        versions = [x for x in ("XGRQ","UpdateTime","JSID") if x in raw]
        if versions:
            raw=raw.sort_values(versions)
        raw = raw.drop_duplicates(["security_id","factor_effective_date"],keep="last")
        raw["factor_source"] = "ods_dps_target."+("qt_adjustingfactor" if name=="adjusting_factor"
                                                   else "lc_stibadjustingfactor")
        raw["factor_source_through"] = raw.factor_effective_date.max()
        out.append(raw)
    return pd.concat(out,ignore_index=True) if out else pd.DataFrame()


def attach_adjustment(panel, factors):
    cols = ["adjustment_factor","adjustment_effective_date","factor_source","factor_source_through"]
    if not factors.empty:
        right = factors.assign(adjustment_effective_date=factors.factor_effective_date)
        panel[cols] = asof_values(panel,right,"security_id","factor_effective_date",cols)
    else:
        for k in cols:
            panel[k] = pd.NaT if k.endswith(("date","through")) else None
    countable = panel.trade_date.le(pd.to_datetime(panel["factor_source_through"]))
    panel["adjustment_factor"] = pd.to_numeric(panel.adjustment_factor,errors="coerce").where(countable)
    panel["adjustment_status"] = np.where(countable,"available",
        np.where(panel.factor_source.notna(),"source_not_updated","no_observed_factor"))
    for field in ("open","high","low","close"):
        panel[field+"_back_adjusted"] = panel[field] * panel.adjustment_factor
    return panel


FINANCIAL_FIELDS = {
    "income": ("OperatingRevenue","TotalOperatingRevenue","OperatingCost","OperatingProfit",
               "NetProfit","NPParentCompanyOwners"),
    "balance": ("TotalAssets","TotalLiability","TotalShareholderEquity","SECParentCompanyOwners",
                "CashEquivalents","Inventories","AccountReceivable"),
    "cashflow": ("NetOperateCashFlow","NetInvestCashFlow","NetFinanceCashFlow","FixIntanOtherAssetAcquiCash"),
    "fundamental_main": ("OperatingReenue","NPFromParentCompanyOwners","NetProfitCut","ROE"),
    "fundamental_derived": ("NetDebt","OperatingRevenueTTM","NetProfitTTM","NPParentCompanyOwnersTTM",
                            "NPDeductNonRecurringPL","GrossProfit","GrossProfitTTM","NetOperateCashFlowTTM"),
    "forecast": ("ForcastType","EProfitFloor","EProfitCeiling","EGrowthRateFloor","EGrowthRateCeiling"),
}


def financial_events(name, values):
    current = read(name,"all",["CompanyCode","EndDate","InfoPublDate","IfMerged","ID",
                  "UpdateTime","InsertTime","JSID",*values],["EndDate","InfoPublDate","UpdateTime","InsertTime"])
    if current.empty:
        return current
    current = current.rename(columns={"CompanyCode":"company_id","EndDate":"report_period",
                                      "InfoPublDate":"disclosure_date"})
    current["disclosure_date"] = current.disclosure_date.dt.normalize()
    current["report_period"] = current.report_period.dt.normalize()
    current = current[current.disclosure_date.dt.year.ge(1980) & current.report_period.dt.year.ge(1980)]
    if "IfMerged" in current:
        current = current[pd.to_numeric(current.IfMerged,errors="coerce").eq(1)]
    # Same-date revisions without independently timestamped disclosure use the earliest saved version.
    order = ["company_id","disclosure_date","report_period"] + [x for x in ("UpdateTime","InsertTime","JSID","ID") if x in current]
    keys = ["company_id","disclosure_date","report_period"]
    current = current.sort_values(order,na_position="last").drop_duplicates(keys,keep="first")
    current = current[current.groupby("company_id")["report_period"].cummax().eq(current.report_period)]
    current = current.drop_duplicates(["company_id","disclosure_date"],keep="last")
    current["available_after"] = current.disclosure_date + pd.Timedelta(days=1)
    number(current,values)
    return current


def attach_financial(panel, events, name):
    if events.empty:
        return panel
    values = FINANCIAL_FIELDS[name]
    fields = ["report_period","disclosure_date",*values]
    bounded = asof_values(panel,events,"company_id","available_after",fields)
    for col in fields:
        panel[name+"_"+col] = bounded[col]
    if name == "income":
        revenue = panel.income_OperatingRevenue.where(panel.income_OperatingRevenue.gt(0))
        panel["income_gross_margin_derived"] = (revenue - panel.income_OperatingCost) / revenue
    return panel


def st_history():
    columns = ["InnerCode","SpecialTradeType","SpecialTradeTime","InfoPublDate","XGRQ","JSID"]
    d = read("st_events","all",columns,["SpecialTradeTime","InfoPublDate","XGRQ"])
    if d.empty:
        return d
    d = d.rename(columns={"InnerCode":"security_id","SpecialTradeTime":"st_effective_date"})
    d["st_effective_date"] = d.st_effective_date.dt.normalize()
    d = d[d.st_effective_date.dt.year.ge(1980) & d.st_effective_date.ge(d.InfoPublDate.dt.normalize())]
    d = d.sort_values(["XGRQ","JSID"]).drop_duplicates(["security_id","st_effective_date"],keep="last")
    d["st_coverage_end"] = d.st_effective_date.max()
    # The withdrawal codes can remove one warning while leaving another in place.
    d["is_st"] = d.SpecialTradeType.map({1:True,5:True,7:True,8:True}).astype("boolean")
    return d


def attach_st(panel, events):
    cols = ["is_st","st_coverage_end"]
    if not events.empty:
        panel[cols] = asof_values(panel,events,"security_id","st_effective_date",cols)
        panel["is_st"] = panel.is_st.where(panel.trade_date.le(panel.st_coverage_end)).astype("boolean")
    else:
        panel["is_st"] = pd.Series(pd.NA,index=panel.index,dtype="boolean")
        panel["st_coverage_end"] = pd.NaT
    return panel


def float_history():
    cols = ["InnerCode","ChangeDate","InfoPublDate","UpdateTime","JSID","FreeFloats","FreeFloatRatio"]
    d = read("free_float","all",cols,["ChangeDate","InfoPublDate","UpdateTime"])
    d = d.rename(columns={"InnerCode":"security_id","ChangeDate":"float_effective_date",
                          "InfoPublDate":"float_disclosure_date","FreeFloats":"free_float_shares",
                          "FreeFloatRatio":"free_float_ratio_raw"})
    if d.empty:
        return d
    d = d[d.float_disclosure_date.dt.year.ge(1980) & d.float_effective_date.dt.year.ge(1980)].copy()
    d["float_available_after"] = d.float_disclosure_date.dt.normalize() + pd.Timedelta(days=1)
    d["float_available_after"] = d["float_available_after"].where(
        d["float_available_after"].gt(d["float_effective_date"]),d["float_effective_date"])
    number(d,["free_float_shares","free_float_ratio_raw"])
    keys = ["security_id","float_available_after"]
    return d.sort_values([*keys,"float_effective_date","UpdateTime","JSID"]).drop_duplicates(keys,keep="last")


def attach_float(panel, data):
    fields = ["free_float_shares","free_float_ratio_raw","float_effective_date","float_disclosure_date"]
    matching = asof_values(panel,data,"security_id","float_available_after",fields)
    for field in fields:
        panel[field] = matching[field]
    panel["free_float_mv_derived"] = panel.close * pd.to_numeric(panel.free_float_shares,errors="coerce")
    return panel


def store_panel(frame, dest):
    frame = frame.sort_values(["trade_date","code"])
    if frame.duplicated(["trade_date","code"]).any() or frame.code.isna().any():
        raise ValueError(f"Membership keys failed for {dest}")
    frame["trade_date"] = frame.trade_date.dt.date
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage = dest.with_suffix(".building")
    frame.to_parquet(stage,index=False)
    result = pq.ParquetFile(stage)
    if str(result.schema_arrow.field("trade_date").type) != "date32[day]" or result.metadata.num_rows != len(frame):
        raise ValueError(f"Output date type or row count failed for {dest}")
    result.close()
    stage.replace(dest)


def field_gap_reason(key, rows):
    if key in ("adjustment_factor","close_back_adjusted"):
        return rows.adjustment_status
    if key in ("limit_up_price","limit_down_price"):
        return "no_verified_price_limit"
    if key == "is_st":
        return "no_verified_st_status"
    if key == "volume_ratio_5d":
        return "missing_or_zero_volume_in_baseline"
    if key in RESEARCH_FIELDS["valuation"][2].values():
        dated = rows.valuation_trading_date.notna() | rows.valuation_legacy_trading_date.notna()
        return dated.map({True:"source_row_has_no_field_value",False:"source_no_record"})
    if key.startswith(tuple(name+"_" for name in FINANCIAL_FIELDS)):
        return "no_point_in_time_field_value"
    return rows.quote_status.where(rows.quote_status.ne("matched"),"source_row_has_no_field_value")


def main():
    expected = {"csi300":300,"csi500":500}
    annual, daily, missing, missing_ids, overlaps, field_cover = [], [], [], [], [], []
    target_samples = {}
    target_gaps = []
    factors = load_adjustments()
    fundamentals = {k:financial_events(k,v) for k,v in FINANCIAL_FIELDS.items()}
    st_events = st_history()
    share_events = float_history()
    dates = pd.read_parquet(STORE/"calendar_daily.parquet",columns=["trade_date"])
    dates = pd.DatetimeIndex(pd.to_datetime(dates.trade_date)).sort_values()
    sessions = pd.Series(np.arange(len(dates)),index=dates)
    start = dates.searchsorted(pd.Timestamp(2015,1,1))
    seed = equity_quotes(2014)
    prior = seed.loc[seed.trade_date.ge(dates[max(0,start-5)]),["trade_date","security_id","volume"]]
    for year in range(2015,2027):
        parts = {}
        for pool, size in expected.items():
            base = pd.read_parquet(VAR/pool/"membership"/f"{year}.parquet")
            base["trade_date"] = pd.to_datetime(base["trade_date"])
            base["code"] = base["code"].astype("string")
            parts[pool] = base
        left, right = parts.values()
        common = left.merge(right,on=["trade_date","code"])
        overlaps.extend(common[["trade_date","code"]].astype(str).to_dict("records"))
        # Load each shared source shard once per year.
        both = pd.concat([d.assign(pool=name) for name,d in parts.items()],ignore_index=True)
        if len(common):
            raise ValueError(f"Cross-pool intersection detected in {year}, cannot use shared one-to-one join")
        full, prior = raw_panel(both, year, prior, sessions)
        for name in RESEARCH_FIELDS:
            full = attach_by_date(full,name,year)
        full = attach_adjustment(full,factors)
        full = attach_st(full,st_events)
        full = attach_float(full,share_events)
        for name,events in fundamentals.items():
            full = attach_financial(full,events,name)
        for pool, size in expected.items():
            data = full[full.pool.eq(pool)].drop(columns=["pool"]).copy()
            dest = VAR/pool/"daily"/f"{year}.parquet"
            store_panel(data,dest)
            sizes = data.groupby("trade_date").agg(constituents=("code","size"),
                matched_quotes=("quote_source","count"),known_id=("security_id","count"))
            sizes["expected"] = size
            sizes["pool"] = pool
            daily.extend(sizes.reset_index().assign(trade_date=lambda x:x.trade_date.astype(str)).to_dict("records"))
            noquote = data[data["quote_source"].isna()]
            missing.append(noquote[["trade_date","code","quote_status","security_id","quote_status_evidence"]].assign(pool=pool))
            missing_ids.append(data[data.security_id.isna()][["trade_date","code","membership_source"]].assign(pool=pool))
            annual.append({"pool":pool,"year":year,"trade_days":len(sizes),"constituents":len(data),
                           "min_per_day":int(sizes.constituents.min()),"max_per_day":int(sizes.constituents.max()),
                           "matched_quotes":int(data.quote_source.notna().sum()),"missing_quotes":len(noquote),
                           "missing_security_ids":int(data.security_id.isna().sum())})
            group = data[data.trade_date.dt.date.eq(TARGET)]
            if len(group):
                target_samples[pool] = {"constituents":len(group),"matched_quotes":int(group.quote_source.notna().sum()),
                    "source_counts":group.quote_source.fillna("missing").value_counts().to_dict(),
                    "missing":group.loc[group.quote_source.isna(),["code","quote_status"]].to_dict("records")}
            for key in [*PRICES,"vwap","turnover_ratio","volume_ratio_5d","trade_count","change_ratio","range_ratio","is_suspended",
                        "limit_up_price","limit_down_price","pe","pe_lyr","pe_ttm_excl","pb","ps","ps_ttm",
                        "pcf","pcf_ttm","dividend_yield_raw","total_mv_raw","float_mv_raw",
                        "adjustment_factor","close_back_adjusted","is_st","free_float_shares","free_float_mv_derived",
                        *(["income_gross_margin_derived"] if "income_gross_margin_derived" in data else []),
                        *(name+"_"+v for name,events in fundamentals.items() if not events.empty
                          for v in FINANCIAL_FIELDS[name])]:
                populated = int(data[key].notna().sum())
                on_target = int(group[key].notna().sum())
                field_cover.append({"pool":pool,"year":year,"field":key,"rows":len(data),
                                    "populated":populated,"coverage_pct":100*populated/len(data),
                                    "target_rows":len(group),"target_populated":on_target,
                                    "target_coverage_pct":100*on_target/len(group) if len(group) else None})
                if len(group):
                    cols = ["trade_date","code","security_id","quote_status","adjustment_status"]
                    empty = group[group[key].isna()]
                    gap = empty[cols].copy()
                    gap["field"] = key
                    gap["pool"] = pool
                    gap["gap_reason"] = field_gap_reason(key,empty)
                    target_gaps.append(gap)
        print(year, annual[-2:],flush=True)
    pd.DataFrame(annual).to_csv(AUDIT/"annual_coverage.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(daily).to_csv(AUDIT/"daily_coverage.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(field_cover).to_csv(AUDIT/"field_coverage.csv",index=False,encoding="utf-8-sig")
    pd.concat(missing,ignore_index=True).to_csv(AUDIT/"missing_quotes.csv",index=False,encoding="utf-8-sig")
    pd.concat(missing_ids,ignore_index=True).to_csv(AUDIT/"missing_security_ids.csv",index=False,encoding="utf-8-sig")
    if target_gaps:
        pd.concat(target_gaps,ignore_index=True).to_csv(AUDIT/"target_field_gaps.csv",index=False,encoding="utf-8-sig")
    save_json(AUDIT/"acceptance_summary.json",{
        "first":min(r["trade_date"] for r in daily),"last":max(r["trade_date"] for r in daily),
        "daily_count_failures":[r for r in daily if r["expected"]!=r["constituents"]],
        "overlaps":overlaps, "target_date":str(TARGET),"target":target_samples,"annual":annual})
    print("target",target_samples,flush=True)


if __name__ == "__main__":
    main()
