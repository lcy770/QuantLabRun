"""Verify delivered panel keys, target-day records and independent index data."""
from datetime import date
from pathlib import Path
import json
import math

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from assemble import equity_quotes, read
from extract import AUDIT, TARGET, VAR
from membership import INDEXES, snapshot
from official import ROOT, save_json


def checks():
    pools = {}
    calendar = pd.read_parquet(AUDIT/"company"/"calendar_daily.parquet")
    sessions = set(pd.to_datetime(calendar.trade_date).dt.date)
    expected = {d for d in sessions if date(2015,1,1)<=d<=TARGET}
    prices = read("benchmark_price","all",["InnerCode","TradingDay","ClosePrice"],["TradingDay"])
    prices["trade_date"] = prices.TradingDay.dt.date
    prices["InnerCode"] = prices.InnerCode.astype(str)
    price_closes = prices.drop_duplicates(["trade_date","InnerCode"]).set_index(["InnerCode","trade_date"]).ClosePrice
    for idx,(inner,pool,count) in INDEXES.items():
        all_dates = set()
        verification = {"rows":0,"partitions":0,"known_security_ids":0,"validated_disclosure_alignments":0}
        reference_schema = None
        for year in range(2015,2027):
            dest = VAR/pool/"daily"/f"{year}.parquet"
            f=pq.ParquetFile(dest)
            schema = f.schema_arrow.remove_metadata()
            assert schema.field("trade_date").type==pa.date32()
            assert reference_schema is None or schema.names==reference_schema.names
            reference_schema = schema
            d=pd.read_parquet(dest,columns=[
                "trade_date","code","security_id","company_id","close","quote_source","high","low"])
            m=pd.read_parquet(VAR/pool/"membership"/f"{year}.parquet",columns=["trade_date","code"])
            assert not d.duplicated(["trade_date","code"]).any()
            assert d.code.str.fullmatch(r"[0-9]{6}").all()
            assert d.security_id.notna().all() and d.company_id.notna().all()
            assert (d.groupby("trade_date").size()==count).all()
            assert d[["trade_date","code"]].reset_index(drop=True).equals(
                m.assign(code=m.code.astype(d.code.dtype)).reset_index(drop=True))
            assert d.trade_date.map(lambda x:x.year==year).all()
            disclosures = [key for key in schema.names if key.endswith("_disclosure_date")]
            asof = pd.read_parquet(dest,columns=disclosures)
            market_day = pd.to_datetime(d.trade_date)
            for field in disclosures:
                available = asof[field].notna()
                assert (pd.to_datetime(asof.loc[available,field]) < market_day[available]).all()
                verification["validated_disclosure_alignments"] += int(available.sum())
            verification["rows"]+=len(d)
            verification["partitions"]+=1
            verification["known_security_ids"]+=int(d.security_id.notna().sum())
            all_dates.update(d.trade_date)
            if year==2026:
                t=d[d.trade_date.eq(TARGET)]
                assert len(t)==count and t.close.notna().all()
                official,_=snapshot(idx)
                assert set(t.code)==set(official.code)
                verification["target_price_rows"]=int(t.quote_source.notna().sum())
                verification["target_company_price_close"] = float(price_closes.loc[(str(inner),TARGET)])
        assert all_dates==expected
        verification["trading_days"]=len(all_dates)
        for label in ("price","total_return"):
            official=pd.read_parquet(VAR/pool/"benchmark"/f"{label}_official.parquet")
            assert official.trade_date.is_unique and set(official.trade_date)==sessions
            value=float(official.loc[official.trade_date.eq(TARGET),"close"].iloc[0])
            verification[label+"_official_close"]=value
            if label=="price":
                assert abs(value-verification["target_company_price_close"])<0.011
        pools[pool]=verification
    for year in range(2015,2027):
        a,b=(pd.read_parquet(VAR/p/"daily"/f"{year}.parquet",columns=["trade_date","code"])
             for p in ("csi300","csi500"))
        assert a.merge(b,on=["trade_date","code"]).empty
    csi500=pd.read_parquet(VAR/"csi500"/"daily"/"2026.parquet",
                         columns=["trade_date","code","security_id","close","volume","amount","quote_source",
                                  "volume_ratio_5d"])
    cdr=csi500[csi500.trade_date.eq(TARGET)&csi500.code.eq("689009")].iloc[0]
    assert (cdr.security_id,cdr.close,int(cdr.volume),int(cdr.amount))==(226037,32.0,8139936,264476144)
    cdr_source = equity_quotes(2026, "cdr")
    last_five = sorted(d for d in sessions if d < TARGET)[-5:]
    previous = cdr_source[cdr_source.trade_date.dt.date.isin(last_five) & cdr_source.security_id.eq(226037)]
    assert len(previous) == 5 and math.isclose(cdr.volume_ratio_5d,cdr.volume/previous.volume.mean())
    old=pd.read_parquet(VAR/"csi500"/"membership"/"2025.parquet")
    change=old[old.security_id.eq(11219)].set_index("trade_date").code
    assert change.loc[date(2025,2,14)]=="300114"
    assert change.loc[date(2025,2,17)]=="302132"
    valuation_fields = ["PE","PB","PS","PCF","TotalMV","NegotiableMV"]
    left = read("valuation","target",["InnerCode","data_time",*valuation_fields],["data_time"])
    right = read("valuation_legacy","target",["InnerCode","TradingDay","UpdateTime","JSID",*valuation_fields],
                 ["TradingDay","UpdateTime"])
    valuation = {}
    if len(left) and len(right):
        for raw in (left,right):
            raw["InnerCode"] = pd.to_numeric(raw.InnerCode,errors="coerce")
        l = left.dropna(subset=["InnerCode"]).drop_duplicates("InnerCode",keep=False)
        r = right.sort_values(["UpdateTime","JSID"]).drop_duplicates("InnerCode",keep="last")
        joined = l.merge(r,on="InnerCode",suffixes=("_main","_secondary"),validate="one_to_one")
        valuation = {"joint_security_ids":len(joined),"fields":{}}
        for k in valuation_fields:
            a,b=(pd.to_numeric(joined[k+suffix],errors="coerce") for suffix in ("_main","_secondary"))
            both=a.notna() & b.notna()
            differences = joined.loc[both & a.ne(b),"InnerCode"].tolist()
            valuation["fields"][k]={
                "both_nonempty":int(both.sum()),"equal_at_saved_precision":int((both & a.eq(b)).sum()),
                "different_security_ids":differences}
    save_json(AUDIT/"verification.json",{"pools":pools,"cross_pool_overlaps":0,
        "target":str(TARGET),"corporate_code_change":"verified","volume_ratio_target_689009":"verified",
        "valuation_source_comparison":valuation})
    print(json.dumps(pools,ensure_ascii=False),flush=True)


if __name__=="__main__":
    checks()
