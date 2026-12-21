"""Fetch CSI's official price/total-return benchmark histories and weight snapshots."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import json
import sys

import pandas as pd

from company import AUDIT, VAR
from official import API, ROOT, OSS, archive_attachment, get, save, save_json
from membership import code, workbook

INDICES = {"000300": ("csi300", "price"), "H00300": ("csi300", "total_return"),
           "000905": ("csi500", "price"), "H00905": ("csi500", "total_return")}


def fetch(idx):
    url = API + "perf/index-perf"
    pool,kind = INDICES[idx]
    records, sources, errors = [], [], []
    for part, first, last in [("full","20140101","20261125")]:
        params = {"indexCode":idx,"startDate":first,"endDate":last}
        raw = ROOT/"benchmark"/idx/f"{part}.json"
        try:
            if not raw.exists():
                response = get(url, params=params)
                data = response.json()
                if str(data.get("code"))!="200" or not isinstance(data.get("data"),list):
                    raise ValueError(f"CSI response {data.get('code')} {data.get('msg')}")
                save(raw,response.content)
            data = json.loads(raw.read_bytes())
            records.extend(data["data"])
            sources.append({"partition":part,"file":str(raw.relative_to(ROOT)),
                            "url":url+"?"+"&".join(f"{k}={v}" for k,v in params.items()),"rows":len(data["data"])})
        except Exception as exc:
            errors.append({"partition":part,"error":str(exc)})
    if records:
        t=pd.DataFrame(records)
        col=next((x for x in ("tradeDate","tradeDateStr","date") if x in t),None)
        if col is None:
            raise ValueError(f"CSI index {idx} date field missing")
        t["trade_date"]=pd.to_datetime(t[col].astype(str),format="%Y%m%d",errors="coerce")
        t["trade_date"]=t.trade_date.fillna(pd.to_datetime(t[col],errors="coerce")).dt.date
        if t.trade_date.isna().any() or t.trade_date.duplicated().any():
            raise ValueError(f"CSI index {idx} dates missing or duplicated")
        t["index_code"]=idx
        calendar = set(pd.to_datetime(pd.read_parquet(AUDIT/"company"/"calendar_daily.parquet")["trade_date"]).dt.date)
        off_calendar = sorted(set(t.trade_date)-calendar)
        missing = sorted(calendar-set(t.trade_date))
        t = t[t.trade_date.isin(calendar)]
        dest=VAR/pool/"benchmark"/f"{kind}_official.parquet"
        dest.parent.mkdir(parents=True,exist_ok=True)
        temp=dest.with_suffix(".tmp")
        t.sort_values("trade_date").to_parquet(temp,index=False)
        temp.replace(dest)
        print(idx,len(t),min(t.trade_date),max(t.trade_date),len(errors),flush=True)
    save_json(ROOT/"benchmark"/idx/"manifest.json",{"sources":sources,"errors":errors,
               "off_calendar_dates":[str(d) for d in off_calendar] if records else [],
               "missing_exchange_dates":[str(d) for d in missing] if records else []})


def weights(idx):
    item = archive_attachment(ROOT/"weights",
        OSS+f"static/html/csindex/public/uploads/file/autofile/closeweight/{idx}closeweight.xls",
        f"{idx}closeweight.xls")
    p=ROOT/item["file"]
    _,rows=workbook(p.read_bytes(),".xls")[0]
    pool,_ = INDICES[idx]
    t=pd.DataFrame(rows[1:],columns=[str(x).strip() for x in rows[0]])
    dest=VAR/pool/"benchmark"/"weights_snapshot.parquet"
    dest.parent.mkdir(parents=True,exist_ok=True)
    temp=dest.with_suffix(".tmp")
    t.to_parquet(temp,index=False)
    temp.replace(dest)
    save_json(ROOT/"weights"/f"{idx}_closeweight.json",item)
    print(idx,"weights",len(t),t.iloc[0].to_dict(),flush=True)


if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(fetch,key) for key in INDICES]
        tasks.extend(pool.submit(weights,key) for key in ("000300","000905"))
        for f in tasks:
            f.result()
