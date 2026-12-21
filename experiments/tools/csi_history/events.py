"""Index the available disclosure timing of unflattened corporate/fundamental rows."""
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from assemble import RAWS
from extract import AUDIT, market_times
from official import save_json

FIELDS = {
    "income":"InfoPublDate","balance":"InfoPublDate","cashflow":"InfoPublDate",
    "fundamental_main":"InfoPublDate","fundamental_derived":"InfoPublDate",
    "forecast":"InfoPublDate","dividend_progress":"InfoPubDate","share_capital":"InfoPublDate",
    "free_float":"InfoPublDate","suspension":"InfoPublDate","st_events":"InfoPublDate",
    "unlock":"InfoPublDate","industry_exchange":"InfoPublDate","public_fund_holdings":"InfoPublDate",
    "public_fund_holdings_backup":"InfoPublDate",
    "research_holdings":"InfoPublDate","security_changes":"InfoPublDate",
    "market_events":"publish_time","company_events":"InfoPublDate","major_shareholders":"InfoPublDate",
}


def build():
    input_dates = pd.read_parquet(AUDIT/"company"/"calendar_daily.parquet")
    sessions = pd.to_datetime(input_dates.trade_date).sort_values().to_numpy(dtype="datetime64[ns]")
    root = AUDIT/"company"/"point_in_time"
    root.mkdir(parents=True,exist_ok=True)
    manifest = {}
    for name,disclosure in FIELDS.items():
        source = next((RAWS/name/f"{p}.parquet" for p in ("all","focused","recent","target")
                       if (RAWS/name/f"{p}.parquet").exists()),None)
        if source is None:
            continue
        with pq.ParquetFile(source) as f:
            cols = [x for x in ["ID","id","InnerCode","CompanyCode","StockInnerCode","stocks",disclosure]
                    if x in f.schema_arrow.names]
            if disclosure not in cols:
                continue
            seen, data = 0, []
            for batch in f.iter_batches(columns=cols):
                raw = market_times(batch.column(batch.schema.get_field_index(disclosure)))
                d = batch.to_pandas().drop(columns=disclosure)
                days = raw.dt.normalize().to_numpy(dtype="datetime64[ns]")
                index = np.searchsorted(sessions, days, side="right")
                valid = (days >= sessions[0]) & (index < len(sessions))
                dates = np.full(len(days), np.datetime64("NaT"),dtype="datetime64[ns]")
                dates[valid] = sessions[index[valid]]
                d["raw_row"] = np.arange(seen,seen+len(d),dtype="int64")
                d["source_disclosure_time"] = raw.where(raw.dt.year.ge(1980))
                d["disclosure_date"] = raw.where(raw.dt.year.ge(1980)).dt.date
                d["available_trade_date"] = pd.Series(dates).dt.date
                seen+=len(d)
                data.append(d)
        if not data:
            continue
        result = pd.concat(data,ignore_index=True)
        path = root/f"{name}.parquet"
        pending = path.with_suffix(".tmp")
        result.to_parquet(pending,index=False)
        assert pq.read_metadata(pending).num_rows==seen
        pending.replace(path)
        manifest[name] = {
            "raw_source": str(source.relative_to(AUDIT)), "file":str(path.relative_to(AUDIT)),
            "indexed_rows":seen,"known_usable_day":int(result.available_trade_date.notna().sum()),
            "point_in_time_rule":"source clock is Asia/Shanghai; available on the first session strictly after disclosure date",
            "raw_row_number_is_zero_based":True}
    save_json(root/"manifest.json",manifest)
    print(f"Disclosure timing mapped for {len(manifest)} sources.",flush=True)


if __name__=="__main__":
    build()
