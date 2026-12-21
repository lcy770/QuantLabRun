"""Characterize the shortlisted stock sources without sampling unrelated business tables."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import re

from company import AUDIT, client, identifier, redacted
from extract import RESEARCH, array_value, schema, universe
from official import save_json

DF = {
    "price_primary": ("dws.ll_stock_daily_sharing","timestamps","code","code"),
    "price_exchange_raw": ("ods_stock.ll_stock_daily_sharing","timestamps","code","code"),
    "price_secondary": ("dwd.dailyquote","TradingDay","InnerCode","security_id"),
    "price_secondary_ods": ("ods_dps_target.qt_dailyquote","TradingDay","InnerCode","security_id"),
    "price_cdr": ("ods_dps_target.lc_stibdailyquote","TradingDay","InnerCode","security_id"),
    **RESEARCH,
}


def main():
    ids, types, ch = universe(), schema(), client()
    path = AUDIT/"database_stock_profiles.json"
    out = {}

    def one(job):
        name,(table,day,key,kind) = job
        if not {key,day} <= types.get(table,{}).keys():
            return name,{"source":table,"error":"Selected identity/date fields not found"}
        fields=types[table]
        sample_cols = [key,day]
        sample_cols.extend(x for x in ("ID","JSID","UpdateTime","XGRQ","SecuMarket","category") if x in fields)
        listed = array_value(ids[kind],fields[key])
        filt = f"WHERE {identifier(key)} IN ({listed})"
        if name in {"price_primary","price_exchange_raw"}:
            filt += " AND category='stock'"
        base = f"FROM {table} {filt}"
        ds=f"toDateOrNull({identifier(day)})" if fields[day]=="String" else f"toDate({identifier(day)})"
        bounds = (
            f"SELECT minIf({ds},{ds}>='1980-01-01') AS first,max({ds}) AS latest,count() AS matched_rows,"
            f"uniqExact({identifier(key)}) AS matched_identities,"
            f"countIf({ds}='2026-11-25') AS target_rows,"
            f"uniqExactIf({identifier(key)},{ds}='2026-11-25') AS target_identities "
            f"{base} SETTINGS max_threads=2, max_block_size=8192")
        target = (
            f"SELECT {','.join(identifier(x) for x in sample_cols)} {base} AND {ds}='2026-11-25' LIMIT 5")
        result={"source":table,"date_field":day,"identity_field":key,"bounds_sql":bounds,"sample_sql":target}
        for code,sql in (("profile",bounds),("target_sample",target)):
            try:
                answer=ch.query(sql)
                if any("exception" in row for row in answer):
                    raise ValueError(next(x["exception"] for x in answer if "exception" in x))
                result[code]=answer
            except Exception as exc:
                result[code+"_error"]=redacted(exc)
        return name,result

    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs={pool.submit(one,x) for x in DF.items()}
        for f in as_completed(jobs):
            name,status=f.result()
            out[name]=status
            save_json(path,out)
            print(name,status.get("profile") or status.get("profile_error") or status["error"],flush=True)


if __name__=="__main__":
    main()
