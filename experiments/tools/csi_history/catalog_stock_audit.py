"""Bounded read-only stock-source profiling across the company catalog."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json

import pandas as pd

from company import AUDIT, PRIVATE, STOCK, client, identifier, redacted
from extract import TARGET, VAR, array_value
from official import save_json

IDENTITIES = {
    "security_id": ("stockinnercode", "secuinnercode", "innercode", "security_id", "secu_inner_code"),
    "code": ("stock_code", "stockcode", "secucode", "securityid", "secu_code", "code", "symbol", "stocks"),
    "company_id": ("companycode", "company_id", "company_code"),
}
DATE_FIELDS = (
    "tradingday", "tradedate", "trade_date", "trading_date", "tradingdate", "timestamps",
    "quote_date", "valuedate", "data_time", "infopubldate", "infopubdate", "publish_time",
    "publish_date", "exdividate", "indate", "changedate", "suspenddate", "specialtradetime",
    "enddate", "report_date", "reportdate", "listeddate", "statdate", "date_time",
)
UNIT_WORDS = ("单位", "千元", "万元", "份", "元", "百分比", "百万", "volume", "yuan", "cny")
LIMITS = "SETTINGS max_execution_time=7, max_threads=1, max_bytes_to_read=536870912"


def pool_ids(pool):
    frames = (
        pd.read_parquet(path, columns=list(IDENTITIES))
        for path in sorted((VAR / pool / "membership").glob("*.parquet"))
    )
    frame = pd.concat(frames, ignore_index=True)
    return {field: set(frame[field].dropna().astype(str)) for field in IDENTITIES}


def audit():
    inventory = json.loads((AUDIT / "database_inventory.json").read_bytes())["clickhouse"]["schemas"]
    pool_codes = {pool: pool_ids(pool) for pool in ("csi300", "csi500")}
    jobs = []
    result = {}
    for db, source in inventory.items():
        if db.lower() in {"system", "information_schema", "mysql_sync"}:
            continue
        by_table = {}
        for field in source["columns"].get("rows", []):
            by_table.setdefault(field["table"], {})[field["name"].lower()] = field
        for table in source["tables"].get("rows", []):
            name = table["name"]
            if not STOCK.search(name) or PRIVATE.search(name):
                continue
            fields = by_table.get(name, {})
            identity = next(((role, fields[key]) for role, options in IDENTITIES.items()
                             for key in options if key in fields), None)
            day = next((fields[key] for key in DATE_FIELDS if key in fields), None)
            key = f"{db}.{name}"
            entry = {"engine": table["engine"], "primary_key": table["primary_key"],
                     "measured_grain": "identity and observation date",
                     "units_from_column_metadata": {f["name"]: f["comment"] for f in fields.values()
                         if any(word in (f["comment"] or "").lower() for word in UNIT_WORDS)}}
            if identity is None or day is None:
                entry["status"] = "stock_related_identity_or_observation_date_unresolved"
                result[key] = entry
                continue
            jobs.append((key, db, name, entry, identity, day))

    ch = client()

    def inspect(job):
        name, db, table, entry, (role, identity), day = job
        key = identifier(identity["name"])
        time = identifier(day["name"])
        business_day = f"toDateOrNull({time})" if "String" in day["type"] else f"toDate({time})"
        qualified = f"{identifier(db)}.{identifier(table)}"
        contains = {p: f"{key} IN ({array_value(ids[role], identity['type'])})" for p, ids in pool_codes.items()}
        where = f"({contains['csi300']} OR {contains['csi500']})"
        counts = ",".join(f"countIf({c}) AS {p}_rows,uniqExactIf({key},{c}) AS {p}_identities"
                          for p, c in contains.items())
        bounds = (f"SELECT minIf({business_day},{business_day}>='1980-01-01') AS first,"
                  f"max({business_day}) AS last,countIf({business_day}='{TARGET}') AS target_rows,{counts} "
                  f"FROM {qualified} WHERE {where} {LIMITS}")
        sample = (f"SELECT {key} AS security_key,{time} AS source_time,{business_day} AS business_day "
                  f"FROM {qualified} WHERE {where} LIMIT 500 {LIMITS}")
        entry.update(identity_field=identity["name"], identity_role=role, date_field=day["name"],
                     bounds_sql=bounds, sample_sql=sample)
        for part, sql in (("bounds", bounds), ("sample", sample)):
            try:
                rows = ch.query(sql)
                if any("exception" in row for row in rows):
                    raise ValueError(next(row["exception"] for row in rows if "exception" in row))
                if part == "sample":
                    groups = {(r["security_key"], r["business_day"]) for r in rows}
                    entry["sample_repeated_identity_days"] = len(rows) - len(groups)
                    entry["sample_rows_checked"] = len(rows)
                    rows = rows[:5]
                entry[part] = rows
            except Exception as exc:
                entry[part + "_error"] = redacted(exc)
        entry["status"] = "bounded_query_failed" if "bounds_error" in entry else "read_only_profile_measured"
        return name, entry

    dest = AUDIT / "database_stock_catalog_checks.json"
    save_json(dest, result)
    with ThreadPoolExecutor(max_workers=4) as workers:
        futures = [workers.submit(inspect, job) for job in jobs]
        for completed, future in enumerate(as_completed(futures), start=1):
            key, entry = future.result()
            result[key] = entry
            if completed % 15 == 0:
                save_json(dest, result)
                print(f"Stock catalog profiles saved: {completed}/{len(jobs)}", flush=True)
    save_json(dest, result)
    print(f"Stock catalog profiles complete: {len(jobs)} queries, {len(result)-len(jobs)} unresolved metadata entries",
          flush=True)


if __name__ == "__main__":
    audit()
