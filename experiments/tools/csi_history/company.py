"""Read-only company source inventory and resumable source extracts."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
from urllib.request import ProxyHandler, build_opener

import pandas as pd
import pyarrow.parquet as parquet

from official import save_json

VAR = Path(__file__).resolve().parents[3] / "var"
AUDIT = VAR / "csi_history_audit"
sys.path.insert(0, str(VAR.parent / "backend"))
from repositories.clickhouse import ClickHouseHTTPClient, resolve_settings
from repositories.mysql_store import MySQLSettings, connect

STOCK = re.compile(
    r"stock|secu|capita|index|quote|price|trading|adjust|dividend|share|financ|suspend|"
    r"valuation|balance|cashflow|income|holder|industry|sector|margin|event|performance|"
    r"restricted|institution|derivative|maindata|transact|trade|moneyflow|marketstatus", re.I)
PRIVATE = re.compile(r"account|login|permission|password|token|platform|audit|session|user|job|config|logs?", re.I)


def identifier(value):
    return "`" + value.replace("`", "``") + "`"


def literal(value):
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def client():
    return ClickHouseHTTPClient(resolve_settings(), opener=build_opener(ProxyHandler({})))


def redacted(exc):
    msg = str(exc)
    for name in ("QL_CH_PASSWORD", "QL_MYSQL_PASSWORD"):
        if os.environ.get(name):
            msg = msg.replace(os.environ[name], "<redacted>")
    return {"type": type(exc).__name__, "message": msg[:1600]}


def checked(statements, query):
    result = {}
    for name, statement in statements.items():
        try:
            result[name] = {"rows": query(statement)}
        except Exception as exc:
            result[name] = {"error": redacted(exc)}
    return result


def clickhouse_metadata():
    ch = client()
    first = checked({
        "connection": "SELECT 1 AS ok",
        "databases": "SELECT name,engine FROM system.databases ORDER BY name",
    }, ch.query)
    if "error" in first["connection"]:
        return first
    targets = [row["name"] for row in first["databases"].get("rows", [])]

    def inventory(db):
        filt = f"WHERE database={literal(db)}"
        return db, checked({
            "tables": "SELECT database,name,engine,comment,primary_key,sorting_key,partition_key,total_rows "
                      "FROM system.tables " + filt + " ORDER BY name",
            "columns": "SELECT database,table,name,type,position,comment,default_kind,is_in_primary_key,"
                       "is_in_sorting_key,is_in_partition_key FROM system.columns " + filt
                       + " ORDER BY table,position",
        }, ch.query)

    with ThreadPoolExecutor(max_workers=5) as pool:
        first["schemas"] = dict(pool.map(inventory, targets))
    return first


def mysql_metadata():
    result = {}
    try:
        prefix = "QL_MYSQL_"
        cfg = MySQLSettings(os.environ[prefix + "HOST"], int(os.getenv(prefix + "PORT", "3306")),
                            os.environ[prefix + "USER"], os.environ[prefix + "PASSWORD"],
                            "information_schema", "environment")
        with connect(cfg, with_database=False) as conn:
            with conn.cursor() as cur:
                def query(sql):
                    if not sql.lstrip().upper().startswith("SELECT "):
                        raise ValueError("MySQL metadata requires SELECT")
                    cur.execute(sql)
                    return list(cur.fetchall())

                result = checked({
                    "connection": "SELECT 1 AS ok",
                    "tables": "SELECT TABLE_SCHEMA,TABLE_NAME,TABLE_TYPE,ENGINE,TABLE_ROWS,TABLE_COMMENT "
                              "FROM information_schema.TABLES ORDER BY TABLE_SCHEMA,TABLE_NAME",
                    "columns": "SELECT TABLE_SCHEMA,TABLE_NAME,COLUMN_NAME,COLUMN_TYPE,ORDINAL_POSITION,"
                               "IS_NULLABLE,COLUMN_KEY,COLUMN_COMMENT FROM information_schema.COLUMNS "
                               "ORDER BY TABLE_SCHEMA,TABLE_NAME,ORDINAL_POSITION",
                    "indexes": "SELECT TABLE_SCHEMA,TABLE_NAME,INDEX_NAME,NON_UNIQUE,SEQ_IN_INDEX,COLUMN_NAME "
                               "FROM information_schema.STATISTICS ORDER BY TABLE_SCHEMA,TABLE_NAME,INDEX_NAME,SEQ_IN_INDEX",
                }, query)
    except Exception as exc:
        result["connection"] = {"error": redacted(exc)}
    return result


def inventory():
    with ThreadPoolExecutor(max_workers=2) as pool:
        clickhouse, mysql = pool.submit(clickhouse_metadata), pool.submit(mysql_metadata)
        data = {"captured_at": datetime.now().astimezone().isoformat(),
                "clickhouse": clickhouse.result(), "mysql": mysql.result()}
    (AUDIT / "database_inventory.json").parent.mkdir(parents=True, exist_ok=True)
    with (AUDIT / "database_inventory.json.tmp").open("w", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1, default=str)
    (AUDIT / "database_inventory.json.tmp").replace(AUDIT / "database_inventory.json")
    summary = {db: {key: len(obj.get("rows", [])) if "rows" in obj else obj.get("error")
                    for key, obj in tables.items()}
               for db, tables in data["clickhouse"].get("schemas", {}).items()}
    print(json.dumps({"clickhouse": summary,
                      "mysql": {k: len(v["rows"]) if "rows" in v else v.get("error")
                                for k,v in data["mysql"].items()}}, ensure_ascii=False), flush=True)


CORE = {
    "component_versions": """SELECT ID,IndexInnerCode,SecuInnerCode,InDate,OutDate,Flag,XGRQ,JSID,SecuMarket,
          count() AS identical_copies FROM ods_dps_target.lc_indexcomponent
          WHERE IndexInnerCode IN (3145,4978) GROUP BY ALL""",
    "security_dimension": """SELECT InnerCode,CompanyCode,SecuCode,SecuAbbr,SecuMarket,SecuCategory,
          ListedDate,ListedState,ListedSector,XGRQ,JSID
          FROM dwd.secumain WHERE SecuMarket IN (83,90,18) AND length(SecuCode)=6 GROUP BY ALL""",
    "calendar_exchange": """SELECT toDate(TradingDate) AS trade_date,SecuMarket,
          argMax(IfTradingDay,tuple(XGRQ,JSID)) AS trading
          FROM ods_dps_target.qt_tradingdaynew WHERE SecuMarket IN (83,90)
          AND TradingDate >= '2014-01-01' AND TradingDate < '2026-11-28'
          GROUP BY trade_date,SecuMarket ORDER BY trade_date,SecuMarket""",
    "calendar_daily": """SELECT DISTINCT toDate(timestamps) AS trade_date FROM dws.ll_stock_daily_sharing
          WHERE code IN ('600000','000001') AND category='stock'
          AND timestamps BETWEEN '2014-01-01' AND '2026-11-25' ORDER BY trade_date""",
    "cdr_main": """SELECT DISTINCT InnerCode, CompanyCode, SecuCode, SecuMarket, SecuCategory, ListedDate,
          SecuAbbr, XGRQ, JSID FROM ods_dps_target.secumain WHERE InnerCode=226037 OR SecuCode='689009'""",
    "price_overview": """SELECT category,min(timestamps) AS first,max(timestamps) AS last,
          countIf(startsWith(timestamps,'2026-11-25')) AS target_rows FROM dws.ll_stock_daily_sharing
          WHERE category IN ('stock','index') GROUP BY category""",
    "price_examples": """SELECT market_code,category,code,timestamps,open,high,low,close,ycp,vol,amount,
          ChangePCT,RangePCT,TurnoverRate,Ifsuspend FROM dws.ll_stock_daily_sharing
          WHERE category='stock' AND code IN ('000001','300114','302132','689009')
          AND (startsWith(timestamps,'2026-11-25') OR startsWith(timestamps,'2025-02-17'))
          LIMIT 20""",
}


def frame_file(name, result):
    if any("exception" in row for row in result):
        raise ValueError(next(row["exception"] for row in result if "exception" in row))
    output = AUDIT / "company" / f"{name}.parquet"
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(".pending")
    pd.DataFrame(result).to_parquet(pending, index=False)
    if parquet.read_metadata(pending).num_rows != len(result):
        raise ValueError(f"Unexpected row count for {name}")
    pending.replace(output)


def core():
    ch = client()
    samples = {"price_overview", "price_examples"}
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(ch.query, sql): name for name, sql in CORE.items()}
        status = {}
        for job in as_completed(jobs):
            name = jobs[job]
            try:
                rows = job.result()
                frame_file(name, rows)
                status[name] = {"rows": len(rows)}
                if name in samples:
                    status[name]["sample"] = rows
            except Exception as exc:
                status[name] = {"error": redacted(exc)}
            print(name, json.dumps(status[name], ensure_ascii=False), flush=True)
    save_json(AUDIT / "company" / "core_status.json", status)


def identities():
    from membership import INDEXES, snapshot

    directory = AUDIT / "company"
    components = pd.read_parquet(directory / "component_versions.parquet", columns=["SecuInnerCode"])
    dims = pd.read_parquet(directory / "security_dimension.parquet")
    inner_ids = sorted(set(components["SecuInnerCode"]) - set(dims["InnerCode"]))
    secus = ",".join(str(int(x)) for x in inner_ids)
    stmt = (
        "SELECT InnerCode,CompanyCode,SecuCode,SecuMarket,ListedDate,DelistingDate,"
        "argMax(SecuAbbr,UpdateTime) AS SecuAbbr,max(UpdateTime) AS XGRQ,max(JSID) AS JSID "
        "FROM ods_dps_target.secumainall WHERE (SecuCode='689009' OR InnerCode IN (" + secus + ")) "
        "GROUP BY InnerCode,CompanyCode,SecuCode,SecuMarket,ListedDate,DelistingDate")
    c = client()
    frame_file("security_missing", c.query(stmt))
    official_codes = set().union(*(set(snapshot(idx)[0]["code"]) for idx in INDEXES))
    known = set(dims["SecuCode"]) | {"689009"}
    need = ",".join(literal(x) for x in sorted(official_codes - known))
    stmt = (
        "SELECT DISTINCT InnerCode,CompanyCode,SecuCode,SecuAbbr,SecuMarket,SecuCategory,"
        "ListedDate,ListedState,ListedSector,XGRQ,JSID FROM ods_dps_target.secumain "
        "WHERE SecuMarket IN (83,90) AND SecuCode IN (" + need + ")")
    rows = c.query(stmt)
    frame_file("security_recent", rows)
    print(f"Historical unmatched security IDs queried: {len(inner_ids)}. Recent versions: {len(rows)}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["inventory","core","identities"])
    args = parser.parse_args()
    {"inventory": inventory, "core": core, "identities": identities}[args.command]()
