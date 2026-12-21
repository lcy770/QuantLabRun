"""Reconcile dated CSI changes and expand verified source intervals to exchange sessions."""
from datetime import date, datetime
from html import unescape
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

import pandas as pd

from company import AUDIT, VAR
from official import ROOT as OFFICIAL, save_json

from openpyxl import load_workbook
from pypdf import PdfReader
from xlrd import open_workbook

START = pd.Timestamp("2015-01-01")
END = pd.Timestamp("2026-11-25")
INDEXES = {"000300": (3145, "csi300", 300), "000905": (4978, "csi500", 500)}
CONDITIONAL = {
    4718: ("2017-01-18", "https://www.szse.cn/aboutus/trends/news/t20170118_518883.html"),
    12524: ("2019-01-18", "https://www.sse.com.cn/assortment/stock/list/info/company/index.shtml?COMPANY_CODE=601598"),
    13420: ("2021-09-28", "https://www.sse.com.cn/disclosure/announcement/listing/ipo/c/c_20210927_83094980.shtml"),
    15546: ("2025-03-04", "https://www.sse.com.cn/disclosure/announcement/listing/stock/c/c_20250226_10773005.shtml"),
    1006022: ("2025-09-05", "https://www.sse.com.cn/disclosure/announcement/listing/stock/c/c_20250829_10790128.shtml"),
    3006227: ("2026-10-19", "https://static.cninfo.com.cn/finalpage/2026-10-27/1225627352.PDF"),
}
CODE_CHANGE = "https://static.cninfo.com.cn/finalpage/2025-02-15/1222544408.PDF"
HOLIDAY_SOURCE = "https://www.sse.com.cn/disclosure/dealinstruc/closed/c/c_20251222_10802510.shtml"
HOLIDAY_DATES = pd.DatetimeIndex(pd.to_datetime(["2026-02-23", "2026-05-04", "2026-05-05"]))


def code(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = str(int(value)) if value == int(value) else str(value)
    else:
        value = str(value or "").strip()
    return value.zfill(6) if re.fullmatch("[0-9]{1,6}", value) else None


def workbook(data, suffix):
    if suffix == ".xls":
        book = open_workbook(file_contents=data)
        return [(sheet.name, [sheet.row_values(i) for i in range(sheet.nrows)]) for sheet in book.sheets()]
    with BytesIO(data) as stream:
        book = load_workbook(stream, read_only=True, data_only=True)
        try:
            return [(sheet.title, list(sheet.values)) for sheet in book]
        finally:
            book.close()


def result():
    return {idx: {"out": set(), "in": set()} for idx in INDEXES}


def index_name(text):
    text = re.sub(r"\s+", "", text)
    if re.search(r"沪深300(?:指数|样本|$)", text):
        return "000300"
    if re.search(r"中证500(?:指数|样本|$)", text):
        return "000905"
    return None


def excel_changes(data, suffix):
    output = result()
    for name, rows in workbook(data, suffix):
        mode = "out" if "调出" in name else "in" if "调入" in name else None
        split = None
        previous = None
        for row in rows:
            if not row:
                continue
            if split is None:
                for n, value in enumerate(row):
                    if "调入" in str(value or ""):
                        split = n
                        break
            first = code(row[0])
            idx = first if first in INDEXES else index_name(str(row[1])) if len(row) > 1 else None
            if first:
                previous = idx
            elif not row[0]:
                idx = previous
            if idx not in INDEXES or len(row) < 3:
                continue
            if mode:
                if val := code(row[2]):
                    output[idx][mode].add(val)
            elif split and split >= 3:
                for direction, values in (("out", row[2:split]), ("in", row[split:])):
                    output[idx][direction].update(z for v in values if (z := code(v)))
    return output


def pdf_changes(data):
    output = result()
    active = None
    for page in PdfReader(BytesIO(data)).pages:
        for line in page.extract_text(extraction_mode="layout").splitlines():
            fixed = re.sub(r"\s+", "", line)
            if ("指数样本调整名单" in fixed or "指数成份股调整名单" in fixed
                    or ("指数" in fixed and "备选名单" in fixed)):
                active = None if "备选" in fixed else index_name(fixed)
                continue
            if active and line.strip().startswith(("备选", "附表")):
                active = None
            if active:
                values = re.findall(r"(?<!\d)[036][0-9]{5}(?!\d)", line)
                if len(values) == 2:
                    output[active]["out"].add(values[0])
                    output[active]["in"].add(values[1])
    return output


def merge_changes(output, extra):
    for idx in INDEXES:
        for side in ("out", "in"):
            output[idx][side].update(extra[idx][side])


def parse_file(data, suffix):
    if suffix in (".xls", ".xlsx"):
        return excel_changes(data, suffix)
    if suffix == ".pdf":
        return pdf_changes(data)
    if suffix == ".zip":
        output = result()
        with ZipFile(BytesIO(data)) as archive:
            for info in archive.infolist():
                ext = Path(info.filename).suffix.lower()
                if ext in (".xls", ".xlsx", ".pdf") and info.file_size <= 30_000_000:
                    merge_changes(output, parse_file(archive.read(info), ext))
        return output
    raise ValueError(f"Attachment format requires separate review: {suffix}")


def date_rules(text, notice_id, sessions):
    if notice_id in CONDITIONAL:
        stamp, url = CONDITIONAL[notice_id]
        rule = "exchange_listing" if notice_id in (12524,13420) else "exchange_delisting"
        return pd.Timestamp(stamp), rule, url
    dates = r"(20\d\d)\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日"
    for regexp, method in (
        (dates + r"\s*(?:收市|收盘|闭市)后.{0,15}(?:生效|调整)", "next_trading_day"),
        (dates + r"\s*(?:起|开市起|开盘起)?\s*(?:正式)?生效", "effective_day"),
        (dates + r"\s*(?:起|开市起|开盘起)?\s*(?:正式)?(?:实施|执行)", "effective_day"),
        (r"于" + dates + r"\s*调整", "effective_day"),
        (r"(?:自|于)" + dates + r"\s*(?:起|对).{0,60}(?:调整|调入|调出)", "effective_day"),
    ):
        match = re.search(regexp, text)
        if not match:
            continue
        stamp = pd.Timestamp(date(*map(int, match.groups())))
        if method == "next_trading_day":
            later = sessions[sessions > stamp]
            return (later[0] if len(later) else None), method, None
        return stamp, method, None
    return None, None, None


def parse_notices(sessions):
    events, reviews = [], []
    for m in sorted((OFFICIAL / "notices").glob("*/manifest.json")):
        manifest = json.loads(m.read_bytes())
        notice_id = int(manifest["id"])
        doc = json.loads(m.with_name("response.json").read_bytes())["data"]
        body = unescape(re.sub(r"<[^>]+>", "", doc["content"] or ""))
        output, parsed, errors = result(), [], list(manifest["errors"])
        for attachment in manifest["attachments"]:
            p = OFFICIAL / attachment["file"]
            try:
                changes = parse_file(p.read_bytes(), p.suffix)
                if any(codes for sides in changes.values() for codes in sides.values()):
                    parsed.append(attachment["file"])
                merge_changes(output, changes)
            except Exception as exc:
                errors.append({"file": attachment["file"], "error": str(exc)[:500]})
        stamp, rule, date_url = date_rules(body, notice_id, sessions)
        for idx, sides in output.items():
            if not sides["out"] and not sides["in"]:
                continue
            declared = re.search(("沪深" if idx == "000300" else "中证") +
                                 ("300" if idx == "000300" else "500") + r"指数更换(\d+)只", body)
            if declared and (len(sides["out"]), len(sides["in"])) != (int(declared[1]),)*2:
                errors.append({"index": idx, "error": "parsed counts differ from announced count"})
                continue
            events.append({
                "index": idx, "id": notice_id, "title": doc["title"], "publication": doc["publishDate"],
                "effective": stamp.date().isoformat() if stamp is not None else None,
                "date_rule": rule, "date_url": date_url, "notice_url": manifest["url"],
                "out": sorted(sides["out"]), "in": sorted(sides["in"]), "parsed": parsed,
            })
        reviews.append({"id": notice_id, "title": doc["title"], "published": doc["publishDate"],
                        "mentioned": [idx for label, idx in (("沪深300","000300"),("中证500","000905"))
                                      if label in (doc["title"] + body)],
                        "body": body, "errors": errors, "parsed": parsed})
    save_json(OFFICIAL / "parsed_changes.json", events)
    save_json(OFFICIAL / "notice_review.json", reviews)
    return events


def snapshot(idx):
    item = json.loads((OFFICIAL / "snapshots" / f"{idx}.json").read_bytes())
    _, rows = workbook((OFFICIAL / item["file"]).read_bytes(), ".xls")[0]
    data = pd.DataFrame(rows[1:], columns=["date", "index", "name", "index_en", "code",
                                         "security_name", "security_en", "exchange_name", "exchange_en"])
    data["code"] = data["code"].map(code)
    data["date"] = pd.to_datetime(data["date"], format="%Y%m%d")
    if len(data) != INDEXES[idx][2] or data["code"].isna().any() or not data["code"].is_unique:
        raise ValueError(f"Workbook constituents failed count/code validation for {idx}")
    if data["date"].nunique() != 1 or not data["index"].eq(idx).all():
        raise ValueError(f"Workbook does not have one date/index for {idx}")
    return data, item


def load_inputs():
    directory = AUDIT / "company"
    source = pd.read_parquet(directory / "calendar_exchange.parquet")
    source["trade_date"] = pd.to_datetime(source["trade_date"])
    trading = source[source["trading"] == 1]
    markets = {m: set(x.trade_date) for m, x in trading.groupby("SecuMarket")}
    session_disagreements = sorted(markets[83] ^ markets[90])
    raw_sessions = pd.DatetimeIndex(sorted(markets[83] & markets[90]))
    quote_sessions = pd.DatetimeIndex(pd.to_datetime(pd.read_parquet(directory / "calendar_daily.parquet").trade_date))
    sessions = raw_sessions.difference(HOLIDAY_DATES)
    save_json(AUDIT / "calendar_check.json", {
        "exchange_disagreements": [d.date().isoformat() for d in session_disagreements],
        "exchange_only_to_target": [d.date().isoformat() for d in sessions[sessions <= END].difference(quote_sessions)],
        "quote_only": [d.date().isoformat() for d in quote_sessions.difference(sessions)],
        "official_holiday_corrections": [d.date().isoformat() for d in raw_sessions.intersection(HOLIDAY_DATES)],
        "holiday_evidence": HOLIDAY_SOURCE,
    })
    securities = pd.concat([pd.read_parquet(directory / name) for name in
                            ("security_dimension.parquet", "security_missing.parquet", "security_recent.parquet",
                             "cdr_main.parquet")], ignore_index=True)
    securities = securities[securities["InnerCode"].notna()].copy()
    securities["InnerCode"] = securities["InnerCode"].astype("int64")
    securities["JSID"] = pd.to_numeric(securities["JSID"]).fillna(0).astype("int64")
    securities = securities.sort_values(["XGRQ", "JSID"], na_position="first")
    versions = pd.read_parquet(directory / "component_versions.parquet")
    versions["JSID"] = versions["JSID"].astype("int64")
    intervals = versions.sort_values(["XGRQ", "JSID"]).drop_duplicates(["IndexInnerCode", "ID"], keep="last").copy()
    intervals["start"] = pd.to_datetime(intervals["InDate"]).dt.normalize()
    intervals["end"] = pd.to_datetime(intervals["OutDate"]).dt.normalize()
    intervals.loc[intervals["end"] < pd.Timestamp("1980-01-01"), "end"] = pd.NaT
    return sessions, securities, intervals


def identity_map(securities, intervals):
    equity = securities[(securities["SecuCategory"] == 1) | securities["InnerCode"].isin(intervals["SecuInnerCode"])]
    return equity.drop_duplicates("InnerCode", keep="last").set_index("InnerCode"), equity


def code_at(inner, observed, day):
    if inner == 11219:
        return "300114" if day < pd.Timestamp("2025-02-17") else "302132"
    return observed


def stats():
    sessions, securities, intervals = load_inputs()
    identities, equity = identity_map(securities, intervals)
    events = parse_notices(sessions)
    for idx, (inner, name, size) in INDEXES.items():
        rs = intervals[intervals["IndexInnerCode"] == inner]
        cutoff = max(rs.start.max(), rs.end.max())
        baseline = rs[(rs.start <= cutoff) & (rs.end.isna() | (rs.end > cutoff))]
        codes = {code_at(c, identities.at[c,"SecuCode"] if c in identities.index else None, cutoff)
                 for c in baseline.SecuInnerCode}
        data, item = snapshot(idx)
        observed = set(data["code"])
        tail = [x for x in events if x["index"] == idx and x["effective"] is not None and
                cutoff < pd.Timestamp(x["effective"]) <= data["date"].iloc[0]]
        log = []
        rename_day = pd.Timestamp("2025-02-17")
        if cutoff < rename_day <= data["date"].iloc[0]:
            tail.append({"id": 0, "effective": str(rename_day.date()), "out": ["300114"], "in": ["302132"],
                         "notice_url": CODE_CHANGE})
        for event in sorted(tail, key=lambda x: (x["effective"], x["id"])):
            removed, added = set(event["out"]), set(event["in"])
            log.append({"id": event["id"], "effective": event["effective"], "out_n": len(removed),
                        "in_n":len(added), "absent_out": sorted(removed-codes), "already_in":sorted(added&codes)})
            codes.difference_update(removed)
            codes.update(added)
        info = {"cutoff": str(cutoff.date()), "baseline_count": len(baseline),
                "unmapped": [int(x) for x in baseline.SecuInnerCode if x not in identities.index],
                "snapshot_date": str(data["date"].iloc[0].date()), "reconstructed_count": len(codes),
                "company_only": sorted(str(x) for x in codes-observed), "official_only": sorted(observed-codes),
                "events": log}
        save_json(AUDIT / f"{name}_reconciliation.json", info)
        print(idx, json.dumps(info, ensure_ascii=False), flush=True)
        build_membership(idx, rs, cutoff, tail, sessions, identities, equity, info)


def build_membership(idx, intervals, cutoff, events, sessions, identities, equity, reconciliation):
    _, name, size = INDEXES[idx]
    modern = {}
    for key, group in equity.groupby("SecuCode"):
        modern[key] = group.drop_duplicates("InnerCode", keep="last")
    metadata = {int(i): (int(r.CompanyCode), int(r.SecuMarket),
                         int(r.SecuCategory) if pd.notna(r.SecuCategory) else None)
                for i, r in identities.iterrows()}
    company_code = identities["SecuCode"].to_dict()
    latest = {r.SecuInnerCode for r in intervals.itertuples()
              if r.start <= cutoff and (pd.isna(r.end) or r.end > cutoff)}
    carried = {code_at(i, company_code.get(i), cutoff): int(i) for i in latest if i in metadata}
    by_day = {}
    for event in sorted(events, key=lambda x: (x["effective"], x["id"])):
        by_day.setdefault(pd.Timestamp(event["effective"]), []).append(event)
    original = {}
    for row in intervals.itertuples():
        mask = sessions >= row.start
        if pd.notna(row.end):
            mask &= sessions < row.end
        for day in sessions[mask & (sessions <= cutoff) & (sessions >= START)]:
            original.setdefault(day, []).append(row.SecuInnerCode)
    recent_verified = not (reconciliation["company_only"] or reconciliation["official_only"] or
                           any(x["absent_out"] or x["already_in"] for x in reconciliation["events"]))
    rows, events_by_year = [], {}
    for day in sessions[(sessions >= START) & (sessions <= END)]:
        if day <= cutoff:
            companies = [(code_at(i, company_code.get(i), day), int(i)) for i in original.get(day, [])]
            status = "company_interval"
        else:
            for event in by_day.get(day, []):
                for key in event["out"]:
                    carried.pop(key, None)
                for key in event["in"]:
                    if key == "302132":
                        carried[key] = 11219
                        continue
                    candidates = modern.get(key)
                    if candidates is not None:
                        dates = pd.to_datetime(candidates["ListedDate"]).dt.normalize()
                        candidates = candidates[dates <= day]
                        delist = pd.to_datetime(candidates.get("DelistingDate"), errors="coerce")
                        if delist is not None:
                            candidates = candidates[delist.isna() | (delist < START) | (delist > day)]
                    carried[key] = int(candidates.InnerCode.iloc[-1]) if candidates is not None and len(candidates) else None
            companies = list(carried.items())
            status = "official_changes_reconciled" if recent_verified else "official_changes_unresolved"
        events_by_year.setdefault(day.year, []).append({
            "trade_date": str(day.date()), "expected": size, "rows": len(companies),
            "distinct_codes": len({c for c, i in companies if c is not None}),
            "missing_identity": sum(i is None or c is None for c, i in companies), "source": status})
        stamp = day.date()
        rows.extend((stamp, key, i, *metadata.get(i, (None,None,None)), status) for key, i in companies)
    frame = pd.DataFrame(rows, columns=["trade_date", "code", "security_id", "company_id", "market_id",
                                         "security_category", "membership_source"])
    frame["exchange"] = frame.market_id.map({83:"SH",90:"SZ",18:"BJ"})
    target = VAR / name / "membership"
    target.mkdir(parents=True, exist_ok=True)
    for year, year_events in events_by_year.items():
        lo, hi = date(year,1,1), date(year,12,31)
        annual = frame[frame.trade_date.between(lo,hi)].sort_values(["trade_date","code"])
        for col in ("security_id","company_id","market_id","security_category"):
            annual[col] = annual[col].astype("Int64")
        dest = target / f"{year}.parquet"
        pending = dest.with_suffix(".tmp")
        annual.to_parquet(pending, index=False)
        pd.read_parquet(pending, columns=["trade_date","code"])
        pending.replace(dest)
    save_json(AUDIT / f"{name}_daily_membership.json", [row for annual in events_by_year.values() for row in annual])


if __name__ == "__main__":
    stats()
