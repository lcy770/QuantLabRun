"""Archive CSI search, notices, attachments and current constituent workbooks."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.parse import urljoin, urlsplit

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[3] / "var" / "csi_history_audit" / "official"
HOST = "https://www.csindex.com.cn/"
API = HOST + "csindex-home/"
OSS = "https://oss-ch.csindex.com.cn/"
NOTICES = ["沪深300", "中证500", "指数样本定期调整", "指数样本临时调整", "指数样本股临时调整"]
EXTS = {".xls", ".xlsx", ".pdf", ".doc", ".docx", ".zip"}
EVIDENCE = {
    "code_300114_to_302132.pdf": "https://static.cninfo.com.cn/finalpage/2025-02-15/1222544408.PDF",
    "delisting_600837.html": "https://www.sse.com.cn/disclosure/announcement/listing/stock/c/c_20250226_10773005.shtml",
    "delisting_601989.html": "https://www.sse.com.cn/disclosure/announcement/listing/stock/c/c_20250829_10790128.shtml",
    "delisting_601198_601059.pdf": "https://static.cninfo.com.cn/finalpage/2026-10-27/1225627352.PDF",
    "holidays_2026.html": "https://www.sse.com.cn/disclosure/dealinstruc/closed/c/c_20251222_10802510.shtml",
    "delisting_601299.pdf": "https://www.hkexnews.hk/listedco/listconews/sehk/2015/0517/ltn20150517011_c.pdf",
    "delisting_600270.html": "https://www.sse.com.cn/disclosure/announcement/general/c/c_20181225_4698811.shtml",
    "delisting_600068.pdf": "https://www1.hkexnews.hk/listedco/listconews/sehk/2021/0909/2021090901368_c.pdf",
    "listing_601598.html": "https://www.sse.com.cn/assortment/stock/list/info/company/index.shtml?COMPANY_CODE=601598",
    "listing_601868.html": "https://www.sse.com.cn/disclosure/announcement/listing/ipo/c/c_20210927_83094980.shtml",
    "delisting_000748.html": "https://www.szse.cn/aboutus/trends/news/t20170118_518883.html",
}


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_bytes(payload)
    pending.replace(path)


def save_json(path, obj):
    save(path, json.dumps(obj, ensure_ascii=False, indent=2).encode())


def get(url, **kwargs):
    # Keep each worker independent and avoid unrestricted requests to links in pages.
    if urlsplit(url).scheme != "https" or urlsplit(url).hostname not in {
        "www.csindex.com.cn", "oss-ch.csindex.com.cn", "static.cninfo.com.cn",
        "oss.csindex.com.cn", "www.sse.com.cn", "www.szse.cn", "www.cnindex.com.cn",
        "www.hkexnews.hk", "www1.hkexnews.hk",
    }:
        raise ValueError(f"Unsupported official host {urlsplit(url).hostname}")
    for use_proxy in (False, True):
        with requests.Session() as session:
            session.trust_env = use_proxy
            session.headers.update({"User-Agent": "Mozilla/5.0", "Referer": HOST})
            session.mount("https://", HTTPAdapter(max_retries=Retry(
                total=1, backoff_factor=0.6, status_forcelist=[429, 500, 502, 503, 504])))
            try:
                response = session.get(url, timeout=(9, 35), **kwargs)
                response.raise_for_status()
                return response
            except (requests.ConnectionError, requests.Timeout):
                if use_proxy:
                    raise


def search(term):
    result = []
    page = 1
    while True:
        path = ROOT / "search" / term / f"{page:04}.json"
        if path.exists():
            obj = json.loads(path.read_bytes())
        else:
            response = get(API + "search/search-content", params={
                "lang": "cn", "contentType": "announcement", "dateRange": "all",
                "sortField": "date", "pageNum": page, "pageSize": 50, "searchInput": term})
            obj = response.json()
            if not obj.get("success") or not isinstance(obj.get("data"), list):
                raise ValueError(f"Search {term} page {page}: {obj.get('code')} {obj.get('msg')}")
            save(path, response.content)
        result.extend(obj["data"])
        if not obj["data"] or len(result) >= int(obj["total"]):
            if len(result) < int(obj["total"]):
                raise ValueError(f"Premature end for {term}: {len(result)} of {obj['total']}")
            return result
        if len(result) > 15000:
            raise ValueError(f"Pagination limit exceeded for {term}")
        page += 1


def archive_attachment(folder, url, name):
    ext = Path(name or urlsplit(url).path).suffix.lower()
    if ext not in EXTS:
        return None
    path = folder / (sha256(url.encode()).hexdigest()[:16] + ext)
    if not path.exists():
        data = get(url).content
        if not data or data.lstrip().lower().startswith((b"<!doctype", b"<html")):
            raise ValueError(f"Non-file response for {url}")
        save(path, data)
    return {"url": url, "name": name, "file": str(path.relative_to(ROOT)),
            "sha256": sha256(path.read_bytes()).hexdigest()}


def notice(item_id):
    folder = ROOT / "notices" / str(item_id)
    body = folder / "response.json"
    url = API + f"announcement/queryAnnouncementById?id={item_id}"
    if not body.exists():
        r = get(url)
        if not r.json().get("data"):
            raise ValueError(f"No notice body for {item_id}")
        save(body, r.content)
    d = json.loads(body.read_bytes())["data"]
    links = {urljoin(HOST, item["fileUrl"]): item.get("fileName")
             for item in d.get("enclosureList") or [] if item.get("fileUrl")}
    for href in re.findall(r'''href\s*=\s*["']([^"']+)''', d.get("content") or "", flags=re.I):
        links.setdefault(urljoin(HOST, href), None)
    attachments, errors = [], []
    for link, name in links.items():
        try:
            row = archive_attachment(folder, link, name)
            if row:
                attachments.append(row)
        except Exception as exc:
            errors.append({"url": link, "error": str(exc)})
    result = {"id": item_id, "url": url, "title": d["title"], "published": d["publishDate"],
              "attachments": attachments, "errors": errors}
    save_json(folder / "manifest.json", result)
    return result


def snapshot(code):
    url = OSS + f"static/html/csindex/public/uploads/file/autofile/cons/{code}cons.xls"
    item = archive_attachment(ROOT / "snapshots", url, f"{code}cons.xls")
    save_json(ROOT / "snapshots" / f"{code}.json", item)


def evidence(name, url):
    path = ROOT / "external_evidence" / name
    if not path.exists():
        data = get(url).content
        if path.suffix==".pdf" and not data.startswith(b"%PDF"):
            raise ValueError(f"Unexpected evidence response for {url}")
        save(path,data)
    return {"file":str(path.relative_to(ROOT)),"url":url,"sha256":sha256(path.read_bytes()).hexdigest()}


def run():
    coverage, selected, errors, notices = {}, {}, [], []
    with ThreadPoolExecutor(max_workers=5) as pool:
        jobs = {pool.submit(search, term): term for term in NOTICES}
        jobs.update({pool.submit(snapshot, code): code for code in ("000300", "000905")})
        for job in as_completed(jobs):
            term = jobs[job]
            try:
                rows = job.result()
                if rows is None:
                    continue
                coverage[term] = {"rows": len(rows), "unique_ids": len({row["id"] for row in rows})}
                for row in rows:
                    title = re.sub(r"<[^>]+>", "", row["headline"])
                    if row["itemDate"] >= "2014-12-01" and re.search("调整|调入|调出|更换|变更|退市", title):
                        selected[row["id"]] = row
            except Exception as e:
                errors.append({"item": term, "error": str(e)})
        jobs = {pool.submit(notice, key): key for key in selected}
        for job in as_completed(jobs):
            try:
                notices.append(job.result())
            except Exception as e:
                errors.append({"item": jobs[job], "error": str(e)})
        work = {pool.submit(evidence,name,url):name for name,url in EVIDENCE.items()}
        external = []
        for job in as_completed(work):
            try:
                external.append(job.result())
            except Exception as e:
                errors.append({"item":work[job],"error":str(e)})
    save_json(ROOT / "official_inventory.json", {
        "coverage": coverage, "selected": list(selected.values()),
        "notices": sorted(notices, key=lambda row: (row["published"], row["id"])),
        "external_evidence":external,
        "errors": errors,
    })
    print(f"Official search archived: {len(notices)} notices; {len(errors)} search/notice/snapshot errors", flush=True)


if __name__ == "__main__":
    run()
