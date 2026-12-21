"""Serve the local QuantLab meeting dashboard and inspectable factor documents."""

import argparse
from collections import Counter
from datetime import datetime
from html import escape
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import sqlite3
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from mining_window_report import METRICS, POOLS, load_snapshot
from ppo_meeting_snapshot import MINING, MODES, NODE, ROOT, read


PAIR = ROOT / "var/experiments/market_dual_csi_cutoff_cpu_20261201"
PAGE = ROOT / "var/reports/QuantLab-PPO-meeting-20261202.html"
ASSETS = Path(__file__).with_name("ppo_dashboard")
ARMS = {"recent": "2025–2026 固定库", "history": "2015–2025 动态库", "pure_random": "纯随机基线"}
MINING_LABELS = {"mining": "挖掘中", "retrying": "重试中", "complete": "已完成",
                 "waiting_for_completed_training": "等待训练完成", "waiting_for_checkpoint": "等待检查点"}
TRAIN_LABELS = {"preparing": "准备中", "running": "训练中", "queued": "等待启动",
                "paused": "等待轮换", "complete": "已完成", "failed": "运行异常"}
FAC_PATH = re.compile(r"/factors/(recent|history|pure_random)/((?:csi300|csi500)_[a-z0-9_]+)/([a-f0-9]{64})\.html")
DASHBOARD_URL = f"http://127.0.0.1:4187/{PAGE.name}"


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def optional(path):
    try:
        return read(path)
    except FileNotFoundError:
        return {}


def number(value):
    return value if isinstance(value, (float, int)) and math.isfinite(value) else None


def curve(length, first_batch):
    arrivals = Counter(first_batch.values())
    targets = set(range(0, length, max(1, math.ceil(length / 160)))) | {length}
    points, total = [[0, 0]], 0
    for index in range(length):
        total += arrivals[index]
        if index + 1 in targets:
            points.append([index + 1, total])
    return points


class Evidence:
    def __init__(self):
        self.lock = Lock()
        self.mining = {}
        self.training = {}

    def mining_state(self, arm):
        folder = MINING / arm
        status = optional(folder / "status.json")
        database = folder / "factors.sqlite3"
        ready = database.is_file() and (folder / "protocol.json").is_file()
        key = (ready, status.get("completed_batches"))
        with self.lock:
            cached = self.mining.get(arm)
            if cached is None or cached[0] != key:
                cached = (key, *self.read_mining(folder, ready))
                self.mining[arm] = cached
        _, mined, factors = cached
        phase = status.get("phase")
        return {**mined, "id": arm, "label": ARMS[arm],
                "phase": MINING_LABELS.get(phase, phase or "等待启动")}, factors

    @staticmethod
    def read_mining(folder, ready):
        if not ready:
            return {"batches": None, "unique": None, "windows": [], "curves": {}, "latest": None}, {}
        windows, gates, latest = load_snapshot(folder)
        batches = sum(window["batches"] for window in windows)
        by_pool = {pool: {} for pool in POOLS}
        window_rows, factors = [], {}
        for w in windows:
            task = w["task"]
            pool, name = task["pool"], task["name"]
            first_seen = by_pool[pool]
            for row in w["records"]:
                identity, batch = row["factor_id"], row["batch"]
                first_seen[identity] = min(first_seen.get(identity, batch), batch)
            selected = [row for row in w["candidates"] if row["state"] == "pass"]
            public = {"name": name, "pool": pool, "window": name.rsplit("_", 1)[-1],
                      "search": [task["search"]["start"], task["search"]["end"]],
                      "review": [task["feedback"]["start"], task["feedback"]["end"]],
                      "batches": w["batches"], "passed": w["n_passed"], "reviewed": w["n_tested"]}
            window_rows.append(public)
            factors[name] = (public, gates, {item["factor_id"]: item for item in selected})
        ids = set().union(*(set(pool) for pool in by_pool.values()))
        return {"batches": batches, "unique": len(ids), "windows": window_rows, "latest": latest,
                "curves": {pool: curve(batches, seen) for pool, seen in by_pool.items()}}, factors

    def training_state(self, key, label, device, cutoff, root, branch=False):
        folder = root / NODE
        progress = optional(folder / "progress.json")
        status = optional(root.parent / "status.json") if branch else {}
        base = status.get("parent_batches", 0)
        joint = progress.get("continuation_iteration")
        series_path = folder / "training_history.json"
        try:
            revision = series_path.stat().st_mtime_ns
        except FileNotFoundError:
            revision = None
        data_key = (revision, joint, base)
        with self.lock:
            cached = self.training.get(key)
            if cached is None or cached[0] != data_key:
                series = {}
                if revision is not None and joint is not None:
                    for row in read(series_path):
                        parts = row.get("tag", "").rsplit("_", 1)
                        if parts[0] not in ("continuation_lower", "continuation_upper"):
                            continue
                        absolute = int(parts[1]) + 1
                        if not base < absolute <= joint:
                            continue
                        point = series.setdefault(absolute, {"batch": absolute - base, "task": row.get("task")})
                        if parts[0] == "continuation_upper":
                            point.update(reward=number(row.get("mean_return")), ic=number(row.get("mean_ic")))
                        else:
                            point["qualified"] = number(row.get("generation", {}).get("new_factors"))
                cached = (data_key, [series[i] for i in sorted(series)])
                self.training[key] = cached
        phase = status.get("phase") if branch else progress.get("phase")
        named_phase = TRAIN_LABELS.get(phase, "训练中" if phase else "等待启动")
        target = status.get("target_batches") if branch else None
        return {"id": key, "label": label, "device": device, "cutoff": cutoff, "phase": named_phase,
                "running": phase in ("running", "continuation"), "batches": joint - base if joint is not None else 0,
                "target": target, "points": cached[1]}

    def dashboard(self):
        inputs = [self.training_state(arm, label, "GPU", cutoff, MODES[arm][2])
                  for arm, label, cutoff in (("history", "2015–2025 动态版", "2025-12-31"),
                                             ("recent", "2025–2026 原版", "2026-11-25"))]
        inputs.extend(self.training_state(arm, label, "CPU", cutoff, PAIR / arm / "results", branch=True)
                      for arm, label, cutoff in (("august", "8 月对照", "2026-08-31"),
                                                  ("october", "10 月对照", "2026-10-30")))
        return {"updated": now(), "training": inputs, "mining": [self.mining_state(arm)[0] for arm in ("recent", "history")]}

    def validated(self, arm, task, query, page):
        _, factors = self.mining_state(arm)
        if task not in factors:
            return {"rows": [], "page": 1, "pages": 1, "total": 0, "window": None}
        window, gates, entries = factors[task]
        match = query.casefold()
        keys = [key for key, row in entries.items() if not match or match in key or match in row["formula"].casefold()]
        page_size = 15
        pages = max(1, math.ceil(len(keys) / page_size))
        page = min(max(1, page), pages)
        rows = []
        for key in keys[(page - 1) * page_size:page * page_size]:
            row = entries[key]
            rows.append({"id": key, "formula": row["formula"], "direction": row["direction"],
                         "metrics": {name: number(row["feedback"].get(name)) for name in METRICS},
                         "href": f"/factors/{arm}/{task}/{key}.html"})
        return {"rows": rows, "page": page, "pages": pages, "total": len(keys), "window": window, "gates": gates}


DATA = Evidence()


def factor_html(arm, task, identity):
    _, factors = DATA.mining_state(arm)
    if task not in factors or identity not in factors[task][2]:
        return None
    window, gates, rows = factors[task]
    row = rows[identity]
    def fmt(value, name):
        return "—" if number(value) is None else f"{value:.1%}" if name == "coverage" else f"{value:.4f}"
    metrics = "".join(f'<tr><th scope="row">{name}</th><td>{fmt(row["search"].get(key), key)}</td>'
                      f'<td>{fmt(row["feedback"].get(key), key)}</td><td>≥ {fmt(gates[key], key)}</td></tr>'
                      for key, name in zip(METRICS, ("IC", "RankIC", "ICIR", "覆盖率"), strict=True))
    direction = "正向排序" if row["direction"] == 1 else "公式值取反后排序"
    href = f"/factors/{arm}/{task}/{identity}.html"
    evidence = f"var/experiments/market_dual_csi_history_20261130/mining/{arm}/factors.sqlite3"
    if arm == "recent":
        training_note = "R 段与固定库 PPO 的历史训练反馈区间有重叠。"
    elif arm == "history":
        cutoff = optional(MINING / arm / "model.json").get("date_cutoff")
        training_note = f"动态库 PPO 的训练标签截至 {cutoff}，此处使用 2026 年 R 段做历史首检。" if cutoff else "R 段用于历史首检。"
    elif arm == "pure_random":
        training_note = "本组用纯随机规则生成公式和选组合，R 段用于历史首检。"
    else:
        training_note = "R 段用于历史首检。"
    style = (ASSETS / "dashboard.css").read_text(encoding="utf-8")
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>因子公式 · {identity[:12]}</title>
<style>{style}</style></head><body><main class="detail-page">
<a class="plain-link" href="{DASHBOARD_URL}#factors">← 返回因子列表</a>
<header class="detail-head"><span class="status-chip">原窗口首检达标</span>
<h1>因子公式</h1><p>{ARMS[arm]} · {POOLS[window["pool"]]} · 窗口 {escape(window["window"])}</p></header>
<section class="panel detail-block"><div class="panel-head"><h2>表达式</h2>
<a class="button" href="{href}?download=1">下载 HTML</a></div>
<pre class="formula-block">{escape(row["formula"])}</pre><p>{direction} · 因子 ID <code>{identity}</code></p></section>
<section class="panel detail-block"><h2>检验指标与门槛</h2>
<p>搜索期 {' 至 '.join(window["search"])} · 首检期 {' 至 '.join(window["review"])}</p>
<div class="table-wrap"><table><thead><tr><th>指标</th><th>搜索</th><th>首检</th><th>首检门槛</th></tr></thead><tbody>{metrics}</tbody></table></div>
<p class="note">通过记录来自第 {row["batch"] + 1} 批，使用当时固定的因子方向。{escape(training_note)}</p></section>
<footer>本地证据 <code>{evidence}</code> · 读取 {now().replace("T", " ")[:19]}</footer>
</main></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def send_body(self, body, content_type, filename=None):
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, data):
        self.send_body(json.dumps(data, ensure_ascii=False, allow_nan=False).encode(), "application/json")

    def do_GET(self):
        parts = urlsplit(self.path)
        path, args = parts.path, parse_qs(parts.query)
        try:
            if path in ("/", "/" + PAGE.name):
                self.send_body((ASSETS / "index.html").read_bytes(), "text/html")
            elif path == "/dashboard.css":
                self.send_body((ASSETS / "dashboard.css").read_bytes(), "text/css")
            elif path == "/dashboard.js":
                self.send_body((ASSETS / "dashboard.js").read_bytes(), "text/javascript")
            elif path == "/api/status":
                self.send_json(DATA.dashboard())
            elif path == "/api/factors":
                arm = args.get("model", ["recent"])[0]
                task = args.get("task", [""])[0]
                if arm not in ARMS:
                    self.send_error(HTTPStatus.BAD_REQUEST, "unknown model")
                    return
                page = args.get("page", ["1"])[0]
                query = args.get("q", [""])[0][:160]
                self.send_json(DATA.validated(arm, task, query, int(page) if page.isdecimal() and len(page) < 7 else 1))
            elif match := FAC_PATH.fullmatch(path):
                arm, task, identity = match.groups()
                html = factor_html(arm, task, identity)
                if html is None:
                    self.send_error(HTTPStatus.NOT_FOUND, "factor not found in this window")
                else:
                    download = f"QuantLab-{identity[:12]}.html" if args.get("download") == ["1"] else None
                    self.send_body(html.encode(), "text/html", download)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except (OSError, ValueError, sqlite3.Error) as error:
            self.log_error("%s", error)
            self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "evidence is temporarily unavailable")

    def log_request(self, code="-", size="-"):
        if str(code) not in ("200", "304", "404"):
            super().log_request(code, size)


class FactorDetailHandler(Handler):
    def do_GET(self):
        if FAC_PATH.fullmatch(urlsplit(self.path).path):
            super().do_GET()
        else:
            self.send_error(HTTPStatus.NOT_FOUND)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=4178)
    cli.add_argument("--details-only", action="store_true")
    args = cli.parse_args()
    print(f"http://127.0.0.1:{args.port}", flush=True)
    handler = FactorDetailHandler if args.details_only else Handler
    ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()
