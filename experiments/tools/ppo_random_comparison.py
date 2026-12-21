"""Read paired RandomEditor and PPO mining results for the local dashboard."""

from collections import defaultdict
from contextlib import closing
import json
import math
from http import HTTPStatus
from http.server import ThreadingHTTPServer
import re
import sqlite3
from urllib.parse import parse_qs, urlsplit

import ppo_dashboard as dashboard


MAIN = "http://127.0.0.1:4187"
PORT = 4189
LABELS = {"preparing": "准备中", "mining": "挖掘中", "complete": "已完成", "failed": "运行异常"}


def configure_baseline(arm, label):
    global RANDOM_ARM, FACTOR
    RANDOM_ARM = arm
    dashboard.ARMS[arm] = label
    FACTOR = re.compile(r"/factors/" + re.escape(arm) + r"/((?:csi300|csi500)_[a-z0-9_]+)/([a-f0-9]{64})\.html")


configure_baseline("random", "随机编辑 + 冻结上层 PPO")


def catalog(arm):
    return sqlite3.connect((dashboard.MINING / arm / "factors.sqlite3").as_uri() + "?mode=ro",
                           uri=True, timeout=5)


def eligible(metrics, gates, direction):
    return (direction in (-1, 1) and not metrics.get("error") and not metrics.get("invalid_values")
            and all(isinstance(metrics.get(key), (float, int)) and math.isfinite(metrics[key])
                    and metrics[key] >= limit for key, limit in gates.items()))


def scores(db, batches, limit, gates):
    groups = defaultdict(lambda: {"attempts": 0, "batches": 0, "ranks": [],
                                  "discovered": set(), "reviewed": set(), "passed": set()})
    for _, task, _, attempts, rank_ic in batches:
        group = groups[task]
        group["attempts"] += attempts
        group["batches"] += 1
        group["ranks"].append(rank_ic)
    for task, identity, direction, raw in db.execute("""
        SELECT b.task, o.factor_id, o.direction, o.feedback_metrics
        FROM observations o JOIN batches b USING (batch) WHERE b.batch < ?
    """, (limit,)):
        group = groups[task]
        group["discovered"].add(identity)
        if raw is not None:
            group["reviewed"].add(identity)
            if eligible(json.loads(raw), gates, direction):
                group["passed"].add(identity)
    return {task: {**{key: len(item[key]) for key in ("discovered", "reviewed", "passed")},
                   "batches": item["batches"], "attempts": item["attempts"],
                   "rank_ic": sum(item["ranks"]) / item["batches"]} for task, item in groups.items()}


def snapshot():
    directory = dashboard.MINING / RANDOM_ARM
    status = dashboard.optional(directory / "status.json")
    arm, _ = dashboard.DATA.mining_state(RANDOM_ARM)
    out = {"updated": dashboard.now(), "random": {**arm, "id": "random"}, "target": status.get("target_batches"),
           "phase": LABELS.get(status.get("phase"), "等待启动"), "shared": 0, "rows": [],
           "windows_per_cycle": None, "error": status.get("error"), "baseline": RANDOM_ARM}
    if not arm["batches"]:
        return out
    if RANDOM_ARM == "pure_random":
        method = dashboard.read(directory / "model.json")
        if (method["uses_ppo"] or method["starting_library"] or method["checkpoint"]
                or method["generator"] != "grammar.sample" or method["selector"] != "uniform_remaining_member_or_stop"):
            raise ValueError("The active baseline is not configured for grammar-only random search")
    protocol = dashboard.read(directory / "protocol.json")
    gates = dict(zip(dashboard.METRICS, protocol["thresholds"], strict=True))
    out["windows_per_cycle"] = len(protocol["tasks"])
    with closing(catalog("recent")) as ppo, closing(catalog(RANDOM_ARM)) as random:
        for db in (ppo, random):
            db.execute("BEGIN")
            signature = db.execute("SELECT value FROM metadata WHERE key='protocol'").fetchone()
            if not signature or signature[0] != protocol["fingerprint"]:
                raise ValueError("Mining protocol fingerprints differ")
        common = min(db.execute("SELECT COUNT(*) FROM batches").fetchone()[0] for db in (ppo, random))
        records = [db.execute("SELECT batch, task, seed, attempts, rank_ic FROM batches WHERE batch < ? ORDER BY batch",
                              (common,)).fetchall() for db in (ppo, random)]
        left, right = ([row[:4] for row in branch] for branch in records)
        if left != right or [row[0] for row in left] != list(range(common)):
            raise ValueError("Batch/task/seed/proposal keys differ between the two ledgers")
        first, second = [scores(db, item, common, gates) for db, item in zip((ppo, random), records)]
    out["shared"] = common
    for task in protocol["tasks"]:
        name = task["name"]
        if name in first:
            out["rows"].append({"task": name, "window": name.rsplit("_", 1)[-1], "pool": task["pool"],
                                "ppo": first[name], "random": second[name]})
    return out


class Handler(dashboard.Handler):
    def end_headers(self):
        if self.headers.get("Origin") == MAIN:
            self.send_header("Access-Control-Allow-Origin", MAIN)
        self.send_header("Vary", "Origin")
        super().end_headers()

    def do_GET(self):
        path = urlsplit(self.path)
        args = parse_qs(path.query)
        try:
            if path.path == "/api/random-comparison":
                self.send_json(snapshot())
            elif path.path == "/api/factors":
                task = args.get("task", [""])[0]
                q = args.get("q", [""])[0][:160]
                page = args.get("page", ["1"])[0]
                self.send_json(dashboard.DATA.validated(RANDOM_ARM, task, q, int(page) if page.isascii() and page.isdecimal() and len(page) < 7 else 1))
            elif match := FACTOR.fullmatch(path.path):
                task, identity = match.groups()
                body = dashboard.factor_html(RANDOM_ARM, task, identity)
                if body is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                else:
                    body = body.replace(f'href="/{dashboard.PAGE.name}#factors"',
                                        f'href="{MAIN}/{dashboard.PAGE.name}#factors"')
                    name = f"QuantLab-Random-{identity[:12]}.html" if args.get("download") == ["1"] else None
                    self.send_body(body.encode(), "text/html", name)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except (OSError, ValueError, sqlite3.Error) as error:
            self.log_error("%s", error)
            self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "comparison data temporarily unavailable")


if __name__ == "__main__":
    print(f"http://127.0.0.1:{PORT}/api/random-comparison", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
