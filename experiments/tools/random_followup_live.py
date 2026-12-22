"""Recheck frozen first-pass cohorts on mature, later 20-session blocks."""

import argparse
from contextlib import closing
import csv
import json
import os
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path
import re
import sqlite3
from threading import Thread
from time import sleep
from urllib.parse import urlsplit

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch

from mining_persistence import month_ranges
from ppo_random_comparison import Handler as BaseHandler, catalog, configure_baseline, dashboard, eligible
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.generation.evaluation import load_slice
from single_factor.hierarchical.runtime.io import clean, save_json
from single_factor.hierarchical.selection.evaluation import SelectionEvaluator


PORT = 4191
MONTHS = 3
SESSIONS = 20
BASELINE = "random"
ARMS = ("recent", "random")
METRICS = dashboard.METRICS
CSV_PATH = re.compile(r"/results/([0-9]+-[0-9]+)/((?:csi300|csi500)_train_[0-9]+)\.csv")


def output_root():
    return dashboard.MINING / BASELINE / "followup"


def freeze(db, prefix, gates, tasks):
    groups = {name: {} for name in tasks}
    for task, identity, direction, metrics, formula, ast in db.execute("""
        SELECT b.task, o.factor_id, o.direction, o.feedback_metrics, f.formula, f.ast_json
        FROM observations o JOIN batches b USING (batch) JOIN factors f USING (factor_id)
        WHERE b.batch < ? AND o.selected=1 AND o.feedback_metrics IS NOT NULL
        ORDER BY b.batch, o.factor_id
    """, (prefix,)):
        scores = json.loads(metrics)
        if eligible(scores, gates, direction):
            existing = groups[task].setdefault(identity, (direction, scores, formula, ast))
            if existing[0] != direction:
                raise ValueError(f"Existing factor direction differs for {task}/{identity}")
    return groups


def paired_cohorts(protocol, gates, completed_prefix):
    tasks = {task["name"] for task in protocol["tasks"]}
    with closing(catalog("recent")) as recent, closing(catalog(BASELINE)) as random:
        for db in (recent, random):
            db.execute("BEGIN")
            row = db.execute("SELECT value FROM metadata WHERE key='protocol'").fetchone()
            if not row or row[0] != protocol["fingerprint"]:
                raise ValueError("The paired ledgers have different evaluation protocols")
        events = [db.execute("SELECT batch,task,seed,attempts FROM batches WHERE batch < ? ORDER BY batch",
                             (completed_prefix,)).fetchall() for db in (recent, random)]
        if (events[0] != events[1] or len(events[0]) != completed_prefix
                or {row[1] for row in events[0]} != tasks):
            raise ValueError("The complete-round task, seed and budget keys must match")
        return {arm: freeze(db, completed_prefix, gates, tasks) for arm, db in zip(ARMS, (recent, random))}


def load_calendar(task, config):
    cache = Path(task["feedback"]["cache"])
    dates = np.load(cache / "dates.npy", allow_pickle=False).astype("datetime64[D]")
    horizon, future = config["target_horizon"], config["future_days"]
    maturity, periods = month_ranges(dates, task["feedback"]["end"], horizon, future, MONTHS)
    first = int(np.searchsorted(dates, np.datetime64(maturity))) + 1
    for i, period in enumerate(periods):
        period["label_ready_days"] = max(0, min(SESSIONS, len(dates) - max(horizon, future) - first - i * SESSIONS))
        if period["mature"] != (period["label_ready_days"] == SESSIONS):
            raise ValueError(f"Follow-up calendar disagrees for {task['name']}")
    return maturity, periods, cache, str(dates[-1])


def save_records(snapshot, task, period_rows, arms, report_root=None):
    path = (report_root or output_root()) / snapshot / f"{task}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".tmp")
    with staged.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["方法", "因子ID", "公式", "首检方向", *["首检_" + key for key in METRICS],
                         *(f"复测{n}_{key}" for n in range(1, len(period_rows) + 1)
                           for key in ("状态", *METRICS)), "连续达标月数"])
        for arm, rows in arms.items():
            for row in rows:
                cells = [BASELINE if arm == "random" else arm, row["id"], row["formula"], row["direction"]]
                cells.extend(row["first"][key] for key in METRICS)
                for scores in row["months"]:
                    if scores is None:
                        cells.extend(["待成熟", *([None] * len(METRICS))])
                    else:
                        cells.append("达标" if scores["passed"] else "未达标")
                        cells.extend(scores[key] for key in METRICS)
                writer.writerow([*cells, row["consecutive"]])
    staged.replace(path)


def evaluate_task(task, cohorts, config, grammar, gates, metrics_cache, calendars, snapshot=None, report_root=None):
    name, pool = task["name"], task["pool"]
    maturity, periods, cache, cutoff = calendars
    groups = {arm: cohort[name] for arm, cohort in cohorts.items()}
    segments = {}
    for idx, period in enumerate(periods):
        if period["mature"]:
            segments[idx] = load_slice({"cache": str(cache), "start": period["start"], "end": period["end"]},
                                       config["target_horizon"], config["lookback"], config["future_days"])
            pane = segments[idx]
            if len(pane.dates) != SESSIONS or not maturity < str(pane.dates[0]) or str(pane.ends[-1]) != period["label_end"]:
                raise ValueError("Mature follow-up series is not strictly later than the first label period")
    summary = {"task": name, "window": name.rsplit("_", 1)[-1], "pool": pool,
               "first_start": task["feedback"]["start"], "first_end": task["feedback"]["end"],
               "first_label_end": maturity, "latest_data": cutoff,
               "first": {arm: len(group) for arm, group in groups.items()}}
    summary["periods"] = [dict(period, counts=None) for period in periods]
    if not segments:
        return summary
    evaluator = SelectionEvaluator(grammar, segments, dict(config, market_width=0, signal_cache_size=8))
    details = {arm: [] for arm in groups}
    for arm, candidates in groups.items():
        for identity, (direction, first, formula, ast) in candidates.items():
            tree = None
            months = [None] * MONTHS
            for index in segments:
                period = periods[index]
                key = (pool, period["start"], period["end"], cutoff, identity, direction)
                measured = metrics_cache.get(key)
                if measured is None:
                    if tree is None:
                        tree = grammar.validate(Node.from_dict(json.loads(ast)))
                        if tree.id != identity:
                            raise ValueError(f"Saved formula identity differs for {name}/{identity}")
                    result = evaluator.directed_metrics(tree, index, direction)
                    measured = clean({**{metric: result.get(metric) for metric in METRICS},
                                      "passed": eligible(result, gates, direction)})
                    metrics_cache[key] = measured
                months[index] = measured
            consecutive = 0
            for result in months:
                if result is None or not result["passed"]:
                    break
                consecutive += 1
            details[arm].append({"id": identity, "direction": direction, "first": first, "formula": formula,
                                 "months": months, "consecutive": consecutive})
    for index in segments:
        summary["periods"][index]["counts"] = {
            arm: {"passed": sum(item["months"][index]["passed"] for item in items),
                  "continuous": sum(item["consecutive"] > index for item in items)}
            for arm, items in details.items()}
    if snapshot is not None:
        save_records(snapshot, name, summary["periods"], details, report_root)
        summary["details"] = f"/results/{snapshot}/{name}.csv"
    return summary


def monitor():
    torch.set_num_threads(1)
    root = dashboard.MINING
    protocol_path = root / BASELINE / "protocol.json"
    while not protocol_path.exists():
        sleep(2)
    protocol = dashboard.read(protocol_path)
    source = dashboard.read(dashboard.MODES["recent"][1])
    config = source["config"]
    if protocol["data_protocol"] != source["fingerprint"] or protocol["thresholds"] != config["reward"]["thresholds"]:
        raise ValueError("Follow-up data, threshold and paired mining identities differ")
    gates = dict(zip(METRICS, protocol["thresholds"], strict=True))
    grammar = Grammar(**config["grammar"])
    windows = len(protocol["tasks"])
    metrics_cache = {}
    last = None
    while True:
        try:
            checkpoints = [dashboard.optional(root / arm / "status.json").get("completed_batches", 0)
                           for arm in ("recent", BASELINE)]
            prefix = (min(checkpoints) // windows) * windows
            files = sorted({Path(task["feedback"]["cache"]) / "dates.npy" for task in protocol["tasks"]})
            revision = tuple(file.stat().st_mtime_ns for file in files)
            key = prefix, revision
            if prefix and key != last:
                if last is not None and revision != last[1]:
                    metrics_cache.clear()
                cohorts = paired_cohorts(protocol, gates, prefix)
                snapshot = f"{prefix}-{max(revision)}"
                with torch.inference_mode():
                    rows = [evaluate_task(task, cohorts, config, grammar, gates, metrics_cache, load_calendar(task, config), snapshot)
                            for task in protocol["tasks"]]
                summary = {"updated": dashboard.now(), "paired_batches": prefix, "rounds": prefix // windows,
                           "latest_data": min(row["latest_data"] for row in rows), "gates": gates, "rows": rows,
                           "baseline": BASELINE}
                save_json(output_root() / "summary.json", summary)
                last = key
                print(summary["updated"], "paired batches", prefix, flush=True)
        except (OSError, ValueError, sqlite3.Error) as error:
            print(f"{dashboard.now()} {type(error).__name__}: {error}", flush=True)
        sleep(15)


class Handler(BaseHandler):
    def do_GET(self):
        path = urlsplit(self.path).path
        try:
            if path == "/api/followup":
                self.send_json(dashboard.optional(output_root() / "summary.json")
                               or {"rows": [], "phase": "preparing", "baseline": BASELINE})
            elif match := CSV_PATH.fullmatch(path):
                file = output_root() / match[1] / (match[2] + ".csv")
                if file.is_file():
                    self.send_body(file.read_bytes(), "text/csv", file.name)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
            else:
                super().do_GET()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--baseline", choices=("random", "pure_random"), default="random")
    cli.add_argument("--port", type=int, default=PORT)
    args = cli.parse_args()
    BASELINE = args.baseline
    if BASELINE == "pure_random":
        configure_baseline(BASELINE, "纯随机生成 + 随机选组合")
    output_root().mkdir(parents=True, exist_ok=True)
    Thread(target=monitor, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
