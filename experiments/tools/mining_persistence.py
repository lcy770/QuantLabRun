"""Measure the persistence of already selected factors on later data."""

import argparse
import csv
from datetime import datetime
from html import escape
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mining_window_report import METRICS, POOLS, html_table, interval, load_snapshot, page, simple_row
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.generation.evaluation import load_slice
from single_factor.hierarchical.selection.evaluation import SelectionEvaluator


def month_ranges(dates, end, horizon, future, months):
    """Start after the initial acceptance labels have fully matured."""
    final = int(np.searchsorted(dates, np.datetime64(end)))
    if final >= len(dates) or dates[final] != np.datetime64(end) or final + horizon >= len(dates):
        raise ValueError(f"Initial verification ending {end} has no mature label in the panel")
    first = final + horizon + 1
    intervals = []
    for month in range(months):
        start = first + month * 20
        stop = start + 19
        label_end = stop + max(horizon, future)
        intervals.append({
            "start": str(dates[start]) if start < len(dates) else None,
            "end": str(dates[stop]) if stop < len(dates) else None,
            "label_end": str(dates[stop + horizon]) if stop + horizon < len(dates) else None,
            "mature": label_end < len(dates),
        })
    return str(dates[final + horizon]), intervals


def qualifies(result, gates):
    return (not result.get("invalid_values") and not result.get("error")
            and all(np.isfinite(result[key]) and result[key] >= gates[key] for key in METRICS))


def cohort(window, config, grammar, gates, months, panel_root):
    task = window["task"]
    cache = panel_root / task["pool"] if panel_root else Path(task["feedback"]["cache"])
    dates = np.load(cache / "dates.npy", allow_pickle=False).astype("datetime64[D]")
    horizon, future = config["target_horizon"], config["future_days"]
    label_end, periods = month_ranges(dates, task["feedback"]["end"], horizon, future, months)
    names = [f"month_{n}" for n in range(1, months + 1)]
    segments = {}
    for name, item in zip(names, periods):
        if not item["mature"]:
            continue
        segment = load_slice({"cache": str(cache), "start": item["start"], "end": item["end"]},
                             horizon, config["lookback"], future)
        if len(segment.dates) != 20 or str(segment.ends[-1]) != item["label_end"]:
            raise ValueError(f"Unexpected follow-up date boundary for {task['name']}/{name}")
        segments[name] = segment
    audit_config = dict(config, market_width=0)
    evaluator = SelectionEvaluator(grammar, segments, audit_config)
    candidates = []
    for row in window["candidates"]:
        if row["state"] != "pass":
            continue
        tree = grammar.validate(Node.from_dict(row["ast_json"]))
        if tree.id != row["factor_id"] or row["direction"] not in (-1, 1):
            raise ValueError(f"Candidate identity or direction is invalid for {task['name']}")
        metrics = {name: evaluator.directed_metrics(tree, name, row["direction"]) for name in segments}
        status = {name: qualifies(values, gates) for name, values in metrics.items()}
        consecutive = 0
        for name in names:
            if status.get(name) is not True:
                break
            consecutive += 1
        censored = consecutive == len(segments) and len(segments) < months
        candidates.append(dict(row, metrics=metrics, followup_pass=status, consecutive=consecutive,
                               waiting_for_data=censored))
    return {"task": task, "window": window, "candidates": candidates, "periods": periods,
            "first_label_end": label_end, "latest_data": str(dates[-1]),
            "results": [{"passed": sum(c["followup_pass"].get(name) is True for c in candidates),
                         "continuous": sum(c["consecutive"] > n for c in candidates)}
                        if name in segments else None for n, name in enumerate(names)]}


def write_details(path, result):
    periods = result["periods"]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("公式ID", "公式", "方向", "首检IC", "首检RankIC", "首检ICIR", "首检覆盖率",
                         "首检最后标签日", "首检后连续过关月数", "连续状态",
                         *(f"后续第{n}月_{k}" for n in range(1, len(periods) + 1)
                           for k in ("开始", "结束", "最后标签日", "状态", *METRICS))))
        for row in result["candidates"]:
            months = []
            for index, period in enumerate(periods, 1):
                key = f"month_{index}"
                status = row["followup_pass"].get(key)
                values = row["metrics"].get(key, {})
                months.extend((period["start"], period["end"], period["label_end"],
                               "达标" if status is True else "未达标" if status is False else "待标签成熟",
                               *(values.get(metric_name) for metric_name in METRICS)))
            writer.writerow((row["factor_id"], row["formula"], row["direction"],
                             *(row["feedback"].get(key) for key in METRICS),
                             result["first_label_end"], row["consecutive"],
                             "等待后续数据" if row["waiting_for_data"] else "当前可判定", *months))


def overview(results, months, snapshot, source):
    groups = []
    labels = ("挖掘与初筛", "首检日期", "初筛达标", "首检达标",
              *(f"后续第{n}月 达标 / 连续达标" for n in range(1, months + 1)), "每个公式的指标")
    for pool, pool_name in POOLS.items():
        rows = []
        for item in results:
            task = item["task"]
            if task["pool"] != pool:
                continue
            cells = []
            for period, score in zip(item["periods"], item["results"]):
                if score is None:
                    cells.append("待标签成熟")
                    continue
                cells.append(f'{score["passed"]} / {score["continuous"]}<br>'
                             f'<small>{period["start"]} 至 {period["end"]}<br>'
                             f'最后标签 {period["label_end"]}</small>')
            rows.append(simple_row(interval(task, "search"), interval(task, "feedback"),
                                   str(len(item["window"]["candidates"])), str(len(item["candidates"])), *cells,
                                   f'<a href="{escape(task["name"])}.csv">下载本窗口 CSV</a>'))
        groups.append(f"<h2>{pool_name}</h2>" + html_table(labels, rows))
    latest = max(item["latest_data"] for item in results)
    return page("因子首检及后续有效期", f"""<h1>因子首检及后续有效期</h1>
<p>{escape(source)} · 挖掘快照 {escape(snapshot)} · 行情和标签最晚 {latest}</p>
<p>每个窗口固定首检达标的公式和原方向，在首检的最后一个收益标签成熟后开始复测。每段使用连续 20 个交易日的信号和 20 个交易日远期收益。</p>
<p>达标数包括该月达标的全部首检因子。连续达标数要求从后续第 1 月到该月每段都达标。</p>
{"".join(groups)}""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("training_protocol", type=Path, help="Protocol that defines the mining evaluation data")
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--months", type=int, default=3)
    parser.add_argument("--panel-root", type=Path, help="Updated panels organized as csi300 and csi500")
    args = parser.parse_args()
    if args.months < 1:
        parser.error("--months must be positive")
    protocol = json.loads(args.training_protocol.read_bytes())
    mining_protocol = json.loads((args.source / "protocol.json").read_bytes())
    if mining_protocol["data_protocol"] != protocol["fingerprint"]:
        raise ValueError("The mining data protocol differs from the supplied protocol")
    windows, gates, snapshot = load_snapshot(args.source, include_ast=True)
    if not snapshot:
        raise ValueError("Mining source has no completed batches")
    config = protocol["config"]
    if dict(zip(METRICS, config["reward"]["thresholds"], strict=True)) != gates:
        raise ValueError("Evaluation thresholds differ from the mining snapshot")
    torch.set_num_threads(2)
    grammar = Grammar(**config["grammar"])
    with torch.inference_mode():
        results = [cohort(window, config, grammar, gates, args.months, args.panel_root) for window in windows]
    time = datetime.fromisoformat(snapshot)
    output = args.output_root / f"factor_persistence_{args.source.name}_{time:%Y%m%d_%H%M%S}"
    output.mkdir(parents=True, exist_ok=True)
    for item in results:
        task = item["task"]
        write_details(output / f'{task["name"]}.csv', item)
        print(task["name"], len(item["window"]["candidates"]), len(item["candidates"]),
              item["first_label_end"], item["results"], flush=True)
    source = {"recent": "2025–2026 年模型", "history": "2015–2025 年模型"}.get(args.source.name, args.source.name)
    index = output / "index.html"
    index.write_text(overview(results, args.months, snapshot, source), encoding="utf-8")
    print(index.resolve(), flush=True)


if __name__ == "__main__":
    main()
