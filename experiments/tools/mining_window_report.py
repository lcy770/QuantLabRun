"""Export a read-only SQLite snapshot as independent per-window factor reports."""

import argparse
import csv
from collections import defaultdict
from contextlib import closing
from datetime import datetime
from html import escape
import json
import math
from pathlib import Path
import sqlite3


METRICS = ("ic", "rank_ic", "icir", "coverage")
METRIC_NAMES = ("IC", "RankIC", "ICIR", "覆盖率")
POOLS = {"csi300": "沪深300", "csi500": "中证500"}
STAGES = (("fit", "定方向"), ("search", "挖掘与初筛"), ("validation", "选组合"), ("feedback", "后续检验"))

STYLE = """
:root{color-scheme:light;--ink:#182a39;--muted:#536678;--line:#d7e2e9;--blue:#175b93;--good:#146443}
*{box-sizing:border-box}
body{margin:0;background:#f4f7fa;color:var(--ink);font:15px/1.55 system-ui,'Microsoft YaHei',sans-serif}
main{max-width:1600px;margin:auto;padding:30px clamp(14px,3.5vw,50px) 52px}
h1{font-size:clamp(23px,3vw,34px);margin:8px 0}
h2{font-size:20px;margin:25px 0 10px}
p{margin:8px 0;color:var(--muted)}
a{color:var(--blue);text-underline-offset:3px}
.frame{overflow:auto;background:#fff;border:1px solid var(--line);border-radius:9px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:8px 11px;text-align:right;border-bottom:1px solid #e5edf2}
th{background:#eaf1f6;font-size:13px;white-space:nowrap;color:#31475c}
th:first-child,td:first-child{text-align:left}
tr:last-child td{border-bottom:0}
tbody tr:hover{background:#f5f9fc}
.dates{white-space:nowrap}
.chips,.toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:8px 14px;margin:15px 0}
.chip{background:#fff;border:1px solid var(--line);border-radius:7px;padding:6px 10px}
input,select{font:inherit;padding:6px 9px;border:1px solid #aabcc9;border-radius:5px;background:white;color:var(--ink)}
input{min-width:min(250px,100%)}
.stage{max-width:660px}
.formula{min-width:240px;max-width:520px;overflow-wrap:anywhere;white-space:normal}
.formula code{font-size:12px}
.details td,.details th{white-space:nowrap}
.details .formula{white-space:normal}
.pass{color:var(--good);font-weight:650}
.fail{color:#9e440d}
[hidden]{display:none!important}
"""

FILTER = """
const rows = Array.from(document.querySelectorAll('#formulas tbody tr'));
const query = document.getElementById('query');
const mode = document.getElementById('mode');
function applyFilter() {
  const term = query.value.trim().toLowerCase();
  let count = 0;
  for (const row of rows) {
    const visible = (mode.value === 'all' || mode.value === row.dataset.state)
      && row.cells[0].textContent.toLowerCase().includes(term);
    row.hidden = !visible;
    count += Number(visible);
  }
  document.getElementById('matches').textContent = '显示 ' + count + ' 个公式';
}
query.addEventListener('input', applyFilter);
mode.addEventListener('change', applyFilter);
applyFilter();
"""


def load_snapshot(source, *, include_ast=False):
    protocol = json.loads((source / "protocol.json").read_bytes())
    tasks = {task["name"]: task for task in protocol["tasks"]}
    gates = dict(zip(METRICS, protocol["thresholds"], strict=True))
    batches, observations = defaultdict(list), defaultdict(list)
    database = (source / "factors.sqlite3").resolve()
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        for row in db.execute("SELECT * FROM batches ORDER BY batch"):
            batches[row["task"]].append(dict(row))
        for row in db.execute("""
            SELECT b.task, b.batch, b.seed, f.factor_id, f.formula, o.direction,
                   o.selected, o.search_metrics, o.feedback_metrics,
                   CASE WHEN ? THEN f.ast_json END AS ast_json
            FROM observations o JOIN batches b USING (batch) JOIN factors f USING (factor_id)
            ORDER BY b.batch, f.factor_id
        """, (include_ast,)):
            item = dict(row)
            ast_json = item.pop("ast_json")
            if include_ast:
                item["ast_json"] = json.loads(ast_json)
            item["search"] = json.loads(item.pop("search_metrics"))
            raw_feedback = item.pop("feedback_metrics")
            item["feedback"] = json.loads(raw_feedback) if raw_feedback is not None else None
            metrics = item["feedback"]
            item["pass"] = bool(
                metrics and item["direction"] in (-1, 1)
                and not metrics.get("invalid_values") and not metrics.get("error")
                and all(metrics.get(key) is not None and math.isfinite(metrics[key])
                        and metrics[key] >= gates[key] for key in METRICS)
            )
            observations[row["task"]].append(item)

    if set(batches) - set(tasks) or set(observations) - set(batches):
        raise ValueError("Observed tasks must exist in the mining protocol")
    windows = []
    for name, task in tasks.items():
        events = batches[name]
        records = observations[name]
        if len(records) != sum(row["qualified"] for row in events):
            raise ValueError(f"Candidate rows and batch counters differ for {name}")
        if any(row["pool"] != task["pool"] for row in events):
            raise ValueError(f"Pool mismatches protocol for {name}")
        groups = defaultdict(list)
        for record in records:
            groups[record["factor_id"]].append(record)
        candidates = []
        for group in groups.values():
            if len({row["direction"] for row in group}) != 1:
                raise ValueError(f"Formula direction varies within {name}")
            passing = [row for row in group if row["pass"]]
            scored = [row for row in group if row["feedback"] is not None]
            exemplar = (passing or scored or group)[0]
            candidates.append(dict(exemplar, appearances=len(group), passes=len(passing),
                                   state="pass" if passing else "fail" if scored else "unscored"))
        candidates.sort(key=lambda row: ({"pass": 0, "fail": 1, "unscored": 2}[row["state"]],
                                         -((row["feedback"] or {}).get("rank_ic") or 0), row["factor_id"]))
        windows.append({"task": task, "name": name, "records": records, "candidates": candidates,
                        "attempts": sum(row["attempts"] for row in events), "batches": len(events),
                        "n_passed": sum(row["state"] == "pass" for row in candidates),
                        "n_tested": sum(row["state"] != "unscored" for row in candidates),
                        "ic": sum(row["ic"] for row in events) / len(events) if events else None,
                        "rank_ic": sum(row["rank_ic"] for row in events) / len(events) if events else None})
    recorded = max((row["recorded_at"] for events in batches.values() for row in events), default=None)
    return windows, gates, recorded


def page(title, body, script=""):
    return f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(title)}</title><style>{STYLE}</style>
<main>{body}</main>
{f"<script>{script}</script>" if script else ""}
</html>
"""


def interval(task, key):
    return f"{task[key]['start']} 至 {task[key]['end']}"


def metric(value, name=""):
    if value is None:
        return "—"
    return f"{value:.1%}" if name == "coverage" else f"{value:.4f}"


def chips(parts):
    return '<div class="chips">' + "".join(f'<span class="chip">{part}</span>' for part in parts) + "</div>"


def gate_text(gates):
    return "、".join(f"{label} ≥ {value:.0%}" if key == "coverage" else f"{label} ≥ {value:g}"
                    for key, label, value in zip(METRICS, METRIC_NAMES, gates.values(), strict=True))


def html_table(headers, rows, *, css="", element_id=""):
    head = "".join(f'<th scope="col">{cell}</th>' for cell in headers)
    body = "".join(f"<tr{attrs}>" + "".join(f"<td{cell_attrs}>{value}</td>" for value, cell_attrs in cells)
                   + "</tr>" for attrs, cells in rows)
    table_id = f' id="{element_id}"' if element_id else ""
    return (f'<div class="frame {css}"><table{table_id}>'
            f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>")


def simple_row(*values):
    return "", [(value, "") for value in values]


def overview(windows, gates, saved):
    groups = []
    for pool, pool_label in POOLS.items():
        rows = []
        for number, item in enumerate((w for w in windows if w["task"]["pool"] == pool), 1):
            name = item["name"]
            task = item["task"]
            rows.append(simple_row(f'<a href="{name}.html">窗口 {number} · 公式明细</a>',
                                   interval(task, "search"), interval(task, "feedback"),
                                   f'{item["batches"]:,}', f'{item["attempts"]:,}',
                                   f'{len(item["candidates"]):,}', f'{item["n_tested"]:,}',
                                   f'<b>{item["n_passed"]:,}</b>', metric(item["ic"]), metric(item["rank_ic"])))
        groups.append(f"<h2>{pool_label}</h2>" + html_table(
            ("窗口", "挖掘与初筛日期", "后续检验日期", "批次", "提案", "初筛达标", "已检验", "后续达标",
             "组合平均 IC", "组合平均 RankIC"), rows))
    return page("逐窗口挖因子结果", f"""
<h1>逐窗口挖因子结果</h1>
<p>2025–2026 年冻结模型 · 数据快照截至北京时间 {escape(saved)}</p>
<p>每行按该股票池、该窗口的公式去重。点击窗口可查看公式和逐批 CSV。</p>
<p>四项门槛为 {gate_text(gates)}。组合指标为该窗口各批次的后续检验平均值。</p>
{"".join(groups)}
""")


def detail(item, gates, saved, ordinal):
    name = item["name"]
    task = item["task"]
    title = f"{POOLS[task['pool']]} · 窗口 {ordinal}"
    stages = html_table(("阶段", "日期"), [simple_row(label, interval(task, key)) for key, label in STAGES],
                        css="stage")
    rows = []
    for row in item["candidates"]:
        state = row["state"]
        status = {"pass": "达标", "fail": "未达标", "unscored": "未检验"}[state]
        formula = f'<code title="{row["factor_id"]}">{escape(row["formula"])}</code>'
        cells = [(formula, ' class="formula"'),
                 ("+1" if row["direction"] == 1 else "−1", ""),
                 (status, f' class="{state}"'),
                 (f'{row["appearances"]} / {row["passes"]}', "")]
        for segment in ("search", "feedback"):
            values = row[segment] or {}
            cells.extend((metric(values.get(key), key), "") for key in METRICS)
        rows.append((f' data-state="{state}"', cells))
    headers = ("公式", "方向", "后续检验", "出现 / 通过次数",
               *(f"{prefix} {label}" for prefix in ("初筛", "后续") for label in METRIC_NAMES))
    table = html_table(headers, rows, css="details", element_id="formulas")
    return page(title, f"""
<a href="index.html">返回全部窗口</a>
<h1>{title}</h1>
<p>2025–2026 年冻结模型 · 数据快照截至北京时间 {escape(saved)}</p>
{stages}
{chips((f'{item["batches"]:,} 批', f'{item["attempts"]:,} 次提案',
        f'{len(item["candidates"]):,} 个初筛达标公式', f'{item["n_passed"]:,} 个后续达标公式',
        f'组合平均 IC {metric(item["ic"])}', f'组合平均 RankIC {metric(item["rank_ic"])}'))}
<p>后续检验门槛为 {gate_text(gates)}。+1 按公式原方向计算，−1 按反方向计算。</p>
<p>同一窗口内每个公式显示一行。重复出现时，指标取最早的达标记录，其次取最早的已检验记录。CSV 保留每次出现的完整记录。</p>
<div class="toolbar">
  <label>搜索公式 <input id="query" type="search"></label>
  <label>后续检验 <select id="mode"><option value="all">全部公式</option><option value="pass">仅达标</option>
    <option value="fail">未达标</option><option value="unscored">未检验</option></select></label>
  <span id="matches"></span><a href="{name}.csv" download>下载本窗口逐批 CSV</a>
</div>
{table}
""", FILTER)


def write_csv(path, item):
    task = item["task"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("股票池", "窗口", "挖掘开始", "挖掘结束", "后续检验开始", "后续检验结束",
                         "批次", "随机种子", "公式ID", "公式", "方向", "被选入组合", "后续检验状态",
                         *(f"{prefix}_{label}" for prefix in ("初筛", "后续") for label in METRIC_NAMES)))
        for row in item["records"]:
            state = "达标" if row["pass"] else "未达标" if row["feedback"] is not None else "未检验"
            writer.writerow((POOLS[task["pool"]], item["name"], task["search"]["start"], task["search"]["end"],
                             task["feedback"]["start"], task["feedback"]["end"], row["batch"], row["seed"],
                             row["factor_id"], row["formula"], row["direction"], row["selected"], state,
                             *((row[seg] or {}).get(key) for seg in ("search", "feedback") for key in METRICS)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output_root", type=Path)
    args = parser.parse_args()
    windows, gates, latest = load_snapshot(args.source)
    if latest is None:
        raise ValueError("No completed mining batches are available")
    time = datetime.fromisoformat(latest)
    saved = time.strftime("%Y-%m-%d %H:%M:%S")
    output = args.output_root / f"mining_windows_{time:%Y%m%d_%H%M%S}"
    output.mkdir(parents=True, exist_ok=True)
    counters = defaultdict(int)
    for item in windows:
        pool = item["task"]["pool"]
        counters[pool] += 1
        name = item["name"]
        (output / f"{name}.html").write_text(detail(item, gates, saved, counters[pool]), encoding="utf-8")
        write_csv(output / f"{name}.csv", item)
        print(pool, counters[pool], item["task"]["search"]["start"], item["task"]["search"]["end"],
              item["task"]["feedback"]["start"], item["task"]["feedback"]["end"],
              item["batches"], item["attempts"], len(item["candidates"]), item["n_passed"],
              metric(item["ic"]), metric(item["rank_ic"]))
    (output / "index.html").write_text(overview(windows, gates, saved), encoding="utf-8")
    print((output / "index.html").resolve())


if __name__ == "__main__":
    main()
