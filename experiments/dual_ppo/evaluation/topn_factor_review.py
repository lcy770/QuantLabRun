"""Backtest the frozen two-pass factor cohort over the covered 2026 sessions."""
from argparse import ArgumentParser
from contextlib import closing
from html import escape
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.dual_ppo.evaluation.long_factor_validation import BACKTEST, DATA_END, POOLS, ROOT, Pool, mining
from mining_window_report import html_table, page, simple_row
from random_followup_live import catalog, eligible, freeze, load_calendar
from single_factor.hierarchical.evaluation.metrics import portfolio_curve
from single_factor.hierarchical.generation.evaluation import load_slice
from single_factor.hierarchical.selection.evaluation import SelectionEvaluator

ARMS = {"recent": "固定库 PPO", "history": "动态库 PPO"}
BASE_DATE = "2025-12-31"
TOPS = (30, 50, 80)
SETTINGS = {**BACKTEST, "initial_cash": 1_000_000}
GATES = {
    "absolute": ("费后收益", 0.0),
    "excess": ("相对全收益指数的费后超额", .05),
    "drawdown": ("最大回撤上限", .20),
    "ir": ("年化信息比率", .5),
    "winning_months": ("超额为正的月份", 6),
    "fill": ("模拟成交率", .90),
    "invested": ("平均股票仓位", .80),
    "robust": ("Top30 和 Top80 的费后超额", 0.0),
}


def cohort_for_pool(snapshot, name, config, protocol, grammar):
    checks = [row for row in snapshot["mature"] if row["pool"] == name]
    if len(checks) != 1:
        raise ValueError(f"Expected one mature window in the fixed snapshot for {name}")
    row = checks[0]
    tasks = {task["name"]: task for task in protocol["tasks"]}
    task = tasks[row["task"]]
    maturity, periods, cache, cutoff = load_calendar(task, config)
    current_period, recorded_period = periods[0], row["periods"][0]
    if (cutoff != snapshot["pricesThrough"] or not current_period["mature"]
            or any(current_period[k] != recorded_period[k] for k in ("start", "end", "label_end"))):
        raise ValueError("Follow-up calendar is not the frozen calendar")
    pane = load_slice({"cache": str(cache), "start": current_period["start"], "end": current_period["end"]},
                      config["target_horizon"], config["lookback"], config["future_days"])
    if len(pane.dates) != 20 or not maturity < str(pane.dates[0]) or str(pane.ends[-1]) != current_period["label_end"]:
        raise ValueError("Invalid follow-up date boundaries")
    evaluator = SelectionEvaluator(grammar, {"followup": pane}, dict(config, market_width=0, signal_cache_size=8))
    result = {}
    measured = {}
    gates = snapshot["gates"]
    for arm in ARMS:
        with closing(catalog(arm)) as db:
            db.execute("BEGIN")
            prefix = snapshot["models"][arm]["batches"]
            metadata = dict(db.execute("SELECT key,value FROM metadata"))
            if metadata["protocol"] != protocol["fingerprint"]:
                raise ValueError(f"Protocol mismatch in {arm}")
            candidates = freeze(db, prefix, gates, tasks)[task["name"]]
        if len(candidates) != row["first"][arm]:
            raise ValueError(f"First-check count mismatch for {arm}/{name}")
        passed = 0
        for index, (identity, (direction, first, formula, ast)) in enumerate(candidates.items(), 1):
            key = (identity, direction)
            if key not in measured:
                tree = grammar.validate(mining.Node.from_dict(json.loads(ast)))
                if tree.id != identity or tree.text() != formula:
                    raise ValueError(f"Formula identity mismatch for {identity}")
                scores = evaluator.directed_metrics(tree, "followup", direction)
                measured[key] = scores if eligible(scores, gates, direction) else None
            if measured[key] is not None:
                passed += 1
                item = result.setdefault(key, {"factor_id": identity, "direction": direction, "formula": formula,
                                               "ast": json.loads(ast), "retest": measured[key], "sources": {}})
                item["sources"][arm] = {"task": task["name"], "first_check": first, "ledger_prefix": prefix}
            if index % 1000 == 0:
                print(name, arm, "retests recomputed", index, "/", len(candidates), flush=True)
        if passed != recorded_period["counts"][arm]["continuous"]:
            raise ValueError(f"Follow-up count mismatch for {arm}/{name}: {passed}")
        print(name, arm, "reproduced passes", passed, flush=True)
    return list(result.values())


def verify_execution_coverage(pool, first, last):
    fields = ["trade_date", "security_id", "open", "close", "limit_up_price", "limit_down_price", "quote_status"]
    data = pd.read_parquet(ROOT / "var" / pool.name / "daily/2026.parquet", columns=fields)
    dates = pool.panel.dates[first + 1 : last + 1]
    index = pd.MultiIndex.from_frame(data[["trade_date", "security_id"]].assign(
        trade_date=pd.to_datetime(data.trade_date), security_id=data.security_id.astype(str)))
    day, stock = np.nonzero(pool.member[first + 1 : last + 1])
    expected = pd.MultiIndex.from_arrays([dates[day], np.asarray(pool.panel.stock_ids)[stock]])
    if not index.is_unique or len(index) != len(expected) or not expected.isin(index).all():
        raise ValueError("2026 execution data differs from the historical membership panel")
    missing_limits = data.limit_up_price.isna() | data.limit_down_price.isna()
    return {"rows": len(index), "sessions": len(dates), "first": str(dates[0].date()),
            "last": str(dates[-1].date()), "limit_rows_missing": int(missing_limits.sum()),
            "suspensions": int(data.quote_status.eq("confirmed_suspended").sum())}


def scenario(execution, signal, benchmark, top):
    result = portfolio_curve(execution, signal, {**SETTINGS, "top_k": top})
    daily = result.pop("daily")
    nav = np.array([row["nav"] for row in daily])
    relative = nav / benchmark
    if len(nav) != len(benchmark) or not np.isfinite(relative).all() or np.any(nav <= 0):
        raise ValueError("Invalid portfolio or benchmark valuation")
    strategy_daily = nav[1:] / nav[:-1] - 1
    benchmark_daily = benchmark[1:] / benchmark[:-1] - 1
    active = strategy_daily - benchmark_daily
    tracking_error = active.std(ddof=1)
    intervals = pd.Series(relative[1:], index=pd.to_datetime([row["date"] for row in daily[1:]]))
    month_ends = intervals.groupby(intervals.index.to_period("M")).last()
    changes = np.array(month_ends) / np.r_[relative[0], np.array(month_ends)[:-1]] - 1
    return {**result, "net_excess": float(relative[-1] - 1), "benchmark_return": float(benchmark[-1] - 1),
            "information_ratio": float(np.sqrt(252) * active.mean() / tracking_error) if tracking_error > 0 else None,
            "winning_months": int((changes > 0).sum()), "total_months": len(changes),
            "invested": float(1 - np.mean([row["cash_weight"] for row in daily[1:]])),
            "monthly_excess": {str(month): float(value) for month, value in zip(month_ends.index, changes, strict=True)}}


def pass_conditions(scenarios):
    main = scenarios["50"]
    value = lambda name: GATES[name][1]
    return {
        "absolute": main["net_return"] > value("absolute"),
        "excess": main["net_excess"] >= value("excess"),
        "drawdown": main["maximum_drawdown"] >= -value("drawdown"),
        "ir": main["information_ratio"] is not None and main["information_ratio"] >= value("ir"),
        "winning_months": main["winning_months"] >= value("winning_months"),
        "fill": main["fill_ratio"] >= value("fill"),
        "invested": main["invested"] >= value("invested"),
        "robust": all(scenarios[str(top)]["net_excess"] > value("robust") for top in (30, 80)),
    }


@torch.inference_mode()
def run_pool(output, name):
    snapshot = mining.read_json(output / "cohort_snapshot.json")
    config, _ = mining.mining_protocol()
    protocol = mining.read_json(mining.MINING / "recent/protocol.json")
    grammar = mining.Grammar(**config["grammar"])
    torch.set_num_threads(1)
    pool = Pool(name, config["lookback"])
    first, last = pool.bounds(BASE_DATE, DATA_END)
    if str(pool.dates[first]) != BASE_DATE or str(pool.dates[last]) != snapshot["pricesThrough"]:
        raise ValueError("Missing required benchmark anchors")
    coverage = verify_execution_coverage(pool, first, last)
    execution, benchmark = pool.execution(first, last, opening_only=True)
    features = pool.features(first, last)
    cohort = cohort_for_pool(snapshot, name, config, protocol, grammar)
    for index, item in enumerate(cohort, 1):
        tree = grammar.validate(mining.Node.from_dict(item["ast"]))
        raw = grammar.compile(tree).evaluate(features).detach().cpu().numpy()
        valid = pool.member[first:last + 1] & np.isfinite(raw)
        signal = np.where(valid, raw * item["direction"], np.nan)
        metrics = {str(top): scenario(execution, signal, benchmark, top) for top in TOPS}
        conditions = pass_conditions(metrics)
        item.update(pool=name, top=metrics, checks=conditions, historical_pass=all(conditions.values()),
                    independent_sample=False)
        if index % 50 == 0 or index == len(cohort):
            print(name, "TopN backtests", index, "/", len(cohort), flush=True)
    mining.save_json(output / f"{name}.json", {"coverage": coverage, "factors": cohort})


def describe(results):
    summary = []
    for name, data in results.items():
        factors = data["factors"]
        arms = {}
        for arm in ARMS:
            sourced = [item for item in factors if arm in item["sources"]]
            arms[arm] = {"tested": len(sourced), "passed": sum(item["historical_pass"] for item in sourced)}
        top50 = [item["top"]["50"] for item in factors]
        summary.append({
            "pool": name, "arms": arms, "unique_tested": len(factors),
            "unique_passed": sum(item["historical_pass"] for item in factors),
            "benchmark_return": top50[0]["benchmark_return"] if top50 else None,
            "best_top50_return": max((item["net_return"] for item in top50), default=None),
            "excess_gate_passed": sum(item["checks"]["excess"] for item in factors),
            "coverage": data["coverage"],
        })
    return summary


def render(output):
    results = {name: mining.read_json(output / f"{name}.json") for name in POOLS}
    info = describe(results)
    qualified = [factor for data in results.values() for factor in data["factors"] if factor["historical_pass"]]
    qualified.sort(key=lambda row: (-row["top"]["50"]["net_excess"], row["pool"], row["factor_id"]))
    mining.save_json(output / "shortlist.json", {
        "gates": {k: v[1] for k, v in GATES.items()}, "settings": SETTINGS, "topn": TOPS, "summary": info,
        "historical_pass": qualified, "independently_confirmed": [],
    })
    def percent(value):
        return f"{value:.2%}" if value is not None else "—"

    summary = [simple_row(POOLS[row["pool"]], row["unique_tested"], row["unique_passed"],
                          percent(row["benchmark_return"]), percent(row["best_top50_return"]), row["excess_gate_passed"],
                          *[f'{row["arms"][arm]["passed"]} / {row["arms"][arm]["tested"]}' for arm in ARMS])
               for row in info]
    factors = []
    for row in qualified:
        a, main, c = (row["top"][str(n)] for n in TOPS)
        source = "、".join(ARMS[arm] for arm in row["sources"])
        factors.append(simple_row(escape(row["formula"]), row["direction"], POOLS[row["pool"]], source,
                                  f'{main["net_return"]:.2%}', f'{main["net_excess"]:.2%}',
                                  f'{-main["maximum_drawdown"]:.2%}', f'{main["information_ratio"]:.2f}',
                                  f'{main["winning_months"]}/{main["total_months"]}',
                                  f'{a["net_excess"]:.2%}', f'{c["net_excess"]:.2%}'))
    intro = """<h1>2026 年 TopN 因子回测</h1>
<p>两池均覆盖 2026 年 1 月 5 日至 11 月 25 日，共 216 个交易日。用 2025 年 12 月 31 日收盘信号参与首个开盘交易。</p>
<p>主策略为 Top50 等权，每 5 个交易日调仓，收盘生成信号、次日开盘交易，以对应官方全收益指数为基准。单边费率 0.15%，滑点 0.05%，最低费用 5 元，初始资金 100 万元，期末按收盘估值。</p>
<p>精确涨跌停价缺失时，用开盘相对昨收的 ±4.8% 保守限制。模拟执行纳入历史成分股、报价和停牌状态，按连续持股计价。</p>
<p>Top50 要求费后收益为正、费后超额至少 5%、最大回撤不超过 20%、年化信息比率至少 0.5、11 个月中至少 6 个月超额为正、模拟成交率至少 90%、平均股票仓位至少 80%。Top30 和 Top80 都需有正超额。</p>
<p>候选的生成和复测使用过本期收益标签。以下名单为 2026 年历史回测达标因子，独立样本确认仍待新的行情。</p>
<p><a href="shortlist.json">入选公式与全部指标</a> · <a href="csi300.json">沪深300 全量结果</a> · <a href="csi500.json">中证500 全量结果</a> · <a href="cohort_snapshot.json">候选冻结记录</a></p>"""
    table = html_table(("股票池", "去重后回测数", "最终达标数", "全收益指数", "最高 Top50 费后收益",
                        "Top50 超额 ≥ 5% 的数量", "固定库 达标/回测", "动态库 达标/回测"), summary)
    selected = html_table(("公式", "方向", "股票池", "候选来源", "Top50 费后收益", "Top50 费后超额",
                           "Top50 最大回撤", "Top50 信息比率", "Top50 超额为正月份",
                           "Top30 费后超额", "Top80 费后超额"), factors)
    (output / "index.html").write_text(page("2026 年 TopN 因子回测", intro + table + "<h2>历史回测达标名单</h2>"
                                            + (selected if factors else "<p>本次没有达到全部门槛的因子。</p>")), encoding="utf-8")
    print(json.dumps({"summary": info, "historical_pass": len(qualified)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pool", choices=POOLS)
    args = parser.parse_args()
    if args.pool:
        run_pool(args.output, args.pool)
    else:
        render(args.output)
