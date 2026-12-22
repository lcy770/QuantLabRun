"""Collect reviewed local results for the dual-PPO meeting report."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from mining_window_report import POOLS, load_snapshot
from single_factor.hierarchical.runtime.io import save_json


EXPERIMENTS = ROOT / "var/experiments"
REPORTS = ROOT / "var/reports"
MINING = EXPERIMENTS / "market_dual_csi_history_20261130/mining"
NODE = Path("seed_0/nodes/market_dual_ppo")
MODES = {
    "recent": ("2025–2026 固定库", EXPERIMENTS / "market_dual_csi_20261128/long_protocol/protocol.json",
               EXPERIMENTS / "market_dual_csi_20261128/long_results"),
    "history": ("2015–2025 动态库", EXPERIMENTS / "market_dual_csi_history_adaptive_gpu_20261201/protocol/protocol.json",
                EXPERIMENTS / "market_dual_csi_history_adaptive_gpu_20261201/results"),
}
COMPARISON = REPORTS / "factor_cutoff_comparison_20261201_022303"
SHORTLIST = REPORTS / "december_factor_shortlist_20261201_015410"


def read(path):
    return json.loads(path.read_bytes())


def name(path):
    return path.relative_to(ROOT).as_posix()


def query(label, rows, sources, detail, period=None):
    source = {"label": label, "files": [name(p) for p in sources],
              "evidenceFlow": [{"title": "本地审计数据", "detail": detail}]}
    if period:
        source["dataThrough"] = period
    return {"label": label, "rows": rows, "source": source}


def training():
    rows, paths = [], []
    for arm, (label, path, results) in MODES.items():
        progress_path = results / NODE / "progress.json"
        paths.extend((path, progress_path))
        protocol, progress = read(path), read(progress_path)
        worker = read(MINING / arm / "status.json")
        adaptive = protocol.get("adaptive_bank")
        schedule = protocol.get("coverage", {}).get("phase_wall_end_epoch", {})
        planned = schedule.get("continuation")
        plan = datetime.fromtimestamp(planned, ZoneInfo("Asia/Shanghai")).isoformat(timespec="minutes") if planned else None
        rows.append({"arm": arm, "model": label, "training_cutoff": protocol["dates"]["training_label_cutoff"],
                     "library_cutoff": protocol["dates"]["library_cutoff"],
                     "phase": "已完成" if progress["phase"] == "complete" else "GPU 联合续训",
                     "mining": "挖掘中" if worker["phase"] == "mining" else "等待最终检查点",
                     "joint": progress["continuation_iteration"], "lower": progress["lower_iteration"],
                     "upper": progress["upper_iteration"], "device": protocol["config"]["device"].upper(),
                     "capacity": adaptive["active_capacity"] if adaptive else protocol["config"]["lower"]["full_bank_size"],
                     "written": datetime.fromtimestamp(progress_path.stat().st_mtime, ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
                     "planned_joint_end": plan})
    return rows, paths


def learning_curves(trained):
    rows, paths = [], []
    for record in trained:
        arm = record["arm"]
        history = MODES[arm][2] / NODE / "training_history.json"
        paths.append(history)
        for event in read(history):
            tag = event.get("tag", "")
            if not tag.startswith("continuation_upper_"):
                continue
            batch = int(tag.rsplit("_", 1)[1]) + 1
            if batch <= record["joint"]:
                rows.append({"arm": arm, "batch": batch, "task": event["task"],
                             "return": event.get("mean_return"), "ic": event.get("mean_ic")})
    return rows, paths


def mining():
    rows, paths, source_times = [], [], {}
    for arm, (label, _, _) in MODES.items():
        folder = MINING / arm
        paths.extend([folder / "status.json"])
        if not (folder / "factors.sqlite3").is_file():
            continue
        paths.extend([folder / "factors.sqlite3", folder / "protocol.json"])
        windows, _, time = load_snapshot(folder)
        if time is None:
            continue
        source_times[arm] = time
        for window in windows:
            task = window["task"]
            count = len(window["candidates"])
            rows.append({"arm": arm, "model": label, "pool": POOLS[task["pool"]], "task": task["name"],
                         "window": task["name"].rsplit("_", 1)[-1],
                         "search": f'{task["search"]["start"][5:]} 至 {task["search"]["end"][5:]}',
                         "review": f'{task["feedback"]["start"][5:]} 至 {task["feedback"]["end"][5:]}',
                         "batches": window["batches"], "attempts": window["attempts"], "search_passed": count,
                         "reviewed": window["n_tested"], "review_passed": window["n_passed"],
                         "review_rate": window["n_passed"] / window["n_tested"] if window["n_tested"] else None,
                         "portfolio_ic": window["ic"], "portfolio_rank_ic": window["rank_ic"], "snapshot": time})
    return rows, paths, source_times


def comparisons():
    summaries = read(COMPARISON / "summary.json")
    payload = read(COMPARISON / "results.json")
    details = payload["windows"]
    keys = (("august_persistent", "8 月筛法"), ("october_recent", "10 月筛法"))
    summary_rows = []
    for pool, summary in summaries.items():
        for pipeline, label in keys:
            summary_rows.append(dict(summary["all_paired"][pipeline], pool=POOLS[pool], pipeline=label,
                                     windows=summary["paired_windows"], case="全部配对"))
            summary_rows.append(dict(summary["entry_45_sensitivity"][pipeline], pool=POOLS[pool], pipeline=label,
                                     windows=summary["entry_45_sensitivity_windows"], case="两组均买入至少 45 只"))
    rows = []
    for row in details:
        for pipeline, label in keys:
            result = row["result"][pipeline]
            portfolio = result["portfolio"] if result else {}
            rows.append({"pool": POOLS[row["pool"]], "window": row["window"], "pipeline": label,
                         "size": row["matched_size"], "passed": result["pass"] if result else None,
                         "rank_ic": portfolio.get("rank_ic"), "net_excess": portfolio.get("net_excess"),
                         "net_return": portfolio.get("net_return"), "bought": portfolio.get("entry_count")})
    return summary_rows, rows, {key: payload[key] for key in (
        "mining_snapshot", "historically_independent", "fee_per_side", "slippage_per_side", "top_k")}


def preparation():
    snapshot = read(SHORTLIST / "frozen_factors.json")
    durability, candidates = [], []
    for pool, section in snapshot["pools"].items():
        maturity = section["followup"]
        durability.append({"pool": POOLS[pool], "first": section["first_pass"], "next": section["full_month_survivors"],
                           "rate": section["full_month_survivors"] / section["first_pass"],
                           "selected": len(section["selected"]), "full_month": f'{maturity["start"]} 至 {maturity["end"]}',
                           "label_through": maturity["label_end"], "frozen": snapshot["frozen_at"]})
        for row in section["selected"]:
            candidates.append({"pool": POOLS[pool], "id": row["factor_id"][:10], "formula": row["formula"],
                               "direction": row["direction"], "next_rank_ic": row["followup_month"]["rank_ic"],
                               "next_ic": row["followup_month"]["ic"], "next_icir": row["followup_month"]["icir"],
                               "coverage": row["followup_month"]["coverage"], "fills": row["paper_fills"],
                               "recent_rank_ic": row["recent_check"]["rank_ic"], "net_return": row["net_return"],
                               "net_excess": row["net_excess_return"], "frozen": snapshot["frozen_at"]})
    return durability, candidates


def build(output, status):
    previous = read(output) if output.exists() else {}
    trained, training_sources = training()
    curves, curve_sources = learning_curves(trained)
    mined, mining_sources, source_times = mining()
    comparison, detail, design = comparisons()
    durability, candidates = preparation()
    assert len([w for w in mined if w["arm"] == "recent"]) == 12
    assert all(0 <= w["review_passed"] <= w["reviewed"] <= w["search_passed"] <= w["attempts"] for w in mined)
    assert len(comparison) == 8 and len(detail) == 24
    assert all(row["next"] <= row["first"] for row in durability)
    now = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")
    title = "双层 PPO 因子研究阶段汇报"
    payload = dict(previous, title=title, surface="report", status="reviewed", buildStatus=status,
                   generatedAt=now, filters=[], report={"asOf": now[:10],
                                                       "originalQuestion": "两套双层 PPO 模型已取得哪些结果，近期数据能否提高因子筛选效果，怎样安排下一轮续训？"})
    payload["comparisonDesign"] = design
    payload["queries"] = {
        "training": query("训练检查点与启用配置", trained, training_sources,
                          "按已落盘联合训练批次读取进度。下层与上层单独阶段批次不含联合阶段；计划截止为协议时间。", now[:10]),
        "learning_curves": query("联合阶段训练曲线", curves, curve_sources,
                                 "联合阶段上层 PPO 日志中的逐批次回报和 IC，只纳入进度文件已确认的批次。回报是 PPO 的 rollout 回报。", now[:10]),
        "mining": query("滚动窗口挖掘明细", mined, mining_sources,
                        "按模型、股票池和原窗口分别去重。达标率分母为该窗口实际获得后续检验指标的去重公式。"
                        "阶段分数来自训练反馈对应的等权纸面组合；组合 IC 与 RankIC 按批次平均。"
                        f"各模型快照时点为 {source_times}。", now[:10]),
        "cutoffs": query("两种筛法的配对汇总", comparison, [COMPARISON / "summary.json", COMPARISON / "results.json"],
                         "每次在同一个原挖掘窗口中取等数目的因子。所列均值以配对窗口为单位，回报基准为同池等权。"
                         "11 月 2 日开盘至 11 月 25 日收盘共 18 个交易日。", "2026-11-25"),
        "cutoff_details": query("8 月与 10 月筛法逐窗口配对", detail, [COMPARISON / "results.json"],
                                "8 月组锁定后需经 9、10 月复测，10 月组用 10 月底已成熟标签。3 个窗口缺少配对，保留空值。", "2026-11-25"),
        "persistence": query("完整次月复测", durability, [SHORTLIST / "frozen_factors.json"],
                             "只显示首检标签成熟后具备完整 20 日复测的两组。首检与次月均按同一原方向和四项门槛。"
                             "数值来自 12 月名单冻结时的快照。", "2026-11-25"),
        "december": query("12 月开盘前冻结名单", candidates, [SHORTLIST / "frozen_factors.json"],
                          "公式是已冻结的研究候选。净收益与超额均为历史纸面测算，扣除模型中固定手续费和滑点。"
                          "12 月未来收益字段尚未产生。", "2026-11-25"),
    }
    save_json(output, payload)
    print(output)
    print("training", [(r["model"], r["phase"], r["joint"]) for r in trained])
    print("recent mining",sum(row["batches"] for row in mined if row["arm"]=="recent"),
          sum(row["attempts"] for row in mined if row["arm"]=="recent"), source_times)
    print("persistence",[(r["pool"], r["first"], r["next"], r["selected"]) for r in durability])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--status", choices=("creating", "updating", "complete", "paused"), default="creating")
    args = parser.parse_args()
    build(args.snapshot.resolve(), args.status)
