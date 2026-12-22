"""Verify and summarize completed chronological PPO comparisons."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, median
import json

POOLS = ("csi300", "csi500")
UPPER = ("historical_ic", "random", "ic_ppo", "portfolio_ppo")
LOWER = ("random_edit", "untrained_editor", "trained_editor")
DRAWDOWN_TOLERANCE = .02


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(fold, directory, seed):
    year = fold["year"]
    assert not fold["short"] and len(fold["training_windows"]) == 8
    assert {value["id"] for value in fold["seed_bank"]} and fold["upper_training_pools"] >= 4
    assert len({value["id"] for value in fold["seed_bank"]}) == len(fold["seed_bank"])
    assert all(value["feedback"]["label_end"] < f"{year}-01-01" for value in fold["training_windows"])
    assert (directory / f"{year}-seed{seed}.pt").is_file()
    assert fold["selection_lock"] == read(directory / f"{year}-seed{seed}-lock.json")
    for phase, pools in fold["phases"].items():
        assert set(pools) == set(POOLS)
        for record in pools.values():
            windows = record["windows"]
            ordered = [name for name in ("fit", "search", "validation", "feedback", "retest") if name in windows]
            assert all(windows[a]["label_end"] < windows[b]["start"] for a, b in zip(ordered, ordered[1:]))
            assert windows[ordered[-1]]["label_end"] <= record["calendar"]["end"]
            if "upper" in record:
                roster = {item["id"] for item in record["roster"]}
                for arm in record["upper"].values():
                    assert all(len(set(group)) == 5 and set(group) <= roster for group in arm["selected"])
                    assert len(arm["daily"]) == record["calendar"]["sessions"]
                    assert abs(arm["daily"][-1]["nav"] - 1 - arm["net_return"]) < 1e-9
            if phase == "validation":
                assert all(row["attempts"] == 320 and row["consecutive_pass"] <= row["first_pass"]
                           <= row["search_pass"] <= row["unique_new"] <= 320 for row in record["lower"].values())


def pct(value):
    return f"{100 * value:+.2f}%"


def add_diagnostics(text, directory, seed, folds):
    original = directory / "original-diagnosis.json"
    if original.is_file():
        source = read(original)
        upper, lower = source["upper"], source["lower"]
        text.extend(["", "## 原模型定位", "",
                     f"GPU 动态历史模型的联合上层 {upper['updates']} 批中，{upper['all_members_selected']} 批平均选完候选，"
                     f"{upper['target_degenerate']} 批的目标回报方差不足。",
                     f"下层执行了 {lower['optimizer_steps']} 个优化步，Critic 解释方差中位数为 {lower['ev_median']:+.3f}。"
                     f"使用最多的起始因子占 {100 * source['history_adaptive']['top_start_share']:.2f}% 的尝试。",
                     "", "[原模型日志统计](original-diagnosis.json)"])
    continuation = directory / "continuation-sensitivity.json"
    if continuation.is_file():
        samples = read(continuation)["summary"]
        text.extend(["", "## 原下层续采样复核", "", "8 个冻结状态的 CPU 实测中位数。每个状态固定公式、策略与 Critic，去掉计时噪声后复测抽样误差。",
                     "", "| 每状态采样次数 | 回报估计波动 | 秒/状态 |", "|---:|---:|---:|"])
        text.extend(f"| {name} | {row['stdev']:.5f} | {row['seconds_per_state']:.4f} |" for name, row in samples.items())
        text.extend(["", "[逐状态结果](continuation-sensitivity.json)"])
    individual = directory / f"individual-backtests-seed{seed}.json"
    if individual.is_file():
        result = read(individual)
        text.extend(["", "## 因子逐只回测", "",
                     "通过上半年两次检验的因子按原方向进入下半年。Top50 使用次日开盘执行，每 20 个交易日调仓。",
                     "通过门槛为净收益大于零、全收益指数超额至少 1%、最大回撤不超过 10%、成交率至少 90%，"
                     "至少 6 个完整调仓周期且超额为正的周期占至少 55%。", "",
                     "| 年份 | 股票池 | 随机编辑 | 未训练编辑器 | 短训编辑器 | 后段奖励 |",
                     "|---|---|---:|---:|---:|---:|"])
        for year, pools in result["folds"].items():
            for name, row in pools.items():
                counts = row["counts"]
                scores = [f"{counts[arm]['passed']} / {counts[arm]['candidates']}" if arm in counts else "—"
                          for arm in (*LOWER, "persistence_reward")]
                text.append("| " + " | ".join((year, name, *scores)) + " |")
        text.extend(["", f"[因子公式及回测明细]({individual.name})"])
    alternate = directory / f"2025-seed{seed}-lower-reward.json"
    if alternate.is_file():
        result = read(alternate)
        text.extend(["", "## 下层奖励单变量复核", "",
                     "后段奖励使用训练期内搜索段与其后已结算段各一半的质量改变量。起点、动作、优化预算与四项门槛相同。",
                     "表中为各方法在同一时期连续两次检验均达标的公式数，每种方法 320 次尝试。", "",
                     "| 时期 | 股票池 | 随机编辑 | 未训练编辑器 | 原短训奖励 | 后段奖励 |",
                     "|---|---|---:|---:|---:|---:|"])
        for phase, pools in result["phases"].items():
            for name, row in pools.items():
                counts = [str(row["counts"][arm]["consecutive_pass"]) for arm in (*LOWER, "persistence_reward")]
                text.append("| " + " | ".join(("2025 上半年" if phase == "validation" else "2025 下半年", name, *counts)) + " |")
        text.extend(["", f"[日期、达标公式及训练记录]({alternate.name})"])
    text.extend(["", "## 可复现范围", "",
                 "每轮抽取 8 个历史训练任务，从 384 个文法样本中筛到 64 个初始公式。"
                 "单随机种子、每臂 16 次更新和两层分开测试，测的是是否有继续放大实验的依据。",
                 "表达式可用历史缓存中的 54 个字段。上下层沿用沪深 300 和中证 500 的 20 日趋势、20 日波动率、"
                 "60 日回撤、两指数趋势差及股票池标识。",
                 "A 股两池使用当日真实成分。收益标签以信号次日开盘为起点，持有 20 个交易日。"
                 "缺少开盘涨跌停价格的记录按开盘缺口 4.8% 保守判断。组合按复权价与模拟费用核算，使用按比例股数。",
                 "首个历史拟合窗口从 " + min(item["fit"]["start"] for fold in folds for item in fold["training_windows"])
                 + " 开始。2023–2025 年数据属于历史回放，三轮验证锁独立于对应历史回测切片。",
                 "", "在项目根目录以 `var/venvs/dualppo/Scripts/python.exe` 依次运行以下入口。", "", "```text",
                 "-m experiments.dual_ppo.evaluation.walk_forward_selector_trial var/reports/ppo_walk_forward_20261206 --year 2023",
                 "-m experiments.dual_ppo.evaluation.walk_forward_selector_trial var/reports/ppo_walk_forward_20261206 --year 2024",
                 "-m experiments.dual_ppo.evaluation.walk_forward_selector_trial var/reports/ppo_walk_forward_20261206 --year 2025",
                 "-m experiments.dual_ppo.evaluation.walk_forward_lower_reward var/reports/ppo_walk_forward_20261206 --year 2025",
                 "-m experiments.dual_ppo.evaluation.walk_forward_factor_backtest var/reports/ppo_walk_forward_20261206",
                 "-m experiments.dual_ppo.evaluation.walk_forward_summary var/reports/ppo_walk_forward_20261206", "```"])


def report(directory, seed):
    folds = [read(directory / f"{year}-seed{seed}.json") for year in (2023, 2024, 2025)]
    upper_wins = 0
    lower_wins = dict.fromkeys(POOLS, 0)
    text = ["# 双层 PPO 滚动训练、验证与回测", "", f"随机种子 `{seed}`。每个年份单独重建起始库并从头短训。",
            "", "## 上层下半年回测", "", "表中为相对各自全收益指数的扣费超额，括号内为最大回撤。",
            "", "| 年份 | 股票池 | 历史 IC | 随机选组 | IC 奖励 PPO | Top50 奖励 PPO |",
            "|---|---|---:|---:|---:|---:|"]
    locks, lower_rows, diagnostic_rows, upper_groups = [], [], [], []
    for fold in folds:
        verify(fold, directory, seed)
        year = fold["year"]
        holdout = fold["phases"]["test"]
        lock = fold["selection_lock"]
        for name in POOLS:
            upper = holdout[name].get("upper", {})
            if upper:
                upper_groups.append(upper)
            scores = [f"{pct(upper[arm]['relative_excess'])}（{pct(upper[arm]['maximum_drawdown'])}）"
                      if arm in upper else "候选不足" for arm in UPPER]
            text.append("| " + " | ".join((str(year), name, *scores)) + " |")
            lower = fold["phases"]["validation"][name]["lower"]
            lower_wins[name] += lower["trained_editor"]["consecutive_pass"] > max(
                lower["random_edit"]["consecutive_pass"], lower["untrained_editor"]["consecutive_pass"])
            counts = [f"{lower[arm]['search_pass']} / {lower[arm]['first_pass']} / {lower[arm]['consecutive_pass']}"
                      for arm in LOWER]
            lower_rows.append("| " + " | ".join((str(year), name, *counts)) + " |")
        if "baseline" in lock and all("upper" in row for row in holdout.values()):
            baseline, variant = lock["baseline"], lock["ppo_variant"]
            average = mean(row["upper"][variant]["relative_excess"] - row["upper"][baseline]["relative_excess"]
                           for row in holdout.values())
            budget = all(row["upper"][variant]["maximum_drawdown"] >=
                         row["upper"][baseline]["maximum_drawdown"] - DRAWDOWN_TOLERANCE for row in holdout.values())
            win = average > 0 and budget
            upper_wins += win
            locks.append(f"- {year} 年锁定 `{variant}` 对 `{baseline}`。两池平均超额差 {100 * average:+.2f} 个百分点，"
                         f"回撤达标 {'是' if budget else '否'}，综合通过 {'是' if win else '否'}。")
        else:
            locks.append(f"- {year} 年候选数不足，综合门槛未通过。")
        for arm, rows in {**fold["upper_training"], "lower": fold["lower_training"]}.items():
            variance = [row["value_explained_variance"] for row in rows if row["value_explained_variance"] is not None]
            dispersion = median(row["within_pool_return_std"] for row in rows) if arm != "lower" else None
            ev_text = f"{median(variance):+.3f}" if variance else "—"
            std_text = f"{dispersion:.4f}" if dispersion is not None else "—"
            diagnostic_rows.append(f"| {year} | {arm} | {sum(row['optimizer_steps'] for row in rows)} | {ev_text} | {std_text} |")
    if upper_groups:
        scores = {arm: pct(mean(row[arm]["relative_excess"] for row in upper_groups)) for arm in UPPER}
        text.extend(["", f"按 {len(upper_groups)} 组平均，历史 IC {scores['historical_ic']}，随机选组 {scores['random']}，"
                     f"IC 奖励 PPO {scores['ic_ppo']}，Top50 奖励 PPO {scores['portfolio_ppo']}。"])
    text.extend(["", "上半年按两池平均超额锁定 PPO 版本和基线。下半年两池平均超额需高于基线，且任一池最大回撤劣化不超过 2 个百分点。",
                 "", *locks, "", "## 下层上半年验证", "", "每格依次为搜索达标数、首次检验达标数、首次和复验均达标数。每臂 320 次尝试。",
                 "", "| 年份 | 股票池 | 随机编辑 | 未训练编辑器 | 短训编辑器 |", "|---|---|---:|---:|---:|", *lower_rows,
                 "", "## 训练诊断", "", "| 年份 | 实验组 | 优化步数 | Critic 解释方差中位数 | 同一候选池回报标准差中位数 |",
                 "|---|---|---:|---:|---:|", *diagnostic_rows, "", "## 放行结果", "",
                 f"上层 {upper_wins}/3 年通过。下层严格超过两个对照的年份为沪深 300 {lower_wins['csi300']}/3，"
                 f"中证 500 {lower_wins['csi500']}/3。联合长训门槛为上层及下层两池各至少 2/3。",
                 "", f"联合长训门槛{'通过' if upper_wins >= 2 and min(lower_wins.values()) >= 2 else '未通过'}。",
                 "", "每轮的原始 JSON 包含公式、组合、实际交易日、验证锁和每日净值。随机选组为同池 8 次抽选的均值。"])
    add_diagnostics(text, directory, seed, folds)
    (directory / f"summary-seed{seed}.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    return upper_wins, lower_wins


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(report(args.directory, args.seed))
