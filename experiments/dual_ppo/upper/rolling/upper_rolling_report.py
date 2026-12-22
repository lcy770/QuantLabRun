"""Summarize rolling upper-layer opportunity, prediction, and executable performance."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import mean, median

import torch

from experiments.dual_ppo.upper.rolling.upper_rolling_books import book_id
from experiments.dual_ppo.upper.rolling.upper_rolling_selector import FIRST_TEST, LAST_YEAR, MODES, POOLS, RISK, RISK_TOLERANCE, objective, read

LABELS = {
    "ppo_original": "PPO 原输入",
    "ppo_replay": "PPO 加入已知交易表现",
    "ppo_stress_relative": "PPO 加入交易表现和压力相对奖励",
    "ridge_summary": "岭排序 原输入",
    "ridge_replay": "岭排序 加入已知交易表现",
    "ridge_guarded": "岭排序 加入交易表现和证据门槛",
}
FULL_LABELS = {"matched_ppo": "相同预算 PPO", "full_labels": "全标签预训练", "full_labels_ppo": "全标签预训练再 PPO"}
STRUCTURE_LABELS = {"formula_summary": "同正则力度 摘要输入", "formula_structure": "加公式结构",
                    "formula_marginal": "加结构和相邻组合信用", "formula_pool_specific": "加结构和股票池交互"}
FORMULA_PPO_LABELS = {"ppo_formula": "PPO 加公式结构", "ppo_formula_pool": "PPO 加结构和股票池交互"}
GATE_LABEL = {"ppo_validation_gate": "验证期决定是否保留 PPO 微调"}


def pct(value):
    return f"{100 * value:+.2f}%"


def passed(window, mode):
    normal, stressed = window["standard"], window["stress"]
    baseline, random, chosen = (normal[key] for key in ("baseline", f"random_same_count_{mode}", mode))
    return (chosen["relative_excess"] > max(baseline["relative_excess"], random["relative_excess"]) + 1e-12
            and chosen["maximum_drawdown"] >= max(baseline["maximum_drawdown"], random["maximum_drawdown"]) - RISK_TOLERANCE
            and objective(stressed[mode], RISK) > max(objective(stressed["baseline"], RISK),
                                                      objective(stressed[f"random_same_count_{mode}"], RISK)) + 1e-12)


def load(directory):
    windows = []
    optional = {suffix: labels for suffix, labels in (("full-label", FULL_LABELS), ("marginal", STRUCTURE_LABELS),
                                                      ("formula-ppo", FORMULA_PPO_LABELS), ("ppo-gate", GATE_LABEL))
                if all((directory / "experiments" / f"{year}-{suffix}.json").is_file()
                       for year in range(FIRST_TEST, LAST_YEAR + 1))}
    for year in range(FIRST_TEST, LAST_YEAR + 1):
        prefix = directory / "experiments"
        result = read(prefix / f"{year}.json")
        locked = read(prefix / f"{year}-decision-lock.json")
        weights = torch.load(prefix / f"{year}-weights.pt", map_location="cpu", weights_only=True)
        assert weights["lock"] == result["lock"]
        assert set(weights["ppo"]) == set(MODES) and all(len(item["weights"]) == 3 for item in weights["ppo"].values())
        assert all(int(identifier[:4]) < year for identifier in locked["affected_training"])
        assert len(locked["affected_training"]) == 4 * (year - 2016)
        extras = {}
        for suffix in optional:
            info = read(prefix / f"{year}-{suffix}.json")
            prediction = read(prefix / f"{year}-{suffix}-lock.json")
            if suffix == "ppo-gate":
                assert info["baseline"] == locked["baseline"] and prediction["selection"] == info["selection"]
                predictions = prediction["decisions"]
            elif suffix == "marginal":
                model = torch.load(prefix / f"{year}-{suffix}-weights.pt", map_location="cpu", weights_only=True)
                assert info["baseline"] == locked["baseline"] and info["book_count"] == len(locked["affected_training"])
                assert model["windows"] == locked["affected_training"]
                predictions = prediction["chosen"]
            else:
                model = torch.load(prefix / f"{year}-{suffix}-weights.pt", map_location="cpu", weights_only=True)
                assert info["scope"] == model["scope"]
                assert info["scope"]["baseline"] == locked["baseline"] and info["scope"]["books"] == locked["affected_training"]
                predictions = prediction["selected" if suffix == "full-label" else "decisions"]
            extras[suffix] = info["second_half"], predictions
        if "full-label" in extras:
            additional = read(prefix / f"{year}-full-label.json")
            assert all(sum(row["optimizer_steps"] for row in run["matched"])
                       == len(run["warm_loss"]) + sum(row["optimizer_steps"] for row in run["tuned"])
                       for run in additional["training"])
        for pool, window in result["second_half"].items():
            inputs = read(directory / "inputs" / f"{book_id(year, 2, pool)}.json")
            decisions = dict(locked["selected"][pool])
            for report, predictions in extras.values():
                scope = report[pool]
                assert all(window[cost]["baseline"] == scope[cost]["baseline"] for cost in ("standard", "stress"))
                for key in ("standard", "stress", "sizes"):
                    window[key].update(scope[key])
                decisions.update(predictions[pool])
            for mode, decision in decisions.items():
                assert window["sizes"][mode] == [len(inputs["groups"][index]) for index in decision]
                assert all(len(set(inputs["groups"][index])) == len(inputs["groups"][index]) for index in decision)
            windows.append((year, pool, len(inputs["roster"]), result["lock"], window))
    assert len(windows) == 12
    return windows, optional


def report(directory):
    windows, optional = load(directory)
    lines = ["# 上层 PPO 深入排查与滚动修复试验", "",
             "使用 2016–2025 年两池共 40 个半年组合账本。各年训练截止上一年底，训练窗从 16 个增至 36 个。"
             "每年上半年锁定简单基线，下半年做历史样本外回放，分别报告 2020–2022 和 2023–2025。",
             "每窗沿用相同候选、组合同步报价、Top50、次日开盘、每 20 个交易日调仓和费用。"
             "每个数量最多八个独立组合，1 至当期候选总数均可选择。", "",
             "## 先判断候选池里有没有机会", "",
             "事后最优只用于诊断。同一组合须在标准和双倍费用下都超过锁定基线，且回撤劣化不超过两个百分点，才计作可选机会。", "",
             "| 年份 | 股票池 | 当年锁定基线 | 有机会的候选组合数 | 在指数之上获得扣费净超额的组合数 | 已知交易表现与后段排序相关 |",
             "|---|---|---|---:|---:|---:|"]
    for year, pool, _, lock, window in windows:
        oracle = window["oracle"]
        rho = oracle["replay_to_forward_rank"]
        lines.append(f"| {year} | {pool} | {lock['baseline']} | {oracle['robust_opportunities']} | "
                     f"{oracle['positive_net_alpha']} | {f'{rho:+.2f}' if rho is not None else '—'} |")
    options = [window["oracle"] for _, _, _, _, window in windows]
    correlations = [item["replay_to_forward_rank"] for item in options if item["replay_to_forward_rank"] is not None]
    lines += ["", f"{sum(row['robust_opportunities'] > 0 for row in options)}/12 个窗存在满足上述条件的组合。"
              f"已知交易表现与未来排序相关的中位数为 {median(correlations):+.2f}。", "",
              "## 把上层信息和交易奖励分开测试", "",
              "PPO 原输入包含已知 IC、RankIC、覆盖率、共线性及市场状态。新增信息是决策日前 82 个交易日的组合交易表现。"
              "压力相对奖励取标准费用和双倍费用下相对全选的较低收益差，再扣相对全选的额外回撤。",
              "岭排序在训练窗学习全部可选组合的反事实收益。证据门槛由更早窗口的时间顺序预测误差估计。"
              "预测优势不足就使用全选。", "",
              "验收要求同时超过锁定基线和同数量随机，回撤劣化不超过两个百分点，双倍费用时风险调整回报仍占优。"
              "前后三年、两只股票池四组均至少 2/3 通过才放行。", "",
              "| 实验组 | 平均扣费超额 | 双倍费用超额 | 回撤 | 同数随机 | 极端选择次数 | 沪深300前段 / 后段 | 中证500前段 / 后段 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    normal_baseline = mean(window["standard"]["baseline"]["relative_excess"] for _, _, _, _, window in windows)
    stress_baseline = mean(window["stress"]["baseline"]["relative_excess"] for _, _, _, _, window in windows)
    lines.append(f"| 锁定简单基线 | {pct(normal_baseline)} | {pct(stress_baseline)} | "
                 f"{pct(mean(window['standard']['baseline']['maximum_drawdown'] for _, _, _, _, window in windows))} | — | — | — | — |")
    promoted = []
    methods = dict(LABELS)
    for labels in optional.values():
        methods.update(labels)
    for mode, label in methods.items():
        normal = mean(window["standard"][mode]["relative_excess"] for _, _, _, _, window in windows)
        stress = mean(window["stress"][mode]["relative_excess"] for _, _, _, _, window in windows)
        drawdown = mean(window["standard"][mode]["maximum_drawdown"] for _, _, _, _, window in windows)
        random = mean(window["standard"][f"random_same_count_{mode}"]["relative_excess"] for _, _, _, _, window in windows)
        extreme = sum(size <= 2 or size == total for _, _, total, _, window in windows for size in window["sizes"][mode])
        trials = sum(len(window["sizes"][mode]) for _, _, _, _, window in windows)
        counts = Counter((name, year >= 2023) for year, name, _, _, window in windows if passed(window, mode))
        values = [f"{counts[(pool, False)]}/3 / {counts[(pool, True)]}/3" for pool in POOLS]
        if all(counts[(pool, phase)] >= 2 for pool in POOLS for phase in (False, True)):
            promoted.append(label)
        lines.append("| " + " | ".join((label, pct(normal), pct(stress), pct(drawdown), pct(random), f"{extreme}/{trials}", *values)) + " |")
    fallbacks = sum(window["sizes"]["ridge_guarded"][0] == full for _, _, full, _, window in windows)
    lines += ["", f"证据门槛组有 {fallbacks}/12 个窗使用了全选。"
              f"放行结果为 {'、'.join(promoted) if promoted else '本轮无版本通过'}。", "",
              *(("全标签预训练将同窗所有组合的压力相对收益转成软标签。预训练后 PPO 和直接 PPO 各使用相同的 192 次优化步骤。"
                 "这组检验全部组合的标签都可计算时，使用更多训练信号能否改善 PPO 排名。", "") if "full-label" in optional else ())]
    comparison = directory / "fit-versus-forward.json"
    if comparison.is_file():
        results = list(read(comparison).values())
        train = [pct(mean(row["in_sample"][method] for row in results)) for method in ("full_labels", "full_labels_ppo")]
        future = [pct(mean(row["future"][method] for row in results)) for method in ("full_labels", "full_labels_ppo")]
        lines += ["## PPO 微调的收益是否能延续", "",
                  f"同一风险调整目标相对全选，预训练、微调后的训练窗收益分别是 {train[0]} 和 {train[1]}。"
                  f"后段对应为 {future[0]} 和 {future[1]}。这项对照支持微调在这些历史窗提高样本内表现，同时降低后段表现。", ""]
        if "ppo-gate" in optional:
            tuning = sum(read(directory / "experiments" / f"{year}-ppo-gate.json")["selection"] == "full_labels_ppo"
                         for year in range(FIRST_TEST, LAST_YEAR + 1))
            lines.extend([f"只在两池上半年标准和双倍费用的风险调整收益都改善时保留微调，六年有 {tuning} 年通过这项验证选择。"
                          "下半年表现列在前表。", ""])
    if "marginal" in optional:
        lines += ["## 公式结构按股票池分开看", "",
                  "公式输入记录组成字段、因子方向、算子、公式深度和回看期限。用同一正则力度比较摘要输入与公式输入。"
                  "相邻组训练另外使用只增添一个成员的配对收益差。股票池交互版允许两池共享结构并学习各自的系数。", "",
                  "| 方法 | 沪深300扣费超额 | 中证500扣费超额 |", "|---|---:|---:|"]
        for mode, label in (STRUCTURE_LABELS | (FORMULA_PPO_LABELS if "formula-ppo" in optional else {})).items():
            by_pool = [pct(mean(window["standard"][mode]["relative_excess"] for _, name, _, _, window in windows if name == pool))
                       for pool in POOLS]
            lines.append(f"| {label} | {by_pool[0]} | {by_pool[1]} |")
        lines.append("")
    coverage = directory / "menu-coverage.json"
    if coverage.is_file():
        lines += ["## 扩大中证500组合样本", "",
                  "固定原来的 26 个候选因子，增加 48 批按数量嵌套的抽样，加上所有单因子和双因子组合。"
                  "这一步只检验历史候选覆盖。", "",
                  "| 窗口 | 原菜单正超额 / 总数 | 扩大后正超额 / 总数 | 标准和双倍费用均为正并满足回撤 |", "|---|---:|---:|---:|"]
        for key, row in read(coverage).items():
            lines.append(f"| {key} | {row['original_positive']} / {row['original']} | "
                         f"{row['positive']} / {row['expanded']} | {row['risk_and_cost_positive']} |")
        lines.extend(["", "[扩大菜单明细](menu-coverage.json)", ""])
    lines += [
              "2020–2022 补足此前只在 2023–2025 做过的验收时间范围。使用同一历史行情的结果用于复现和排查，"
              "未来实际投产还需向前验证。"]
    (directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Verified", len(windows), "held-out screens, release", promoted)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report(args.directory)
