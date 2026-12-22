"""Validate and summarize the paired upper-layer cardinality experiment."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from experiments.dual_ppo.upper.count.upper_cardinality_trial import ARMS, FIXED, POOLS, RISK, RISK_TOLERANCE, mean_metrics, objective, read


def pct(value):
    return f"{100 * value:+.2f}%"


def actual_size(by_size, target):
    return min(by_size, key=lambda count: (abs(count - target), count))


def verify(year, fold, directory):
    if fold["year"] != year or not (directory / f"{year}-policy.pt").is_file():
        raise ValueError("Missing frozen policy")
    assert len(fold["windows"]) == 8 and all(row["calendar"]["end"] < f"{year}-01-01" for row in fold["windows"])
    assert len(fold["seeds"]) == 3
    assert all(row["old_logp_max_error"] < 2e-5 and row["optimizer_steps"] > 0
               for mode in fold["training"].values() for arm in mode for row in arm)
    for stage in ("validation_inputs", "test_inputs"):
        for record in fold[stage].values():
            menu = record["menu"]
            groups, roster = menu["groups"], menu["roster"]
            assert set(menu["windows"]) == {"fit", "search", "validation"}
            assert menu["windows"]["validation"]["label_end"] < record["calendar"]["start"]
            assert all(len(groups[index]) == len(set(groups[index])) == int(count)
                       and all(0 <= member < len(roster) for member in groups[index])
                       for count, indices in menu["blocks"].items() for index in indices)
            assert sorted(index for indices in menu["blocks"].values() for index in indices) == list(range(len(groups)))
            for arm in record["decisions"].values():
                for row in arm:
                    assert abs(sum(row["size_probabilities"].values()) - 1) < 2e-6
                    for size, index in row["fixed"].items():
                        assert len(groups[index]) == int(size)


def comparison(test, lock):
    runs = test[lock["ppo_reward"]]
    auto, fixed = (mean_metrics([run[key] for run in runs]) for key in ("auto", "locked_fixed"))
    naive = {int(k): v for k, v in test[lock["naive_method"]].items()}
    naive_size = actual_size(naive, lock["naive_count"])
    same_k = mean_metrics([test["random_by_size"][str(run["auto_count"])] for run in runs])
    return auto, fixed, naive[naive_size], same_k


def split_credit_report(directory, across_windows=False):
    results, stats, wins = [], [], Counter()
    suffix = "split-cross-credit" if across_windows else "split-credit"
    for year in (2023, 2024, 2025):
        target = directory / f"{year}-{suffix}.json"
        if not target.is_file():
            return []
        split = read(target)
        assert all(row["old_logp_max_error"] < 2e-5 and row["optimizer_steps"] > 0
                   for arm in split["training"] for row in arm)
        original = read(directory / f"{year}.json")
        for name in POOLS:
            def compare(cost):
                data = split["test"][name][cost]
                assert len(data) == 3
                for member in data:
                    assert len(set(member["selected"])) == member["auto_count"]
                    assert abs(sum(member["probabilities"].values()) - 1.) < 2e-6
                automatic = mean_metrics([run["auto"] for run in data])
                forced = mean_metrics([run["locked_fixed"] for run in data])
                old_auto, _, naive, _ = comparison(original["test"][name][cost], original["lock"])
                return automatic, forced, naive, old_auto
            normal = compare("standard_cost")
            stress = compare("double_cost")
            auto, fixed, naive, joint = normal
            margin = auto["relative_excess"] - max(fixed["relative_excess"], naive["relative_excess"])
            risk = auto["maximum_drawdown"] >= max(fixed["maximum_drawdown"], naive["maximum_drawdown"]) - RISK_TOLERANCE
            survives = objective(stress[0], RISK) > max(objective(stress[1], RISK), objective(stress[2], RISK))
            passed = margin > 0 and risk and survives
            wins[name] += passed
            chosen = " / ".join(str(run["auto_count"]) for run in split["test"][name]["standard_cost"])
            results.append("| " + " | ".join((str(year), name, chosen, pct(auto["relative_excess"]),
                pct(fixed["relative_excess"]), pct(naive["relative_excess"]), pct(joint["relative_excess"]),
                "通过" if passed else "未通过")) + " |")
            stats.append(normal)
    overall = [pct(mean(row[index]["relative_excess"] for row in stats)) for index in range(4)]
    title = "分别计分并用跨窗口波动惩罚数量" if across_windows else "给选多少和选哪些分别计分"
    uncertainty = ("数量的波动按同一数量在不同历史窗口的相对回报计算。全选只有一个组合，它仍有跨窗口波动。"
                   if across_windows else "数量头根据同数量多个组合的平均风险调整收益计分，并扣掉组间波动的一半。"
                   "全选只有一个组合，因此这项组间波动在全选时恒为零。")
    return ["", f"## {title}", "",
            uncertainty + "成员头按相对同数量随机均值的增益计分。组合、日期、交易规则保持一致。"
            "数量可以取候选范围内任意整数。", "",
            "| 年份 | 股票池 | 自选数量（3 种子） | 分头自选 | 分头固定数量 | 简单基线 | 原联合奖励自选 | 验收 |",
            "|---|---|---|---:|---:|---:|---:|---|", *results, "",
            f"六个窗口的平均扣费超额为分头自选 {overall[0]}、分头固定数量 {overall[1]}、简单基线 {overall[2]}、"
            f"原联合奖励自选 {overall[3]}。沪深 300 通过 {wins['csi300']}/3，中证 500 通过 {wins['csi500']}/3。"]


def cross_window_report(directory):
    output, comparisons, passes = [], [], Counter()
    for year in (2023, 2024, 2025):
        path = directory / f"{year}-cross-window-size.json"
        if not path.is_file():
            return []
        result = read(path)["stages"]["test"]
        original = read(directory / f"{year}.json")
        for name in POOLS:
            trial = result[name]
            old, fixed, naive, _ = comparison(original["test"][name]["standard_cost"], original["lock"])
            _, fixed2, naive2, _ = comparison(original["test"][name]["double_cost"], original["lock"])
            covered = {int(k) for k in original["test_inputs"][name]["menu"]["blocks"]}
            assert trial["size"] in covered and len(trial["choices"]) == 3
            auto, stress = (mean_metrics(trial[key]) for key in ("standard_cost", "double_cost"))
            passed = (auto["relative_excess"] > max(fixed["relative_excess"], naive["relative_excess"])
                      and auto["maximum_drawdown"] >= max(fixed["maximum_drawdown"], naive["maximum_drawdown"]) - RISK_TOLERANCE
                      and objective(stress, RISK) > max(objective(fixed2, RISK), objective(naive2, RISK)))
            passes[name] += passed
            comparisons.append((auto, old, fixed, naive))
            output.append("| " + " | ".join((str(year), name, str(trial["size"]), pct(auto["relative_excess"]),
                                                pct(stress["relative_excess"]), "通过" if passed else "未通过")) + " |")
    summary = [pct(mean(row[index]["relative_excess"] for row in comparisons)) for index in range(4)]
    return ["", "## 跨训练窗口确定数量，再用 PPO 选成员", "",
            "对各数量按相邻数量和同数量多个组合取平均。过去窗口的平均风险调整收益再扣除一半的跨窗口波动。"
            "至少六个历史窗口支持该数量才参与选择，同股票池的训练窗口权重为两倍。", "",
            "| 年份 | 股票池 | 选出数量 | 扣费超额 | 双倍费用超额 | 验收 |", "|---|---|---:|---:|---:|---|", *output, "",
            f"六个窗口平均扣费超额为跨窗定数量 {summary[0]}、原联合奖励自选 {summary[1]}、固定 PPO {summary[2]}、"
            f"简单基线 {summary[3]}。沪深 300 通过 {passes['csi300']}/3，中证 500 通过 {passes['csi500']}/3。"]


def report(directory):
    lines = ["# 上层 PPO 因子数量和组合交易奖励", "",
             "同一时间、股票池、候选名单和 Top50 执行规则。5、10、15 组直接比较。"
             "自动版可选从 1 到当期可用候选数的任意整数。每个数量最多抽取 8 个不同组合。",
             "", "每轮在上一年底前使用 8 个历史窗训练，两种奖励各用三个随机种子。"
             "上半年锁定 PPO 奖励版本、固定数量和最强简单基线，下半年按锁定设置评价。", "",
             "## 固定数量的同池对照", "",
             "表中为锁定 PPO 奖励版本在不同强制数量下的下半年扣费超额，三个种子取均值。", "",
             "| 年份 | 股票池 | 候选数 | 固定 5 | 固定 10 | 固定 15 | 自选数量（3 个种子） |",
             "|---|---|---:|---:|---:|---:|---|" ]
    locked_lines, counts, wins = [], Counter(), Counter()
    fixed_outcomes, rewards = defaultdict(list), defaultdict(list)
    standard, stress = [], []
    for year in (2023, 2024, 2025):
        fold = read(directory / f"{year}.json")
        verify(year, fold, directory)
        lock = fold["lock"]
        for name in POOLS:
            normal = fold["test"][name]["standard_cost"]
            stressed = fold["test"][name]["double_cost"]
            seeds = normal[lock["ppo_reward"]]
            group_sizes = [run["auto_count"] for run in seeds]
            counts.update(group_sizes)
            k_values = []
            for size in FIXED:
                key = str(size)
                if key in seeds[0]["fixed"]:
                    value = mean(run["fixed"][key]["relative_excess"] for run in seeds)
                    fixed_outcomes[size].append(value)
                    k_values.append(pct(value))
                else:
                    k_values.append("候选不足")
            roster = len(fold["test_inputs"][name]["menu"]["roster"])
            choices = " / ".join(map(str, group_sizes))
            lines.append("| " + " | ".join((str(year), name, str(roster), *k_values, choices)) + " |")
            auto, fixed, naive, same_k = normal_row = comparison(normal, lock)
            auto2, fixed2, naive2, _ = stressed_row = comparison(stressed, lock)
            standard.append(normal_row)
            stress.append(stressed_row)
            margin = auto["relative_excess"] - max(fixed["relative_excess"], naive["relative_excess"])
            drawdown = auto["maximum_drawdown"] >= max(fixed["maximum_drawdown"], naive["maximum_drawdown"]) - RISK_TOLERANCE
            stress_margin = objective(auto2, RISK) - max(objective(fixed2, RISK), objective(naive2, RISK))
            passed = margin > 0 and drawdown and stress_margin > 0
            wins[name] += passed
            locked_lines.append("| " + " | ".join((str(year), name, lock["ppo_reward"], str(seeds[0]["locked_fixed_size"]),
                *(pct(item["relative_excess"]) for item in (auto, fixed, naive, same_k)), "通过" if passed else "未通过")) + " |")
            for mode in ARMS:
                rewards[mode].extend(row["auto"] for row in normal[mode])

    lines += ["", "固定数量均值在可比较窗口上计算。", ""]
    lines.extend(f"- {size} 个因子为 {pct(mean(values))}，覆盖 {len(values)}/6 个窗口。"
                 for size, values in fixed_outcomes.items())
    lines += ["", "## 自选数量的验收", "",
              "同一 PPO 的固定数对照和最强简单基线均在上半年锁定。候选不足时按预定规则采用最接近的可选数量。"
              "同数随机沿用自选数量，检验成员选择是否另有贡献。", "",
              "| 年份 | 股票池 | 上半年锁定的 PPO 奖励 | 固定 PPO 实际数量 | 自选扣费超额 | 固定 PPO | 简单基线 | 同数随机 | 验收 |",
              "|---|---|---|---:|---:|---:|---:|---:|---|", *locked_lines, ""]
    lines.append("通过要求自选扣费超额同时超过两条锁定基线，最大回撤劣化≤2 个百分点，双倍成本下风险调整收益也超过两条基线。")
    lines.append(f"沪深 300 通过 {wins['csi300']}/3，中证 500 通过 {wins['csi500']}/3。"
                 f"两池均至少 2/3 才放行，结果{'通过' if all(wins[p] >= 2 for p in POOLS) else '未通过'}。")
    lines.append("自选数量出现次数为 " + "、".join(f"{size} 个 × {number}" for size, number in sorted(counts.items())) + "。")
    lines += ["", "## 实际交易进奖励的方式", "",
              "以信号次日开盘成交、每 20 个交易日调仓的 Top50 组合计算活跃对数收益，使用相应全收益指数对照。"
              "手续费、滑点和最低费用在模拟成交中扣除，换手率单独记录。风险版再扣除超出指数最大回撤部分的 0.30 倍。"
              "PPO 基线在同一历史窗对各数量等权，保留不同数量之间的收益差异。", "",
              "| 奖励 | 平均扣费超额 | 平均最大回撤 | 平均双边换手 |", "|---|---:|---:|---:|"]
    for mode, rows in rewards.items():
        avg = mean_metrics(rows)
        lines.append(f"| {mode} | {pct(avg['relative_excess'])} | {pct(avg['maximum_drawdown'])} | {avg['turnover']:.2f} |")
    for label, books in (("标准费用", standard), ("双倍费用", stress)):
        averages = [mean(row[index]["relative_excess"] for row in books) for index in range(4)]
        lines.extend(["", f"{label}完整窗口的均值依次为自选 {pct(averages[0])}、固定 PPO {pct(averages[1])}、"
                           f"简单基线 {pct(averages[2])}、同数随机 {pct(averages[3])}。"])
    lines += ["", "本次历史市场窗口固定。三个种子是各折独立训练重复，统计样本仍为六个市场窗口。"
              "每次决策先选号数，再从同样数量的可选组合中选成员。"]
    lines.extend(split_credit_report(directory))
    lines.extend(split_credit_report(directory, across_windows=True))
    lines.extend(cross_window_report(directory))
    (directory / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print({"wins": dict(wins), "auto_sizes": dict(counts)})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report(args.directory)
