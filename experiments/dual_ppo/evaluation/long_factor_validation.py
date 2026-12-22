"""Replay equally budgeted mining, test two months of IC, and run a Top50 backtest."""
from argparse import ArgumentParser
from datetime import date
from html import escape
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from single_factor.hierarchical.compatibility.checkpoint import load_checkpoint

from experiments.dual_ppo.paths import ROOT
sys.path.insert(0, str(ROOT / "experiments/tools"))
import experiments.dual_ppo.lower.mine_models as mining
from experiments.dual_ppo.lower.adaptive_bank_study import AdaptiveStartBank, expand_generator
from mining_window_report import POOLS, html_table, page, simple_row
from single_factor.data import PanelData
from single_factor._vendor.alphagen.utils.correlation import batch_spearmanr
from single_factor.hierarchical.evaluation.metrics import portfolio_curve
from single_factor.hierarchical.generation.evaluation import Slice
from single_factor.hierarchical.selection.evaluation import daily_correlation
from single_factor.hierarchical.selection.search import CandidatePool

HORIZON = 5
GATES = dict(ic=.03, rank_ic=.02, icir=.15, coverage=.85)
BACKTEST = dict(top_k=50, rebalance_days=5, fee_rate=.0015, slippage=.0005, minimum_fee=5.0)
TRADE_GATES = dict(net_return=0, net_excess=.01, max_drawdown=.10, fill_ratio=.90,
                   positive_period_ratio=.55, min_sessions=30, min_periods=6)
METHODS = {"recent": "固定库 PPO", "history": "动态库 PPO", "pure_random": "纯随机"}
FOLDS = {
    "recent": ("2026-08-01", "2026-09-30", "2026-10-01", "2026-11-25", False),
    "earlier": ("2026-06-01", "2026-07-31", "2026-08-01", "2026-09-30", True),
}
DATA_END = "2026-11-25"
SOURCE = ROOT / "var/experiments/market_dual_csi_20261128/long_protocol/panels"
LIBRARY_LABEL_END = "2026-11-25"


class Pool:
    def __init__(self, name, lookback):
        self.name = name
        self.panel = PanelData.from_memmap(SOURCE / name)
        self.dates = self.panel.dates.values.astype("datetime64[D]")
        self.member = np.load(SOURCE / name / "membership.npy", mmap_mode="r")
        self.market = np.load(SOURCE / name / "market_state.npy", mmap_mode="r")
        self.lookback = lookback
        if str(self.dates[-1]) != DATA_END:
            raise ValueError("The experiment requires the verified November 25 snapshot")
        daily = self.panel._arrays["daily_return"]
        self.target = np.full(daily.shape, np.nan, dtype=float)
        days = len(daily) - HORIZON
        gross = np.ones_like(self.target[:days])
        for lead in range(1, HORIZON + 1):
            gross *= 1 + daily[lead:lead + days]
        self.target[:days] = gross - 1

    def bounds(self, start, end):
        first = self.dates.searchsorted(np.datetime64(start))
        last = self.dates.searchsorted(np.datetime64(end), side="right") - 1
        return int(first), int(last)

    def calendar(self, first, last):
        return dict(start=str(self.dates[first]), end=str(self.dates[last]), sessions=last - first + 1)

    def features(self, first, last, future=0):
        selection = slice(first - self.lookback, last + future + 1)
        return PanelData({key: v[selection] for key, v in self.panel._arrays.items()},
                         self.panel.dates[selection], self.panel.stock_ids, self.lookback, future)

    def segment(self, first, last):
        selection = slice(first, last + 1)
        return Slice(self.features(first, last, HORIZON), HORIZON, self.target[selection],
                     self.member[selection], tuple(self.market[first - 1]), tuple(self.market[last]))

    def mining_windows(self, start, end):
        first, cutoff = self.bounds(start, end)
        a_last = cutoff - HORIZON
        a_first = a_last - 9
        g_last = a_first - HORIZON - 1
        f_last = first - HORIZON - 1
        ranges = {"fit": (f_last - 29, f_last), "search": (first, g_last), "validation": (a_first, a_last)}
        if g_last - first + 1 < 18:
            raise ValueError("Too few mining signal days")
        assert f_last + HORIZON < first and g_last + HORIZON < a_first
        windows = {key: dict(self.calendar(*v), label_end=str(self.dates[v[1] + HORIZON]))
                   for key, v in ranges.items()}
        return {key: self.segment(*value) for key, value in ranges.items()}, windows

    def holdout(self, start, end, independent):
        first, cutoff = self.bounds(start, end)
        last = cutoff - HORIZON
        sub = self.dates[first:last + 1].astype(str)
        months = {month: np.flatnonzero(np.char.startswith(sub, month)) for month in sorted({d[:7] for d in sub})}
        if len(months) != 2 or any(len(indices) < 10 for indices in months.values()):
            raise ValueError("Two months with at least ten mature signal days each are required")
        trade_first, trade_last = self.bounds("2026-10-01", DATA_END) if independent else (first, cutoff)
        assert not independent or trade_first > last + HORIZON
        return self.segment(first, last), months, self.calendar(first, last), (trade_first, trade_last)

    def execution(self, first, last, *, opening_only=False):
        dates = self.panel.dates[first:last + 1]
        codes = self.panel.stock_ids
        columns = ["open", "prev_close", "volume", "is_suspended", "quote_status",
                   "limit_up_price", "limit_down_price", "limit_up_vendor_flag", "limit_down_vendor_flag"]
        frames = [pd.read_parquet(ROOT / "var" / name / "daily" / f"{year}.parquet",
                                  columns=["trade_date", "security_id", *columns],
                                  filters=[("trade_date", ">=", dates[0].date()),
                                           ("trade_date", "<=", dates[-1].date())])
                  for name in POOLS for year in range(dates[0].year, dates[-1].year + 1)]
        quotes = pd.concat(frames, ignore_index=True)
        quotes["trade_date"] = pd.to_datetime(quotes["trade_date"])
        quotes["security_id"] = quotes.security_id.astype(str)
        if quotes.duplicated(["trade_date", "security_id"]).any():
            raise ValueError("Execution rows must be unique by date and security")
        grid = pd.MultiIndex.from_product((dates, codes))
        raw = quotes.set_index(["trade_date", "security_id"]).reindex(grid)
        shape = (len(dates), len(codes))
        tradable = (raw.open.gt(0) & raw.volume.gt(0) & raw.quote_status.eq("matched")
                    & ~raw.is_suspended.fillna(False)).fillna(False)
        opening_gap = raw.open.div(raw.prev_close.where(raw.prev_close.gt(0))) - 1
        # Flags may describe any touch. Treat a touch as a block for the whole day.
        # The 4.8% cutoff is a conservative trading filter when exact limit prices are absent.
        buy_fallback = ~opening_gap.lt(.048)
        sell_fallback = ~opening_gap.gt(-.048)
        if not opening_only:
            buy_fallback |= raw.limit_up_vendor_flag.ne("0")
            sell_fallback |= raw.limit_down_vendor_flag.ne("0")
        buy_block = raw.open.ge(raw.limit_up_price).where(raw.limit_up_price.notna(), buy_fallback)
        sell_block = raw.open.le(raw.limit_down_price).where(raw.limit_down_price.notna(), sell_fallback)
        arrays = {name: self.panel._arrays[name][first:last + 1] for name in ("open", "close")}
        arrays["Ifsuspend"] = (~tradable).to_numpy(dtype=bool).reshape(shape)
        arrays["if_up"] = buy_block.fillna(True).to_numpy(dtype=bool).reshape(shape)
        arrays["if_down"] = sell_block.fillna(True).to_numpy(dtype=bool).reshape(shape)
        official = pd.read_parquet(ROOT / "var" / self.name / "benchmark/total_return_official.parquet",
                                   columns=["trade_date", "close"])
        index = official.set_index(pd.to_datetime(official.trade_date)).close.astype(float).reindex(dates)
        if index.isna().any() or (index <= 0).any():
            raise ValueError("Official total-return index has missing backtest sessions")
        return (SimpleNamespace(panel=PanelData(arrays, dates, codes), source_rows=raw.quote_status.notna().to_numpy()),
                index.to_numpy() / index.iloc[0])


def load_policy(arm, grammar, config):
    directory = mining.MINING / arm
    model = mining.read_json(directory / "model.json")
    if arm == "pure_random":
        if model["uses_ppo"] or model["starting_library"] or model["checkpoint"]:
            raise ValueError("The control must use grammar-only generation")
        return [], None, None, model, None
    initial = [grammar.validate(mining.Node.from_dict(json.loads(line)["ast"]))
               for line in Path(config["initial_library"]).read_bytes().splitlines() if line]
    if len({tree.id for tree in initial}) != 3000:
        raise ValueError("Expected a frozen library of 3,000 seed formulas")
    weights = directory / "frozen_policy.pt"
    if mining.file_hash(weights) != model["frozen_sha256"]:
        raise ValueError("Checkpoint checksum differs from the mining manifest")
    generator = mining.create_generator("diffusion_ppo", grammar, config)
    selector = mining.create_selector("upper_ppo", grammar, config)
    archive = None
    if arm == "history":
        generator = expand_generator(generator, grammar, config, model["adaptive_bank"]["active_capacity"])
        checkpoint = Path(model["checkpoint_path"])
        if mining.file_hash(checkpoint) != model["checkpoint_sha256"]:
            raise ValueError("Adaptive archive checkpoint identity changed")
        archive = load_checkpoint(checkpoint, map_location="cpu")["banks"]
    weights = torch.load(weights, map_location="cpu", weights_only=True)
    generator.policy.load_state_dict(weights["generator"])
    selector.policy.load_state_dict(weights["selector"])
    generator.policy.eval()
    selector.policy.eval()
    return initial, generator, selector, model, archive


def mine_batch(arm, grammar, config, panels, windows, policy, pool, seed, batch):
    initial, generator, selector, model, archive = policy
    evaluator = mining.SelectionEvaluator(grammar, panels, config)
    rng = random.Random(seed)
    if arm == "pure_random":
        candidates = CandidatePool(config["search"]["candidate_capacity"])
        for i in range(mining.ATTEMPTS):
            try:
                tree = grammar.sample(rng)
            except RuntimeError:
                continue
            candidate, eligible = evaluator.assess(tree, f"random_{batch}_{i}")
            candidates.add(dict(candidate=candidate, eligible=eligible))
        known = set()
    else:
        mining.seed_all(seed)
        bank = mining.StartBank(initial)
        known = {tree.id for tree in initial}
        if archive is not None:
            rule = model["adaptive_bank"]
            search = windows["search"]
            bank = AdaptiveStartBank(initial, pool, date.fromisoformat(search["start"]),
                                     date.fromisoformat(search["label_end"]), rule["max_additions"])
            bank.refresh(archive.values(), rule["recent_label_days"], rule["minimum_exposures"],
                         rule["active_capacity"], rule["low_usage_rate"])
            known.update(record.tree.id for record, _ in bank.active)
        task = {"name": pool, "pool": pool, **windows}
        candidates, _, result = mining.build_candidate_pool(generator, evaluator, bank, config, rng, 1., task,
                                                             mining.ATTEMPTS, f"mine_{batch}", None)
        if result["attempts"] != mining.ATTEMPTS:
            raise ValueError("The PPO generator did not use the registered search budget")
    roster = sorted(candidates.candidates, key=lambda row: row.tree.id) if arm == "pure_random" else candidates.candidates
    observation = evaluator.observation(roster, config["upper"]["max_members"])
    selection = "random" if arm == "pure_random" else "upper_ppo"
    _, chosen, _, _ = mining.select_members(selector, observation, evaluator, roster, segment="validation",
                                           method=selection, deterministic=True, contribution_ids=(),
                                           rng=random.Random(mining.seed_number("long-factor-select", seed)))
    found = {row.tree.id: row for row in candidates.discoveries if row.tree.id not in known}
    selected = {roster[i].tree.id for i in chosen} & found.keys()
    return found, selected


def verify_factor(evaluator, candidate, months):
    tree, direction = candidate.tree, candidate.direction
    result = evaluator.directed_metrics(tree, "holdout", direction)
    raw = evaluator.segment(tree, "holdout")[0] * direction
    target = evaluator.panels["holdout"].target
    valid = np.isfinite(raw) & np.isfinite(target)
    daily = batch_spearmanr(torch.tensor(np.where(valid, raw, np.nan)),
                            torch.tensor(np.where(valid, target, np.nan))).numpy()
    daily[~np.isfinite(daily_correlation(raw, target))] = np.nan
    monthly = {}
    for month, points in months.items():
        values = daily[points]
        finite = values[np.isfinite(values)]
        monthly[month] = {"rank_ic": float(finite.mean()) if len(finite) else None,
                          "days": len(finite), "sessions": len(values)}
    result["monthly"] = monthly
    passed = (not result.get("error") and not result.get("invalid_values")
              and all(np.isfinite(result[k]) and result[k] >= v for k, v in GATES.items())
              and all(m["days"] >= .8 * m["sessions"] and m["rank_ic"] > 0 for m in monthly.values()))
    return passed, result


def backtest(pool, grammar, candidate, dates, execution, benchmark):
    first, last = dates
    raw = grammar.compile(candidate.tree).evaluate(pool.features(first, last)).detach().cpu().numpy()
    signal = np.where(pool.member[first:last + 1], raw * candidate.direction, np.nan)
    sim = portfolio_curve(execution, signal, BACKTEST)
    nav = np.array([row["nav"] for row in sim["daily"]])
    relative = nav / benchmark
    snapshots = [*range(0, len(nav) - 1, BACKTEST["rebalance_days"]), len(nav) - 1]
    periods = np.diff(relative[snapshots]) > 0
    outcomes = {
        "net_return": sim["net_return"] > TRADE_GATES["net_return"],
        "net_excess": relative[-1] - 1 >= TRADE_GATES["net_excess"],
        "maximum_drawdown": sim["maximum_drawdown"] >= -TRADE_GATES["max_drawdown"],
        "fill_ratio": sim["fill_ratio"] >= TRADE_GATES["fill_ratio"],
        "positive_period_ratio": periods.mean() >= TRADE_GATES["positive_period_ratio"],
        "sample": len(nav) - 1 >= TRADE_GATES["min_sessions"] and len(periods) >= TRADE_GATES["min_periods"],
    }
    return {**sim, "benchmark_return": float(benchmark[-1] - 1), "net_excess": float(relative[-1] - 1),
            "execution_policy": "exact_limit_or_vendor_flags_gap_4_8pct",
            "positive_period_ratio": float(periods.mean()), "periods": len(periods), "sessions": len(nav) - 1,
            "checks": outcomes, "passed": all(outcomes.values())}


@torch.inference_mode()
def run(arm, batches, pools):
    config, _ = mining.mining_protocol()
    config.update(target_horizon=HORIZON, future_days=HORIZON, torch_threads=1, signal_cache_size=16)
    config["reward"]["thresholds"] = list(GATES.values())
    torch.set_num_threads(1)
    grammar = mining.Grammar(**config["grammar"])
    policy = load_policy(arm, grammar, config)
    reports = []
    for name in pools:
        stock_pool = Pool(name, config["lookback"])
        for fold, (mine_start, mine_end, check_start, check_end, independent) in FOLDS.items():
            panels, windows = stock_pool.mining_windows(mine_start, mine_end)
            found, selected = {}, set()
            for batch in range(batches):
                seed = mining.seed_number("long-factor-validation-v1", fold, name, batch)
                candidates, chosen = mine_batch(arm, grammar, config, panels, windows, policy, name, seed, batch)
                found.update(candidates)
                selected.update(chosen)
                print(arm, name, fold, "batch", batch + 1, "of", batches, flush=True)
            scoring, months, verification, trade_dates = stock_pool.holdout(check_start, check_end, independent)
            checker = mining.SelectionEvaluator(grammar, {"holdout": scoring}, dict(config, market_width=0))
            execution, benchmark = stock_pool.execution(*trade_dates)
            items = []
            for identity in sorted(selected):
                candidate = found[identity]
                passed, metrics = verify_factor(checker, candidate, months)
                result = backtest(stock_pool, grammar, candidate, trade_dates, execution, benchmark) if passed else None
                items.append(dict(id=identity, formula=candidate.tree.text(), ast=candidate.tree.to_dict(),
                                  direction=candidate.direction, search=candidate.search_metrics,
                                  verification=metrics, verification_passed=passed, backtest=result,
                                  final=bool(result and result["passed"] and independent and arm == "pure_random")))
            reports.append(dict(arm=arm, pool=name, fold=fold, mining=windows, verification=verification,
                                verification_label_end=str(scoring.ends[-1]), execution=stock_pool.calendar(*trade_dates),
                                separate_backtest_window=independent, ppo_library_label_end=LIBRARY_LABEL_END if arm != "pure_random" else None,
                                model=policy[3]["frozen_sha256"], attempts=batches * mining.ATTEMPTS,
                                discovered=len(found), selected=len(selected), results=items))
    return reports


@torch.inference_mode()
def rerun_execution(path, arm, name):
    config, _ = mining.mining_protocol()
    torch.set_num_threads(1)
    grammar = mining.Grammar(**config["grammar"])
    pool = Pool(name, config["lookback"])
    rows = mining.read_json(path)
    for row in rows:
        bounds = pool.bounds(row["execution"]["start"], row["execution"]["end"])
        execution, benchmark = pool.execution(*bounds)
        for item in row["results"]:
            if not item["verification_passed"]:
                continue
            tree = grammar.validate(mining.Node.from_dict(item["ast"]))
            if tree.id != item["id"]:
                raise ValueError("Formula identity changed")
            candidate = SimpleNamespace(tree=tree, direction=item["direction"])
            result = backtest(pool, grammar, candidate, bounds, execution, benchmark)
            item.update(backtest=result, final=bool(
                result["passed"] and row["separate_backtest_window"] and arm == "pure_random"))
    mining.save_json(path, rows)


def report(output):
    groups = []
    for arm in METHODS:
        rows = [row for name in POOLS for row in mining.read_json(output / f"{arm}-{name}.json")]
        mining.save_json(output / f"{arm}.json", rows)
        groups.extend(rows)
    budgets = {row["attempts"] for row in groups}
    if len(budgets) != 1 or len(groups) != len(METHODS) * len(POOLS) * len(FOLDS):
        raise ValueError("Incomplete or unequal mining budgets")
    tables, details = [], []
    for row in groups:
        results = row["results"]
        if any(f["backtest"] and f["backtest"].get("execution_policy") != "exact_limit_or_vendor_flags_gap_4_8pct"
               for f in results):
            raise ValueError("Rerun backtests under the verified quote execution policy")
        verified = sum(f["verification_passed"] for f in results)
        passed = sum(bool(f["backtest"] and f["backtest"]["passed"]) for f in results)
        final = sum(f["final"] for f in results)
        tag = "-".join(row[k] for k in ("arm", "pool", "fold"))
        tables.append(simple_row(POOLS[row["pool"]], METHODS[row["arm"]],
                                 f'<a href="#{tag}">' + ("8–9 月" if row["fold"] == "recent" else "6–7 月") + "</a>",
                                 row["attempts"], row["discovered"], row["selected"], verified, passed, final))
        records = []
        for item in results:
            m, test = item["verification"], item["backtest"]
            measures = [f"{m[k]:.4f}" if m[k] is not None else "—" for k in ("ic", "rank_ic", "icir")]
            measures.append(f"{m['coverage']:.1%}" if m["coverage"] is not None else "—")
            month_rank = " / ".join(f"{value['rank_ic']:+.4f}" if value["rank_ic"] is not None else "—"
                                    for value in m["monthly"].values())
            trading_fields = ("net_return", "net_excess", "maximum_drawdown", "fill_ratio", "positive_period_ratio")
            money = [f"{test[k]:+.2%}" for k in trading_fields] if test else ["—"] * len(trading_fields)
            if not item["verification_passed"]:
                names = ("IC", "RankIC", "ICIR", "覆盖率")
                reasons = [name for name, (key, level) in zip(names, GATES.items(), strict=True)
                           if m[key] is None or m[key] < level]
                reasons.extend(month for month, values in m["monthly"].items()
                               if values["days"] < .8 * values["sessions"] or not (values["rank_ic"] or 0) > 0)
                status = "统计未达标 · " + "、".join(reasons or ["计算异常"])
            elif not test["passed"]:
                names = ("费后收益", "超额", "回撤", "成交率", "胜率", "样本")
                status = "回测未达标 · " + "、".join(name for name, passed in zip(names, test["checks"].values(), strict=True) if not passed)
            else:
                status = "最终通过" if item["final"] else "回测达标 · 待独立确认"
            records.append(simple_row(escape(item["formula"]), item["direction"], *measures, month_rank, *money, status))
        stages = {"fit": "定方向", "search": "搜索", "validation": "选组合"}
        windows = " · ".join(f"{stages[k]} {v['start']} 至 {v['end']}（标签至 {v['label_end']}）"
                             for k, v in row["mining"].items())
        date_line = " · ".join(f"{label} {row[k]['start']} 至 {row[k]['end']}"
                               for label, k in (("统计信号期", "verification"), ("回测期", "execution")))
        month_label = "8–9 月挖掘" if row["fold"] == "recent" else "6–7 月挖掘"
        details.append(f'<h2 id="{tag}">{POOLS[row["pool"]]} · {METHODS[row["arm"]]} · {month_label}</h2>'
                       f"<p>{windows}</p><p>{date_line} · 统计标签截至 {row['verification_label_end']}</p>"
                       + (html_table(("公式", "方向", "IC", "RankIC", "ICIR", "覆盖率", "两个月 RankIC",
                                      "费后收益", "费后超额", "最大回撤", "成交率", "区间胜率", "结果"), records)
                          if records else "<p>这一组没有符合初筛并进入组合的公式。</p>"))
    gate = " · ".join(f"{name} ≥ {GATES[key]:.2f}" for name, key in
                      (("IC", "ic"), ("RankIC", "rank_ic"), ("ICIR", "icir"))) + f" · 覆盖率 ≥ {GATES['coverage']:.0%}"
    intro = f"""<h1>长窗口因子检验与组合回测</h1>
<p>两个股票池均使用 2026-11-25 快照。两支 PPO 使用冻结权重。为在两个月切点前取得成熟标签，本实验改用连续五个未来交易日的复权日收益连乘。每组同池同窗口采用相同尝试数。</p>
<p>统计门槛 {gate}。两个月各至少 80% 的信号日可计算，月度平均 RankIC 均为正。</p>
<p>Top50 等权，每 5 个交易日按收盘信号、下一交易日开盘执行。按实测行情排除停牌。数据缺少精确限价时，用供应商涨跌停标志和开盘相对昨收 ±4.8% 的保守限制模拟成交。单边费率 0.15%、滑点 0.05%、最低费用 5 元。基准为对应官方全收益指数，期末按收盘估值。</p>
<p>回测门槛为费后收益为正、相对全收益指数费后超额至少 1%、最大回撤不超过 10%、成交率至少 90%、跑赢基准的调仓区间占比至少 55%、至少 30 个交易日和 6 个区间。</p>
<p>8–9 月挖掘组的统计检验和纸面回测同用 10–11 月，等待之后的行情做独立回测。6–7 月挖掘组用 8–9 月做统计检验，10–11 月做独立回测。两支 PPO 都使用标签覆盖至 11 月 25 日的起始库，历史结果用于回放。最终通过要求独立回测及按时间可用的候选来源。</p>
<p><a href="final_factors.json">最终通过名单</a> · <a href="backtest_candidates.json">回测达标公式与方向</a> · <a href="recent.json">固定库 PPO 全量指标</a> · <a href="history.json">动态库 PPO 全量指标</a> · <a href="pure_random.json">纯随机全量指标</a></p>"""
    headers = ("股票池", "方法", "挖掘月", "尝试数", "初筛", "入组", "统计通过", "回测达标", "最终通过")
    (output / "index.html").write_text(page("长窗口因子检验与组合回测", intro + html_table(headers, tables) + "".join(details)), encoding="utf-8")
    mining.save_json(output / "final_factors.json",
                     [dict(pool=row["pool"], arm=row["arm"], fold=row["fold"], **factor)
                      for row in groups for factor in row["results"] if factor["final"]])
    mining.save_json(output / "backtest_candidates.json",
                     [dict(pool=row["pool"], arm=row["arm"], fold=row["fold"],
                           verification_label_end=row["verification_label_end"],
                           library_label_end=row["ppo_library_label_end"],
                           separate_backtest_window=row["separate_backtest_window"], **factor)
                      for row in groups for factor in row["results"]
                      if factor["backtest"] and factor["backtest"]["passed"]])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--arm", choices=METHODS)
    parser.add_argument("--pool", choices=POOLS)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--execution-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.batches < 1:
        parser.error("Positive batch count required")
    if args.arm:
        if not args.pool:
            parser.error("--pool is required when running a mining method")
        target = args.output / f"{args.arm}-{args.pool}.json"
        if args.execution_only:
            rerun_execution(target, args.arm, args.pool)
        else:
            mining.save_json(target, run(args.arm, args.batches, (args.pool,)))
    else:
        report(args.output)
