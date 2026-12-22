"""候选生成与集合选择共用的有向单因子、等权组合和成员贡献评价。"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
import hashlib
from time import perf_counter

import numpy as np
import torch

from single_factor.hierarchical.generation.evaluation import load_slice, normalize
from single_factor.hierarchical.runtime.io import digest
from single_factor._vendor.alphagen.utils.correlation import _batch_pearsonr_given_mask, _rank_data, batch_spearmanr


def daily_correlation(first, second, mask=None):
    """在每日共同有限样本上计算 Pearson 相关，无有效截面时返回 NaN。"""
    valid = np.isfinite(first) & np.isfinite(second)
    if mask is not None:
        valid &= mask
    x, _, x_active = normalize(first, valid)
    y, _, y_active = normalize(second, valid)
    count = valid.sum(1)
    result = np.sum(x * y, axis=1) / np.maximum(count, 1)
    result[~(x_active & y_active)] = np.nan
    return np.clip(result, -1.0, 1.0)


def pairwise_day_correlation(values):
    """批量计算同一天所有因子对在共同有效股票上的 Pearson 相关。"""
    finite = np.isfinite(values)
    if np.all(finite == finite[:1]):
        z, _, variable = normalize(values, finite)
        correlation = z @ z.T / max(1, int(finite[0].sum()))
        correlation[~(variable[:, None] & variable)] = np.nan
        return np.clip(correlation, -1.0, 1.0)

    safe = np.where(finite, values, 0.0)
    scale = np.max(abs(safe), axis=1)
    scaled = safe / np.where(scale > 0, scale, 1.0)[:, None]
    observed = finite.astype(float)
    center = scaled.sum(1) / np.maximum(finite.sum(1), 1)
    centered = np.where(finite, scaled - center[:, None], 0.0)
    count = observed @ observed.T
    denominator = np.maximum(count, 1)
    sums = centered @ observed.T
    variances = (centered * centered) @ observed.T - sums ** 2 / denominator
    covariance = centered @ centered.T - sums * sums.T / denominator
    # 少样本和常量无相关。接近零方差时按原单对算法重算，避开矩阵相减误差。
    variable = np.min(values, axis=1, where=finite, initial=np.inf) < np.max(
        values, axis=1, where=finite, initial=-np.inf)
    usable = (count >= 3) & variable[:, None] & variable
    stable = (variances > 1e-10 * count)
    stable = usable & stable & stable.T
    positive = np.maximum(variances, 0)
    correlation = np.divide(covariance, np.sqrt(positive * positive.T),
                            out=np.full_like(covariance, np.nan), where=stable)
    for i, j in np.argwhere(np.tril(usable & ~stable, -1)):
        correlation[i, j] = correlation[j, i] = daily_correlation(values[i:i+1], values[j:j+1])[0]
    return np.clip(correlation, -1.0, 1.0)


def block_deviation(daily, block_days=10):
    """将每日 IC 的不可计算值记零，计算连续交易日块均值的总体标准差。"""
    values = np.nan_to_num(daily, nan=0.0)
    blocks = [values[start:start + block_days].mean() for start in range(0, len(values), block_days)]
    return float(np.std(blocks, ddof=0)) if blocks else 0.0


def quality_score(metrics, thresholds):
    """严格计算 Word 中的连续质量裕量与覆盖扣分，不可计算时 Q=-1。"""
    values = np.array([metrics[name] for name in ("ic", "rank_ic", "icir", "coverage")], dtype=float)
    if not np.isfinite(values).all() or metrics.get("invalid_values", False):
        return -1.0
    limits = np.asarray(thresholds, dtype=float)
    margins = np.clip((values[:3] - limits[:3]) / limits[:3], -1.0, 1.0)
    return float(margins.mean() - max(0.0, (limits[3] - values[3]) / limits[3]))


def member_deficiency(metrics, thresholds):
    """计算每个成员四项门槛欠缺度的平均值，不可计算项记一。"""
    values = np.array([metrics[name] for name in ("ic", "rank_ic", "icir", "coverage")], dtype=float)
    limits = np.asarray(thresholds, dtype=float)
    deficiencies = np.ones(4)
    finite = np.isfinite(values)
    deficiencies[finite] = np.clip((limits[finite] - values[finite]) / limits[finite], 0.0, 1.0)
    return float(deficiencies.mean())


def load_selection_task(task, config, with_feedback=False, with_future=False):
    """加载 F/G/A 及显式请求的 R/验收段，按标签成熟日验证相邻数据边界。"""
    names = ["fit", "search", "validation"]
    if with_feedback:
        names.append("feedback")
    panels = {name: load_slice(task[name], config["target_horizon"], config["lookback"],
                               config["future_days"]) for name in names}
    for name, panel in panels.items():
        if not panel.panel.dates.is_monotonic_increasing or not panel.panel.dates.is_unique:
            raise ValueError(f"{task['name']}: {name} trading dates must be strictly increasing")
    for previous, current in zip(names, names[1:]):
        first, second = panels[previous], panels[current]
        if first.panel.stock_ids != second.panel.stock_ids:
            raise ValueError(f"{task['name']}: stock identity/order differs between {previous} and {current}")
        if first.ends.max() >= second.dates.min():
            raise ValueError(f"{task['name']}: immature {previous} labels overlap {current}")
    if with_future:
        final = load_slice(task["future"], config["target_horizon"], config["lookback"], config["future_days"])
        previous = panels[names[-1]]
        if previous.ends.max() >= final.dates.min() or previous.panel.stock_ids != final.panel.stock_ids:
            raise ValueError(f"{task['name']}: future labels/stock identity violate the locked boundary")
        panels["future"] = final
    return panels


@dataclass(frozen=True)
class Candidate:
    """已按 G 段准入的候选及其生成来源，方向由 F 段唯一确定。"""
    tree: object
    direction: int
    quality: float
    search_metrics: dict
    signal_hash: str
    proposal_id: str


class ContinuationQuality:
    """只计算续采样需要的 F 段方向与 G 段质量，复用同掩码的标签排名。"""

    def __init__(self, grammar, panels, config):
        self.grammar = grammar
        self.panels = panels
        self.thresholds = config["reward"]["thresholds"]
        self.target_ranks = OrderedDict()
        self.calls = 0

    def quality(self, tree):
        fit, search = self.panels["fit"], self.panels["search"]
        try:
            self.grammar.validate(tree)
            expression = self.grammar.compile(tree)
            self.calls += 1
            raw_fit = expression.evaluate(fit.panel).detach().cpu().numpy().astype(np.float64)
            if raw_fit.shape != fit.target.shape:
                return -1.0
            fit_ic = daily_correlation(raw_fit, fit.target)
            fit_finite = np.isfinite(fit_ic)
            if not fit_finite.any():
                return -1.0
            direction = 1 if fit_ic[fit_finite].mean() >= 0 else -1

            self.calls += 1
            raw = expression.evaluate(search.panel).detach().cpu().numpy().astype(np.float64)
            if raw.shape != search.target.shape:
                return -1.0
            if search.membership is not None:
                raw[~search.membership] = np.nan
            if np.isinf(raw).any():
                return -1.0
            daily = daily_correlation(raw, search.target)
            finite = np.isfinite(daily)
            if not finite.any():
                return -1.0
            ic, deviation = float(daily[finite].mean()), float(daily[finite].std(ddof=0))
            if deviation <= 0:
                return -1.0

            valid = np.isfinite(raw) & search.mask
            mask = torch.from_numpy(~valid)
            ranks = _rank_data(torch.from_numpy(np.where(valid, raw, np.nan)), mask)
            key = np.packbits(valid).tobytes()
            if key not in self.target_ranks:
                target = torch.from_numpy(np.where(valid, search.target, np.nan))
                self.target_ranks[key] = _rank_data(target, mask)
                if len(self.target_ranks) > 8:
                    self.target_ranks.popitem(last=False)
            else:
                self.target_ranks.move_to_end(key)
            daily_rank_ic = _batch_pearsonr_given_mask(ranks, self.target_ranks[key], (~mask).sum(dim=1), mask).numpy()
            daily_rank_ic[~finite] = np.nan
            rank_ic = float(np.nanmean(daily_rank_ic)) if np.isfinite(daily_rank_ic).any() else float("nan")
            return quality_score({"ic": direction * ic, "rank_ic": direction * rank_ic,
                                  "icir": direction * (ic / deviation),
                                  "coverage": float(valid.sum() / max(search.mask.sum(), 1))}, self.thresholds)
        except (ValueError, RuntimeError, FloatingPointError, IndexError, KeyError):
            return -1.0


class SelectionEvaluator:
    """缓存原始单因子评价，向策略仅提供指定的历史可见特征。"""

    def __init__(self, grammar, panels, config):
        """绑定任务数据、门槛、奖励权重与有界信号缓存。"""
        self.grammar, self.panels, self.config = grammar, panels, config
        self.thresholds = tuple(config["reward"]["thresholds"])
        width = config.get("market_width", 0)
        self.lower_market = panels["search"].market_before if width else ()
        self.upper_market = panels["validation"].market_end if width else ()
        if width and any(len(v) != width or not np.isfinite(v).all()
                         for v in (self.lower_market, self.upper_market)):
            raise ValueError("market context is missing, non-finite, or has the wrong width")
        self.cache = OrderedDict()
        self.metrics = {}
        self.directions = {}
        self.errors = {}
        self.assessments = {}
        self.portfolio_cache = OrderedDict()
        self.calls = 0
        self.combination_seconds = 0.0

    def segment(self, tree, name):
        """在填零前统计单因子指标，并独立返回用于组合的标准化信号。"""
        key = (tree.id, name)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        panel = self.panels[name]
        self.calls += 1
        try:
            self.grammar.validate(tree)
            raw = self.grammar.compile(tree).evaluate(panel.panel).detach().cpu().numpy().astype(np.float64)
            if raw.shape != panel.target.shape:
                raise ValueError("formula output differs from the scoring grid")
            if panel.membership is not None:
                raw[~panel.membership] = np.nan
            valid = np.isfinite(raw) & panel.mask
            daily = daily_correlation(raw, panel.target)
            finite = np.isfinite(daily)
            ic = float(daily[finite].mean()) if finite.any() else float("nan")
            deviation = float(daily[finite].std(ddof=0)) if finite.any() else 0.0
            x = torch.tensor(np.where(valid, raw, np.nan), dtype=torch.float64)
            y = torch.tensor(np.where(valid, panel.target, np.nan), dtype=torch.float64)
            ranks = batch_spearmanr(x, y).numpy()
            ranks[~finite] = np.nan
            rank_ic = float(np.nanmean(ranks)) if np.isfinite(ranks).any() else float("nan")
            metrics = {"ic": ic, "rank_ic": rank_ic,
                       "icir": ic / deviation if deviation > 0.0 else float("nan"),
                       "coverage": float(valid.sum() / max(panel.mask.sum(), 1)),
                       "days": int(finite.sum()), "invalid_day_fraction": float((~finite).mean()),
                       "block_std": block_deviation(daily, self.config["reward"]["block_days"]),
                       "invalid_values": bool(np.isinf(raw).any())}
            # 标准化使用当日因子有效股票，避免收益标签的缺失改变可部署的因子信号。
            z, _, _ = normalize(raw, np.isfinite(raw))
            result = (raw, z, daily, metrics)
        except (ValueError, RuntimeError, FloatingPointError, IndexError, KeyError) as error:
            self.errors[key] = f"{type(error).__name__}: {error}"
            metrics = {"ic": float("nan"), "rank_ic": float("nan"), "icir": float("nan"),
                       "coverage": 0.0, "days": 0, "invalid_day_fraction": 1.0,
                       "block_std": 0.0, "invalid_values": True}
            result = (np.full_like(panel.target, np.nan), np.zeros_like(panel.target),
                      np.full(len(panel.dates), np.nan), metrics)
        self.metrics[key] = result[3]
        self.cache[key] = result
        while len(self.cache) > self.config["signal_cache_size"]:
            self.cache.popitem(last=False)
        return result

    def direction(self, tree):
        """仅使用 F 段 IC 确定方向，F 不可计算时返回零并阻止候选准入。"""
        if tree.id not in self.directions:
            ic = self.segment(tree, "fit")[3]["ic"]
            self.directions[tree.id] = (1 if ic >= 0 else -1) if np.isfinite(ic) else 0
        return self.directions[tree.id]

    def directed_metrics(self, tree, name, direction=None):
        """将 F 固定方向应用于指定段的 IC、RankIC 和 ICIR，覆盖率保持原义。"""
        key = (tree.id, name)
        metrics = dict(self.metrics[key] if key in self.metrics else self.segment(tree, name)[3])
        direction = self.direction(tree) if direction is None else direction
        if key in self.errors:
            metrics["error"] = self.errors[key]
        elif not direction:
            metrics["error"] = self.errors.get((tree.id, "fit"), "fit IC is not computable")
        for metric in ("ic", "rank_ic", "icir"):
            metrics[metric] = metrics[metric] * direction if direction else float("nan")
        return metrics

    def assess(self, tree, proposal_id):
        """计算 G 段质量、四项准入和精确信号身份，不读取 A/R。"""
        if tree.id in self.assessments:
            candidate, eligible = self.assessments[tree.id]
            return replace(candidate, proposal_id=proposal_id), eligible
        metrics = self.directed_metrics(tree, "search")
        quality = quality_score(metrics, self.thresholds)
        values = np.array([metrics[name] for name in ("ic", "rank_ic", "icir", "coverage")])
        eligible = bool(np.isfinite(values).all() and (values >= self.thresholds).all()
                        and not metrics["invalid_values"] and self.direction(tree))
        z = self.segment(tree, "search")[1] * self.direction(tree)
        # 数值相同的有向标准化信号共用身份，公式规范化身份由 tree.id 提供。
        signal_hash = hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest()
        candidate = Candidate(tree, self.direction(tree), quality, metrics, signal_hash, proposal_id)
        self.assessments[tree.id] = (candidate, eligible)
        return candidate, eligible

    def observation(self, candidates, maximum):
        """只根据 A 段建立成员特征与保留符号的共同有效样本相关矩阵。"""
        from single_factor.hierarchical.selection.models import SelectionObservation
        features, raw_signals = [], []
        for candidate in candidates:
            metrics = self.directed_metrics(candidate.tree, "validation", candidate.direction)
            values = [metrics["ic"], metrics["rank_ic"], np.tanh(metrics["icir"]), metrics["coverage"],
                      metrics["block_std"], metrics["invalid_day_fraction"]]
            features.append(tuple(np.nan_to_num(values, nan=0.0, posinf=1.0, neginf=-1.0)))
            raw_signals.append(self.segment(candidate.tree, "validation")[0])
        correlations = np.zeros((len(candidates), len(candidates)))
        if raw_signals:
            valid_days = np.zeros_like(correlations, dtype=int)
            for day in range(len(raw_signals[0])):
                daily = pairwise_day_correlation(np.stack([signal[day] for signal in raw_signals]))
                correlations += np.nan_to_num(daily)
                valid_days += np.isfinite(daily)
            directions = np.array([candidate.direction for candidate in candidates])
            correlations = correlations / np.maximum(valid_days, 1) * np.outer(directions, directions)
        np.fill_diagonal(correlations, 1.0)
        members = [(candidate.tree.id, candidate.direction, candidate.proposal_id) for candidate in candidates]
        identity = digest([members, self.upper_market] if self.upper_market else members)
        counts = self.config["upper"].get("dynamic_fixed_counts")
        independent_stop = maximum is None and not counts
        if counts:
            offset = 0 if self.upper_market[-2] > self.upper_market[-1] else 3
            trend, volatility, drawdown = self.upper_market[offset:offset + 3]
            regime = 2 if volatility >= np.log1p(.30 / .20) or drawdown <= -.50 else int(
                volatility >= np.log1p(.20 / .20) or trend < 0.)
            maximum = min(counts[regime], max(1, len(candidates)))
        elif independent_stop:
            maximum = max(1, len(candidates))
        return SelectionObservation(tuple(c.tree for c in candidates), tuple(features),
                                    tuple(map(tuple, correlations)), (), maximum, identity, independent_stop,
                                    self.upper_market, bool(counts))

    def trade_feedback(self, members, coefficients, segment):
        """Score only decision-time signals and execute at the next opening quote."""
        from types import SimpleNamespace
        from single_factor.hierarchical.evaluation.metrics import portfolio_curve
        from single_factor.data import PanelData

        key = (segment, tuple((member.tree.id, member.direction, float(weight))
                              for member, weight in zip(members, coefficients, strict=True)))
        if key in self.portfolio_cache:
            self.portfolio_cache.move_to_end(key)
            return self.portfolio_cache[key]
        scoring = self.panels[segment]
        panel = scoring.panel
        base = panel.max_backtrack_days
        finish = base + panel.n_days + scoring.horizon
        benchmark = scoring.benchmark_values
        if benchmark is None or not np.isfinite(benchmark[base:finish]).all() or (benchmark[base:finish] <= 0.).any():
            raise ValueError("The portfolio reward requires an aligned official total-return benchmark")
        names = ("open", "close", "volume", "Ifsuspend", "if_up", "if_down")
        execution = SimpleNamespace(panel=PanelData({name: panel._arrays[name][base:finish] for name in names},
                                                    panel.dates[base:finish], panel.stock_ids))
        combined = np.zeros_like(scoring.target)
        available = np.zeros(scoring.target.shape, dtype=bool)
        for member, weight in zip(members, coefficients, strict=True):
            raw, standardized, _, _ = self.segment(member.tree, segment)
            combined += weight * member.direction * standardized
            available |= np.isfinite(raw) & (weight != 0.)
        signal = np.full((finish - base, panel.n_stocks), np.nan)
        enough = available.sum(1) >= 50
        signal[:panel.n_days] = np.where(available & enough[:, None], combined, np.nan)
        settings = dict(top_k=50, rebalance_days=self.config["reward"]["trading_rebalance_days"],
                        initial_cash=1_000_000., fee_rate=.0015, slippage=.0005, minimum_fee=5.)
        stressed = {**settings, **{field: 2 * settings[field] for field in ("fee_rate", "slippage", "minimum_fee")}}
        normal, stress = (portfolio_curve(execution, signal, config) for config in (settings, stressed))
        index = benchmark[base:finish] / benchmark[base]
        index_dd = float(np.min(index / np.maximum.accumulate(index) - 1.))
        possible = int(enough[::settings["rebalance_days"]].sum())
        # Data scarcity cannot generate a positive reward merely by leaving the account in cash.
        excess = min(np.log1p(normal["net_return"]), np.log1p(stress["net_return"])) - np.log(index[-1])
        excess_dd = max(0., index_dd - min(normal["maximum_drawdown"], stress["maximum_drawdown"]))
        scheduled = len(enough[::settings["rebalance_days"]])
        value = 20. * (excess - .30 * excess_dd)
        if possible < scheduled:
            value = min(0., value)
        result = dict(portfolio_reward=float(value), portfolio_net_return=normal["net_return"],
                      portfolio_stress_return=stress["net_return"], portfolio_drawdown=normal["maximum_drawdown"],
                      portfolio_benchmark_return=float(index[-1] - 1.), portfolio_signal_rebalances=possible)
        self.portfolio_cache[key] = result
        if len(self.portfolio_cache) > 128:
            self.portfolio_cache.popitem(last=False)
        return result

    def utility(self, candidates, indices, segment="feedback", weights=None):
        """以同一有向等权组合计算三项上层奖励，空组合奖励为零。"""
        started = perf_counter()
        indices = tuple(indices)
        if len(set(indices)) != len(indices) or any(i < 0 or i >= len(candidates) for i in indices):
            raise ValueError("selected members must be distinct valid candidate indices")
        if not indices:
            return {"utility": 0.0, "ic": 0.0, "block_std": 0.0, "deficiency": 0.0,
                    "prediction_score": 0.0, "stability_penalty": 0.0, "quality_penalty": 0.0,
                    "invalid_day_fraction": 0.0, "daily_ic": [], "members": []}
        members = [candidates[i] for i in indices]
        weights = np.full(len(members), 1 / len(members)) if weights is None else np.asarray(weights, dtype=float)
        if weights.shape != (len(members),) or not np.isfinite(weights).all():
            raise ValueError("one finite locked weight per selected member is required")
        prediction = sum(self.segment(c.tree, segment)[1] * c.direction * weight for c, weight in zip(members, weights))
        daily = daily_correlation(prediction, self.panels[segment].target)
        invalid = ~np.isfinite(daily)
        daily = np.nan_to_num(daily, nan=0.0)
        mean = float(daily.mean())
        stability = block_deviation(daily, self.config["reward"]["block_days"])
        deficiency_segment = self.config["reward"]["member_segment"]
        # 独立验收时，反馈型 H 同样在验收段评价，方向与成员均已锁定。
        if deficiency_segment == "feedback":
            deficiency_segment = segment
        metrics = [self.directed_metrics(c.tree, deficiency_segment, c.direction) for c in members]
        deficiency = float(np.mean([member_deficiency(m, self.thresholds) for m in metrics]))
        reward = self.config["reward"]
        prediction_score = reward["alpha"] * mean
        stability_penalty = reward["beta"] * stability
        quality_penalty = reward["gamma"] * deficiency
        portfolio = self.trade_feedback(members, weights, segment) if segment == "feedback" and reward.get("portfolio_weight") else {}
        trading_bonus = reward.get("portfolio_weight", 0.) * portfolio.get("portfolio_reward", 0.)
        self.combination_seconds += perf_counter() - started
        return {"utility": prediction_score - stability_penalty - quality_penalty + trading_bonus,
                "ic": mean, "block_std": stability, "deficiency": deficiency,
                "prediction_score": prediction_score, "stability_penalty": stability_penalty,
                "quality_penalty": quality_penalty, "invalid_day_fraction": float(invalid.mean()),
                "daily_ic": daily.tolist(), "members": metrics, **portfolio}

    def contributions(self, candidates, indices, segment="feedback", *, proposal_ids=None):
        """固定已选成员并逐个移除，重新等权，返回 D 与两侧效用证据。"""
        whole = self.utility(candidates, indices, segment)
        result = {}
        for index in indices:
            if proposal_ids is not None and candidates[index].proposal_id not in proposal_ids:
                continue
            reduced = self.utility(candidates, [i for i in indices if i != index], segment)
            result[candidates[index].proposal_id] = {"value": whole["utility"] - reduced["utility"],
                "whole_utility": whole["utility"], "without_utility": reduced["utility"],
                "factor_id": candidates[index].tree.id, "remaining_count": len(indices) - 1}
        return whole, result
