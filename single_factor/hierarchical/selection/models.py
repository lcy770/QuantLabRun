"""同一下层 PPO 训练起点与扩散编辑，上层 PPO 构造等权成员集合。"""
from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter

import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from single_factor.hierarchical.generation.models import LowerPolicy, LowerTask, RPNEncoder, UpperPolicy, mlp


class FullBankStarter(nn.Module):
    """Learn one categorical policy over the fixed library, with an exploration floor."""

    def __init__(self, width, size, market_width, exploration):
        super().__init__()
        self.ids = nn.Embedding(size, width)
        self.actor_stats = mlp(7, width, width)
        self.actor_context = mlp(market_width + 1, width, width)
        self.critic = mlp(market_width + 8, width, 1)
        self.exploration = exploration

    def distribution(self, observation):
        if len(observation.ids) != self.ids.num_embeddings:
            raise ValueError("full-bank action count differs from the fixed library")
        reference = self.ids.weight
        stats = reference.new_tensor(observation.statistics)
        context = reference.new_tensor((*observation.market, observation.remaining_fraction))
        query = self.actor_context(context)
        logits = (reference + self.actor_stats(stats)) @ query / math.sqrt(reference.shape[1])
        probabilities = logits.softmax(dim=0) * (1 - self.exploration)
        probabilities = probabilities + self.exploration / len(probabilities)
        value = self.critic(torch.cat((context, stats.mean(dim=0)))).squeeze()
        return Categorical(probs=probabilities), value

    @torch.no_grad()
    def sample(self, observation):
        distribution, value = self.distribution(observation)
        index = int(distribution.sample())
        return {"observation": observation, "index": index, "value": float(value),
                "logp": float(distribution.logits[index])}

    def rows(self, rows):
        evaluated = {}
        output = []
        for row in rows:
            observation = row["observation"]
            key = id(observation)
            if key not in evaluated:
                distribution, value = self.distribution(observation)
                evaluated[key] = distribution.logits, value, distribution.entropy()
            logits, value, entropy = evaluated[key]
            output.append((logits[row["index"]], value, entropy))
        return output

    def row(self, row):
        return self.rows([row])[0]

    replay_row = row


class GeneratorPolicy(nn.Module):
    """起点选择头与原生 RPN 去噪策略共用一个下层优化器和终点奖励。"""

    def __init__(self, grammar, width, noise_steps, *, learned_stop=False,
                 market_width=0, full_bank_size=0, start_exploration=0.1):
        """复用现有起点网络及合法编辑策略，保留源公式的持续条件。"""
        super().__init__()
        self.grammar, self.width, self.noise_steps = grammar, width, noise_steps
        self.starter = (FullBankStarter(width, full_bank_size, market_width, start_exploration)
                        if full_bank_size else UpperPolicy(grammar, width, representation="rpn"))
        self.editor = LowerPolicy(grammar, width, noise_steps, use_task=True,
                                  representation="rpn", edit_backend="rpn", learned_stop=learned_stop,
                                  market_width=market_width)

    def rows(self, rows):
        """按动作种类重放同一下层轨迹，返回各决策自己的概率、价值和熵。"""
        result = [None] * len(rows)
        for kind, policy in (("start", self.starter), ("edit", self.editor)):
            positions = [i for i, row in enumerate(rows) if row["kind"] == kind]
            if positions:
                evaluated = policy.rows([rows[i] for i in positions])
                for index, value in zip(positions, evaluated):
                    result[index] = value
        if any(value is None for value in result):
            raise ValueError("unknown lower action kind")
        return result

    def replay_logp(self, row):
        """按原采样入口分别复核起点选择或编辑概率，不受其他轨迹的批次影响。"""
        if row["kind"] == "start":
            return self.starter.row(row)[0]
        if row["kind"] == "edit":
            return self.editor.replay_logp(row)
        raise ValueError("unknown lower action kind")

    def replay_row(self, row):
        """分别使用起点与编辑动作的原采样布局做可微重放。"""
        if row["kind"] == "start":
            return self.starter.replay_row(row)
        if row["kind"] == "edit":
            return self.editor.replay_row(row)
        raise ValueError("unknown lower action kind")

    @torch.no_grad()
    def generate(self, observation, rng, steps, perturbation_steps, record=True):
        """采样起点或 NEW，经固定正向扰动与原生 RPN 反向编辑生成终点。"""
        start_row = self.starter.sample(observation)
        index = start_row["index"]
        try:
            source = observation.trees[index] if index < len(observation.trees) else self.grammar.sample(rng)
        except RuntimeError as error:
            if "grammar prior exhausted" not in str(error):
                raise
            start_row["kind"] = "start"
            start_row["error"] = str(error)
            return None, [start_row], None
        noisy, _ = self.editor.corrupt(source, perturbation_steps, rng)
        task = LowerTask(source, (), (), 0.0, market=getattr(observation, "market", ()))
        learned_stop = self.editor.stop_head is not None
        if learned_stop and record:
            start_row["edit_completed_at"] = perf_counter()
        final, edits = self.editor.sample(noisy, remaining=None if learned_stop else steps,
                                          record=record, task=task, time_edits=learned_stop and record,
                                          pack_actions=learned_stop)
        start_row["kind"] = "start"
        for row in edits:
            row["kind"] = "edit"
        return final, [start_row, *edits], source


@dataclass(frozen=True)
class SelectionObservation:
    """冻结的 A 段候选特征、相关矩阵与当前成员索引，完全不含 R 数据。"""
    trees: tuple
    features: tuple
    correlations: tuple
    selected: tuple
    maximum: int
    pool_id: str
    independent_stop: bool = False
    market: tuple[float, ...] = ()
    fixed_count: bool = False

    def __post_init__(self):
        """验证候选、特征、相关矩阵和已选成员的一致性。"""
        count = len(self.trees)
        if (len(self.features) != count or len(self.correlations) != count or self.maximum < 1
                or any(len(row) != count for row in self.correlations)
                or any(len(row) != 6 for row in self.features)
                or len(set(self.selected)) != len(self.selected)
                or any(index < 0 or index >= count for index in self.selected)
                or len(self.selected) > self.maximum or not all(map(math.isfinite, self.market))):
            raise ValueError("inconsistent selection observation")


class SelectionTower(nn.Module):
    """对候选置换等变、对已选集合置换不变的成员条件编码。"""

    def __init__(self, grammar, width, market_width=0):
        """分别创建公式编码器与 A 段指标投影。"""
        super().__init__()
        self.encoder = RPNEncoder(grammar, width)
        self.candidate = mlp(width + 6, width, width)
        self.width = width
        self.market = mlp(market_width, width, width) if market_width else None

    def forward(self, observation, encoded=None):
        """汇总候选及已选集合，并为每个候选计算对已选集合的有向相关特征。"""
        reference = self.encoder.embedding.weight
        zero = reference.new_zeros(self.width)
        if observation.trees:
            encoded = self.encoder.encode([], roots=observation.trees) if encoded is None else encoded
            features = reference.new_tensor(observation.features)
            values = self.candidate(torch.cat((torch.stack([encoded[t] for t in observation.trees]), features), dim=1))
            whole = values.mean(0)
        else:
            values, whole = reference.new_empty((0, self.width)), zero
        fraction = reference.new_tensor([len(observation.selected) / observation.maximum])
        selected = values[list(observation.selected)].mean(0) if observation.selected else zero
        context = torch.cat((whole, selected, fraction))
        if self.market is not None:
            context = torch.cat((context, self.market(reference.new_tensor(observation.market))))
        relations = reference.new_zeros((len(observation.trees), 3))
        if observation.selected:
            # 每步只复制已选成员对应的列，避免反复搬运整个大候选池的矩阵。
            rho = reference.new_tensor([[row[i] for i in observation.selected] for row in observation.correlations])
            relations = torch.stack((rho.min(1).values, rho.max(1).values, rho.mean(1)), dim=1)
        return values, context, relations


class SelectorPolicy(nn.Module):
    """上层仅选择未选成员或 STOP，状态价值与策略使用独立参数。"""

    def __init__(self, grammar, width, market_width=0):
        """创建成员、停止与价值输出头。"""
        super().__init__()
        self.actor = SelectionTower(grammar, width, market_width)
        self.critic = SelectionTower(grammar, width, market_width)
        extra = width if market_width else 0
        self.member_head = mlp(3 * width + 4 + extra, width, 1)
        self.stop_head = mlp(2 * width + 1 + extra, width, 1)
        self.value_head = mlp(2 * width + 1 + extra, width, 1)

    def distribution(self, observation, actor_encoding=None, critic_encoding=None):
        """在完整候选索引上屏蔽已选成员，末索引始终表示 STOP。"""
        values, context, relations = self.actor(observation, actor_encoding)
        features = torch.cat((values, context.expand(len(values), -1), relations), dim=1)
        members = self.member_head(features).flatten()
        blocked = list(observation.selected)
        if len(observation.selected) >= observation.maximum:
            blocked = list(range(len(observation.trees)))
        if blocked:
            mask = torch.zeros(len(members), dtype=torch.bool, device=members.device)
            mask[blocked] = True
            members = members.masked_fill(mask, -torch.inf)
        stop = self.stop_head(context).reshape(1)
        if observation.fixed_count and len(blocked) < len(members):
            stop = torch.full_like(stop, -torch.inf)
        if observation.independent_stop and len(blocked) < len(members):
            # 先决定是否停止，继续时再在未选成员中分配概率。
            logits = torch.cat((F.log_softmax(members, dim=0) + F.logsigmoid(-stop), F.logsigmoid(stop)))
        else:
            logits = torch.cat((members, stop))
        _, critic_context, _ = self.critic(observation, critic_encoding)
        return Categorical(logits=logits), self.value_head(critic_context).squeeze()

    @torch.no_grad()
    def sample(self, observation, deterministic=False):
        """采样或确定性选择一个成员/STOP，并保存 PPO 旧策略证据。"""
        distribution, value = self.distribution(observation)
        if deterministic and observation.independent_stop:
            # 确定性推理也先比较停止与继续的概率，再挑具体成员。
            index = len(observation.trees) if distribution.probs[-1] >= 0.5 else int(distribution.logits[:-1].argmax())
        else:
            index = int(distribution.logits.argmax() if deterministic else distribution.sample())
        return {"observation": observation, "index": index,
                "logp": float(distribution.logits[index]), "value": float(value)}

    def rows(self, rows):
        """共享批内公式编码，准确重放每行的冻结池、已选掩码与 STOP 概率。"""
        trees = [tree for row in rows for tree in row["observation"].trees]
        actor = self.actor.encoder.encode([], roots=trees)
        critic = self.critic.encoder.encode([], roots=trees)
        result = []
        for row in rows:
            distribution, value = self.distribution(row["observation"], actor, critic)
            result.append((distribution.logits[row["index"]], value, distribution.entropy()))
        return result

    def replay_row(self, row):
        """按单次选成员的原采样布局重算概率、价值和熵。"""
        distribution, value = self.distribution(row["observation"])
        return distribution.logits[row["index"]], value, distribution.entropy()

    def replay_logp(self, row):
        """按单次选成员的原采样布局复核概率，保持已选成员掩码。"""
        distribution, _ = self.distribution(row["observation"])
        return distribution.logits[row["index"]]
