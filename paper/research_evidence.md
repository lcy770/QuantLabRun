# 研究证据、版本与可主张范围

项目版本基点为 Git HEAD `af6573d`，审阅时已有工作区改动与未跟踪实验文件。稿件以 2026 年 12 月 12 日读取到的本地源码和留存记录为准。路径相对于本文件，属内部审阅材料。

## 科学问题和论文定位

核心问题是，怎样用双层 PPO 在有限计算预算下同时学习因子公式生成与互补因子的组合选择。下层解决“从哪里开始、怎样编辑”，上层解决“选择哪几个因子、何时停止”。下层生成候选交给上层，上层把组合效用的删除差反馈给生成该因子的下层轨迹。双策略的不同动作空间、观测时间、终点评价与交替训练接口是论文的设计主线。预算、数据和信息边界匹配的单策略实验用于检验这个分工的增量。

固定集合删除差给已选公式提供当前组合下的边际反馈。重等权会改变剩余公式的影响，所得数值的适用范围是这一组合。已实现并记录了这种反馈。全选导致奖励退化和数据缺口改变仓位属于训练修复和评价诊断，[开发附稿](sections/development_diagnostics.tex)保留对应结果。泛化、盈利和跨层反馈的独立增益需要正式对照支持。

**投稿范围待作者确认。** ACL 方向可以用公开可执行程序任务检验同一双层算法在金融之外的适用性，正文仍围绕双层 PPO 的生成、选择和信用耦合。当前研究与自然语言任务的联系属于投稿范围问题。

## 证据映射

### 正文采用的冻结参照

| 证据 | 实际记录 | 用于稿件 |
| --- | --- | --- |
| 全市场取数与冻结协议 | [面板清单](../var/experiments/data_all_stocks_2025h2_2026_f0cb7c8/manifest.json) · [协议](../var/experiments/primary_all_stocks_w256_f0cb7c8/protocol/protocol.json) · [配置](../var/experiments/primary_all_stocks_w256_f0cb7c8/protocol/config.json) · [399 条原始库](../experiments/dual_ppo/assets/library.jsonl) | 5,585 个证券、438 日，标签截止 2026-11-19，最晚信号 2026-10-22，19 个训练与开发对比共用任务。选作方法的可复现参考。协议没有独立验收，行情惯例核验标记为未完成。 |
| 结构恢复、逐步学习与参照续跑 | [生成器](../single_factor/hierarchical/comparison_generators.py#L50) · [生成主路径](../single_factor/hierarchical/selection_models.py#L110) · [枚举与采样目标](../single_factor/hierarchical/selection_search.py#L157) · [真实轨迹目标及 PPO](../single_factor/hierarchical/ppo.py#L81) · [八样本续跑配置](../var/experiments/primary_all_stocks_w256_f0cb7c8/resume_sampled_lower_56h_cpu8/protocol/config.json) | 初版配置启用学习停止和逐步质量差。实际编辑对下一状态用旧策略加权的单步延续改写优势。枚举版与八样本续跑分别描述。Critic 从真实轨迹基础回报拟合。 |
| A 段输入与 R 段反馈 | [A 段观察与 R 段效用](../single_factor/hierarchical/selection_evaluation.py#L294) · [上下层训练](../single_factor/hierarchical/comparison_training.py#L403) · [三组旧续训](../single_factor/hierarchical/comparison_study.py#L48) | 上层成员头使用有向相关摘要，价值头使用自己的汇总上下文。按提案 ID 仅回传当前批实际入选项。旧续训组改变更新层级，独立归因仍待同协议只切换 η 的实验。 |
| 双池开发协议和时间重叠 | [固定库长期协议](../var/experiments/market_dual_csi_20261128/long_protocol/protocol.json) · [动态版历史协议](../var/experiments/market_dual_csi_history_adaptive_gpu_20261201/protocol/protocol.json) | 固定库 62 项、动态历史版 128 项。两套协议均标记筛选标签重叠，库筛选截止为 2026-11-25。历史版训练标签至 2025-12-31，初始库筛选截止不随之回退。 |
| 标签与执行 | [参考价收益链](../single_factor/prepare_budget_study.py#L20) · [全市场回测执行](../single_factor/hierarchical/comparison_metrics.py#L40) · [历史回放记录](../var/reports/ppo_walk_forward_20261206/summary-seed0.md) | 原协议按后 20 日参考价收益复利，回测按收盘信号、下一开盘执行。历史回放采用开盘收益标签及指数基准，和全市场同池等权基准分别写。 |

### 开发证据

| 编号 | 主张或结果 | 证据 | 状态与边界 |
| --- | --- | --- | --- |
| E1 | F 定方向，G 初筛，A 给上层观测，R 给训练效用 | [任务加载、评价与效用](../single_factor/hierarchical/selection_evaluation.py) · [11 月 19 日核验](../docs/双层PPO_当前算法与训练核验_20261119.md) | 已实现。标签成熟边界是单任务约束，同日多轮和不同任务之间的重用仍需单独审计。 |
| E2 | 原生 RPN 区间、合法动作屏蔽、保持和停止 | [RPN 内核](../single_factor/hierarchical/rpn.py) · [生成器和编辑模型](../single_factor/hierarchical/models.py) · [采集及目标](../single_factor/hierarchical/selection_search.py) | 已实现。扰动恢复、固定步数和学习停止属于不同配置。没有概率扩散目标的证据。 |
| E3 | 市场状态、3000 全库起点和探索下限 | [市场状态变换](../experiments/dual_ppo/market_study.py) · [起点网络](../single_factor/hierarchical/selection_models.py) · [长期配置](../var/experiments/market_dual_csi_20261128/long_protocol/config.json) | 固定库配置为 3000、均匀探索 10%、宽度 64。源库利用 2025–2026 年收益筛选，属于开发期证据。动态版另有扩充及修剪，不能把它当成固定 3000 分布。 |
| E4 | 上层 RPN 特征与集合上下文、Actor/Critic 分开 | [选择网络](../single_factor/hierarchical/selection_models.py) · [A 段特征](../single_factor/hierarchical/selection_evaluation.py) | 正文参考版观察含每个候选的六项统计、选中比例和有向相关矩阵。成员分数使用与已选集合的有向相关摘要。价值头使用自身的集合上下文。市场状态出现在另有配置证据的变体。 |
| E5 | 三项 (U)、固定成员删除差 (D) | [评价器](../single_factor/hierarchical/selection_evaluation.py) · [交替执行](../single_factor/hierarchical/comparison_training.py) · [下层目标](../single_factor/hierarchical/selection_search.py) | 11 月 19 日口径和该实现一致。学习停止分支将 D 加入优势，价值计算与基础回报分开。 |
| E6 | 234/274 全选，235 批目标方差不足 | [原始诊断账本](../var/reports/ppo_walk_forward_20261206/original-diagnosis.json) · [2023 固定池原始数据](../var/reports/ppo_causal_diagnosis_20261208/2023.json) · [2024](../var/reports/ppo_causal_diagnosis_20261208/2024.json) · [2025](../var/reports/ppo_causal_diagnosis_20261208/2025.json) | 逐池复算的最大排列效用极差为 \(1.7764\times10^{-15}\)。固定五个并改变成员时，效用极差为 2.5934 至 8.8028。干预说明奖励可辨识性，未来最佳数量待检验。 |
| E7 | 2023–2025 六窗 Top50、下层短训与候选持久性 | [时间锁定结果](../var/reports/ppo_walk_forward_20261206/summary-seed0.md) · [逐因子回测](../var/reports/ppo_walk_forward_20261206/individual-backtests-seed0.json) | 独立重建历史种子。单训练种子，两池共享年份所经历的市场环境，不作显著性推断。 |
| E8 | 合法编辑与强制扰动的对照 | [配对复核及明细](../var/reports/ppo_causal_diagnosis_20261208/candidate-backtests.json) · [编辑口径](../var/reports/ppo_causal_diagnosis_20261208/summary.md) | 192 尝试/臂；只在 2024 沪深300出现三个跨方法交易通过。不同处理可能找到相同公式。 |
| E9 | 数量先验与 bounded PPO | [同输入、同预算人工奖励](../var/reports/upper_count_prior_20261211/matched-known-reward.json) · [真实市场](../var/reports/upper_count_prior_20261211/summary.md) · [代码](../experiments/dual_ppo/upper_count_prior_trial.py) | 人工任务已知最佳数；先验单用即能答对。真实收益仅沪深300前后时段都达门槛，中证500早段 0/3。 |
| E10 | 续采样耗时与波动 | [八个冻结状态](../var/reports/ppo_walk_forward_20261206/continuation-sensitivity.json) | 冻结模型、去掉计时噪声，是局部成本精度曲线。没有据此推断训练期限或最终有效产出。 |
| E11 | 两段估值断档，实际次日现金和同策略重放 | [逐日审计](../var/reports/upper_valuation_bridge_20261212/valuation-gap-ablation.json) · [说明](../var/reports/upper_valuation_bridge_20261212/summary.md) | 38 个交易日。估计仅用已知锚点，保持持仓是无需估计的独立敏感性处理。 |
| E12 | 原始历史样本规模、成分确认与缺失 | [历史股池验收](../var/csi_history_audit/acceptance.md) · [重建财务 TTM](../var/reports/upper_fresh_financials_20261211/summary.md) | 主表的行数不是某次模型实际训练样本数。估值字段缺口和财报更新不同。 |
| E13 | 删除差记录可复算 | [原始交替训练轨迹](../var/experiments/market_dual_csi_history_adaptive_gpu_20261201/results/seed_0/nodes/market_dual_ppo/training_history.json) · [导出统计](figures/attribution_counts.json) | 274 批 1644 个提案，235 负、1206 零、203 正。验证 reward = base + D。无法凭零值区分恰好无影响和未获得署名。 |
| E14 | 下层正文汇总为 155/67/29、169/61/27、168/59/26 | [2023 回放 JSON](../var/reports/ppo_walk_forward_20261206/2023-seed0.json) · [2024](../var/reports/ppo_walk_forward_20261206/2024-seed0.json) · [2025](../var/reports/ppo_walk_forward_20261206/2025-seed0.json) | 从三个年度文件的 validation / 两池 / lower 中求和 search_pass、first_pass 和 consecutive_pass。每臂每窗 320 次，共 1,920 次。窗口间同一公式可以重复出现。 |
| E15 | 两种上层奖励与同数量随机的净超额，及奖励排序跨期变化 | [固定五只回放源代码](../experiments/dual_ppo/walk_forward_selector_trial.py) · [年度存档](../var/reports/ppo_walk_forward_20261206/summary-seed0.md) · [可编辑图](figures/utility_transfer.svg) | 交易表从各年度 test / 两池 / upper 的 relative_excess 换成百分数后等权平均。随机参考在每窗抽八组。相关性图使用 E6 三份原始 JSON 的已知期与同期 Spearman 数据，属于另一个同规模诊断。 |

## 版本冲突和取舍

| 议题 | 文档中的旧口径 | 实现或运行中的后续口径 | 初稿处理 |
| --- | --- | --- | --- |
| 贡献差 (D) | [11 月 12 日教师汇报稿](../docs/双层PPO算法与实验方案_教师汇报版_20261112.md) 从候选池移除再重选 | [11 月 19 日核验](../docs/双层PPO_当前算法与训练核验_20261119.md) 与评价器为固定已选集合、移除成员再等权 | 方法按后者描述。重选版留作消融。 |
| 上层奖励与数量 | 早期 128 候选、最多 10 个成员和数量扣分 | 11 月 19 日口径三项 utility，独立 STOP，可全选。Top50 直接奖励、数量菜单、数量先验均是独立研究分支 | 每张结果明确所属分支，不把交易奖励写成原 GPU 交替训练的组成。 |
| 下层起点 | 早期最多 32 个短名单及 NEW，旧实验另有 399 条公式 | 固定市场条件模型使用 3000 起点，动态版有不同档案；历史检验重建 64 起点 | 各自注明。在 2023–2025 表格中不混入 3000 库。 |
| 学习反馈 | 早期有终点奖励、枚举续采样和逐步耗时等写法 | 已实现可配置逐步 Q 差、采样续估计与批末计算贡献项 | 分支选择以真实配置和训练记录为准，不把所有备选写成一套。 |
| 目标与时间 | 早期 CSI500、2026 开发分割，以及实时查询全市场计划 | 后续两池历史成分，长开发主要基准为 20 日收盘标签，历史执行诊断用开盘到开盘 | 明确区分标签与下单时间、开发成绩与历史窗口检验。 |
| 导师确认 | 教师汇报稿说明提交讨论内容 | 可定位用户确认的 11 月 19 日 H 在 R、D 分阶段权重；未找到签署的导师确认或最终创新清单 | 保留待作者确认，不称所有改动均获导师批准。 |
| 竞争研究 | 旧文献目录有 37 条、32 份全文的既往核验记录 | 本次在线核对 AlphaForge、AlphaPADI、Alpha-R1 和 Geng 等的来源及作者元数据 | [正文相关工作](sections/related_work.tex)与[文献审计](literature_audit.md)同步更新。 |

旧方案、复用历史窗口和开发筛选所得结果均保留原记录。新的数字、图表和中文稿只写入本目录。正文涉及的市场和模拟假设仅针对研究数据。
