# QuantLabRun 双层 PPO 仓库重构说明

**适用版本**　`dual-ppo` 分支，重构前 `318c576`，重构后 `344d224`。本文按两个提交之间的实际差异编写。

本次重构把**运行实验、实现算法、查阅研究记录**分到三个位置。日常训练仍从 `experiments/dual_ppo/` 的主脚本启动。修改可复用算法时进入 `single_factor/hierarchical/`。查找研究方案、算法图和历史结果时从[文档导航](../README.md)进入。

> **已有实验需要续训时，先确认原始代码版本。** 新版能读取部分旧对象，但仍会校验实验身份。不要在旧输出目录里试跑新代码。具体操作见[历史复现与续训](#历史复现与续训)。

## 改动概览

| 范围 | 重构前 | 重构后 |
|---|---|---|
| 双层实验 | 100 个 Python 文件平铺 | 根目录保留 7 个入口、3 个公共模块和包初始化文件，其余脚本按任务归类 |
| 上层实验 | 41 个 `upper_*.py` 混放 | 分为数量、策略、组合、滚动、交易、数据、诊断 7 组，公共组合工具放在 `upper/portfolio_book.py` |
| 核心算法 | 29 个 Python 文件平铺 | 根目录保留包初始化和两个入口，26 个原模块迁入子包，另增加检查点兼容和评分模块 |
| 单因子研究 | 研究脚本与配置文件混放 | 6 个研究脚本迁至 `studies/`，已有配置和面板准备入口保留原位置 |
| 文档 | 53 个文件集中在根目录 | 按主题归档，增加导航页，保留图片及 Word 原件 |

按文件去向统计，迁移 178 个、原位修改 48 个、新增 23 个。Git 默认相似度识别将 `upper_swap_study.py` 的迁移动作计作一次删除和一次新增，因为训练逻辑已提取到独立模块。可运行 `git diff --name-status -M 318c576 344d224` 查阅原始差异。

## 项目整体目录树

列出 `344d224` 中 Git 跟踪的全部 **72 个目录**及关键文件。每行右侧说明用途。省略重复的包初始化文件、部分专项脚本及数据文件。本地 `var/`、虚拟环境和缓存不在此树中。

```text
QuantLabRun/                                          # 双层 PPO 因子研究仓库
├── README.md                                         # 项目概览、依赖安装和训练入口
├── requirements-experiments.txt                      # 实验环境依赖及本地包安装列表
├── pytest.ini                                        # 默认测试目录与模块搜索路径
├── .gitattributes                                    # Git 文件属性与换行处理
├── .gitignore                                        # 排除本地运行产物和缓存
├── experiments/                                      # 组织实验、准备数据并比较研究方案
│   ├── dual_ppo/                                     # 双层 PPO 主入口和专项实验
│   │   ├── README.md                                 # 实验命令、资源准备与续训指南
│   │   ├── experiment_plan.md                        # 实验设计与评价约定
│   │   ├── language_guided_train.py                  # 最新联合训练入口，装配指导库与去噪权重
│   │   ├── language_guidance_study.py                # 模板翻译核验、去噪预训练及搜索对照
│   │   ├── redesign_experiment.py                    # 训练任务构造、交替更新、断点恢复和年度验证
│   │   ├── annual_long_train.py                      # 年度长训练与父模型衔接
│   │   ├── market_study.py                           # 市场特征与实验协议准备
│   │   ├── history_run.py                            # 历史训练调度与时间预算管理
│   │   ├── run_selected_dual.py                      # 运行已选定的双层策略方案
│   │   ├── base.json                                 # 基础实验配置
│   │   ├── profiles.json                             # 不同运行规模的参数配置
│   │   ├── paths.py                                  # 定位仓库、指导库和迁移后的源码
│   │   ├── common.py                                 # 共享股票池标识与 JSON 读取
│   │   ├── protocol.py                               # 生成按仓库相对路径索引的源码摘要
│   │   ├── assets/                                   # 随仓库分发的公式库与股票名单
│   │   │   ├── library.jsonl                         # 公共起始公式库
│   │   │   ├── codes.json                            # 参考股票代码
│   │   │   └── language_guidance/                    # 两个股票池的语法、模板和起始程序
│   │   │       ├── guides.json                       # 结构化语言指导模板
│   │   │       ├── seeds_csi300.jsonl                # 沪深 300 起始程序
│   │   │       ├── seeds_csi500.jsonl                # 中证 500 起始程序
│   │   │       ├── manifest.json                     # 语言资源文件校验信息
│   │   │       └── raw/                              # 生成指导库时的原始请求与响应
│   │   ├── lower/                                    # 下层因子搜索、编辑器与动态起始库实验
│   │   │   ├── adaptive_bank_study.py                # 动态因子库的更新与使用实验
│   │   │   └── subexpression_editor.py               # 子表达式编辑与菜单构造
│   │   ├── upper/                                    # 上层因子组合研究，原 41 个 upper_ 脚本按问题分类
│   │   │   ├── portfolio_book.py                     # 共享候选组合菜单与组合评价
│   │   │   ├── count/                                # 比较组合规模和因子数量决策
│   │   │   │   └── upper_cardinality_trial.py        # 组合数量与收益目标的配对研究
│   │   │   ├── policy/                               # 上层策略、奖励与动作贡献实验
│   │   │   │   └── upper_swap_study.py               # 终局奖励与同数量成员替换贡献对照
│   │   │   ├── portfolio/                            # 因子权重、股票排序和市场状态研究
│   │   │   ├── rolling/                              # 按月决策、滚动训练及历史表现汇总
│   │   │   ├── execution/                            # 调仓频率、预测周期与交易执行对照
│   │   │   ├── data/                                 # 行情口径对齐、估值补全与财务指标更新
│   │   │   └── diagnostics/                          # 检查候选菜单和起始库覆盖范围
│   │   ├── joint/                                    # 上下层联合研究及各阶段改进
│   │   │   └── redesign_objective.py                 # 下层奖励、因子库及 Actor 与 Critic 更新
│   │   ├── language/                                 # 语言指导生成、语义绑定与跨股票池验证
│   │   │   └── language_guidance.py                  # 将指导模板绑定到合法公式编辑动作
│   │   ├── evaluation/                               # 滚动回测、因子验证与组合归因
│   │   ├── diagnostics/                              # 检查策略、奖励与搜索行为
│   │   ├── coverage_studies/                         # 股票池覆盖要求与奖励消融
│   │   ├── baselines/                                # 外部基线算法比较与结果汇总
│   │   ├── data/                                     # 历史面板准备
│   │   ├── launch/                                   # 多股票池启动、训练监督和重试
│   │   └── tests/                                    # 语言、奖励、入口与历史兼容回归测试
│   │       ├── test_protocol_compatibility.py        # 旧对象读取、源码身份与错误协议拒绝
│   │       └── test_training_equivalence.py          # 对照快速替换评分与直接重算
│   └── tools/                                        # 数据准备及实验监控工具
│       ├── ppo_dashboard.py                          # 启动训练监控看板
│       ├── csi_factor_library/                       # 生成、筛选与核验起始公式库
│       ├── csi_history/                              # 历史成分股、行情与基准数据整理
│       └── ppo_dashboard/                            # 看板页面、样式和交互脚本
├── single_factor/                                    # 单因子研究、基础数据结构和分层学习算法
│   ├── hierarchical_config.example.json              # 参考面板实验的配置模板
│   ├── prepare_budget_study.py                       # 准备面板、远期标签与换手率检查
│   ├── data.py                                       # 行情面板与数据读取
│   ├── expression.py                                 # 因子表达式基础接口
│   ├── hierarchical/                                 # 双层强化学习的可复用实现
│   │   ├── __main__.py                               # 执行训练、实验套件和进度查询
│   │   ├── comparison_cli.py                         # 准备、运行、评估、汇总及扩展对照实验
│   │   ├── expressions/                              # 公式树和逆波兰表达式
│   │   │   ├── ast.py                                # 公式节点、语法约束和可逆编辑
│   │   │   └── rpn.py                                # 逆波兰表达式表示与操作
│   │   ├── generation/                               # 基础因子生成与训练
│   │   │   ├── models.py                             # 表达式编码及生成策略模型
│   │   │   ├── search.py                             # 采样、搜索与编辑流程
│   │   │   ├── evaluation.py                         # 读取时间切片、标准化并评价信号
│   │   │   └── training.py                           # 基础训练流程和模型状态管理
│   │   ├── selection/                                # 候选池、因子选择和组合评价
│   │   │   ├── config.py                             # 解析选择配置、校验资源并计算实现摘要
│   │   │   ├── models.py                             # 上层策略网络和观测结构
│   │   │   ├── search.py                             # 构建候选池并选择成员
│   │   │   ├── evaluation.py                         # 因子方向、准入、相关性与组合效用
│   │   │   ├── persistence.py                        # 按反馈窗口评价持续性与成员不足惩罚
│   │   │   ├── swap_training.py                      # 同数量成员替换评分与上层策略更新
│   │   │   ├── training.py                           # 因子选择训练流程
│   │   │   └── bridge.py                             # 组合选择与外部系统对接
│   │   ├── learning/                                 # 共享强化学习更新逻辑
│   │   │   └── ppo.py                                # 回报、广义优势估计与 PPO 参数更新
│   │   ├── evaluation/                               # 跨实验通用预测与组合指标
│   │   │   └── metrics.py                            # 预测、排名相关性与组合曲线计算
│   │   ├── comparison/                               # 多种生成器、选择器的对照实验框架
│   │   │   ├── study.py                              # 实验节点、依赖与汇总
│   │   │   ├── training.py                           # 执行对照实验节点和管理训练状态
│   │   │   └── resume.py                             # 校验源协议与检查点并扩展实验
│   │   ├── runtime/                                  # 运行控制、并行计算与外部系统衔接
│   │   │   ├── io.py                                 # 运行锁、摘要及 JSON 和模型持久化
│   │   │   └── verify.py                             # 核验训练与评价行为
│   │   └── compatibility/                            # 受信任的历史训练对象加载
│   │       ├── checkpoint.py                         # 读取包含模型及训练状态的检查点
│   │       └── legacy_pickle.py                      # 将历史序列化对象的模块名映射到新路径
│   ├── studies/                                      # 六个独立的架构、预算、奖励与协同研究脚本
│   ├── tests/                                        # 算法、训练和数据接口测试
│   └── _vendor/                                      # 随项目分发的外部研究代码
│       ├── alphagen/                                 # AlphaGen 相关实现
│       │   ├── data/                                 # 表达式树与符号表示
│       │   ├── rl/                                   # 强化学习策略
│       │   └── utils/                                # 相关性等公共计算
│       └── alphagen_qlib/                            # 股票数据适配
├── backend/                                          # 数据访问、公式解析与回测支持
│   ├── adapters/                                     # 算子注册和表达式适配
│   │   └── operator_registry.py                      # 查询可用算子及映射
│   ├── config/                                       # 运行环境设置加载
│   ├── configs/                                      # 数据源配置示例与字段目录
│   │   └── pools/                                    # 股票池定义
│   ├── custom_bt/                                    # 公式解析、回测引擎与指标
│   │   ├── expression_parser.py                      # 解析公式文本
│   │   ├── engine.py                                 # 执行回测
│   │   └── ai_research/                              # 研究用语言模型客户端
│   ├── repositories/                                 # 本地缓存、数据库与快照读取
│   └── tests/                                        # 数据源、算子和表达式测试
├── quantops/                                         # 独立算子包及项目说明
│   ├── quantops/                                     # 算子实现、注册与表达式求值
│   │   ├── operators.py                              # 金融及数值算子实现
│   │   └── registry.py                               # 算子注册表
│   └── tests/                                        # 算子数值、接口和命令行测试
├── datasets/                                         # 历史流程测试数据
│   ├── README.md                                     # 无数据库的参考面板运行步骤
│   ├── manifest.json                                 # 数据文件大小及 SHA256 清单
│   └── ppo_reference_20260213/                       # 500 只股票的历史参考面板
│       ├── dates.npy                                 # 面板交易日期
│       └── label_h20.npy                             # 20 日预测标签
├── docs/                                             # 研究文档与实验历史
│   ├── README.md                                     # 按主题浏览研究资料
│   ├── architecture/                                 # 架构、实现和重构说明
│   ├── algorithms/                                   # 算法设计、奖励说明和结构图
│   ├── proposals/                                    # 研究提案与实验方案
│   ├── experiments/                                  # 实验记录和调优过程
│   ├── diagnostics/                                  # 训练复核、诊断和修复记录
│   ├── handover/                                     # 阶段交接材料
│   ├── references/                                   # 算子、字段和研究方法参考
│   └── assets/                                       # 文档引用的图片资源
│       └── rpn_goal_alignment_20261110/              # RPN 目标对齐实验图
│           └── rounds/                               # 各轮奖励、训练和结果曲线
└── .github/                                          # GitHub 自动化配置
    └── workflows/                                    # 持续集成任务
        └── ci.yml                                    # 安装 CPU 依赖并运行选定的回归测试
```

## 读懂一次联合训练

以语言引导训练为例。下面的路径从仓库根目录起算，点击文件名可直接查看实现。

| 阶段 | 从哪里读 | 发生了什么 |
|---|---|---|
| 1. 准备实验 | [language_guided_train.py](../../experiments/dual_ppo/language_guided_train.py) | 选择股票池、训练阶段和预算，读取指导库、起始公式和去噪权重，校验冻结协议 |
| 2. 生成候选 | [redesign_experiment.py](../../experiments/dual_ppo/redesign_experiment.py) 的 `train()` | 调度滚动任务，从起始因子库生成候选，计算上层组合对本批因子的贡献 |
| 3. 更新下层 | [joint/redesign_objective.py](../../experiments/dual_ppo/joint/redesign_objective.py) | 结合质量、重复、持续性和组合贡献更新生成策略 |
| 4. 更新上层 | [selection/swap_training.py](../../single_factor/hierarchical/selection/swap_training.py) | 使用下层更新后重新生成的候选池，在组合数量固定时估算替换成员的收益变化 |
| 5. 保存与验证 | [redesign_experiment.py](../../experiments/dual_ppo/redesign_experiment.py) 的 `annual_verify()` | 保存训练状态，先锁定候选及所选成员，再读取年度反馈并出具报告 |

评价数据的时间顺序由 [selection/evaluation.py](../../single_factor/hierarchical/selection/evaluation.py) 等模块共同约束。F 段确定因子方向，G 段检查准入，A 段构建上层观测，R 段提供奖励反馈。年度报告标记为 `annual_is_development=True`，引用结果时应注明它属于开发验证。

## 常用路径迁移表

表中路径分别相对于对应模块根目录。上层替换实验是一个典型例子，复跑对照实验和修改评分算法需要打开不同的文件。

| 根目录 | 旧路径 | 当前路径及用途 |
|---|---|---|
| `experiments/dual_ppo/` | `upper_swap_study.py` | [upper/policy/upper_swap_study.py](../../experiments/dual_ppo/upper/policy/upper_swap_study.py) 负责实验，评分和更新见 [selection/swap_training.py](../../single_factor/hierarchical/selection/swap_training.py) |
| 同上 | `upper_cardinality_trial.py` | [upper/count/upper_cardinality_trial.py](../../experiments/dual_ppo/upper/count/upper_cardinality_trial.py) 负责数量研究，共用菜单和评价见 [upper/portfolio_book.py](../../experiments/dual_ppo/upper/portfolio_book.py) |
| 同上 | `redesign_objective.py` | [joint/redesign_objective.py](../../experiments/dual_ppo/joint/redesign_objective.py)，持续性评价见 [selection/persistence.py](../../single_factor/hierarchical/selection/persistence.py) |
| 同上 | `language_guidance.py` | [language/language_guidance.py](../../experiments/dual_ppo/language/language_guidance.py) |
| `single_factor/hierarchical/` | `ast.py`、`rpn.py` | `expressions/ast.py`、`expressions/rpn.py` |
| 同上 | `models.py`、`training.py` | `generation/models.py`、`generation/training.py` |
| 同上 | `selection_models.py`、`selection_training.py` | `selection/models.py`、`selection/training.py` |
| 同上 | `comparison_metrics.py`、`comparison_training.py` | `evaluation/metrics.py`、`comparison/training.py` |

外部脚本需更新 Python 导入。以下示例给出新的完整模块名。

```python
from single_factor.hierarchical.expressions.ast import Grammar, Node
from single_factor.hierarchical.selection.evaluation import SelectionEvaluator
from experiments.dual_ppo.language.language_guidance import GuideCompiler
```

## 启动与验证

所有命令从仓库根目录运行。使用项目环境并安装 [requirements-experiments.txt](../../requirements-experiments.txt) 中的依赖。先检查入口和测试，再决定是否启动正式训练。

```powershell
# 检查已安装的运行依赖和设备
python -m single_factor.hierarchical.comparison_cli doctor

# 原有主要入口保留脚本启动方式
python experiments/dual_ppo/language_guided_train.py --help

# 移入子目录的专项脚本按完整模块名启动，省略 .py
python -m experiments.dual_ppo.upper.policy.upper_swap_study --help

# 运行双层实验回归测试
python -m pytest -q experiments/dual_ppo/tests
```

**只有仓库自带数据时**，按[参考面板说明](../../datasets/README.md)执行历史流程的准备、短训练和汇总。参考面板适合检查代码和数据是否接通，不能替代正式实验的冻结面板。

**已准备正式资源时**，先确认股票池面板、时间协议、父模型及去噪编辑器都能从本机访问。下例使用默认去噪权重路径。若权重存放在其他位置，追加 `--editor` 指定文件。每次独立试验更换输出目录。

```powershell
python experiments/dual_ppo/language_guided_train.py --pool csi300 --stage smoke --device cpu --output var/experiments/refactor_check_01
```

该入口会在输出根目录下追加阶段和股票池。以上命令的结果位于 `var/experiments/refactor_check_01/smoke/csi300/`。

| 运行产物 | 排查问题时看什么 |
|---|---|
| `protocol.json` | 核对股票池、任务、预算、父模型及代码和资源摘要 |
| `checkpoint.pt` | 检查训练阶段、模型状态、动态因子库和候选集合 |
| `training_history.json`、`attempts/` | 查看每批上下层指标及候选生成记录 |
| `annual_validation/selection_lock.json` | 核对评分前锁定的公式与组合成员 |
| `annual_validation/report.json` | 查看年度评价结果 |

## 历史复现与续训

| 目的 | 建议操作 |
|---|---|
| 查看历史结果 | 直接查看原有日志和报告，保留原目录 |
| 使用旧模型做新研究 | 核对父模型来源及摘要，创建新协议和独立输出目录 |
| 原实验断点续训 | 使用产生检查点的代码、配置、依赖及原始数据，保留冻结协议校验 |
| 严格复现 | 从原始提交或保存的源码快照创建独立环境，核对种子、训练预算、数据和设备环境 |

如果实验确实使用重构前提交 `318c576`，可在独立工作树取出该版本，不改变当前分支。更早的实验应替换为实际使用的提交。

```powershell
git worktree add --detach ../QuantLabRun-318c576 318c576
```

### 注意事项

1. **工作树不复制本地训练产物。** 单独准备 `var/` 下的面板、协议和模型，检查历史配置中的绝对路径。不要将数据库凭据或私有数据提交到仓库。
2. **源码路径参与实验身份。** [新版联合训练协议](../../experiments/dual_ppo/protocol.py)递归扫描双层实验与核心算法目录的 Python 源码，排除测试目录，使用仓库相对路径区分同名文件。即使只调整导入或注释，源码摘要也可能变化。
3. **旧对象读取与断点续训分别校验。** [兼容加载器](../../single_factor/hierarchical/compatibility/checkpoint.py)映射历史序列化对象的模块名。它不会恢复旧脚本路径，也不替代协议校验。遇到 `Incompatible checkpoint protocol` 时先核对原提交和输出目录，不要覆盖旧协议。
4. **仅加载可信检查点。** 完整训练状态包含 Python 对象，兼容加载器使用 `weights_only=False`。来源不明的文件不要加载。
5. **区分验证范围。** 迁移时已验证主要入口帮助命令、旧版因子树跨版本读取及固定样本的替换评分。未使用真实历史长训练检查点完成端到端续训，也未验证 GPU 长训练结果一致性。

更多命令和各实验的资源依赖见[双层 PPO 实验指南](../../experiments/dual_ppo/README.md)。
