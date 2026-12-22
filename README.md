# QuantLab 双层 PPO 实验

自然语言引导修订版：语义角色绑定、复合编辑检索、离散 Diffusion 逆操作预训练，以及下层质量与去重奖励、Critic 校准、持续有效性奖励和动态起始因子库。

## 目录

| 目录 | 内容 |
| --- | --- |
| single_factor/hierarchical | 双层策略、公式编辑、训练、预测评价和组合选择 |
| experiments/dual_ppo | 主实验、对照、消融及历史实验脚本 |
| experiments/tools | 历史股票池取数、公式库筛选及验证报告 |
| quantops | 公式算子库 |
| backend | 实验需要的数据接口、公式解析与评价工具 |
| datasets/ppo_reference_20260213 | 历史流程测试参考面板 |
| docs | 双层 PPO 设计与实验记录 |

[研究文档导航](docs/README.md) · [实验入口与旧版复现](experiments/dual_ppo/README.md)

### 如何查找代码

- 在 single_factor/hierarchical 下，expressions 管理公式，generation 负责生成，selection 负责组合与替换评分，learning 实现 PPO，evaluation 提供公共指标。comparison 组织对照实验，runtime 管理运行与验证，compatibility 读取历史训练对象。
- 单因子专项研究在 single_factor/studies，配置和面板准备入口仍在 single_factor 根目录。
- 双层实验保留原有主入口。各实验的具体位置见[实验指南](experiments/dual_ppo/README.md)。

## 环境

```bash
git clone --branch dual-ppo https://github.com/lcy770/QuantLabRun.git
cd QuantLabRun
python -m pip install -r requirements-experiments.txt
python -m single_factor.hierarchical.comparison_cli doctor
```

GPU 实验需先安装与驱动匹配的 [PyTorch CUDA 构建](https://pytorch.org/get-started/locally/)。

## 运行实验

主要入口位于 experiments/dual_ppo 目录下。新增语言引导组件实验使用 language_guidance_study.py，语言引导双层 PPO 使用 language_guided_train.py，历史奖励修订版仍可使用 redesign_experiment.py。

[实验指南](experiments/dual_ppo/README.md) 提供历史复现、数据库取数、配置与检查点恢复方法。
[参考面板说明](datasets/README.md) 包含无需数据库的短训练命令。

语言引导版两池各3,000条起始程序及抽象指导库已经保存在 experiments/dual_ppo/assets/language_guidance/。正式长训练还依赖本地 var/ 中的历史股票池面板、冻结协议、父模型及去噪检查点。这些运行产物需要从训练机迁移或按实验指南准备。数据库凭据通过进程环境变量或被 Git 忽略的本地配置传入。

## 分支

- [dual-ppo](https://github.com/lcy770/QuantLabRun/tree/dual-ppo)：最新修订实验。
- [baseline](https://github.com/lcy770/QuantLabRun/tree/baseline)：修订前实验备份。
- [main](https://github.com/lcy770/QuantLabRun/tree/main)：历史系统与原始研究档案。

## 版本历史

本实验分支以独立源码快照发布，原始 Git 提交历史及作者信息完整保存在 [dual-ppo-history](https://github.com/lcy770/QuantLabRun/tree/dual-ppo-history) 标签中。历史系统与研究过程还可通过 main 和 baseline 分支查阅。
