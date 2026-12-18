# 文献与投稿核验

本轮为叙述性近邻复核。以“formulaic alpha”“grammar-constrained decoding”“pool-aware diffusion”“alpha screening”为检索概念，沿原始设计文档的参考线索进入 arXiv、ACL Anthology 和出版索引。核对作者顺序、版本、年份和 DOI 或官方链接。方法比较依据出版摘要或公开版本明确描述的机制。完整基线复现和跨会议正文比较仍待补。 [原研究文献目录](../docs/任务交接_双层PPO重设计与完整讨论_20261116.md#附录c-完整文献目录与原核验层级)

| 本轮复核 | 方法对照与核验来源 |
| --- | --- |
| AlphaGen，Yu 等，KDD 2023 | 联合因子池评价与表达式生成。正文以它校准“协同因子”已有证据。 [ACM DOI](https://doi.org/10.1145/3580305.3599831) |
| AlphaForge，Shi 等，AAAI 2025，39(12)，12524–12532 | 生成预测网络形成候选库，组合阶段利用时序表现调整选择与权重。作者全名、页码与 DOI 经 DBLP 和公开稿交叉核对。 [DBLP](https://dblp.org/rec/conf/aaai/ShiSZSLAAS25.html) · [作者公开稿](https://arxiv.org/abs/2406.18394) |
| AlphaPADI，Jin 等，arXiv 2026，v2 | 池条件、多尺度离散扩散，结合池级预测质量与多样性进行重建及偏好学习。引用按预印本。 [arXiv v2](https://arxiv.org/abs/2610.04959v2) |
| Alpha-R1，Jiang 等，arXiv 2025，v2 修订于 2026 年 | 依赖有界候选池的语义筛选，以市场情境和因子理由作为匹配条件，并用 GRPO 对齐。公开页列出 Rui Sun 与 Ruohan Sun，BibTeX 按其作者顺序保留。 [arXiv v2](https://arxiv.org/abs/2512.23515v2) |
| Geng 等，EMNLP 2023，10932–10952 | 用输入相关文法约束结构化输出，在信息抽取、实体消歧和成分句法分析上分别检验。用于说明共同的结构合法性问题，与本文预算约束、再编辑和集合选股分开论证。 [ACL Anthology](https://aclanthology.org/2023.emnlp-main.674/) |

原稿保留的符号回归、PPO、options、Deep Sets 和 Data Shapley 沿用截至上轮已核对的出版记录。对应条目带 DOI 或公开链接。后续复现规划按所测问题分别选直接基线，不能用一套回测点值跨论文对比。Preprint 的实证指标属于其自身候选、日期和费用设定。 [BibTeX](references.bib)

## 投稿范围与技能

ACL 2027 的范围要求对自然语言计算处理作出贡献。结构化生成是本文当前最接近的联系。金融公式和股票池本身提供金融任务证据。英文稿以匿名双栏模板为目标，保留独立 Limitations，告知作者按 ARR 的 Responsible NLP Checklist 核实披露。 [ACL 2027 主会](https://2027.aclweb.org/calls/main/) · [官方样式](https://github.com/acl-org/acl-style-files) · [ARR CFP](https://aclrollingreview.org/cfp) · [ARR 作者指南](https://aclrollingreview.org/authors)

此轮增加语义解析与语法约束生成、势函数奖励变换和反事实信用三类直接近邻。四条新增文献按正式出版元数据核对。Yin 与 Neubig 的模型受语法产生式约束，PICARD 在自回归 SQL 解码时增量检查合法性。Ng 等给出回报变换条件，本文对完成轨迹给出不折扣求和恒等式。COMA 在保持其他智能体动作时对一个智能体的备选动作边际化，本文测量在实际集合中删除一个成员的差值。 [Yin 与 Neubig](https://aclanthology.org/P17-1041/) · [PICARD](https://aclanthology.org/2021.emnlp-main.779/) · [Ng 等作者稿](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf) · [COMA 出版入口](https://doi.org/10.1609/aaai.v32i1.11794)

前三节定稿加入 Chen 与 Tian 的 NeuRewriter 作为学习局部改写的直接近邻。该工作用两级动作选位置与规则，并在表达式化简等任务上评价。本文保留了“位置与替换”的实现渊源，论文的比较重点放在预算内终止、候选准入以及后续集合选择。AlphaGen 的容量裁剪描述也按其论文算法 1 核对。 [NeuRewriter 正式论文](https://proceedings.neurips.cc/paper/2019/hash/131f383b434fdf48079bff1e44e2d9a5-Abstract.html) · [页码记录](https://dblp.org/rec/conf/nips/ChenT19.html) · [AlphaGen 算法原文](https://arxiv.org/html/2306.12964)

七个指定技能经 Git 签出安装。本轮按 scientific-writing 组织证据和段落，按 literature-review 和 citation-management 复核近邻、版本和引用，按 scientific-critical-thinking 和 peer-review 核对可归因性、局限和结论，按 scientific-visualization 和 scientific-schematics 检查矢量图和双栏成稿。审阅和图的源数据均在本地。 [官方技能仓库](https://github.com/K-Dense-AI/scientific-agent-skills)
