# ACL 2027 英文初稿

[官方 ACL 模板匿名 PDF](paper.pdf) · [LaTeX 主文件](main.tex) · [中文对应稿](paper_zh.md) · [参考文献](references.bib)

论文研究双层 PPO 在同等计算预算下能否提高持久有效的公式产出、学到更好的组合成员和数量，以及实际入选新提案的信用能否改善后续搜索。方法包含 RPN 合法编辑、基础轨迹回报、单步续估计、可停止集合选择、真实成员删除反馈和交替训练。正文报告已经复算的历史诊断，附录给出分池年结果、扰动对照及风险案例。独立样本和整体增益按待补实验记录。

- [算法设计依据](algorithm_design.md) · [代码和结果证据](research_evidence.md)
- [匹配实验与独立验收清单](experiment_todo.md) · [内部模拟审稿](review_report.md)
- [文献与投稿核验](literature_audit.md) · [AI 使用与 Responsible NLP 清单](ai_usage.md)

## 官方版式复现

本目录的 acl.sty 和 acl_natbib.bst 取自 ACL 官方仓库，保持原文件内容。主文件以 review 模式编译。正文截至 Conclusion 为 8 页，Limitations、伦理、参考文献和附录随后。数据、代码检查点和内部证据账本包含项目路径，匿名提交材料只应使用作者批准可公开的内容。 [ACL 样式](https://github.com/acl-org/acl-style-files) · [ACL 2027 主会](https://2027.aclweb.org/calls/main/) · [ARR CFP](https://aclrollingreview.org/cfp)

如需更新取证图，从项目根目录运行所附脚本。图的源为项目存档，输出为可编辑 SVG 和矢量 PDF。

    python paper/figures/plot.py

从 paper 目录编译并放入同一交付路径。已经下载到本机的 Tectonic 资源可离线复用。

    New-Item -ItemType Directory -Path build/official -Force | Out-Null
    tectonic -X compile --untrusted --keep-logs --outdir build/official main.tex
    Copy-Item -LiteralPath build/official/main.pdf -Destination paper.pdf

也可用标准 LaTeX 工具链执行 latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex。原有 build_preview.py 和 render_reading_pdf.py 供离线阅读预览使用。
