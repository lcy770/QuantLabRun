# 沪深300和中证500 DeepSeek 初始因子库

候选响应、取数指纹、验证记录和库产物位于 var/experiments/csi_seed_library_2025_2026。
expanded 保存加入估值、财务、市值及归一化行情字段的版本。每个入库因子保留 DeepSeek
响应文件、回复中的序号、适用文法、参数替换和本地实测指标。

## 评价口径

- 股票范围使用两个历史池在信号日的实际成分，通过证券 ID 串联行情和代码变更。
- 日收益以收盘价除以前收参考价，未来 20 个交易日的日收益连乘。尾端标签截至 2026-11-25，
  最晚信号日为 2026-10-28。缺任一必要交易日时标签为空。信号日之后调出股票池的证券仍按实测行情计算成熟收益。
- 2024 年两池日 IC 等权确定同一个方向，所有方向拟合标签均于 2025 年前成熟。
  2025–2026 年两池各自计算截面 Pearson IC、Spearman RankIC、未年化 ICIR 和填充前覆盖率，
  各自达到 0.02、0.01、0.10、80% 才准入。逐年指标另行留存。
- 量价参考收益链、因子运算符和日期边界沿用 QuantLab。财务比率使用已披露报表，披露后首个交易日才可见。
- pct_ 字段使用沪深300、中证500当日实际成分的并集计算截面分位，同值取平均秩。
- 读取旧起点库排除重复。另按规范 AST、两池标准化信号指纹和抽样标准化信号相似度去重。
  贪心选择优先补足数量少的类别，并限制同一运算符树形的数量。
- 2025–2026 年是选库样本。实验的生成期需要晚于最后筛选标签日。扩展库的面板还需包含清单中的全部输入字段。

## 本地复跑

在 QuantLab 项目根目录通过 PowerShell 运行。DeepSeek 认证读取本机进程环境中的 DEEPSEEK_API_KEY。

    $py = 'var/venvs/dualppo/Scripts/python.exe'
    $script = 'experiments/tools/csi_factor_library'
    $env:PYTHONPATH = (Join-Path $PWD.Path 'var/tools/csi_factor_dependencies')
    $out = (Resolve-Path 'var/experiments/csi_seed_library_2025_2026/expanded').Path
    $env:QL_CSI_FACTOR_OUTPUT = $out
    $env:QL_CSI_FACTOR_CONFIG = (Join-Path $out 'screen_protocol.json')
    & $py -X utf8 "$script/generate.py" --start 0 --batches 216 --count 70 --workers 12 --templates
    & $py -X utf8 "$script/generate.py" --start 216 --batches 144 --count 56 --workers 12 --templates --anchors (Join-Path $out 'anchor_formulas.json')
    & $py -X utf8 "$script/add_percentiles.py"
    & $py -X utf8 "$script/generate.py" --start 360 --batches 140 --count 56 --workers 12 --templates --anchors (Join-Path $out 'anchor_formulas.json') --percentile-focus --families valuation cashflow capitalization profitability volume intraday liquidity
    & $py -X utf8 "$script/screen.py" --prefer-anchors
    & $py -X utf8 "$script/select_library.py" --include-basic --equal-categories
    & $py -X utf8 "$script/verify_library.py"

按交付时的候选集合重建同一份库，可直接执行 select_library.py 和 verify_library.py，
使用现有 validation.jsonl、矩阵和相似度向量。继续扩展候选时运行 screen.py，
该脚本复用 panel.npz，已评估的规范 AST ID 从 validation.jsonl 接续。
若修改数据或评价口径，另建输出目录。library.jsonl 用于达到目标时交付，
qualified_library.jsonl 保存当前实际通过质量和多样性验证的结果。清单中的 complete 和 library_size
记录实际完成状态。accepted_metrics.csv 保存各因子分池和分年的指标。
