# 沪深300和中证500历史股票池

在 QuantLab 项目根目录用 Windows PowerShell 执行。脚本从当前 Python 进程读取 ClickHouse 的
QL_CH_HOST、QL_CH_PORT、QL_CH_USER、QL_CH_PASSWORD，以及 MySQL 的 QL_MYSQL_HOST、
QL_MYSQL_PORT、QL_MYSQL_USER、QL_MYSQL_PASSWORD。MySQL 用于只读盘点和可用性核验。
在启动 Python 之前从公司凭据管理方式把这些变量设到当前进程。配置文件、命令示例和审计清单不存储密码值。

## 本地运行

    $py = 'D:/Anaconda3/python.exe'
    $script = 'experiments/tools/csi_history'
    $dependencyPath = (Join-Path $PWD.Path 'var/tools/csi_dependencies')
    & $py -m pip install --target $dependencyPath PyMySQL xlrd openpyxl pypdf
    $env:PYTHONPATH = "$dependencyPath;$env:PYTHONPATH"
    & $py -X utf8 "$script/official.py"
    & $py -X utf8 "$script/company.py" inventory
    & $py -X utf8 "$script/company.py" core
    & $py -X utf8 "$script/company.py" identities
    & $py -X utf8 "$script/membership.py"
    & $py -X utf8 "$script/extract.py" quotes
    & $py -X utf8 "$script/extract.py" research
    & $py -X utf8 "$script/profile_sources.py"
    & $py -X utf8 "$script/catalog_stock_audit.py"
    & $py -X utf8 "$script/benchmarks.py"
    & $py -X utf8 "$script/assemble.py"
    & $py -X utf8 "$script/events.py"
    & $py -X utf8 "$script/verify.py"
    & $py -X utf8 "$script/report.py"

本机 Python 需有 requests、pandas、numpy 和 pyarrow。重跑现有分片时，只有 SQL、回执行数及可读性
检查一致的 Parquet 才能缓存复用。补充表查询受限时可按原表逻辑名指定范围。例如先补取近期的利润表和资产负债表：

    & $py -X utf8 "$script/extract.py" research_recent income balance

research 与 research_recent 产物分别标注全范围或近期范围，审计表优先采用全范围完整分片。
早期的原始估值表如果全量传输超时，也可运行 extract.py research_annual 逐年接续。
需重新抓取滚动官网快照时，先把原始官方证据目录复制到日期标记的本地归档，再运行收集流程。
目录里的历史证据和缓存分片只供本期截止日复现。

## 文件和时点

- 主表分别为 var/csi300/daily 和 var/csi500/daily 下的年度 Parquet。唯一键为 trade_date、code。
- membership 子目录保留日历展开后的成分事实和证券身份。两个指数各自按官方调样日延续公司区间。
- 两池通过各自的 sources.json 访问共享的原始表。var/csi_history_audit/company/shards 下的 quotes 和补充表
  保留源字段。原始行情含截至 2014 年起的滚动因子预热记录，主表仅含实际成分证券日。
- 成交量以股或份计，成交额为元。主表含原始百分数、比例、派生 VWAP 和来源字段。
- volume_ratio_5d 使用当日成交量除以前五个连续的交易日的平均成交量，按证券 ID 接续历史代码。
- 复权累计因子以上市后生效日为准，原始事件表保留全部已获取版本。复权价按当时可找到的因子算出，
  并受原始源有效期限制。缺覆盖的值留空。
- 财务报告和预告保留报告期和披露日。日频对齐采用披露日期后第一个交易日；同日修订留存于原始表。
  company/point_in_time 单独记录带披露日的事件及其可用交易日，可按原始文件和从零起算的行号回连。
- 基准目录中 price_official 为价格指数，total_return_official 为全收益指数。权重文件按文件标注日作为快照。
- 公司库完整元数据以及逐日、逐年、逐字段和逐补充表的验收位于 var/csi_history_audit。
