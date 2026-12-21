# 历史实验参考数据集

本分支包含 500 只股票、截至 2026-02-13 的历史实验面板 `datasets/ppo_reference_20260213`。
manifest.json 记录随本分支提供的文件大小与 SHA256。历史主行情缓存保存在 main 历史分支中。
data_readiness_20261117.json 为历史行情核验记录，正式实验使用另行准备的冻结面板。
历史面板中的部分换手率缺失已标记为 NaN，数据认证状态为 exploratory。

## 克隆后检查历史流程

安装项目实验依赖后，在仓库根目录执行。该流程使用历史任务，smoke配置只进行少量更新以检查代码、数据和模型连接。

```powershell
python -m single_factor.hierarchical.comparison_cli prepare --cache datasets/ppo_reference_20260213 --tasks-config single_factor/hierarchical_config.example.json --output var/experiments/bundled_smoke_protocol --profile smoke --device cpu
python -m single_factor.hierarchical.comparison_cli run --protocol var/experiments/bundled_smoke_protocol/protocol.json --output var/experiments/bundled_smoke_results --seeds 0 --nodes g_diffusion s_upper_ppo
python -m single_factor.hierarchical.comparison_cli summarize --output var/experiments/bundled_smoke_results
```

最新数据库取数、2025年后期至2026年的滚动任务及GPU命令见 [实验运行指南](../experiments/dual_ppo/README.md)。本目录参考数据按原始字节存储，数据读取路径由配置相对位置解析。
