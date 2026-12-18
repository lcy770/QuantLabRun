# QuantLab 双层 PPO 训练机 Codex 对接

适用日期 2026 年 11 月 22 日。用户希望先在公司训练电脑查清最近一次下层续训退出的原因，保留已保存的进度，修好后接着跑主算法。请用直白中文报告停在哪一步、保存了多少、下一步做什么。提交号用于核验版本，用户操作说明以目录名和可复制的命令为主。

把本文件交给训练机 Codex 后，可以发这句话：

> 请按这份文件在本机查出训练中断原因。先查现场日志和最新检查点。保留已有进度，针对根因修复，并实际验证能保存新的一批。告诉我续训目录、最新批次和怎么看曲线。

## 1 现场状态和第一步

| 项目        | 已知信息                                                                                                      |
| --------- | --------------------------------------------------------------------------------------------------------- |
| 工作区       | `C:\Users\13650\QuantLabRun-train`，Windows PowerShell 5.1                                                 |
| 训练 Python | 工作区下 `var\venvs\dualppo\Scripts\python.exe`                                                               |
| 已验证环境     | 公司机曾显示 Python 3.11.7、PyTorch 2.5.1+cu121、CUDA 可用、RTX 4060。以本机 `doctor` 为准。                                |
| 代码来源      | [用户训练仓库的 main](https://github.com/lcy770/QuantLabRun/tree/main)，远程名以本机为准。已知包含批量切换线 0.0006 的基线为 `af6573d`。 |
| 已准备行情     | 工作区下 `var\experiments\data_all_stocks_2025h2_2026_f0cb7c8`                                                |
| 初始正式轮次    | 工作区下 `var\experiments\primary_all_stocks_w256_f0cb7c8`                                                    |
| 最后报告的续训轮次 | 初始正式轮次下 `resume_after_fix`。也检查本机实际存在的其他续训轮次，如 `replay_fix_*`、`round_*`。                                   |

全市场 CUDA 短跑曾完成结构预训练、下层、上层和交替四个节点。第一次正式训练进入下层后，批量重放的对数概率最大误差为 `0.0002454519271850586`，超过当时的 `0.0002`，该批在更新前中止。这个旧故障已有修复。

最近日志有两次独立事件。第一次 Git 拉取连接重置。重试时 Git 成功并显示 `Already up to date`，随后命令打印“上次已保存 2 批”，这只是读取**源目录**的记录。之后 Python 退出，屏幕只显示 NumPy 只读数组警告和 PowerShell 抛出的“下层续训中断”。此日志缺少退出码和异常栈，**最新故障的原因及新目录保存量待本机核实**。同一警告曾出现在成功的短跑中。

1. 先查进程。如果训练正在运行，记录命令、活动目录和最后保存时间。用现有日志观察，避免启动第二个同目录训练或在进程内更新代码。
2. 若进程已退出，先收集 stderr、Python 退出码、失败 JSON 和 Windows 同一时间的事件。程序未退出时长时间没有新批次，可能仍在采集、续采样、建池或写盘。
3. 查原目录和续训目录，选**进度最靠后的有效检查点**。候选轮次的协议、结果清单和节点依赖须匹配。迁移时检查点会被复制并重新写入，仅看目录时间可能误判。
4. 先隔离复现一批，针对有证据的故障修复。验证原检查点仍可用、实际保存了新批次后，再让主链继续长训。对比实验随后单独运行。

### 在训练机找进度和错误

刚报错且原窗口保留时先单独读 `$LASTEXITCODE`，在运行 Git、Python 或其他外部程序前记下它。新窗口可以查日志和状态，但没有原退出码。下面初始化路径并查进程、版本和 GPU。后续命令沿用这些变量。

~~~powershell
Set-Location 'C:\Users\13650\QuantLabRun-train' -ErrorAction Stop
$taskRepo = $PWD.Path
$taskPython = Join-Path $taskRepo 'var\venvs\dualppo\Scripts\python.exe'
$taskPanel = Join-Path $taskRepo 'var\experiments\data_all_stocks_2025h2_2026_f0cb7c8'
$taskRoot = Join-Path $taskRepo 'var\experiments\primary_all_stocks_w256_f0cb7c8'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'

Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'single_factor\.hierarchical\.comparison_cli' } |
    Select-Object ProcessId, CreationDate, ExecutablePath, CommandLine

git log -1 --oneline
git status --short --branch
& $taskPython -X utf8 -m single_factor.hierarchical.comparison_cli doctor
nvidia-smi
~~~

确认进程退出后，运行下段收集初始轮次与各直接子轮次的状态。仍在训练时，监控用同目录 NTFS 硬链接临时快照读取进度 JSON，避免在 Windows 上阻塞原子替换。训练结束后可直接读。

~~~powershell
$rounds = @($taskRoot)
if (Test-Path -LiteralPath $taskRoot -PathType Container) {
    $rounds += @(Get-ChildItem -LiteralPath $taskRoot -Directory |
        Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'protocol\protocol.json') -PathType Leaf } |
        Select-Object -ExpandProperty FullName)
}
foreach ($round in $rounds) {
    $results = Join-Path $round 'results'
    if (-not (Test-Path -LiteralPath $results -PathType Container)) { continue }
    Write-Host "轮次 $round"
    $runProgress = Join-Path $results 'progress.json'
    if (Test-Path -LiteralPath $runProgress -PathType Leaf) {
        Get-Content -LiteralPath $runProgress -Raw -Encoding UTF8
    }
    $nodes = Join-Path $results 'seed_0\nodes'
    if (-not (Test-Path -LiteralPath $nodes -PathType Container)) { continue }
    foreach ($node in (Get-ChildItem -LiteralPath $nodes -Directory)) {
        $progress = Join-Path $node.FullName 'progress.json'
        $failure = Join-Path $node.FullName 'failure.json'
        $checkpoint = Join-Path $node.FullName 'checkpoint.pt'
        if (Test-Path -LiteralPath $progress -PathType Leaf) {
            Get-Content -LiteralPath $progress -Raw -Encoding UTF8 | ConvertFrom-Json |
                Select-Object @{n='Node';e={$node.Name}}, phase, syntax_epoch, lower_iteration,
                    upper_iteration, continuation_iteration, costs, latest_metrics | Format-List
        }
        foreach ($path in @($checkpoint, $failure)) {
            if (Test-Path -LiteralPath $path -PathType Leaf) {
                Get-Item -LiteralPath $path | Select-Object FullName, LastWriteTime, Length | Format-List
            }
        }
        if (Test-Path -LiteralPath $failure -PathType Leaf) {
            Get-Content -LiteralPath $failure -Raw -Encoding UTF8
        }
    }
}

$since = (Get-Date).AddHours(-24)
Get-WinEvent -FilterHashtable @{LogName='Application'; Id=1000,1001; StartTime=$since} -ErrorAction SilentlyContinue |
    Where-Object { $_.Message -match 'python(?:w)?\.exe|torch_cuda|cudnn|nvcuda' } |
    Select-Object -First 8 TimeCreated, Id, ProviderName, Message | Format-List
Get-WinEvent -FilterHashtable @{LogName='System'; Id=2004,4101; StartTime=$since} -ErrorAction SilentlyContinue |
    Select-Object -First 8 TimeCreated, Id, ProviderName, Message | Format-List
~~~

顶层 `results\progress.json` 记录当前节点，节点 `progress.json` 记录最近保存的计数和指标。`failure.json` 可能是旧记录，用时间核对。进程退出后，`running` 可能只是最后一次写入的状态。程序先提交 `checkpoint.pt` 再写进度 JSON，二者不一致时以检查点 `state` 为准。保留 `checkpoint.pt.tmp` 作为现场文件，恢复使用已提交的 `checkpoint.pt`。只对本项目自己生成、来源可信的检查点使用 `torch.load(..., map_location="cpu", weights_only=False)`。

## 2 当前算法设计

### 行情及每个任务的用途

已核对的正式面板包含公司 ClickHouse 请求区间内有行情的 **5,585 只股票**，覆盖 **2025-01-27 至 2026-11-19**。训练信息从 **2025-07-01** 开始，标签截止 **2026-11-19**，最晚可评分信号日为 **2026-10-22**，共有 **19 个滚动任务**。以实际面板清单和协议为准。已下载的面板直接复用。更换行情会改变实验身份。

未来 20 个交易日收益标签按收盘价和昨收参考价的日收益连乘，所需个股日期缺失时标签保留缺失。每个任务的 F、G、A、R 各含 20 个信号交易日，段间留 20 个交易日让前段标签成熟，通常按 10 个交易日滚动。

| 段 | 用途 |
| --- | --- |
| F | 用单因子 IC 固定方向。Ridge 对照也在 F 拟合。 |
| G | 按固定方向评价下层公式，算 Q 和候选准入。 |
| A | 提供上层候选特征及因子间有向相关性。 |
| R | 计算上层组合奖励、成员质量扣分 H 和贡献 D。 |

训练和对比使用同一批任务，评价属于训练期。独立检验需要先冻结模型，再用新增行情构造独立测试任务。

### 下层 PPO 和续采样

- 每个任务用同一份 **399 条历史初筛的 DeepSeek 公式**初始化起点池，筛选标签最晚到 2022-11-28。当前任务重新评分，交替选取高质量和访问少的公式，形成最多 32 条的短名单。策略选已有公式，或选 `NEW` 按文法生成。达标且去重的新公式可在批末加入起点池。结构预训练用另外 144 条文法语料。
- 起点先做 4 步随机合法正向扰动。反向编辑先选完整 RPN 子式位置或 `STOP`，选位置后再按概率选合法替换。根位置可以保持原式。反向编辑次数由模型的 `STOP` 决定，第一次反向决策也可以停。
- 当前正式文法限制每一步的公式最多 **15 个节点、8 层、回看 100 个交易日**。这与模型连续改多少次是两件事。当前行情预热也为 100 日。放宽文法是独立实验，不作为中断修复。
- 在 G 计算有向 IC、Rank IC、ICIR、覆盖率。门槛分别为 `0.02 / 0.01 / 0.10 / 0.80`。前三项各取 `clip((指标−门槛)/门槛, −1, 1)` 后平均，再扣覆盖率不足的相对比例。公式无效或指标不可计算时 Q 为 −1。四项同时达标才可入池，按规范公式和 G 段有向标准化信号的精确身份去重，超容量按 Q 保留。
- 起点动作记扰动后公式的 Q。实际编辑的即时奖励是 `Q(改后)−Q(改前)`，保持原式为 0。STOP 一次结算整条轨迹成本 `κC`。`κ=0.05`，`C=实际耗时/基准耗时中位数`，所以基础总回报是 `Q(终点)−κC`。
- **续采样已经进入正式 PPO 更新。** 对主轨迹的每次非 STOP 编辑，从编辑后的状态出发，用更新前的策略枚举下一步所有合法动作。STOP 用当前公式的实际 Q，继续编辑用更新前的价值网络估计后继远期回报。按动作概率加权、合并同一后继的概率，并扣下一步的期望成本。换算到逐步质量差尺度后，用这个期望计算该次已执行编辑的策略优势。价值网络拟合主轨迹基础回报。假设分支只看 F 和 G，入池由主轨迹终点决定。代码精确覆盖一步，更远的路径用价值估计。
- 单训下层时 D 的权重为 0，交替训练时为 1。D 只加给实际入选的新因子对应主轨迹的策略优势。`edit_continuations` 记录后续估计的状态和动作数，某批如果没有发生非 STOP 编辑，计数可以为 0。 [下层奖励和续采样代码](https://github.com/lcy770/QuantLabRun/blob/af6573d448dd369908d1b971b1edd661767d33a3/single_factor/hierarchical/selection_search.py)

### 上层 PPO 和两层连接

上层从空集合开始，观察 A 段候选特征及相关性。每步先按独立 STOP 概率决定是否继续，继续时从尚未选入的候选中选一个。可以立即停止得到空组合，选完也会结束。正式配置 `max_members=null`，组合大小由模型和实际池大小决定。质量排名基线取前 10 是该基线的规则。选中信号逐日截面标准化，沿用 F 固定的方向并等权组合。

在 R 结算 `U = 50 × 组合平均日 IC − 25 × 十日块平均 IC 的总体标准差 − 0.5 × H`。H 用 R 段各成员 IC、Rank IC、ICIR 和覆盖率的门槛欠缺度，先对指标平均，再对成员平均。达标项罚 0，无法计算的项罚 1。上层中间步即时奖励为 0，终点结算 U，空组合为 0。D 为 `U(完整组合)−U(移除该因子并重新等权)`。交替时，先用当前上层为本批实际入选的新提案算 D 并更新下层，再用新下层重建当前任务候选池、重新采样上层回合并更新上层。 [上层奖励实现](https://github.com/lcy770/QuantLabRun/blob/af6573d448dd369908d1b971b1edd661767d33a3/single_factor/hierarchical/selection_evaluation.py)

## 3 训练和对比实验设计

主算法首轮用 `primary`、CUDA、上下层隐藏宽度 256 和种子 0。实例化得到下层 3,602,950 个参数、上层 1,537,027 个参数，以节点 `model_metadata.json` 为准。CLI 选 `--nodes c_alternating` 会按依赖运行下面四个阶段。

| 阶段 | 节点 | 预算与采集 |
| --- | --- | --- |
| 结构预训练 | `syntax` | 144 条随机合法公式，逆编辑预训练 10 轮。 |
| 下层单训 | `g_diffusion` | 48 小时，每次更新采集 16 次生成尝试。 |
| 上层单训 | `s_upper_ppo` | 24 小时，冻结下层和候选池，每次更新采集 4 个组合回合。 |
| 上下层交替 | `c_alternating` | 48 小时，包含交替期间的候选池重建。 |

正式建池每次尝试 2,048 次，最多保留 512 个达标且去重的候选。上下层 Adam 学习率均为 0.0003，PPO 每次更新 4 轮、小批 16 条动作记录、裁剪系数 0.2、熵系数 0.01、价值损失权重 0.5。预算在完整更新边界检查。预训练、独立建池、写盘和完整评价另占墙钟时间。`--train-only` 延后完整搜索和回测，训练奖励照常计算。 [训练配置说明](https://github.com/lcy770/QuantLabRun/blob/af6573d448dd369908d1b971b1edd661767d33a3/experiments/dual_ppo/README.md)

主算法跑稳之后，在同一份行情、任务与对应预算下做对比。先做少量短对照，正式比较补配对训练种子 0、1、2。搜索种子和训练种子是两层重复，分别记录。固定尝试和等搜索时间分别报告。

- `generation` 比较原生自回归 RPN PPO、统一奖励的 RPN PPO、随机编辑、仅结构预训练、扩散 PPO 和 GP，统一常规选择器。
- `selection` 用同一候选池比较随机、质量排序、前向交换、LinUCB、Double DQN 和上层 PPO。
- `pairing` 比较旧双层、新下层加常规筛选、完整双层，以及原 RPN、随机编辑或 GP 分别接上层 PPO。
- `reward` 分别消融上层稳定性和成员质量扣分。`continuation` 从同一基础检查点比较只续下层、只续上层、交替续训，记录交替同时启用 D。`weighting` 固定成员比较等权和 F 拟合的 Ridge。新颖性有无属于尚未接入的单独消融，硬去重有独立作用。
- 15 对 18 节点是独立初筛。两组使用同版本、初始库、行情、任务、CUDA、宽度 256、种子 0 和 `short`。下层、上层、交替的预算分别为 120、60、120 秒，两组建池尝试和容量都设为 256。只改 `grammar.max_nodes` 和由此产生的协议指纹，分别新建协议和结果目录。现有 CLI 无 `--max-nodes`。如需重建对照协议，在 Python 进程内用临时模板目录，复制 `profiles.json`，把临时 `base.json` 的 `initial_library` 设为真实库的绝对路径，分别写入节点上限，再以临时目录作为 `comparison_study.TEMPLATES` 调用 `prepare_protocol`。保持工作区的正式模板和正式轮次原样。协议生成已在本地验证，公司全市场 CUDA 待跑。优先看等墙钟搜索的反馈 IC、组合得分、新因子数、实际入选的 16～18 节点因子数。用一张 GPU 时串行安排主训和对照。

完整分组用 `run --groups`，单项用 `run --nodes`。先核对用户要跑的组和预算，默认全组和完整评价都可能很久。 [实验设计](https://github.com/lcy770/QuantLabRun/blob/af6573d448dd369908d1b971b1edd661767d33a3/experiments/dual_ppo/experiment_plan.md) · [分组和节点依赖](https://github.com/lcy770/QuantLabRun/blob/af6573d448dd369908d1b971b1edd661767d33a3/single_factor/hierarchical/comparison_study.py)

## 4 定位故障并做最小修复

### 留下退出码和完整日志

确认无并发训练后，使用实际训练 Python，以 `-X faulthandler -u` 启动。下面函数单独保存 stdout、stderr 和退出码到 `var\logs\dualppo`，前台等待。调用示例在第 5 节。更新 Git 与启动训练分开。重跑相同代码时直接用本地版本。

~~~powershell
function Invoke-TrainLogged {
    param([Parameter(Mandatory=$true)][string[]]$TrainArgs)

    $logDir = Join-Path $taskRepo 'var\logs\dualppo'
    $null = New-Item -ItemType Directory -Path $logDir -Force -ErrorAction Stop
    $tag = (Get-Date -Format 'yyyyMMdd_HHmmss') + '_' + [guid]::NewGuid().ToString('N').Substring(0,8)
    $outLog = Join-Path $logDir "$tag.stdout.log"
    $errLog = Join-Path $logDir "$tag.stderr.log"
    $launch = @('-X','utf8','-X','faulthandler','-u','-m','single_factor.hierarchical.comparison_cli') + $TrainArgs

    # 本文件使用的 CLI 参数是固定选项、数字或没有嵌入引号的文件路径。
    $nativeArguments = ($launch | ForEach-Object { '"' + $_ + '"' }) -join ' '
    Write-Host "训练日志 $outLog"
    Write-Host "错误日志 $errLog"
    $options = @{
        FilePath = $taskPython
        ArgumentList = $nativeArguments
        WorkingDirectory = $taskRepo
        WindowStyle = 'Hidden'
        RedirectStandardOutput = $outLog
        RedirectStandardError = $errLog
        Wait = $true
        PassThru = $true
        ErrorAction = 'Stop'
    }
    $process = Start-Process @options
    $code = [int]$process.ExitCode
    $status = 'Python exit {0} (0x{1:X8})' -f $code, $code
    $status | Set-Content -LiteralPath (Join-Path $logDir "$tag.exit.txt") -Encoding UTF8 -ErrorAction Stop
    Write-Host $status
    if ($code -ne 0) {
        Get-Content -LiteralPath $errLog -Tail 60 -Encoding UTF8 -ErrorAction SilentlyContinue
        throw "Python 失败，请检查 $errLog"
    }
}
~~~

| 看到的证据 | 对应动作 |
| --- | --- |
| Git 连接重置 | 原进程退出后，核对本地改动和远端，只拉取用户仓库的 `main`。用 `git -c http.version=HTTP/1.1 pull --ff-only 'https://github.com/lcy770/QuantLabRun.git' main`。如直连重试失败，先查公司机实际运行且获准使用的代理。拉取失败与 Python 训练失败分开诊断。 |
| `old-policy` 回放异常 | 核对训练 Python 实际导入的源码和现场检查点。默认 `clip=0.2` 下，批量偏差大于 `0.00002` 的记录按原采样布局复核。最大批量偏差大于 `0.0006` 时整批逐条核验，通过后切换到逐条更新。旧概率保留为 PPO 分母。逐条误差超 `0.00002` 或非有限值仍拦截。查动作掩码、合法动作和状态重放、计算布局。 |
| CUDA OOM 或资源事件 | 同一检查点复现，定位采集、续采样估值、PPO、建池或写盘。优先测峰值并减少中间张量或分块，再验证概率和梯度。变更网络宽度、训练样本量、动作空间或评价规则属于实验变更。 |
| 无 Python 栈且退出码异常 | 对照故障时间、进程路径和事件模块。`0xC0000005` 是原生访问违规，需再定位故障模块。`0xC000013A` 常见于控制台中断。普通退出码 1 优先看 stderr。仅有 NumPy 警告时继续取证。 |
| `WinError 5/32` 或磁盘错误 | 查并发进程、读锁、磁盘和权限。程序通过替换临时文件提交检查点和 JSON，监控时短时读取快照。若是数据文件损坏，核对原始快照和面板，再决定是否重建到新目录。 |
| `protocol code/data/config identity changed` | 比对源协议、配置、数据和实际代码。仅兼容代码变化时，用第 5 节迁移。原冻结指纹用于验证状态身份。 |
| `BudgetExpired` | 查是否继承了过期的 `QUANTLAB_DEADLINE_EPOCH`。它和 `primary` 的阶段预算是两套机制。 |

修复前复现，修复后验证。保住两层 STOP、每步 ΔQ、续采样的一步全枚举、交替 D 和 R 段 H。数据库凭据、公司行情、检查点和现场日志留在公司机。对外推送按用户授权，只包含经过核对的源码改动。

### 用真实检查点隔离复现一批

只在进程已经停止、源检查点可信、当前问题确实涉及下层更新时运行。先把 `$sourceRound` 设为现场确认的来源轮次。现有测试把检查点复制到临时目录，在 GPU 实际执行一批下层更新，并比较源检查点哈希。pytest 跳过时需要核对 CUDA 或环境变量，跳过没有验证现场故障。

~~~powershell
$env:QUANTLAB_AUDIT_PROTOCOL = Join-Path $sourceRound 'protocol\protocol.json'
$env:QUANTLAB_AUDIT_RESULTS = Join-Path $sourceRound 'results'
try {
    & $taskPython -X utf8 -X faulthandler -u -m pytest -q -s -rs single_factor/tests/test_saved_gpu_checkpoint.py
    if ($LASTEXITCODE -ne 0) { throw "检查点 GPU 审计退出码 $LASTEXITCODE" }
} finally {
    Remove-Item Env:QUANTLAB_AUDIT_PROTOCOL, Env:QUANTLAB_AUDIT_RESULTS -ErrorAction SilentlyContinue
}
~~~

如果崩溃在这项测试覆盖之外，用日志包装器复现对应 CLI 阶段。涉及 PPO 和恢复的修复，分别运行 `single_factor/tests/test_ppo_replay.py` 和 `single_factor/tests/test_comparison_suite.py` 的相关用例。现有本地 CPU 用例验证过回放阈值、续采样、交替和恢复，训练机 CUDA 和全市场检查点是此次现场验证。 [检查点审计源码](https://github.com/lcy770/QuantLabRun/blob/af6573d448dd369908d1b971b1edd661767d33a3/single_factor/tests/test_saved_gpu_checkpoint.py)

没有合适的下层检查点时，可先用现面板做独立 CUDA 短跑。将第 5 节全新启动示例的 `--profile primary` 换成 `--profile smoke`，并换成新的验收目录。每个训练阶段最多做一次更新。短跑适合验证整条链路，正式批量和真实检查点的故障仍需按现场配置复现。

## 5 恢复正式训练

### 同版本接着原轮次跑

代码仍匹配当前活动轮次的协议时，直接 `run`。以下以 `resume_after_fix` 为例，按实际活动轮次替换。`run` 复用已完成节点，从最后一个检查点继续。确认该轮确有保存的正式检查点后再启动，防止无意从零重训。

~~~powershell
$activeRound = Join-Path $taskRoot 'resume_after_fix'
$activeProtocol = Join-Path $activeRound 'protocol\protocol.json'
$activeResults = Join-Path $activeRound 'results'
$lowerCheckpoint = Join-Path $activeResults 'seed_0\nodes\g_diffusion\checkpoint.pt'
if (-not (Test-Path -LiteralPath $activeProtocol -PathType Leaf) -or
    -not (Test-Path -LiteralPath $lowerCheckpoint -PathType Leaf)) {
    throw '续训协议或下层检查点缺失，请核对来源轮次。'
}
Invoke-TrainLogged -TrainArgs @('run','--protocol',$activeProtocol,'--output',$activeResults,
    '--seeds','0','--nodes','c_alternating','--train-only')
~~~

### 兼容代码改动后迁移检查点

代码变化后普通 `run` 会核验协议指纹。这时用 `extend` 显式迁移，保留源轮次，选择一个尚不存在的新目录。若源轮还在下层，选择 `g_diffusion`。若已进入上层或交替，分别选择 `s_upper_ppo` 或 `c_alternating`，按对应预算和检查点状态处理。所有依赖检查点必须已完成。变更了行情、奖励、文法或模型结构，按新实验处理。

下面专用于确认**还在下层且要补足原预算**的情况。先用检查点读取实际已用时间，再通过 `extend` 接续，避免按旧的进度 JSON 叠加训练时间。`$sourceRound = $taskRoot` 是最初轮次示例，若续训目录有更新鲜的有效检查点，用该目录。

~~~powershell
$sourceRound = $taskRoot
$sourceProtocol = Join-Path $sourceRound 'protocol\protocol.json'
$sourceResults = Join-Path $sourceRound 'results'
$sourceCheckpoint = Join-Path $sourceResults 'seed_0\nodes\g_diffusion\checkpoint.pt'
$targetRound = Join-Path $taskRoot 'resume_after_diagnosis'
if (Test-Path -LiteralPath $targetRound) { throw '目标已存在，请核对现有续训轮次。' }
if (-not (Test-Path -LiteralPath $sourceCheckpoint -PathType Leaf)) { throw '找不到源下层检查点。' }

$probe = @'
import json, math, sys
from pathlib import Path
import torch

protocol = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
state = torch.load(sys.argv[2], map_location="cpu", weights_only=False)["state"]
remaining = (float(protocol["settings"]["lower_seconds"]) - float(state["costs"]["generator_training"])) / 3600
if state["phase"] != "lower" or not math.isfinite(remaining) or remaining <= 0:
    raise SystemExit("Source checkpoint is outside the active lower budget.")
print(json.dumps({"iteration": state["lower_iteration"], "hours": remaining}))
'@

$raw = $probe | & $taskPython -X utf8 -X faulthandler - $sourceProtocol $sourceCheckpoint
if ($LASTEXITCODE -ne 0) { throw "检查点读取失败，退出码 $LASTEXITCODE" }
$saved = $raw | ConvertFrom-Json -ErrorAction Stop
$hours = ([double]$saved.hours).ToString('R', [Globalization.CultureInfo]::InvariantCulture)
Write-Host "源下层已保存 $($saved.iteration) 批，接着补足预算。"

Invoke-TrainLogged -TrainArgs @('extend','--protocol',$sourceProtocol,'--source',$sourceResults,
    '--output',$targetRound,'--node','g_diffusion','--seed','0','--hours',$hours,'--train-only')
Invoke-TrainLogged -TrainArgs @('run','--protocol',(Join-Path $targetRound 'protocol\protocol.json'),
    '--output',(Join-Path $targetRound 'results'),'--seeds','0','--nodes','c_alternating','--train-only')
~~~

迁移成功并生成目标轮次协议及检查点后，若再次中断，直接对该轮执行上一小节的 `run`。首轮交替阶段完成后想额外再训 24 小时，使用同轮协议和结果为源，`extend --node c_alternating --seed 0 --hours 24 --train-only` 输出到新轮次。重复原续训请求会保留原预算。 [恢复入口和指纹规则](https://github.com/lcy770/QuantLabRun/blob/af6573d448dd369908d1b971b1edd661767d33a3/single_factor/hierarchical/comparison_resume.py)

用户决定重训或确认没有有效检查点时，才走首次启动。使用已下载面板，先准备独立协议，再启动训练。例如：

~~~powershell
$freshRound = Join-Path $taskRoot 'fresh_primary'
if (Test-Path -LiteralPath $freshRound) { throw '请选一个全新的实验目录。' }
Invoke-TrainLogged -TrainArgs @('prepare','--cache',$taskPanel,
    '--output',(Join-Path $freshRound 'protocol'),'--profile','primary',
    '--device','cuda','--width','256','--training-start','2025-07-01')
Invoke-TrainLogged -TrainArgs @('run','--protocol',(Join-Path $freshRound 'protocol\protocol.json'),
    '--output',(Join-Path $freshRound 'results'),'--seeds','0','--nodes','c_alternating','--train-only')
~~~

## 6 进度 曲线和完成验收

- 记录恢复前的阶段和检查点计数。若实际源下层是第 2 批，恢复后要看到可信检查点保存第 3 批或更多，才能说已完成新更新。应同时报出真实结果目录和 GPU 环境。已经进入后续阶段时，看相应节点及 `upper_iteration` 或 `continuation_iteration`。
- 按需读取节点 `training_history.json`，用 CPU 画 PNG 给用户点开看。用户也可以每 60 秒读一次进度，绘图按需启动。下层看新达标因子、平均反馈、续采样量和耗时。上层与交替看 `mean_return`、`mean_ic`、`mean_members`。跨时间比较应按相同任务窗口配对。
- `phase=complete` 且 `evaluation_deferred=true` 是训练完成。要补完整评价，在该轮协议和结果目录中运行 `run --seeds 0 --nodes c_alternating`，省略 `--train-only`。它复用已完成训练，另跑候选搜索及评价。`comparison.csv`、`seed_means.json` 和逐任务 JSON 包含反馈 IC、Rank IC、组合得分、Top50 净收益与回撤等训练期结果。
- 向用户交代实际根因和证据、改动与验证、从第几批接上、已经保存到哪一批、输出和日志路径。若尚未复现故障或进度还没更新，用现场证据说明目前状态。

### 源码位置

| 内容 | 仓库内路径 |
| --- | --- |
| 命令和冻结协议 | `single_factor/hierarchical/comparison_cli.py`、`comparison_study.py`、`selection_config.py` |
| 数据和训练推进 | `single_factor/hierarchical/comparison_data.py`、`comparison_training.py` |
| 下层编辑和续采样 | `single_factor/hierarchical/rpn.py`、`models.py`、`selection_search.py`、`comparison_generators.py` |
| 上层 STOP、奖励与贡献 D | `single_factor/hierarchical/selection_models.py`、`selection_evaluation.py` |
| PPO 回放、写盘、续接 | `single_factor/hierarchical/ppo.py`、`io.py`、`comparison_resume.py` |
| 基准与配置 | `experiments/dual_ppo/base.json`、`profiles.json`、`experiment_plan.md`、`README.md` |
