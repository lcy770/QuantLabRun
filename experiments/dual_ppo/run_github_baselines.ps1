param(
    [int]$Attempts = 256,
    [int]$TrainingAttempts = 128,
    [string]$OutputRoot = '',
    [switch]$AllWindows,
    [switch]$SkipQuantLab,
    [int]$WaitForPid = 0
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location -LiteralPath $root
$env:PYTHONPATH = $root
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$python = Join-Path $root 'var\venvs\dualppo\Scripts\python.exe'
$output = if ($OutputRoot) { [System.IO.Path]::GetFullPath($OutputRoot) } else { Join-Path $root 'var\experiments\github_baselines_annual_20261218' }
New-Item -ItemType Directory -Force -Path $output | Out-Null
$methods = if ($SkipQuantLab) { @('alphagen_closed','alphaforge','random') } else { @('alphagen_closed','alphaforge','random','quantlab') }
$schedule = foreach ($pool in @('csi300', 'csi500')) {
    foreach ($method in $methods) {
        [pscustomobject]@{pool=$pool; method=$method; phase='pending'; exit_code=$null}
    }
}

function Publish-Status {
    $status = [ordered]@{updated=(Get-Date).ToString('o'); pid=$PID; attempts=$Attempts; training_attempts_per_window=$TrainingAttempts; all_windows=[bool]$AllWindows; wait_for_pid=$WaitForPid; jobs=$schedule}
    $status | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $output 'supervisor_status.json') -Encoding UTF8
}

Publish-Status
if ($WaitForPid -gt 0) {
    $previous = Get-Process -Id $WaitForPid -ErrorAction SilentlyContinue
    if ($previous) { $previous.WaitForExit() }
}
foreach ($job in $schedule) {
    $directory = Join-Path $output "$($job.pool)\$($job.method)"
    New-Item -ItemType Directory -Force -Path $directory | Out-Null
    if (Test-Path -LiteralPath (Join-Path $directory 'report.json')) {
        $job.phase = 'complete'
        $job.exit_code = 0
        Publish-Status
        continue
    }
    $job.phase = 'running'
    Publish-Status
    $arguments = @('-u', '-m', 'experiments.dual_ppo.baselines.github_baseline_comparison', $job.pool, $job.method, '--attempts', $Attempts, '--train-attempts', $TrainingAttempts, '--output-root', $output)
    if ($AllWindows) { $arguments += '--all-windows' }
    $process = Start-Process -FilePath $python -ArgumentList $arguments -RedirectStandardOutput (Join-Path $directory 'worker_stdout.log') -RedirectStandardError (Join-Path $directory 'worker_stderr.log') -WindowStyle Hidden -PassThru
    $process.WaitForExit()
    $job.exit_code = $process.ExitCode
    $job.phase = if ($process.ExitCode -eq 0 -and (Test-Path -LiteralPath (Join-Path $directory 'report.json'))) {'complete'} else {'failed'}
    Publish-Status
}
