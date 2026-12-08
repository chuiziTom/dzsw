<#
.SYNOPSIS
    复现「延迟转化反馈建模：Chapelle DFM、DDFM 与 MISS 的真实数据对比」。

.DESCRIPTION
    依次执行：建虚拟环境并安装依赖 → 单元测试 → 主实验（5 个种子 × 4 个方法）
    → 由 CSV 生成四张图与中文报告。全部产物写入 -Output（默认 results）。

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduce.ps1

.EXAMPLE
    powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduce.ps1 -Offline -Seeds 1
#>
param(
    [switch]$Offline,
    [switch]$SkipInstall,
    [switch]$SkipTests,
    [string]$EnvironmentDir = ".venv",
    [string]$Output = "results",
    [string]$Raw = "data/raw/criteo_search_sample.csv",
    [int]$Seeds = 5
)

$ErrorActionPreference = "Stop"
$previousPlotCache = $env:MPLCONFIGDIR
Push-Location -LiteralPath $PSScriptRoot
try {
    $projectPython = Join-Path $EnvironmentDir "Scripts/python.exe"

    if (-not $SkipInstall) {
        python -m venv $EnvironmentDir
        if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment." }
        $installArgs = @("-m", "pip", "install", "-r", "requirements.txt")
        if ($Offline) { $installArgs += @("--no-index", "--find-links", ".wheelhouse") }
        & $projectPython @installArgs
        if ($LASTEXITCODE -ne 0) { throw "Could not install requirements." }
    }

    $env:MPLCONFIGDIR = Join-Path (Resolve-Path -LiteralPath $EnvironmentDir).Path "matplotlib"

    if (-not (Test-Path -LiteralPath $Raw)) {
        throw "找不到原始数据 $Raw。请把 Criteo Sponsored Search 的导出文件放到该路径，或用 -Raw 指定（见 README 的数据说明）。"
    }

    if (-not $SkipTests) {
        & $projectPython -m unittest discover -s tests -t .
        if ($LASTEXITCODE -ne 0) { throw "单元测试未通过。" }
    }

    & $projectPython -m experiments.run_main --raw $Raw --output $Output --seeds $Seeds
    if ($LASTEXITCODE -ne 0) { throw "主实验失败。" }

    & $projectPython -m experiments.build_report --results $Output --raw $Raw
    if ($LASTEXITCODE -ne 0) { throw "报告生成失败。" }

    $report = Join-Path $Output "实验报告.md"
    $check = Join-Path $Output "report_check.csv"
    Write-Host ""
    Write-Host "完成。报告：$report"
    Write-Host "数字一致性核对：$check"
    Get-Content -LiteralPath $check | Select-Object -First 3
}
finally {
    $env:MPLCONFIGDIR = $previousPlotCache
    Pop-Location
}
