param(
    [switch]$Offline,
    [string]$EnvironmentDir = ".venv",
    [string]$Output = "results"
)

$ErrorActionPreference = "Stop"
$previousPlotCache = $env:MPLCONFIGDIR
Push-Location -LiteralPath $PSScriptRoot
try {
    python -m venv $EnvironmentDir
    if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment." }
    $projectPython = Join-Path $EnvironmentDir "Scripts/python.exe"
    $installArgs = @("-m", "pip", "install", "-r", "requirements.txt")
    if ($Offline) { $installArgs += @("--no-index", "--find-links", ".wheelhouse") }
    & $projectPython @installArgs
    if ($LASTEXITCODE -ne 0) { throw "Could not install requirements." }
    $env:MPLCONFIGDIR = Join-Path (Resolve-Path -LiteralPath $EnvironmentDir).Path "matplotlib"
    & $projectPython -m delayed_feedback --config config.json --output $Output
    if ($LASTEXITCODE -ne 0) { throw "The experiment failed." }
} finally {
    $env:MPLCONFIGDIR = $previousPlotCache
    Pop-Location
}
