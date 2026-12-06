param(
    [switch]$Offline,
    [switch]$Suite,
    [switch]$SkipInstall,
    [string]$EnvironmentDir = ".venv",
    [string]$Output = "results",
    [int]$Seeds = 20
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

    & $projectPython -m delayed_feedback --check-only
    if ($LASTEXITCODE -ne 0) { throw "The boundary and likelihood checks failed." }

    if ($Suite) {
        $suiteOutput = "results-review"
        & $projectPython -m experiments.run_main --output $suiteOutput
        if ($LASTEXITCODE -ne 0) { throw "The headline experiment failed." }
        & $projectPython -m experiments.run_ablation --output $suiteOutput
        if ($LASTEXITCODE -ne 0) { throw "The ablation study failed." }
        & $projectPython -m experiments.run_drift --output $suiteOutput
        if ($LASTEXITCODE -ne 0) { throw "The drift study failed." }
        & $projectPython -m experiments.run_multiseed --output $suiteOutput --seeds $Seeds
        if ($LASTEXITCODE -ne 0) { throw "The multi-seed study failed." }
        & $projectPython -m experiments.build_report --output $suiteOutput
        if ($LASTEXITCODE -ne 0) { throw "The report could not be assembled." }
    }
    else {
        & $projectPython -m delayed_feedback --config config.json --output $Output
        if ($LASTEXITCODE -ne 0) { throw "The experiment failed." }
    }

    & $projectPython -m unittest discover -s tests -t .
    if ($LASTEXITCODE -ne 0) { throw "The test suite failed." }
}
finally {
    $env:MPLCONFIGDIR = $previousPlotCache
    Pop-Location
}
