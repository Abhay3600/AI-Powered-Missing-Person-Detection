$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

function Find-Python310Plus {
    $candidates = @(
        @{ Cmd = "python"; Args = @() },
        @{ Cmd = "py"; Args = @("-3.12") },
        @{ Cmd = "py"; Args = @("-3.11") },
        @{ Cmd = "py"; Args = @("-3.10") },
        @{ Cmd = "py"; Args = @("-3") }
    )

    foreach ($candidate in $candidates) {
        if (Get-Command $candidate.Cmd -ErrorAction SilentlyContinue) {
            try {
                & $candidate.Cmd @($candidate.Args + @("-c", "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)")) *> $null
                if ($LASTEXITCODE -eq 0) {
                    return $candidate
                }
            }
            catch {
                continue
            }
        }
    }
    return $null
}

$python = Find-Python310Plus
if ($null -eq $python) {
    Write-Error "Python 3.10 or newer is required."
    exit 1
}

$versionText = & $python.Cmd @($python.Args + @("--version"))
Write-Host "Using Python: $versionText"

if (-not (Test-Path "venv")) {
    & $python.Cmd @($python.Args + @("-m", "venv", "venv"))
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$venvPython = Join-Path $ScriptDir "venv\Scripts\python.exe"

& $venvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& $venvPython -m pip install -r backend/requirements.txt
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host ""
Write-Host "Setup complete."
Write-Host "Activate the virtual environment: .\venv\Scripts\Activate.ps1"
Write-Host "Run the server:                 python backend/run.py"
