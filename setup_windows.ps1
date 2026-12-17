<#
.SYNOPSIS
    Sets up the ZEROTRACE Windows Python 3.11 virtual environment, installs CUDA PyTorch,
    project dependencies, and runs Gate A environment verification.
#>

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $ProjectRoot

Write-Host "=== ZEROTRACE Windows Setup ===" -ForegroundColor Cyan
Write-Host "Project root: $ProjectRoot"

$env:PYTHONUTF8 = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

# Locate Python 3.11 (64-bit)
$PyProbe = "import sys, struct; print(str(sys.version_info.major)+'.'+str(sys.version_info.minor)+':'+str(struct.calcsize('P')*8))"
$PythonCmd = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    try {
        $verCheck = & py -3.11 -c $PyProbe 2>$null
        if ($verCheck -eq "3.11:64") {
            $PythonCmd = @("py", "-3.11")
        }
    } catch {}
}

if (-not $PythonCmd -and (Get-Command python -ErrorAction SilentlyContinue)) {
    $verCheck = & python -c $PyProbe 2>$null
    if ($verCheck -eq "3.11:64") {
        $PythonCmd = @("python")
    }
}

if (-not $PythonCmd) {
    Write-Error "Python 3.11 (64-bit) was not found. Install Python 3.11 x64 from python.org and re-run."
    exit 1
}

$VenvDir = Join-Path $ProjectRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path -LiteralPath $VenvPython)) {
    Write-Host "Creating virtual environment at .venv ..." -ForegroundColor Yellow
    if ($PythonCmd.Count -eq 2) {
        & $PythonCmd[0] $PythonCmd[1] -m venv $VenvDir
    } else {
        & $PythonCmd[0] -m venv $VenvDir
    }
} else {
    Write-Host "Using existing .venv at $VenvDir" -ForegroundColor Green
}

Write-Host "Upgrading pip, setuptools, and wheel ..." -ForegroundColor Yellow
& $VenvPython -m pip install --upgrade pip setuptools wheel

Write-Host "Installing CUDA-enabled PyTorch (cu128) ..." -ForegroundColor Yellow
& $VenvPython -m pip install torch --index-url https://download.pytorch.org/whl/cu128

Write-Host "Installing ZEROTRACE requirements ..." -ForegroundColor Yellow
& $VenvPython -m pip install -r (Join-Path $ProjectRoot "requirements.txt")

Write-Host "Running Environment Gate verification (scripts/verify_environment.py) ..." -ForegroundColor Cyan
& $VenvPython (Join-Path $ProjectRoot "scripts\verify_environment.py")
if ($LASTEXITCODE -ne 0) {
    Write-Error "Environment verification failed. See output above for exact diagnostic fix commands."
    exit $LASTEXITCODE
}

Write-Host "Setup and Environment Gate (Gate A) PASSED." -ForegroundColor Green
