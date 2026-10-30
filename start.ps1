$ErrorActionPreference = 'Stop'
$backend = Join-Path $PSScriptRoot 'backend'
Set-Location $backend
if (-not (Test-Path '.venv\Scripts\Activate.ps1')) {
    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --upgrade pip
    .\.venv\Scripts\pip.exe install -r requirements.txt
}
& .\.venv\Scripts\python.exe -m uvicorn main:app --reload
