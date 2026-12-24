param([string]$Python = '3.13')
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$env:UV_CACHE_DIR = Join-Path (Get-Location).Path '.uv-cache'
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    uv venv --no-python-downloads --python $Python .venv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
uv pip install --python .venv/Scripts/python.exe --require-hashes -r requirements/kavach-windows.lock -r requirements/kavach-observability.lock
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv pip check --python .venv/Scripts/python.exe
exit $LASTEXITCODE
