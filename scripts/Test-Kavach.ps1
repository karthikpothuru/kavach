$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$env:ANONYMIZED_TELEMETRY = 'False'
$env:HF_HUB_OFFLINE = '1'
$base = Join-Path (Get-Location).Path ('.venv/pytest-' + [guid]::NewGuid().ToString('N'))
& .venv/Scripts/ruff.exe check .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& .venv/Scripts/python.exe -m pytest -m 'not live' "--basetemp=$base" --cov=insurance_poc --cov=kavach --cov-fail-under=90 -o junit_family=legacy
exit $LASTEXITCODE
