param([string]$ProviderConfig, [int]$Port = 8501)
$ErrorActionPreference = 'Stop'
Set-Location (Join-Path $PSScriptRoot '..')
$env:PYTHONPATH = Join-Path (Get-Location).Path 'src'
$env:ANONYMIZED_TELEMETRY = 'False'
$env:KAVACH_PROVIDER_MODE = 'offline'
if ($ProviderConfig) {
    $env:KAVACH_PROVIDER_CONFIG = (Resolve-Path -LiteralPath $ProviderConfig).Path
    $env:KAVACH_PROVIDER_MODE = 'live'
}
& .venv/Scripts/python.exe -m streamlit run src/kavach/ui.py --server.address 127.0.0.1 --server.port $Port --browser.gatherUsageStats false
exit $LASTEXITCODE
