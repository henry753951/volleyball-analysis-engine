[CmdletBinding()]
param(
    [ValidateSet("cu130", "cpu")]
    [string]$TorchBackend = "cu130"
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

Push-Location $projectRoot
try {
    uv sync --extra $TorchBackend --extra models --extra dev
    uv run --no-sync volleyball-analysis doctor --load-models
}
finally {
    Pop-Location
}
