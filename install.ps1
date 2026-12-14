# One-click installer for SpinGNN V1-SpinAware + ase_spin_tool (Windows PowerShell)
# Usage:
#   conda create -n SpinGNN_V1 python=3.10 -y
#   conda activate SpinGNN_V1
#   .\install.ps1

param(
    [string]$TorchIndexUrl = "",
    [switch]$VerifyOnly,
    [switch]$NoEditable
)

$ErrorActionPreference = "Stop"
$RepoDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ArgsList = @("$RepoDir\scripts\install_all.py")

if ($TorchIndexUrl -ne "") {
    $ArgsList += @("--torch-index-url", $TorchIndexUrl)
}
if ($VerifyOnly) {
    $ArgsList += "--verify-only"
}
if ($NoEditable) {
    $ArgsList += "--no-editable"
}

& python @ArgsList
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
