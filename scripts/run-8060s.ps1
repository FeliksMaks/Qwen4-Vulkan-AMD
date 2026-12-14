# Launch Qwen4-35B-A3B GSQ-RCO-IQ3_S on AMD Strix Halo Radeon 8060S (iGPU, 40 CUs, Windows AMDVLK)
param(
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$Ple,
    [string]$Mtp = "",
    [int]$Context = 131072,
    [int]$Port = 8792,
    [int]$Device = 1
)
$here = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$exe = Join-Path $here "bin\amd-engine-server.exe"
if (-not (Test-Path $exe)) { throw "Not built yet: $exe (run .\build.ps1 first)" }

$env:AMD_ENGINE_NO_WMMA = "1"
$env:AMD_ENGINE_PLE_CACHE = "1"
$env:PF_MAX_TOK = "1024"
$env:MV_WAVE4 = "64"
$env:MVR_IQ_RPG_2048 = "16"
$env:MVR_IQ_RPG_512 = "64"

$argsList = @("--model", $Model, "--ple", $Ple, "--device", "$Device", "--ctx", "$Context", "--kv-type", "q8", "--port", "$Port")
if ($Mtp) { $argsList += @("--mtp", $Mtp, "--spec", "3", "--margins", "0.5,1,2") }
& $exe @argsList
