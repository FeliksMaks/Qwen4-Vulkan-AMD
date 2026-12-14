# Launch Qwen4-35B-A3B GSQ-RCO-IQ3_S on AMD RX 7900 XT (20 GB, 84 CUs, Windows AMDVLK)
param(
    [Parameter(Mandatory)][string]$Model,
    [Parameter(Mandatory)][string]$Ple,
    [string]$Mtp = "",
    [int]$Context = 196608,
    [int]$Port = 8790,
    [int]$Device = 0
)
$here = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
$exe = Join-Path $here "bin\amd-engine-server.exe"
if (-not (Test-Path $exe)) { throw "Not built yet: $exe (run .\build.ps1 first)" }

$env:AMD_ENGINE_NO_WMMA = "1"
$env:AMD_ENGINE_PLE_CACHE = "1"
$env:PF_MAX_TOK = "2048"
$env:MV_WAVE4 = "32"
$env:MVR_IQ_RPG_2048 = "8"
$env:MVR_IQ_RPG_512 = "32"

$argsList = @("--model", $Model, "--ple", $Ple, "--device", "$Device", "--ctx", "$Context", "--kv-type", "q8", "--port", "$Port")
if ($Mtp) { $argsList += @("--mtp", $Mtp, "--spec", "3", "--margins", "0.5,1,2") }
& $exe @argsList
