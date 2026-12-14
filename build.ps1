# Builds amd-engine-server.exe on Windows from upstream Maggus407/AMD-XTX-Qwen4-Engine + this patchset.
param([string]$OutDir = "build-src")
$ErrorActionPreference = "Stop"
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$dst = Join-Path $here $OutDir

if (-not (Test-Path "$dst\.git")) {
    git clone https://github.com/Maggus407/AMD-XTX-Qwen4-Engine.git $dst
}
Push-Location $dst
try {
    git fetch origin
    git checkout e22f9be
    Copy-Item (Join-Path $here "kernels\gemm_f16_fma.comp") (Join-Path $dst "kernels\gemm_f16_fma.comp") -Force
    git apply --check (Join-Path $here "patches\qwen4-vk-windows-rdna3.patch")
    git apply (Join-Path $here "patches\qwen4-vk-windows-rdna3.patch")
    cargo build --release --bin amd-engine-server
    New-Item -ItemType Directory -Force (Join-Path $here "bin") | Out-Null
    Copy-Item (Join-Path $dst "target\release\amd-engine-server.exe") (Join-Path $here "bin\amd-engine-server.exe") -Force
    Write-Host "Built: $(Join-Path $here 'bin\amd-engine-server.exe')"
} finally {
    Pop-Location
}
