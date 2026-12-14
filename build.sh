#!/usr/bin/env bash
# Builds amd-engine-server on Linux (Mesa RADV) from upstream Maggus407/AMD-XTX-Qwen4-Engine + this patchset.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DST="${1:-$HERE/build-src}"

if [ ! -d "$DST/.git" ]; then
  git clone https://github.com/Maggus407/AMD-XTX-Qwen4-Engine.git "$DST"
fi
cd "$DST"
git fetch origin
git checkout e22f9be
cp "$HERE/kernels/gemm_f16_fma.comp" "$DST/kernels/gemm_f16_fma.comp"
git apply --check "$HERE/patches/qwen4-vk-windows-rdna3.patch"
git apply "$HERE/patches/qwen4-vk-windows-rdna3.patch"
cargo build --release --bin amd-engine-server
mkdir -p "$HERE/bin"
cp "$DST/target/release/amd-engine-server" "$HERE/bin/amd-engine-server"
echo "Built: $HERE/bin/amd-engine-server"
