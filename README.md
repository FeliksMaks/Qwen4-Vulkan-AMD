# Qwen4-35B-A3B on AMD RDNA 3 & RDNA 3.5 (Windows AMDVLK + Linux RADV)

Windows AMDVLK prefill shader, PLE row cache + Win32 prefetch, and per-GPU Wave/RPG tuning patchset for AMD RDNA 3 (`gfx1100`) and RDNA 3.5 (`gfx1151`).

## Upstream Credits & Contributions

**~99.5% of the underlying inference engine (~74,800 lines of Rust + GLSL) is upstream work.** This repository provides only the Windows RDNA 3 / 3.5 patchset, custom FMA prefill shader, and launch settings (~340 added / ~44 modified lines) on top of:

- **Maggus407** ([AMD-XTX-Qwen4-Engine](https://github.com/Maggus407/AMD-XTX-Qwen4-Engine), upstream commit `e22f9be`) — author of the Rust + Vulkan Qwen4-35B-A3B engine base.
- **jarojarojaro-jaro** ([7900-xtx](https://github.com/jarojarojaro-jaro/7900-xtx)) — author of the RDNA 3 Vulkan optimization series that this engine builds upon.
- **ISTA-DASLab** — `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` quantization & MTP patch.
- **Unsloth** — `Qwen4-35B-A3B` PLE / GGUF packaging.

## Verified Benchmarks (`Qwen4-35B-A3B-GSQ-RCO-IQ3_S`, `--spec 3 --margins 0.5,1,2`)

| GPU | Context (`q8` KV) | Prefill | Decode |
| :--- | :---: | :---: | :---: |
| **AMD RX 7900 XT** (20 GB, 84 CUs, 775 GB/s, USB4 eGPU) | **192K** | **2,642.0 tok/s** | **209.1 – 228.0 tok/s** |
| **AMD Radeon 8060S** (Strix Halo iGPU, 40 CUs, 241.6 GB/s) | **128K** | **836.4 tok/s** | **92.8 tok/s** |

## What This Patch Adds (on top of upstream)
1. **Barrier-free 4x4 `uvec2` FP32 FMA Prefill GEMM (`kernels/gemm_f16_fma.comp`):** Replaces the Windows AMDVLK `GL_KHR_cooperative_matrix` crash path under `AMD_ENGINE_NO_WMMA=1` while preserving native WMMA on Linux Mesa RADV (**2,642 tok/s** on RX 7900 XT, **836.4 tok/s** on Radeon 8060S).
2. **Bit-exact 136 MiB Direct-Mapped In-RAM PLE Row Cache + Win32 `PrefetchVirtualMemory` (`crates/model/src/ple.rs`):** Eliminates repeated NVMe page faults when streaming PLE rows (`AMD_ENGINE_PLE_CACHE=1`).
3. **CU-Count-Aware Per-GPU Launch Tuning:**
   - **RX 7900 XT (84 CUs):** `MV_WAVE4=32`, `MVR_IQ_RPG_2048=8`, `MVR_IQ_RPG_512=32` (+6.1% over Wave64/16,64 by spawning enough workgroups to fill all 84 CUs).
   - **Radeon 8060S (40 CUs):** `MV_WAVE4=64`, `MVR_IQ_RPG_2048=16`, `MVR_IQ_RPG_512=64` (**92.8 tok/s = 94.1% of bandwidth ceiling**; Wave32 + 8/32 regresses -18.6% on 40 CUs).
4. **Windows Stability & Build Fixes:** GGUF/mmap and Vulkan device execution fixes across `crates/gguf/src/model.rs`, `crates/gpu/src/exec.rs`, and `crates/server/src/main.rs`.

## Recommended Launch Settings

### Windows — RX 7900 XT (20 GB, 192K context)
```powershell
$env:AMD_ENGINE_NO_WMMA = "1"
$env:AMD_ENGINE_PLE_CACHE = "1"
$env:PF_MAX_TOK = "2048"
$env:MV_WAVE4 = "32"
$env:MVR_IQ_RPG_2048 = "8"
$env:MVR_IQ_RPG_512 = "32"
.\amd-engine-server.exe --model Qwen4-35B-A3B-GSQ-RCO-IQ3_S.gguf --ple Qwen4-35B-A3B-PLE.gguf --mtp Qwen4-35B-A3B-MTP.gguf --ctx 196608 --kv-type q8 --spec 3 --margins 0.5,1,2 --port 8790
```

### Windows — Strix Halo Radeon 8060S (32-48 GB UMA, 128K context)
```powershell
$env:AMD_ENGINE_NO_WMMA = "1"
$env:AMD_ENGINE_PLE_CACHE = "1"
$env:PF_MAX_TOK = "1024"
$env:MV_WAVE4 = "64"
$env:MVR_IQ_RPG_2048 = "16"
$env:MVR_IQ_RPG_512 = "64"
.\amd-engine-server.exe --model Qwen4-35B-A3B-GSQ-RCO-IQ3_S.gguf --ple Qwen4-35B-A3B-PLE.gguf --mtp Qwen4-35B-A3B-MTP.gguf --ctx 131072 --kv-type q8 --spec 3 --margins 0.5,1,2 --port 8792
```

### Linux (Mesa RADV)
Keep native WMMA enabled (do **not** set `AMD_ENGINE_NO_WMMA=1`); keep `AMD_ENGINE_PLE_CACHE=1` and the same per-GPU `MV_WAVE4` / `MVR_IQ_RPG_*` settings.

## Build From Upstream
```bash
git clone https://github.com/Maggus407/AMD-XTX-Qwen4-Engine.git
cd AMD-XTX-Qwen4-Engine
git checkout e22f9be
cp /path/to/this-repo/kernels/gemm_f16_fma.comp kernels/
git apply /path/to/this-repo/patches/qwen4-vk-windows-rdna3.patch
cargo build --release --bin amd-engine-server
```

## Credits
- **Maggus407** ([AMD-XTX-Qwen4-Engine](https://github.com/Maggus407/AMD-XTX-Qwen4-Engine)) — Rust + Vulkan Qwen4-35B-A3B engine base.
- **jarojarojaro-jaro** ([7900-xtx](https://github.com/jarojarojaro-jaro/7900-xtx)) — RDNA 3 Vulkan optimization series.
- **ISTA-DASLab** — `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` quantization & MTP patch.
- **Unsloth** — PLE / GGUF packaging.
