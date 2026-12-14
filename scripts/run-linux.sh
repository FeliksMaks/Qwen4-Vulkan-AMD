#!/usr/bin/env bash
# Launch Qwen4-35B-A3B GSQ-RCO-IQ3_S on Linux (Mesa RADV — keeps native WMMA enabled!)
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
EXE="$HERE/bin/amd-engine-server"
GPU="${GPU:-7900}"   # 7900 (84 CUs) or 8060 (40 CUs)

export AMD_ENGINE_PLE_CACHE=1
if [ "$GPU" = "8060" ]; then
  export PF_MAX_TOK=1024 MV_WAVE4=64 MVR_IQ_RPG_2048=16 MVR_IQ_RPG_512=64
else
  export PF_MAX_TOK=2048 MV_WAVE4=32 MVR_IQ_RPG_2048=8 MVR_IQ_RPG_512=32
fi

exec "$EXE" "$@"
