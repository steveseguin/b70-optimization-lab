#!/usr/bin/env bash
# Zero-sudo userspace wrapper to run Arcane (or any SYCL/Level-Zero binary) against
# Intel compute-runtime NEO 26.44.40734.8 + Level Zero Loader 1.36.0 + IGC 2.43.9
# unpacked under B70_NEO_ROOT (default: /mnt/fast-ai/neo-26.44).
#
# Usage:
#   scripts/run_neo2644.sh ./build/arcane --model ... --cards 0,1,2,3 ...
#   scripts/run_neo2644.sh --model ...   (shorthand: prefixes build/arcane)
#
# Environment overrides:
#   B70_NEO_ROOT=/mnt/fast-ai/neo-26.44         Unpacked userspace NEO root
#   SYCL_UR_USE_LEVEL_ZERO_V2=1                 Default 1 (set 0 to force L0 v1)
#   UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1       Keep compute queue on pure CCS
#   B70_NEO_USE_OCLOC=0                         Set 1 to prepend userspace ocloc-26.44.1 to PATH
set -euo pipefail

NEO_ROOT="${B70_NEO_ROOT:-/mnt/fast-ai/neo-26.44}"
LIB_GNU="${NEO_ROOT}/root/usr/lib/x86_64-linux-gnu"
LIB_LOCAL="${NEO_ROOT}/root/usr/local/lib"
ALT_DRV="${LIB_GNU}/libze_intel_gpu.so.1"

if [[ ! -r "${ALT_DRV}" ]]; then
    echo "[run_neo2644] ERROR: userspace NEO driver not found at ${ALT_DRV}" >&2
    echo "[run_neo2644] Set B70_NEO_ROOT to your unpacked NEO 26.44 directory." >&2
    exit 1
fi

if [[ "${SETVARS_COMPLETED:-0}" != "1" && -r /opt/intel/oneapi/setvars.sh ]]; then
    set +u
    # shellcheck disable=SC1091
    source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
    set -u
fi

export LD_LIBRARY_PATH="${LIB_GNU}:${LIB_LOCAL}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export ZE_ENABLE_ALT_DRIVERS="${ALT_DRV}"
export SYCL_UR_USE_LEVEL_ZERO_V2="${SYCL_UR_USE_LEVEL_ZERO_V2:-1}"
# Leave UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD unset unless caller overrides it so b70_engine.cpp
# can enforce pure-CCS primary queues (=1) on multi-card TP>1 / EP=6 loads without BCS copy-offload hangs.
if [[ -n "${UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD:-}" ]]; then
    export UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD
fi

if [[ "${B70_NEO_USE_OCLOC:-0}" == "1" && -d "${NEO_ROOT}/bin" ]]; then
    export PATH="${NEO_ROOT}/bin:${PATH}"
fi

if [[ $# -eq 0 ]]; then
    echo "Usage: $0 <command> [args...]  OR  $0 --model <path> [arcane args...]" >&2
    exit 2
fi

if [[ "$1" == -* ]]; then
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    exec "${SCRIPT_DIR}/../build/arcane" "$@"
fi

exec "$@"
