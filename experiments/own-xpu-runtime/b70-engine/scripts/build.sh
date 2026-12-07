#!/usr/bin/env bash
# build.sh [out_path] — Compile ONE single universal Xe2 SYCL/ESIMD b70_engine binary for Intel Arc Pro B70
# combining:
#   - b70_engine_main   : Qwen4 (qwen4exp), Gemma4, Qwen3.5/3.6/3.8, Llama/Qwen2/Qwen3/Phi3 + unified CLI/tokenizer
#   - inkling2_single_tu: Mega-Win #62 Inkling-2-Mini (1x/TP2/TP4, DFlash2, DSpark, Vision, Cache, Split)
#   - inkling2_wide_tu  : Mega-Win #62 Inkling-2-Mini Wide (B=1..32, Ring9, 2x Split+Pipe, -multi-bench)
# Uses -fsycl-device-code-split=per_source so each engine's AOT device modules stay cleanly isolated.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-/tmp/b70-engine-build/b70_engine}"
OBJ_DIR="${B70_OBJ_DIR:-$(dirname "$OUT")/obj}"
mkdir -p "$(dirname "$OUT")" "$OBJ_DIR"

set +u
if [ "${SETVARS_COMPLETED:-0}" != "1" ]; then
  source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1
fi
set -u

avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge 5 ] || { echo "build: only $avail GiB host memory available (need >=5)" >&2; exit 3; }

if [ -z "${TMPDIR:-}" ] && [ -d /mnt/fast-ai/inkling-cache ]; then
  mkdir -p /mnt/fast-ai/inkling-cache/tmp
  export TMPDIR=/mnt/fast-ai/inkling-cache/tmp
fi

# Auto-use userspace NEO 26.44 ocloc + IGC 2.43.9 when staged (opt-out: B70_USE_NEO2644_OCLOC=0).
# Verified Wave-8P: +1.0% to +3.0% across all lanes, -16 MiB binary, 0 spills, compatible with host NEO 26.22+.
NEO_DIR="${B70_NEO2644_DIR:-/mnt/fast-ai/neo-26.44}"
if [ "${B70_USE_NEO2644_OCLOC:-1}" = "1" ] && [ -x "$NEO_DIR/bin/ocloc" ] && [ -d "$NEO_DIR/root/usr/local/lib" ]; then
  export PATH="$NEO_DIR/bin:$PATH"
  export LD_LIBRARY_PATH="$NEO_DIR/root/usr/local/lib:$NEO_DIR/root/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
  echo "==> Using userspace ocloc $(ocloc --version 2>/dev/null || echo 26.44) + IGC 2.43.9 ($NEO_DIR)"
fi

COMMON_FLAGS=(
  -fsycl -O2 -std=c++20
  -Wall -Wextra
  -fp-model=precise -ffp-contract=off
  -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
  -Wno-overriding-option
  -fsycl-targets=intel_gpu_bmg_g31
)
NO_INKLING="${B70_NO_INKLING:-0}"
if [ "$NO_INKLING" = "1" ]; then
  COMMON_FLAGS+=(-DB70_NO_INKLING)
fi
LINK_JOBS="${B70_LINK_JOBS:-2}"

obj_is_fresh() {
  local obj="$1"
  local src="$2"
  local hdr_roots="$3"
  [ "${B70_REUSE_OBJ:-0}" = "1" ] || return 1
  [ -f "$obj" ] && [ "$obj" -nt "$src" ] || return 1
  if [ -n "$hdr_roots" ]; then
    local newer
    newer=$(find $hdr_roots -maxdepth 4 -type f \( -name '*.hpp' -o -name '*.h' -o -name '*.cpp' \) -newer "$obj" 2>/dev/null | head -n 1 || true)
    [ -z "$newer" ] || return 1
  fi
  return 0
}

compile_tu() {
  local step="$1"
  local label="$2"
  local src="$3"
  local obj="$4"
  local hdr_roots="${5:-}"
  if obj_is_fresh "$obj" "$src" "$hdr_roots"; then
    echo "==> [$step/3] Reusing cached $(basename "$obj")..."
    return 0
  fi
  echo "==> [$step/3] Compiling $label -> $(basename "$obj") (-Wall -Wextra, intel_gpu_bmg_g31)..."
  set +e
  icpx "${COMMON_FLAGS[@]}" ${B70_CFLAGS:-} -c "$src" -o "$obj" 2>&1 \
    | grep -vE "Compilation from IR|Build succeeded|^$"
  local rc=${PIPESTATUS[0]}
  set -e
  [ "$rc" -eq 0 ] || { echo "ERROR: compilation failed for $label (exit $rc)" >&2; exit "$rc"; }
}

OBJ_MAIN="$OBJ_DIR/b70_engine_main.o"
OBJ_INK_SINGLE="$OBJ_DIR/inkling2_single_tu.o"
OBJ_INK_WIDE="$OBJ_DIR/inkling2_wide_tu.o"
if [ "$NO_INKLING" = "1" ]; then
  OBJ_MAIN="$OBJ_DIR/b70_engine_main_noink.o"
fi

compile_tu 1 "b70_engine.cpp (Qwen4/Gemma4/Qwen35/Dense + dispatch)" "$HERE/tools/b70_engine.cpp" "$OBJ_MAIN" "$HERE/src $HERE/tools $HERE/../shared"
LINK_OBJS=("$OBJ_MAIN")
if [ "$NO_INKLING" != "1" ]; then
  compile_tu 2 "inkling2_single_tu.cpp (Inkling-2-Mini Mega-Win #62 single/TP/DFlash2)" "$HERE/src/inkling2_single_tu.cpp" "$OBJ_INK_SINGLE" "$HERE/../inkling2"
  compile_tu 3 "inkling2_wide_tu.cpp (Inkling-2-Mini Mega-Win #62 wide B<=32/Split+Pipe)" "$HERE/src/inkling2_wide_tu.cpp" "$OBJ_INK_WIDE" "$HERE/../inkling2"
  LINK_OBJS+=("$OBJ_INK_SINGLE" "$OBJ_INK_WIDE")
fi

echo "==> Linking unified b70_engine -> $OUT (per_source AOT split, jobs=$LINK_JOBS, no_inkling=$NO_INKLING)..."
set +e
icpx "${COMMON_FLAGS[@]}" \
  -fsycl-device-code-split=per_source \
  -fsycl-max-parallel-link-jobs="$LINK_JOBS" \
  "${LINK_OBJS[@]}" -o "$OUT" 2>&1 \
  | grep -vE "Compilation from IR|Build succeeded|^$"
rc=${PIPESTATUS[0]}
set -e
[ "$rc" -eq 0 ] || { echo "ERROR: link failed (exit $rc)" >&2; exit "$rc"; }

[ -x "$OUT" ] || { echo "ERROR: compilation failed ($OUT missing)" >&2; exit 1; }
if [ "$(basename "$OUT")" = "b70_engine" ]; then
  ln -sf b70_engine "$(dirname "$OUT")/arcane"
elif [ "$(basename "$OUT")" = "arcane" ]; then
  ln -sf arcane "$(dirname "$OUT")/b70_engine"
fi
ls -lh "$OUT"
echo "Built unified Arcane ($OUT) successfully."
