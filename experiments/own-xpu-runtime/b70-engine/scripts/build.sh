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

# Keep the existing shell-splitting semantics for B70_CFLAGS.
EXTRA_FLAGS=(${B70_CFLAGS:-})
CACHE_COMPILER=""
CACHE_TOOLCHAIN=""
if [ "${B70_REUSE_OBJ:-0}" = "1" ]; then
  # Reuse requires an explicit B70_AOT_TOOLCHAIN_MANIFEST: newline-separated
  # absolute paths of the actual delegated compiler tools and loaded backend
  # libraries (including the IGC libraries used by ocloc). Keep reuse off for
  # compiler A/B runs; the caller is responsible for manifest completeness.
  # The cache path only supports ordinary define/undef/include overrides.
  cache_supported=1
  for flag in "${EXTRA_FLAGS[@]}"; do
    case "$flag" in -D?*|-U?*|-I?*) ;; *) cache_supported=0 ;; esac
  done
  if [ "$cache_supported" = "1" ] && [ "$(type -t icpx || true)" = "file" ]; then
    CACHE_COMPILER="$(command -v icpx)"
    CACHE_TOOLCHAIN="$(python3 "$HERE/scripts/aot-cache-key.py" toolchain "$CACHE_COMPILER" 2>/dev/null || true)"
  fi
  if [ -z "$CACHE_TOOLCHAIN" ]; then
    echo "==> AOT object reuse disabled: need a supported compiler/flags and a readable B70_AOT_TOOLCHAIN_MANIFEST." >&2
  fi
fi

obj_key() {
  [ -n "$CACHE_TOOLCHAIN" ] || return 1
  python3 "$HERE/scripts/aot-cache-key.py" object "$CACHE_COMPILER" "$CACHE_TOOLCHAIN" "$1" \
    "${COMMON_FLAGS[@]}" "${EXTRA_FLAGS[@]}" 2>/dev/null
}

compile_tu() {
  local step="$1"
  local label="$2"
  local src="$3"
  local obj="$4"
  local stamp="$obj.arcane-cache" key after object_sha stamp_tmp
  key="$(obj_key "$src" || true)"
  if [ -n "$key" ] && [ -s "$obj" ] && [ -f "$stamp" ]; then
    object_sha="$(sha256sum < "$obj")"
    if [ "$(cat "$stamp")" = "$key $object_sha" ]; then
      echo "==> [$step/3] Reusing cached $(basename "$obj")..."
      return 0
    fi
  fi
  # Invalidate any old stamp before a potentially incomplete compile.
  rm -f -- "$stamp"
  echo "==> [$step/3] Compiling $label -> $(basename "$obj") (-Wall -Wextra, intel_gpu_bmg_g31)..."
  set +e
  icpx "${COMMON_FLAGS[@]}" "${EXTRA_FLAGS[@]}" -c "$src" -o "$obj" 2>&1 \
    | grep -vE "Compilation from IR|Build succeeded|^$"
  local rc=${PIPESTATUS[0]}
  set -e
  [ "$rc" -eq 0 ] || { echo "ERROR: compilation failed for $label (exit $rc)" >&2; exit "$rc"; }
  if [ -n "$key" ] && [ -s "$obj" ]; then
    after="$(obj_key "$src" || true)"
    if [ "$key" = "$after" ]; then
      object_sha="$(sha256sum < "$obj")"
      stamp_tmp="$(mktemp "$stamp.XXXXXX")"
      printf '%s %s\n' "$key" "$object_sha" > "$stamp_tmp"
      mv -f -- "$stamp_tmp" "$stamp"
    fi
  fi
}

OBJ_MAIN="$OBJ_DIR/b70_engine_main.o"
OBJ_INK_SINGLE="$OBJ_DIR/inkling2_single_tu.o"
OBJ_INK_WIDE="$OBJ_DIR/inkling2_wide_tu.o"
if [ "$NO_INKLING" = "1" ]; then
  OBJ_MAIN="$OBJ_DIR/b70_engine_main_noink.o"
fi

compile_tu 1 "b70_engine.cpp (Qwen4/Gemma4/Qwen35/Dense + dispatch)" "$HERE/tools/b70_engine.cpp" "$OBJ_MAIN"
LINK_OBJS=("$OBJ_MAIN")
if [ "$NO_INKLING" != "1" ]; then
  compile_tu 2 "inkling2_single_tu.cpp (Inkling-2-Mini Mega-Win #62 single/TP/DFlash2)" "$HERE/src/inkling2_single_tu.cpp" "$OBJ_INK_SINGLE"
  compile_tu 3 "inkling2_wide_tu.cpp (Inkling-2-Mini Mega-Win #62 wide B<=32/Split+Pipe)" "$HERE/src/inkling2_wide_tu.cpp" "$OBJ_INK_WIDE"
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
