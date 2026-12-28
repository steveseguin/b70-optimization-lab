#!/usr/bin/env bash
# build_dev.sh [out_path] — Fast JIT (spir64) dev build of Arcane (no AOT ocloc): the same nine TUs as build.sh
# (src/models/{inkling2,qwen4,qwen35,lfm3,other_models,mla_moe,muse,nemochonk}_tu.cpp + tools/b70_engine.cpp), compiled in parallel
# (B70_COMPILE_JOBS, default 2) into <out_path>.obj/ and linked.
# Use SYCL_CACHE_PERSISTENT=1 at runtime so Level Zero caches only the kernels launched.
# Always run scripts/build.sh (full AOT intel_gpu_bmg_g31 + .ze_info/spill audit) as the merge gate!
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$HERE/build/arcane_dev}"
OBJ_DIR="$OUT.obj"
mkdir -p "$(dirname "$OUT")" "$OBJ_DIR"
COMPILE_JOBS="${B70_COMPILE_JOBS:-2}"
if ! [[ "$COMPILE_JOBS" =~ ^[0-9]{1,6}$ ]] || (( 10#$COMPILE_JOBS < 1 )); then
  echo "build_dev: B70_COMPILE_JOBS must be a positive integer (got '$COMPILE_JOBS')" >&2; exit 2
fi
COMPILE_JOBS=$((10#$COMPILE_JOBS))   # normalize "02" -> 2
# One build per object directory at a time (overlapping builds would clobber each other's .o/.rc).
exec 9> "$OBJ_DIR/.build.lock"
if ! flock -n 9; then
  echo "==> Waiting for another dev build holding $OBJ_DIR/.build.lock..."
  flock 9
fi

set +u
if [ "${SETVARS_COMPLETED:-0}" != "1" ]; then
  source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1
fi
set -u

DEV_FLAGS=(
  -fsycl -O2 -std=c++20
  -Wall -Wextra
  -fp-model=precise -ffp-contract=off
  -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
  -Wno-overriding-option
  -fsycl-targets=spir64
)

# Arcane header layout (include/{runtime,loaders,kernels/*}). Every directory is on the include path so the existing
# bare includes (#include "xe2_gemv.hpp") keep compiling unchanged, and new code may also spell the layout out
# (#include "kernels/attention/xe2_fa2_esimd.hpp").
INCLUDE_FLAGS=(
  "-I$HERE/include"
  "-I$HERE/include/runtime"
  "-I$HERE/include/loaders"
)
for sub in dpas moe attention ssm norm_hc quant sampling; do INCLUDE_FLAGS+=("-I$HERE/include/kernels/$sub"); done

echo "==> [dev JIT] Building $OUT from 9 TUs (-fsycl-targets=spir64 -Wall -Wextra, jobs=$COMPILE_JOBS)..."
t0=$(date +%s)
SRCS=(
  "$HERE/src/models/inkling2_tu.cpp"
  "$HERE/src/models/qwen4_tu.cpp"
  "$HERE/src/models/qwen35_tu.cpp"
  "$HERE/src/models/lfm3_tu.cpp"
  "$HERE/src/models/other_models_tu.cpp"
  "$HERE/src/models/mla_moe_tu.cpp"
  "$HERE/src/models/muse_tu.cpp"
  "$HERE/src/models/nemochonk_tu.cpp"
  "$HERE/tools/b70_engine.cpp"
)
OBJS=()
for src in "${SRCS[@]}"; do
  obj="$OBJ_DIR/$(basename "${src%.cpp}").o"
  OBJS+=("$obj")
  while [ "$(jobs -rp | wc -l)" -ge "$COMPILE_JOBS" ]; do wait -n || true; done
  ( set +e; rm -f "$obj.rc"; icpx "${DEV_FLAGS[@]}" "${INCLUDE_FLAGS[@]}" ${B70_CFLAGS:-} -c "$src" -o "$obj"; echo $? > "$obj.rc" ) &
done
wait
for obj in "${OBJS[@]}"; do
  rc=$(cat "$obj.rc" 2>/dev/null || echo 1)
  [[ "$rc" =~ ^[0-9]+$ ]] || rc=1
  [ "$rc" -eq 0 ] || { echo "ERROR: dev compile failed for $(basename "$obj") (exit $rc)" >&2; exit "$rc"; }
done
# B70_CFLAGS also reaches the link so e.g. -fsanitize=address links its runtime.
icpx "${DEV_FLAGS[@]}" ${B70_CFLAGS:-} -fsycl-device-code-split=per_source "${OBJS[@]}" -o "$OUT"
TOK_SRC="$HERE/tools/arcane_tokenizer.cpp"
TOK_OUT="$(dirname "$OUT")/arcane_tokenizer"
CXX_HOST_BIN="${CXX_HOST:-g++}"
if [ -f "$TOK_SRC" ] && command -v "$CXX_HOST_BIN" > /dev/null 2>&1; then
  "$CXX_HOST_BIN" -O2 -std=c++20 -Wall -Wextra -DB70_SHARED_HOST_ONLY "-I$HERE/include" "-I$HERE/include/runtime" "-I$HERE/include/loaders" \
    "$TOK_SRC" -o "$TOK_OUT"
else
  rm -f "$TOK_OUT"
fi
# Wave-58C: optional standalone LTX 2.5 dev JIT binary (off by default; leaves the default 9-TU arcane_dev build untouched).
B70_BUILD_LTX25="${B70_BUILD_LTX25:-0}"
case "$B70_BUILD_LTX25" in
  0|1) ;;
  *) echo "build_dev: B70_BUILD_LTX25 must be 0 or 1 (got '$B70_BUILD_LTX25')" >&2; exit 2 ;;
esac
LTX25_MAIN_SRC="$HERE/tools/arcane_ltx25.cpp"
LTX25_OUT="$(dirname "$OUT")/arcane_ltx25"
if [ "$B70_BUILD_LTX25" = "0" ]; then
  echo "==> SKIPPED arcane_ltx25 dev JIT build (B70_BUILD_LTX25=0)"
elif [ ! -f "$LTX25_MAIN_SRC" ]; then
  echo "==> SKIPPED arcane_ltx25 dev JIT build ($LTX25_MAIN_SRC not present)"
else
  LTX25_OBJ_DIR="$OBJ_DIR/ltx25"
  LTX25_LOG_DIR="$LTX25_OBJ_DIR/logs"
  mkdir -p "$LTX25_LOG_DIR"
  LTX25_DEV_FLAGS=("${DEV_FLAGS[@]}" -fsycl-device-code-split=per_kernel)
  LTX25_DEV_INCLUDES=("-I$HERE/src/models" "-I$HERE/include/kernels/video" "${INCLUDE_FLAGS[@]}")
  LTX25_SRCS=(
    "$HERE/src/models/ltx25_tu.cpp"
    "$HERE/src/models/ltx25_dit_tu.cpp"
    "$HERE/src/models/ltx25_video_vae_tu.cpp"
    "$HERE/src/models/ltx25_upscaler_audio_tu.cpp"
    "$LTX25_MAIN_SRC"
  )
  LTX25_OBJS=()
  for src in "${LTX25_SRCS[@]}"; do
    [ -f "$src" ] || { echo "ERROR: missing LTX 2.5 source $src" >&2; exit 1; }
    obj="$LTX25_OBJ_DIR/$(basename "${src%.cpp}").o"
    log="$LTX25_LOG_DIR/$(basename "${src%.cpp}").log"
    LTX25_OBJS+=("$obj")
    while [ "$(jobs -rp | wc -l)" -ge "$COMPILE_JOBS" ]; do wait -n || true; done
    rm -f "$obj.rc"
    ( set +e; icpx "${LTX25_DEV_FLAGS[@]}" "${LTX25_DEV_INCLUDES[@]}" ${B70_CFLAGS:-} -c "$src" -o "$obj" > "$log" 2>&1; echo $? > "$obj.rc" ) &
  done
  wait
  ltx25_fail=0
  for obj in "${LTX25_OBJS[@]}"; do
    log="$LTX25_LOG_DIR/$(basename "${obj%.o}").log"
    if [ -f "$log" ]; then cat "$log"; fi
    rc=$(cat "$obj.rc" 2>/dev/null || echo 1)
    [[ "$rc" =~ ^[0-9]+$ ]] || rc=1
    if [ "$rc" -ne 0 ]; then
      echo "ERROR: LTX 2.5 dev compile failed for $(basename "$obj") (exit $rc)" >&2
      ltx25_fail="$rc"
    fi
  done
  [ "$ltx25_fail" -eq 0 ] || exit "$ltx25_fail"
  LTX25_TMP="$LTX25_OUT.tmp.$$"
  trap 'rm -f "$LTX25_TMP"' EXIT
  rm -f "$LTX25_TMP"
  if ! icpx "${LTX25_DEV_FLAGS[@]}" ${B70_CFLAGS:-} "${LTX25_OBJS[@]}" -o "$LTX25_TMP"; then
    rm -f "$LTX25_TMP"
    echo "ERROR: LTX 2.5 dev link failed" >&2
    exit 1
  fi
  if [ ! -s "$LTX25_TMP" ] || [ ! -x "$LTX25_TMP" ]; then
    rm -f "$LTX25_TMP"
    echo "ERROR: LTX 2.5 dev link produced no executable for $LTX25_OUT" >&2
    exit 1
  fi
  mv -f "$LTX25_TMP" "$LTX25_OUT"
  trap - EXIT
  ls -lh "$LTX25_OUT"
fi

# Wave-60B: optional standalone MiniMax-H3 dev JIT binary (off by default; links only the 5 MiniMax-H3 TUs + CLI).
B70_BUILD_MINIMAX_H3="${B70_BUILD_MINIMAX_H3:-0}"
case "$B70_BUILD_MINIMAX_H3" in
  0|1) ;;
  *) echo "build_dev: B70_BUILD_MINIMAX_H3 must be 0 or 1 (got '$B70_BUILD_MINIMAX_H3')" >&2; exit 2 ;;
esac
MINIMAX_H3_MAIN_SRC="$HERE/tools/arcane_minimax_h3.cpp"
MINIMAX_H3_OUT="$(dirname "$OUT")/arcane_minimax_h3"
if [ "$B70_BUILD_MINIMAX_H3" = "0" ]; then
  echo "==> SKIPPED arcane_minimax_h3 dev JIT build (B70_BUILD_MINIMAX_H3=0)"
elif [ ! -f "$MINIMAX_H3_MAIN_SRC" ]; then
  echo "==> SKIPPED arcane_minimax_h3 dev JIT build ($MINIMAX_H3_MAIN_SRC not present)"
else
  MINIMAX_H3_OBJ_DIR="$OBJ_DIR/minimax_h3"
  MINIMAX_H3_LOG_DIR="$MINIMAX_H3_OBJ_DIR/logs"
  mkdir -p "$MINIMAX_H3_LOG_DIR"
  MINIMAX_H3_DEV_FLAGS=("${DEV_FLAGS[@]}" -fsycl-device-code-split=per_kernel)
  MINIMAX_H3_DEV_INCLUDES=("-I$HERE/src/models" "-I$HERE/include/kernels/video" "${INCLUDE_FLAGS[@]}")
  MINIMAX_H3_SRCS=(
    "$HERE/src/models/minimax_h3_dit_tu.cpp"
    "$HERE/src/models/minimax_h3_pipeline_tu.cpp"
    "$HERE/src/models/minimax_h3_te_tu.cpp"
    "$HERE/src/models/minimax_h3_video_vae_tu.cpp"
    "$HERE/src/models/minimax_h3_audio_vae_tu.cpp"
    "$MINIMAX_H3_MAIN_SRC"
  )
  MINIMAX_H3_OBJS=()
  for src in "${MINIMAX_H3_SRCS[@]}"; do
    [ -f "$src" ] || { echo "ERROR: missing MiniMax-H3 source $src" >&2; exit 1; }
    obj="$MINIMAX_H3_OBJ_DIR/$(basename "${src%.cpp}").o"
    log="$MINIMAX_H3_LOG_DIR/$(basename "${src%.cpp}").log"
    MINIMAX_H3_OBJS+=("$obj")
    while [ "$(jobs -rp | wc -l)" -ge "$COMPILE_JOBS" ]; do wait -n || true; done
    rm -f "$obj.rc"
    ( set +e; icpx "${MINIMAX_H3_DEV_FLAGS[@]}" "${MINIMAX_H3_DEV_INCLUDES[@]}" ${B70_CFLAGS:-} -c "$src" -o "$obj" > "$log" 2>&1; echo $? > "$obj.rc" ) &
  done
  wait
  minimax_h3_fail=0
  for obj in "${MINIMAX_H3_OBJS[@]}"; do
    log="$MINIMAX_H3_LOG_DIR/$(basename "${obj%.o}").log"
    if [ -f "$log" ]; then cat "$log"; fi
    rc=$(cat "$obj.rc" 2>/dev/null || echo 1)
    [[ "$rc" =~ ^[0-9]+$ ]] || rc=1
    if [ "$rc" -ne 0 ]; then
      echo "ERROR: MiniMax-H3 dev compile failed for $(basename "$obj") (exit $rc)" >&2
      minimax_h3_fail="$rc"
    fi
  done
  [ "$minimax_h3_fail" -eq 0 ] || exit "$minimax_h3_fail"
  MINIMAX_H3_TMP="$MINIMAX_H3_OUT.tmp.$$"
  trap 'rm -f "$MINIMAX_H3_TMP"' EXIT
  rm -f "$MINIMAX_H3_TMP"
  if ! icpx "${MINIMAX_H3_DEV_FLAGS[@]}" ${B70_CFLAGS:-} "${MINIMAX_H3_OBJS[@]}" -ldl -o "$MINIMAX_H3_TMP"; then
    rm -f "$MINIMAX_H3_TMP"
    echo "ERROR: arcane_minimax_h3 dev link failed" >&2
    exit 1
  fi
  if [ ! -s "$MINIMAX_H3_TMP" ] || [ ! -x "$MINIMAX_H3_TMP" ]; then
    rm -f "$MINIMAX_H3_TMP"
    echo "ERROR: arcane_minimax_h3 dev link produced no executable for $MINIMAX_H3_OUT" >&2
    exit 1
  fi
  mv -f "$MINIMAX_H3_TMP" "$MINIMAX_H3_OUT"
  trap - EXIT
  ls -lh "$MINIMAX_H3_OUT"
fi
t1=$(date +%s)
ls -lh "$OUT"
echo "Built Arcane dev JIT ($OUT) in $((t1 - t0))s."
