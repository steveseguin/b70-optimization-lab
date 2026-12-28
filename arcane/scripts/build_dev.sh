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
t1=$(date +%s)
ls -lh "$OUT"
echo "Built Arcane dev JIT ($OUT) in $((t1 - t0))s."
