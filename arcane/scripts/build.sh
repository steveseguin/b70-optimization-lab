#!/usr/bin/env bash
# build.sh [out_path] — Compile one SYCL/ESIMD binary (G31 by default) from nine TUs
# compiled in parallel (B70_COMPILE_JOBS, default 2) and linked with a per_source device-code split:
#   - inkling2_tu.o       : Inkling-2-Mini (Inkling2Graph 1x/TP2/TP4 + DFlash-2/Vision/prefix cache, Inkling2WideGraph B<=32)
#   - qwen4_tu.o          : Qwen4 (qwen4exp; GGUF + safetensors)
#   - qwen35_tu.o         : Qwen3.5/3.6/3.8, Ornith, Bonsai
#   - lfm3_tu.o           : LFM3 / LFM2 / LFM2-VL
#   - other_models_tu.o   : Gemma4, Llama/Qwen2/Qwen3/Phi3 (+ shared XeBit4 runtime switches)
#   - mla_moe_tu.o        : MLA + sparse MoE (deepseek2 / glm4moelite: DeepSeek-Coder-V2-Lite, GLM-4.7-Flash; Wave-16B)
#   - muse_tu.o           : Muse Glimmer 1.5 (text)
#   - nemochonk_tu.o      : NemoChonk-Nano-95B-A7B (host-RAM MXFP4 experts; Wave-NC1)
#   - b70_engine_main.o   : unified CLI / --serve loop / tokenizer / UniversalEngine dispatch (host only, no kernels)
# B70_DYNAMIC_PACKS=1 links shared device images, eight family libraries and a host-only executable.
# B70_STATIC_PACKS=1 forces the original unified build even if dynamic packs were requested.
# B70_REUSE_OBJ=1 reuses an object whose source and every header it included (the compiler's own -MMD list, kept
# beside the object as <obj>.d) are older than it AND whose <obj>.stamp (compiler + ocloc identity, flags incl.
# B70_CFLAGS, source path) matches this build exactly, so editing one family's graph header recompiles only that
# family and a flag/toolchain change recompiles everything. An exclusive flock on $OBJ_DIR/.build.lock serializes
# builds that share an object directory.
# M9 (2026-12-08): the two legacy Mega-Win #62 wrapper TUs (single and wide) are retired; the
# historical sources stay under archive/own-xpu-runtime-legacy/inkling2/ for reference only and are no longer compiled
# or linked here.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AOT_TARGET="${B70_AOT_TARGET:-intel_gpu_bmg_g31}"
DYNAMIC_PACKS="${B70_DYNAMIC_PACKS:-0}"
if [ "${B70_STATIC_PACKS:-0}" = "1" ]; then DYNAMIC_PACKS=0; fi
case "$DYNAMIC_PACKS" in
  0|1) ;;
  *) echo "build: B70_DYNAMIC_PACKS must be 0 or 1 (got '$DYNAMIC_PACKS')" >&2; exit 2 ;;
esac
if [ "$DYNAMIC_PACKS" = 1 ] && [ "$AOT_TARGET" = spir64 ]; then
  echo "build: spir64 (Xe-LPG) requires static packs, set B70_STATIC_PACKS=1" >&2
  exit 2
fi
# The resolved target list feeds compilation, the object stamp and the final link.
SYCL_TARGETS="$AOT_TARGET"
NEO_DEFAULT=0
case "$AOT_TARGET" in
  intel_gpu_bmg_g31)
    DEFAULT_OUT=/tmp/b70-engine-build/b70_engine
    OBJ_SUBDIR=obj
    NEO_DEFAULT=1
    ;;
  intel_gpu_bmg_g21)
    DEFAULT_OUT=/tmp/arcane-g21-build/arcane-g21
    OBJ_SUBDIR=obj-g21
    ;;
  intel_gpu_lnl_m)
    DEFAULT_OUT=/tmp/arcane-lnl-build/arcane-lnl
    OBJ_SUBDIR=obj-lnl
    ;;
  xe2_fat)
    SYCL_TARGETS=intel_gpu_bmg_g31,intel_gpu_bmg_g21
    DEFAULT_OUT=/tmp/arcane-xe2-fat-build/arcane-xe2-fat
    OBJ_SUBDIR=obj-xe2-fat
    ;;
  spir64)
    DEFAULT_OUT=/tmp/arcane-spir64-build/arcane-spir64
    OBJ_SUBDIR=obj-spir64
    ;;
  *)
    echo "build: unsupported B70_AOT_TARGET '$AOT_TARGET' (expected intel_gpu_bmg_g31, intel_gpu_bmg_g21, intel_gpu_lnl_m, xe2_fat or spir64)" >&2
    exit 2
    ;;
esac
# B70_CFLAGS reaches compilation only; AOT target selection must also reach the final link.
for flag in ${B70_CFLAGS:-}; do
  case "$flag" in
    -fsycl-targets|-fsycl-targets=*)
      echo "build: use B70_AOT_TARGET instead of passing -fsycl-targets in B70_CFLAGS" >&2
      exit 2
      ;;
  esac
done
OUT="${1:-$DEFAULT_OUT}"
case "$OUT" in
  /*) ;;
  *) OUT="$PWD/$OUT" ;;
esac
OBJ_DIR="${B70_OBJ_DIR:-$(dirname "$OUT")/$OBJ_SUBDIR}"
if [ "$DYNAMIC_PACKS" = 1 ]; then
  OBJ_DIR="${B70_OBJ_DIR:-$(dirname "$OUT")/${OBJ_SUBDIR}-packs}"
fi
mkdir -p "$(dirname "$OUT")" "$OBJ_DIR"

# One build per object directory at a time: overlapping builds would clobber each other's .o/.d.tmp/.rc/.stamp.
exec 9> "$OBJ_DIR/.build.lock"
if ! flock -n 9; then
  echo "==> Waiting for another build holding $OBJ_DIR/.build.lock..."
  flock 9
fi

set +u
if [ "${SETVARS_COMPLETED:-0}" != "1" ]; then
  source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1
fi
set -u

MIN_MEM_GB="${B70_MIN_MEM_GB:-5}"
if ! [[ "$MIN_MEM_GB" =~ ^[0-9]{1,6}$ ]] || (( 10#$MIN_MEM_GB < 1 )); then
  echo "build: B70_MIN_MEM_GB must be a positive integer (got '$MIN_MEM_GB')" >&2; exit 2
fi
MIN_MEM_GB=$((10#$MIN_MEM_GB))
if [ "${B70_ALLOW_SWAP_MEM:-0}" = "1" ]; then
  avail=$(awk '/^(MemAvailable|SwapFree):/ {s+=$2} END {print int(s/1048576)}' /proc/meminfo)
  echo "==> B70_ALLOW_SWAP_MEM=1: checking MemAvailable+SwapFree=${avail} GiB (need >=${MIN_MEM_GB})"
else
  avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
fi
[ "$avail" -ge "$MIN_MEM_GB" ] || { echo "build: only $avail GiB host memory available (need >=$MIN_MEM_GB)" >&2; exit 3; }

# Compiler scratch on the fast disk (the root disk fills up): /mnt/fast-ai/arcane-cache/tmp when /mnt/fast-ai is
# writable, else an existing /mnt/fast-ai/inkling-cache/tmp, else the system default (/tmp).
if [ -z "${TMPDIR:-}" ]; then
  if [ -d /mnt/fast-ai ] && [ -w /mnt/fast-ai ] && mkdir -p /mnt/fast-ai/arcane-cache/tmp 2>/dev/null; then
    export TMPDIR=/mnt/fast-ai/arcane-cache/tmp
  elif [ -d /mnt/fast-ai/inkling-cache/tmp ] && [ -w /mnt/fast-ai/inkling-cache/tmp ]; then
    export TMPDIR=/mnt/fast-ai/inkling-cache/tmp
  fi
fi

# Use userspace NEO 26.44 ocloc + IGC 2.43.9 when staged (G31 auto, other AOT opt-in, JIT skips ocloc).
# Verified Wave-8P: +1.0% to +3.0% across all lanes, -16 MiB binary, 0 spills, compatible with host NEO 26.22+.
NEO_DIR="${B70_NEO2644_DIR:-/mnt/fast-ai/neo-26.44}"
if [ "$AOT_TARGET" != spir64 ] && [ "${B70_USE_NEO2644_OCLOC:-$NEO_DEFAULT}" = "1" ] && [ -x "$NEO_DIR/bin/ocloc" ] && [ -d "$NEO_DIR/root/usr/local/lib" ]; then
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
  "-fsycl-targets=$SYCL_TARGETS"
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
LINK_JOBS="${B70_LINK_JOBS:-2}"
if [ -z "${B70_LINK_JOBS:-}" ] && [ "$avail" -lt 7 ]; then
  LINK_JOBS=1
fi

COMPILE_JOBS="${B70_COMPILE_JOBS:-2}"
if ! [[ "$COMPILE_JOBS" =~ ^[0-9]{1,6}$ ]] || (( 10#$COMPILE_JOBS < 1 )); then
  echo "build: B70_COMPILE_JOBS must be a positive integer (got '$COMPILE_JOBS')" >&2; exit 2
fi
COMPILE_JOBS=$((10#$COMPILE_JOBS))   # normalize "02" -> 2
# 15 GiB host: about 5 GiB per concurrent heavy icpx -c. Fewer parallel jobs (never fewer than 1) when memory is short.
if [ "$COMPILE_JOBS" -gt 1 ] && [ $((avail / 5)) -lt "$COMPILE_JOBS" ]; then
  new_jobs=$((avail / 5))
  [ "$new_jobs" -ge 1 ] || new_jobs=1
  echo "==> Only $avail GiB host memory available: compiling with $new_jobs job(s) instead of $COMPILE_JOBS"
  COMPILE_JOBS="$new_jobs"
fi

# Toolchain identity for the per-object stamp: resolved icpx and ocloc (which one is on PATH depends on
# B70_USE_NEO2644_OCLOC/B70_NEO2644_DIR) plus their version banners.
ICPX_BIN="$(command -v icpx)"
OCLOC_BIN=none
if [ "$AOT_TARGET" != spir64 ]; then OCLOC_BIN="$(command -v ocloc || echo none)"; fi
TOOLCHAIN_ID="icpx=$(readlink -f "$ICPX_BIN")
$(icpx --version 2>&1)
ocloc=$( [ "$OCLOC_BIN" = none ] && echo none || readlink -f "$OCLOC_BIN")
$( [ "$OCLOC_BIN" = none ] || ocloc --version 2>&1)
ld_library_path=${LD_LIBRARY_PATH:-}
CPATH=${CPATH:-}
CPLUS_INCLUDE_PATH=${CPLUS_INCLUDE_PATH:-}"

if [ "$DYNAMIC_PACKS" = 1 ]; then
  ONEAPI_ROOT="$(dirname "$(dirname "$(readlink -f "$ICPX_BIN")")")"
  ONEAPI_LIB="$ONEAPI_ROOT/lib"
  INCLUDE_FLAGS+=("-I$HERE/src")
  HOST_FLAGS=(-fno-sycl -O2 -std=c++20 -Wall -Wextra -fp-model=precise -ffp-contract=off -Wno-overriding-option
              -isystem "$ONEAPI_ROOT/include" -DSYCL_DISABLE_FSYCL_SYCLHPP_WARNING)
  # The C entry point returns C++ objects. A layout, toolchain or flags change invalidates all nine TUs.
  ABI_ID="$(
    {
      printf '%s\n' "$SYCL_TARGETS" "${COMMON_FLAGS[*]}" "${HOST_FLAGS[*]}" "${B70_CFLAGS:-}" "$TOOLCHAIN_ID"
      cd "$HERE" && sha256sum "$ONEAPI_LIB/libsycl.so" \
        include/runtime/{pack_abi,dense_prefix_ckpt,dispatch_m,platform,adaptive_mtp_config,device_weight,prof_hook}.hpp \
        include/loaders/{gguf,ggml_types,safetensors}.hpp \
        include/kernels/sampling/{sampler_params,json_schema_mask}.hpp \
        src/models/{model_factories,model_graph,qwen4_wide_cache_api,dsv41_wide_cache_api,inkling2_wide_cache_api}.hpp
    } | sha256sum
  )"
  ABI_ID="${ABI_ID%% *}"
  ABI_FLAGS=(-DARCANE_DYNAMIC_PACKS=1 "-DARCANE_PACK_ABI_ID=\"$ABI_ID\"")
  HOST_FLAGS+=("${ABI_FLAGS[@]}")
  PACK_FLAGS=("${COMMON_FLAGS[@]}" -fPIC -DARCANE_BUILD_PACK=1 "${ABI_FLAGS[@]}")
fi

# obj_stamp <src> <obj>: everything besides the dependency files that decides what the object contains.
obj_stamp() {
  local flags="${COMMON_FLAGS[*]}"
  if [ "$DYNAMIC_PACKS" = 1 ]; then
    printf 'dynamic_packs=1\nabi_id=%s\n' "$ABI_ID"
    if [ "$1" = "$HERE/tools/b70_engine.cpp" ]; then
      flags="${HOST_FLAGS[*]}"
    else
      printf 'pic=1\n'
      flags="${PACK_FLAGS[*]}"
    fi
  fi
  printf 'b70-obj-stamp v1\nsrc=%s\nobj=%s\nflags=%s\nincludes=%s\nb70_cflags=%s\n%s\n' \
    "$1" "$2" "$flags" "${INCLUDE_FLAGS[*]}" "${B70_CFLAGS:-}" "$TOOLCHAIN_ID"
}

# Accept one -MMD rule for this object and source. Decode Make escapes on both sides of the colon (-MQ target).
# Strip final newlines first so a truncated continuation also fails as a dangling escape.
DEP_PARSER='
import sys
text = open(sys.argv[1], encoding="utf-8", errors="surrogateescape").read().rstrip("\n")
targets, deps, tok = [], [], []
words = targets
def flush():
    if tok:
        words.append("".join(tok))
        tok.clear()
i, n = 0, len(text)
while i < n:
    c = text[i]
    i += 1
    if c == "\\":
        if i == n: sys.exit(1)
        if text[i] == "\n": flush()
        elif text[i] in " \t#:": tok.append(text[i])
        else: sys.exit(1)
        i += 1
    elif c == "$":
        if i == n or text[i] != "$": sys.exit(1)
        tok.append("$")
        i += 1
    elif c in " \t": flush()
    elif c == ":":
        flush()
        if words is not targets or targets != [sys.argv[2]]: sys.exit(1)
        words = deps
    elif c in "\n#\0": sys.exit(1)
    else: tok.append(c)
flush()
if sys.argv[3] not in deps: sys.exit(1)
sys.stdout.write("".join(d + "\n" for d in deps))
'

# <obj>.d (make syntax, written by -MMD) lists the source and every non-system header the TU included. The object is
# fresh only when its stamp matches this build exactly, that list parses, every file in it still exists, and none is
# newer than the object.
obj_is_fresh() {
  local src="$1" obj="$2"
  local dep="$obj.d" stamp="$obj.stamp"
  [ "${B70_REUSE_OBJ:-0}" = "1" ] || return 1
  [ -f "$obj" ] && [ -s "$obj" ] && [ -s "$dep" ] && [ -f "$stamp" ] || return 1
  [ "$(cat "$stamp")" = "$(obj_stamp "$src" "$obj")" ] || return 1
  local deps f
  deps="$(python3 -c "$DEP_PARSER" "$dep" "$obj" "$src")" || return 1
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    [ -f "$f" ] && ! [ "$f" -nt "$obj" ] || return 1
  done <<< "$deps"
}

# compile_one <label> <src> <obj> <log>: one icpx -c with its dependency list; the exit code goes to <log>.rc.
compile_one() {
  set +e   # runs as a background job: always record the exit code instead of dying under set -e
  local label="$1" src="$2" obj="$3" log="$4"
  local flags=("${COMMON_FLAGS[@]}")
  if [ "$DYNAMIC_PACKS" = 1 ]; then
    if [ "$src" = "$HERE/tools/b70_engine.cpp" ]; then
      flags=("${HOST_FLAGS[@]}")
    else
      flags=("${PACK_FLAGS[@]}")
    fi
  fi
  # Invalidate first, publish the stamp last. Any failed step must prevent linking.
  rm -f "$obj.d.tmp" "$obj.tmp" "$obj.stamp.tmp" "$obj.stamp" &&
    icpx "${flags[@]}" "${INCLUDE_FLAGS[@]}" ${B70_CFLAGS:-} -MMD -MF "$obj.d.tmp" -MQ "$obj" -c "$src" -o "$obj.tmp" > "$log" 2>&1 &&
    [ -s "$obj.tmp" ] && [ -s "$obj.d.tmp" ] &&
    mv -f "$obj.tmp" "$obj" &&
    mv -f "$obj.d.tmp" "$obj.d" &&
    obj_stamp "$src" "$obj" > "$obj.stamp.tmp" &&
    mv -f "$obj.stamp.tmp" "$obj.stamp"
  local rc=$?
  if [ "$rc" -ne 0 ]; then rm -f "$obj.tmp" "$obj.d.tmp" "$obj.stamp.tmp"; fi
  echo "$rc" > "$log.rc"
}

# name | source | object | label. Heaviest first so the host-only main TU fills the last slot.
TUS=(
  "inkling2|$HERE/src/models/inkling2_tu.cpp|$OBJ_DIR/inkling2_tu.o|Inkling-2 native graphs (Inkling2Graph + Inkling2WideGraph)"
  "qwen4|$HERE/src/models/qwen4_tu.cpp|$OBJ_DIR/qwen4_tu.o|Qwen4 (qwen4exp) graph"
  "qwen35|$HERE/src/models/qwen35_tu.cpp|$OBJ_DIR/qwen35_tu.o|Qwen3.5 / Qwen3.8 / Ornith / Bonsai graph"
  "other|$HERE/src/models/other_models_tu.cpp|$OBJ_DIR/other_models_tu.o|Dense / Gemma4 graphs"
  "mla_moe|$HERE/src/models/mla_moe_tu.cpp|$OBJ_DIR/mla_moe_tu.o|MLA + MoE (deepseek2 / glm4moelite) graph"
  "lfm3|$HERE/src/models/lfm3_tu.cpp|$OBJ_DIR/lfm3_tu.o|LFM3 / LFM2 / LFM2-VL hybrid graph"
  "muse|$HERE/src/models/muse_tu.cpp|$OBJ_DIR/muse_tu.o|Muse Glimmer 1.5 text graph"
  "nemochonk|$HERE/src/models/nemochonk_tu.cpp|$OBJ_DIR/nemochonk_tu.o|NemoChonk (host-RAM MXFP4 experts) graph"
  "main|$HERE/tools/b70_engine.cpp|$OBJ_DIR/b70_engine_main.o|b70_engine.cpp CLI + UniversalEngine dispatch (host only)"
)
LOG_DIR="$OBJ_DIR/logs"
mkdir -p "$LOG_DIR"
LINK_OBJS=()
STARTED=()
for spec in "${TUS[@]}"; do
  IFS='|' read -r name src obj label <<< "$spec"
  LINK_OBJS+=("$obj")
  if obj_is_fresh "$src" "$obj"; then
    echo "==> Reusing cached $(basename "$obj") ($label)"
    continue
  fi
  while [ "$(jobs -rp | wc -l)" -ge "$COMPILE_JOBS" ]; do wait -n || true; done
  echo "==> Compiling $label -> $(basename "$obj") (-Wall -Wextra, $AOT_TARGET)..."
  rm -f "$LOG_DIR/$name.log.rc"
  compile_one "$label" "$src" "$obj" "$LOG_DIR/$name.log" &
  STARTED+=("$name|$label")
done
wait
fail=0
for entry in "${STARTED[@]}"; do
  IFS='|' read -r name label <<< "$entry"
  log="$LOG_DIR/$name.log"
  grep -vE "Compilation from IR|Build succeeded|^$" "$log" || true
  rc=$(cat "$log.rc" 2>/dev/null || echo 1)
  [[ "$rc" =~ ^[0-9]+$ ]] || rc=1
  if [ "$rc" -ne 0 ]; then
    echo "ERROR: compilation failed for $label (exit $rc; log: $log)" >&2
    fail="$rc"
  fi
done
[ "$fail" -eq 0 ] || exit "$fail"

trap 'rm -f "$OUT.tmp.$$"' EXIT
rm -f "$OUT.tmp.$$"
if [ "$DYNAMIC_PACKS" = 1 ]; then
  PACK_DIR="$(dirname "$OUT")/packs"
  mkdir -p "$PACK_DIR"
  # Different object directories can target the same pack set. Serialize publication too.
  exec 8>"$(dirname "$OUT")/.packs.lock"
  flock 8
  map="$OBJ_DIR/pack.map"
  manifest="$PACK_DIR/packs.manifest"
  staged=()
  trap 'rm -f "$OUT.tmp.$$" "$manifest.tmp.$$" "$map.tmp.$$" "${staged[@]}"' EXIT
  printf '%s\n' '{ global: arcane_get_pack_v1; local: *; };' > "$map.tmp.$$"
  # Keep the map mtime stable for incremental links.
  if cmp -s "$map.tmp.$$" "$map"; then rm -f "$map.tmp.$$"; else mv -f "$map.tmp.$$" "$map"; fi
  # Resolve duplicate device definitions once, before IGC runs. Keep the original
  # objects intact for dependency tracking and the main TU entirely host-only.
  PARTS="$OBJ_DIR/partitioned"
  PACK_INPUTS=()
  for obj in "${LINK_OBJS[@]}"; do
    if [ "$obj" != "$OBJ_DIR/b70_engine_main.o" ]; then PACK_INPUTS+=("$obj"); fi
  done
  python3 "$HERE/scripts/partition_pack_images.py" "$ONEAPI_ROOT" "$PARTS" "${PACK_INPUTS[@]}"
  RUNPATH="$ONEAPI_LIB"
  UMF_LIB="$ONEAPI_ROOT/../../umf/latest/lib"
  HOST_RUNTIME=(-lsycl)
  # DT_RUNPATH is not transitive. Load the adapter's UMF dependency with
  # libsycl so a clean environment needs neither setvars nor LD_LIBRARY_PATH.
  if [ -f "$UMF_LIB/libumf.so.1" ]; then
    RUNPATH+=":$(readlink -f "$UMF_LIB")"
    HOST_RUNTIME+=("-L$UMF_LIB" -l:libumf.so.1)
  fi
  PACK_LINK_FLAGS=("${COMMON_FLAGS[@]}" -shared -fPIC -fsycl-device-code-split=per_source
                   "-Wl,-rpath,$RUNPATH" "-Wl,-z,defs" "-Wl,--version-script=$map")
  printf 'abi_id=%s\n' "$ABI_ID" > "$manifest.tmp.$$"
  for input in "$PARTS/common_tu.o" "${PACK_INPUTS[@]}"; do
    family="$(basename "$input" _tu.o)"
    obj="$PARTS/${family}_tu.o"
    filename="libarcane_${family}.so"
    so="$PACK_DIR/$filename"
    stamp="$obj.link.stamp"
    # Check both input and output bytes. Never bless a stale or damaged DSO with a fresh manifest.
    key="$ABI_ID ${PACK_LINK_FLAGS[*]} $(sha256sum "$obj" "$map")"
    digest=
    if [[ ${B70_REUSE_OBJ:-0} == 1 && -f "$so" && -s "$so" && ! -L "$so" &&
          "$so" -nt "$obj" && "$so" -nt "$map" && -f "$stamp" ]]; then
      digest="$(sha256sum < "$so")"
      if [ "$(cat "$stamp")" != "$key $digest" ]; then digest=; fi
    fi
    if [ -n "$digest" ]; then
      echo "==> Reusing cached $filename"
    else
      echo "==> Linking $filename ($SYCL_TARGETS, per_source split, jobs=$LINK_JOBS)..."
      staged+=("$so.tmp.$$" "$stamp.tmp.$$")
      # Scheduler concurrency follows available RAM and is not an input to code generation.
      icpx "${PACK_LINK_FLAGS[@]}" -fsycl-max-parallel-link-jobs="$LINK_JOBS" "$obj" -o "$so.tmp.$$"
      [ -s "$so.tmp.$$" ] || { echo "ERROR: link produced no library for $so" >&2; exit 1; }
      digest="$(sha256sum < "$so.tmp.$$")"
      printf '%s\n' "$key $digest" > "$stamp.tmp.$$"
    fi
    printf '%s %s\n' "$filename" "${digest%% *}" >> "$manifest.tmp.$$"
  done
  echo "==> Linking host-only b70_engine -> $OUT (pack ABI $ABI_ID)..."
  # Keep a single SYCL runtime resident even if the CLI has no direct references.
  icpx -fno-sycl "$OBJ_DIR/b70_engine_main.o" -L"$ONEAPI_LIB" -Wl,-rpath,"$RUNPATH" \
    -Wl,--push-state,--no-as-needed "${HOST_RUNTIME[@]}" -Wl,--pop-state -ldl -lpthread -o "$OUT.tmp.$$"
else
  echo "==> Linking unified b70_engine -> $OUT ($AOT_TARGET, targets=$SYCL_TARGETS, per_source split, jobs=$LINK_JOBS)..."
  set +e
  icpx "${COMMON_FLAGS[@]}" \
    -fsycl-device-code-split=per_source \
    -fsycl-max-parallel-link-jobs="$LINK_JOBS" \
    '-Wl,-rpath,$ORIGIN/../lib' \
    "${LINK_OBJS[@]}" -o "$OUT.tmp.$$" 2>&1 \
    | grep -vE "Compilation from IR|Build succeeded|^$"
  rc=${PIPESTATUS[0]}
  set -e
  [ "$rc" -eq 0 ] || { echo "ERROR: link failed (exit $rc)" >&2; exit "$rc"; }
fi

[ -s "$OUT.tmp.$$" ] && [ -x "$OUT.tmp.$$" ] || { echo "ERROR: link produced no executable for $OUT" >&2; exit 1; }
if [ "$DYNAMIC_PACKS" = 1 ]; then
  # A failed pack or CLI link leaves the previous set usable. Publish the manifest last.
  for tmp in "${staged[@]}" "$manifest.tmp.$$"; do mv -f "$tmp" "${tmp%.tmp.$$}"; done
fi
mv -f "$OUT.tmp.$$" "$OUT"
trap - EXIT
if [ "$(basename "$OUT")" = "b70_engine" ]; then
  ln -sf b70_engine "$(dirname "$OUT")/arcane"
elif [ "$(basename "$OUT")" = "arcane" ]; then
  ln -sf arcane "$(dirname "$OUT")/b70_engine"
fi

# Wave-16D (PR #281): the GPU-free arcane_tokenizer CPU sidecar (V/E/E0 pipe, shared tokenizer_pipe.hpp) beside the
# engine. Pure host C++20 (no SYCL, no oneAPI): one g++ call. Skipped explicitly when the source
# is absent (trimmed trees) or no host compiler exists; universal_server.py only uses it with
# --native-tokenizer-helper and falls back to the worker tokenizer otherwise.
TOK_SRC="$HERE/tools/arcane_tokenizer.cpp"
TOK_OUT="$(dirname "$OUT")/arcane_tokenizer"
CXX_HOST_BIN="${CXX_HOST:-g++}"
if [ ! -f "$TOK_SRC" ]; then
  rm -f "$TOK_OUT"
  echo "==> SKIPPED arcane_tokenizer ($TOK_SRC not present)"
elif ! command -v "$CXX_HOST_BIN" > /dev/null 2>&1; then
  rm -f "$TOK_OUT"
  echo "==> SKIPPED arcane_tokenizer (host compiler '$CXX_HOST_BIN' not found; set CXX_HOST)"
else
  echo "==> Compiling host-only arcane_tokenizer -> $TOK_OUT ($CXX_HOST_BIN -O2 -std=c++20)..."
  "$CXX_HOST_BIN" -O2 -std=c++20 -Wall -Wextra -DB70_SHARED_HOST_ONLY "-I$HERE/include" "-I$HERE/include/runtime" "-I$HERE/include/loaders" \
    "$TOK_SRC" -o "$TOK_OUT" || { echo "ERROR: arcane_tokenizer compilation failed" >&2; exit 1; }
  ls -lh "$TOK_OUT"
fi

# Wave-58C: standalone LTX 2.5 audio-video generator beside the engine. Links only the four disjoint LTX 2.5
# TUs plus tools/arcane_ltx25.cpp (never the 8 LLM TUs or b70_engine / libarcane_*.so). Default on; skip cleanly
# with B70_BUILD_LTX25=0 or when the main source is absent (trimmed trees).
B70_BUILD_LTX25="${B70_BUILD_LTX25:-1}"
case "$B70_BUILD_LTX25" in
  0|1) ;;
  *) echo "build: B70_BUILD_LTX25 must be 0 or 1 (got '$B70_BUILD_LTX25')" >&2; exit 2 ;;
esac
LTX25_SRC_DIR="$HERE/src/models"
LTX25_MAIN_SRC="$HERE/tools/arcane_ltx25.cpp"
LTX25_OUT="$(dirname "$OUT")/arcane_ltx25"
if [ "$B70_BUILD_LTX25" = "0" ]; then
  echo "==> SKIPPED arcane_ltx25 (B70_BUILD_LTX25=0)"
  if [ -f "$LTX25_OUT" ]; then
    echo "WARNING: B70_BUILD_LTX25=0 left pre-existing binary at $LTX25_OUT stale/unrebuilt" >&2
  fi
elif [ ! -f "$LTX25_MAIN_SRC" ]; then
  echo "==> SKIPPED arcane_ltx25 ($LTX25_MAIN_SRC not present)"
else
  LTX25_OBJ_DIR="$OBJ_DIR/ltx25"
  LTX25_LOG_DIR="$LTX25_OBJ_DIR/logs"
  mkdir -p "$LTX25_LOG_DIR"
  LTX25_FLAGS=("${COMMON_FLAGS[@]}" -fsycl-device-code-split=per_kernel)
  LTX25_INCLUDE_FLAGS=("-I$HERE/src/models" "-I$HERE/include/kernels/video" "${INCLUDE_FLAGS[@]}")

  ltx25_stamp() {
    local src="$1" obj="$2"
    printf 'ltx25-obj-stamp v1\nsrc=%s\nobj=%s\nflags=%s\nincludes=%s\nb70_cflags=%s\n%s\n' \
      "$src" "$obj" "${LTX25_FLAGS[*]}" "${LTX25_INCLUDE_FLAGS[*]}" "${B70_CFLAGS:-}" "$TOOLCHAIN_ID"
  }
  ltx25_is_fresh() {
    local src="$1" obj="$2"
    local dep="$obj.d" stamp="$obj.stamp"
    [ "${B70_REUSE_OBJ:-0}" = "1" ] || return 1
    [ -f "$obj" ] && [ -s "$obj" ] && [ -s "$dep" ] && [ -f "$stamp" ] || return 1
    [ "$(cat "$stamp")" = "$(ltx25_stamp "$src" "$obj")" ] || return 1
    local deps f
    deps="$(python3 -c "$DEP_PARSER" "$dep" "$obj" "$src")" || return 1
    while IFS= read -r f; do
      [ -n "$f" ] || continue
      [ -f "$f" ] && ! [ "$f" -nt "$obj" ] || return 1
    done <<< "$deps"
  }
  ltx25_compile_one() {
    set +e
    local src="$1" obj="$2" log="$3"
    rm -f "$obj.d.tmp" "$obj.tmp" "$obj.stamp.tmp" "$obj.stamp" &&
      icpx "${LTX25_FLAGS[@]}" "${LTX25_INCLUDE_FLAGS[@]}" ${B70_CFLAGS:-} -MMD -MF "$obj.d.tmp" -MQ "$obj" -c "$src" -o "$obj.tmp" > "$log" 2>&1 &&
      [ -s "$obj.tmp" ] && [ -s "$obj.d.tmp" ] &&
      mv -f "$obj.tmp" "$obj" &&
      mv -f "$obj.d.tmp" "$obj.d" &&
      ltx25_stamp "$src" "$obj" > "$obj.stamp.tmp" &&
      mv -f "$obj.stamp.tmp" "$obj.stamp"
    local rc=$?
    if [ "$rc" -ne 0 ]; then rm -f "$obj.tmp" "$obj.d.tmp" "$obj.stamp.tmp"; fi
    echo "$rc" > "$log.rc"
  }

  echo "==> Building standalone arcane_ltx25 -> $LTX25_OUT ($SYCL_TARGETS, per_kernel split, jobs=$COMPILE_JOBS)..."
  LTX25_SOURCES=(
    "$LTX25_SRC_DIR/ltx25_tu.cpp"
    "$LTX25_SRC_DIR/ltx25_dit_tu.cpp"
    "$LTX25_SRC_DIR/ltx25_video_vae_tu.cpp"
    "$LTX25_SRC_DIR/ltx25_upscaler_audio_tu.cpp"
    "$LTX25_MAIN_SRC"
  )
  LTX25_OBJS=()
  LTX25_STARTED=()
  for src in "${LTX25_SOURCES[@]}"; do
    if [ ! -f "$src" ]; then
      echo "ERROR: missing LTX 2.5 source $src" >&2
      exit 1
    fi
    obj="$LTX25_OBJ_DIR/$(basename "${src%.cpp}").o"
    LTX25_OBJS+=("$obj")
    if ltx25_is_fresh "$src" "$obj"; then
      echo "==> Reusing cached $(basename "$obj") (LTX 2.5)"
      continue
    fi
    while [ "$(jobs -rp | wc -l)" -ge "$COMPILE_JOBS" ]; do wait -n || true; done
    echo "==> Compiling LTX 2.5 $(basename "$src") -> $(basename "$obj")..."
    rm -f "$LTX25_LOG_DIR/$(basename "${obj%.o}").log.rc"
    ltx25_compile_one "$src" "$obj" "$LTX25_LOG_DIR/$(basename "${obj%.o}").log" &
    LTX25_STARTED+=("$(basename "${obj%.o}")")
  done
  wait
  ltx25_fail=0
  for name in ${LTX25_STARTED[@]+"${LTX25_STARTED[@]}"}; do
    log="$LTX25_LOG_DIR/$name.log"
    grep -vE "Compilation from IR|Build succeeded|^$" "$log" || true
    rc=$(cat "$log.rc" 2>/dev/null || echo 1)
    [[ "$rc" =~ ^[0-9]+$ ]] || rc=1
    if [ "$rc" -ne 0 ]; then
      echo "ERROR: LTX 2.5 compilation failed for $name (exit $rc; log: $log)" >&2
      ltx25_fail="$rc"
    fi
  done
  [ "$ltx25_fail" -eq 0 ] || exit "$ltx25_fail"

  LTX25_TMP="$LTX25_OUT.tmp.$$"
  trap 'rm -f "$LTX25_TMP"' EXIT
  rm -f "$LTX25_TMP"
  set +e
  icpx "${LTX25_FLAGS[@]}" ${B70_CFLAGS:-} \
    -fsycl-max-parallel-link-jobs="$LINK_JOBS" \
    '-Wl,-rpath,$ORIGIN/../lib' \
    "${LTX25_OBJS[@]}" -o "$LTX25_TMP" 2>&1 \
    | grep -vE "Compilation from IR|Build succeeded|^$"
  ltx25_link_rc=${PIPESTATUS[0]}
  set -e
  if [ "$ltx25_link_rc" -ne 0 ]; then
    rm -f "$LTX25_TMP"
    echo "ERROR: arcane_ltx25 link failed (exit $ltx25_link_rc)" >&2
    exit "$ltx25_link_rc"
  fi
  if [ ! -s "$LTX25_TMP" ] || [ ! -x "$LTX25_TMP" ]; then
    rm -f "$LTX25_TMP"
    echo "ERROR: link produced no executable for $LTX25_OUT" >&2
    exit 1
  fi
  mv -f "$LTX25_TMP" "$LTX25_OUT"
  (cd "$HERE" && LC_ALL=C find include/kernels/video src/models/ltx25_* tools/arcane_ltx25.cpp -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | awk '{print $1}' > "$LTX25_OUT.src_sha256")
  trap - EXIT
  ls -lh "$LTX25_OUT"
fi

# Wave-60B: standalone MiniMax-H3 audio-video generator beside the engine. Links only the five disjoint
# MiniMax-H3 TUs plus tools/arcane_minimax_h3.cpp (never the 8 LLM TUs, b70_engine or libarcane_*.so).
# Default on; skip cleanly with B70_BUILD_MINIMAX_H3=0 or when the main source is absent (trimmed trees).
B70_BUILD_MINIMAX_H3="${B70_BUILD_MINIMAX_H3:-1}"
case "$B70_BUILD_MINIMAX_H3" in
  0|1) ;;
  *) echo "build: B70_BUILD_MINIMAX_H3 must be 0 or 1 (got '$B70_BUILD_MINIMAX_H3')" >&2; exit 2 ;;
esac
MINIMAX_H3_SRC_DIR="$HERE/src/models"
MINIMAX_H3_MAIN_SRC="$HERE/tools/arcane_minimax_h3.cpp"
MINIMAX_H3_OUT="$(dirname "$OUT")/arcane_minimax_h3"
if [ "$B70_BUILD_MINIMAX_H3" = "0" ]; then
  echo "==> SKIPPED arcane_minimax_h3 (B70_BUILD_MINIMAX_H3=0)"
  if [ -f "$MINIMAX_H3_OUT" ]; then
    echo "WARNING: B70_BUILD_MINIMAX_H3=0 left pre-existing binary at $MINIMAX_H3_OUT stale/unrebuilt" >&2
  fi
elif [ ! -f "$MINIMAX_H3_MAIN_SRC" ]; then
  echo "==> SKIPPED arcane_minimax_h3 ($MINIMAX_H3_MAIN_SRC not present)"
else
  MINIMAX_H3_OBJ_DIR="$OBJ_DIR/minimax_h3"
  MINIMAX_H3_LOG_DIR="$MINIMAX_H3_OBJ_DIR/logs"
  mkdir -p "$MINIMAX_H3_LOG_DIR"
  MINIMAX_H3_FLAGS=("${COMMON_FLAGS[@]}" -fsycl-device-code-split=per_kernel)
  MINIMAX_H3_INCLUDE_FLAGS=("-I$HERE/src/models" "-I$HERE/include/kernels/video" "${INCLUDE_FLAGS[@]}")

  minimax_h3_stamp() {
    local src="$1" obj="$2"
    printf 'minimax-h3-obj-stamp v1\nsrc=%s\nobj=%s\nflags=%s\nincludes=%s\nb70_cflags=%s\n%s\n' \
      "$src" "$obj" "${MINIMAX_H3_FLAGS[*]}" "${MINIMAX_H3_INCLUDE_FLAGS[*]}" "${B70_CFLAGS:-}" "$TOOLCHAIN_ID"
  }
  minimax_h3_is_fresh() {
    local src="$1" obj="$2"
    local dep="$obj.d" stamp="$obj.stamp"
    [ "${B70_REUSE_OBJ:-0}" = "1" ] || return 1
    [ -f "$obj" ] && [ -s "$obj" ] && [ -s "$dep" ] && [ -f "$stamp" ] || return 1
    [ "$(cat "$stamp")" = "$(minimax_h3_stamp "$src" "$obj")" ] || return 1
    local deps f
    deps="$(python3 -c "$DEP_PARSER" "$dep" "$obj" "$src")" || return 1
    while IFS= read -r f; do
      [ -n "$f" ] || continue
      [ -f "$f" ] && ! [ "$f" -nt "$obj" ] || return 1
    done <<< "$deps"
  }
  minimax_h3_compile_one() {
    set +e
    local src="$1" obj="$2" log="$3"
    rm -f "$obj.d.tmp" "$obj.tmp" "$obj.stamp.tmp" "$obj.stamp" &&
      icpx "${MINIMAX_H3_FLAGS[@]}" "${MINIMAX_H3_INCLUDE_FLAGS[@]}" ${B70_CFLAGS:-} -MMD -MF "$obj.d.tmp" -MQ "$obj" -c "$src" -o "$obj.tmp" > "$log" 2>&1 &&
      [ -s "$obj.tmp" ] && [ -s "$obj.d.tmp" ] &&
      mv -f "$obj.tmp" "$obj" &&
      mv -f "$obj.d.tmp" "$obj.d" &&
      minimax_h3_stamp "$src" "$obj" > "$obj.stamp.tmp" &&
      mv -f "$obj.stamp.tmp" "$obj.stamp"
    local rc=$?
    if [ "$rc" -ne 0 ]; then rm -f "$obj.tmp" "$obj.d.tmp" "$obj.stamp.tmp"; fi
    echo "$rc" > "$log.rc"
  }

  echo "==> Building standalone arcane_minimax_h3 -> $MINIMAX_H3_OUT ($SYCL_TARGETS, per_kernel split, jobs=$COMPILE_JOBS)..."
  MINIMAX_H3_SOURCES=(
    "$MINIMAX_H3_SRC_DIR/minimax_h3_dit_tu.cpp"
    "$MINIMAX_H3_SRC_DIR/minimax_h3_pipeline_tu.cpp"
    "$MINIMAX_H3_SRC_DIR/minimax_h3_te_tu.cpp"
    "$MINIMAX_H3_SRC_DIR/minimax_h3_video_vae_tu.cpp"
    "$MINIMAX_H3_SRC_DIR/minimax_h3_audio_vae_tu.cpp"
    "$MINIMAX_H3_MAIN_SRC"
  )
  MINIMAX_H3_OBJS=()
  MINIMAX_H3_STARTED=()
  for src in "${MINIMAX_H3_SOURCES[@]}"; do
    if [ ! -f "$src" ]; then
      echo "ERROR: missing MiniMax-H3 source $src" >&2
      exit 1
    fi
    obj="$MINIMAX_H3_OBJ_DIR/$(basename "${src%.cpp}").o"
    MINIMAX_H3_OBJS+=("$obj")
    if minimax_h3_is_fresh "$src" "$obj"; then
      echo "==> Reusing cached $(basename "$obj") (MiniMax-H3)"
      continue
    fi
    while [ "$(jobs -rp | wc -l)" -ge "$COMPILE_JOBS" ]; do wait -n || true; done
    echo "==> Compiling MiniMax-H3 $(basename "$src") -> $(basename "$obj")..."
    rm -f "$MINIMAX_H3_LOG_DIR/$(basename "${obj%.o}").log.rc"
    minimax_h3_compile_one "$src" "$obj" "$MINIMAX_H3_LOG_DIR/$(basename "${obj%.o}").log" &
    MINIMAX_H3_STARTED+=("$(basename "${obj%.o}")")
  done
  wait
  minimax_h3_fail=0
  for name in ${MINIMAX_H3_STARTED[@]+"${MINIMAX_H3_STARTED[@]}"}; do
    log="$MINIMAX_H3_LOG_DIR/$name.log"
    grep -vE "Compilation from IR|Build succeeded|^$" "$log" || true
    rc=$(cat "$log.rc" 2>/dev/null || echo 1)
    [[ "$rc" =~ ^[0-9]+$ ]] || rc=1
    if [ "$rc" -ne 0 ]; then
      echo "ERROR: MiniMax-H3 compilation failed for $name (exit $rc; log: $log)" >&2
      minimax_h3_fail="$rc"
    fi
  done
  [ "$minimax_h3_fail" -eq 0 ] || exit "$minimax_h3_fail"

  MINIMAX_H3_TMP="$MINIMAX_H3_OUT.tmp.$$"
  trap 'rm -f "$MINIMAX_H3_TMP"' EXIT
  rm -f "$MINIMAX_H3_TMP"
  set +e
  icpx "${MINIMAX_H3_FLAGS[@]}" ${B70_CFLAGS:-} \
    -fsycl-max-parallel-link-jobs="$LINK_JOBS" \
    '-Wl,-rpath,$ORIGIN/../lib' \
    "${MINIMAX_H3_OBJS[@]}" -ldl -o "$MINIMAX_H3_TMP" 2>&1 \
    | grep -vE "Compilation from IR|Build succeeded|^$"
  minimax_h3_link_rc=${PIPESTATUS[0]}
  set -e
  if [ "$minimax_h3_link_rc" -ne 0 ]; then
    rm -f "$MINIMAX_H3_TMP"
    echo "ERROR: arcane_minimax_h3 link failed (exit $minimax_h3_link_rc)" >&2
    exit "$minimax_h3_link_rc"
  fi
  if [ ! -s "$MINIMAX_H3_TMP" ] || [ ! -x "$MINIMAX_H3_TMP" ]; then
    rm -f "$MINIMAX_H3_TMP"
    echo "ERROR: link produced no executable for $MINIMAX_H3_OUT" >&2
    exit 1
  fi
  mv -f "$MINIMAX_H3_TMP" "$MINIMAX_H3_OUT"
  (cd "$HERE" && LC_ALL=C find include/kernels/video src/models/minimax_h3_* tools/arcane_minimax_h3.cpp -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | awk '{print $1}' > "$MINIMAX_H3_OUT.src_sha256")
  trap - EXIT
  ls -lh "$MINIMAX_H3_OUT"
fi
ls -lh "$OUT"
echo "Built unified Arcane ($OUT) successfully."
