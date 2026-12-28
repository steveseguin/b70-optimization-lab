#!/usr/bin/env bash
# Build portable xe_calib for BMG-G31 (B70), BMG-G21 (B50/B60/B580) or spir64 JIT.
# AOT targets must pass arcane_zeinfo.py with 0 spills, 0 private, 0 thread_buffer (fail closed).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

TARGET="bmg_g31"
OUT="/tmp/xe_calib"
JOBS=1

usage() {
  cat <<EOF
Usage: $0 [--target bmg_g31|bmg_g21|spir64] [--out <path>] [--jobs <N>]

Env:
  B70_USE_NEO2644_OCLOC=1   Use staged NEO 26.44 ocloc + IGC (recommended for bmg_g21)
  B70_NEO2644_DIR=<dir>     Staged NEO directory (default /mnt/fast-ai/neo-26.44)
  CXX=<compiler>            SYCL compiler (default icpx)
  ARCANE_ZEINFO=<path>      Override arcane_zeinfo.py path
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target)
      [[ $# -ge 2 ]] || { echo "ERROR: --target needs a value" >&2; exit 2; }
      TARGET="$2"; shift 2 ;;
    --out)
      [[ $# -ge 2 ]] || { echo "ERROR: --out needs a value" >&2; exit 2; }
      OUT="$2"; shift 2 ;;
    --jobs|-j)
      [[ $# -ge 2 ]] || { echo "ERROR: --jobs needs a value" >&2; exit 2; }
      JOBS="$2"; shift 2 ;;
    -h|--help)
      usage; exit 0 ;;
    *)
      echo "ERROR: unknown argument '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

case "$TARGET" in
  bmg_g31) SYCL_TARGET="intel_gpu_bmg_g31" ;;
  bmg_g21) SYCL_TARGET="intel_gpu_bmg_g21" ;;
  spir64)  SYCL_TARGET="spir64" ;;
  *) echo "ERROR: --target must be bmg_g31, bmg_g21 or spir64 (got '$TARGET')" >&2; exit 2 ;;
esac

if ! [[ "$JOBS" =~ ^[0-9]+$ ]] || (( 10#$JOBS < 1 )); then
  echo "ERROR: --jobs must be a positive integer (got '$JOBS')" >&2
  exit 2
fi
JOBS=$((10#$JOBS))
export MAKEFLAGS="-j$JOBS"
export CMAKE_BUILD_PARALLEL_LEVEL="$JOBS"

# Ensure icpx is discoverable without requiring a login shell.
if ! command -v icpx >/dev/null 2>&1 && [[ -x /opt/intel/oneapi/compiler/latest/bin/icpx ]]; then
  export PATH="/opt/intel/oneapi/compiler/latest/bin:$PATH"
fi
CXX_BIN="${CXX:-icpx}"
if ! command -v "$CXX_BIN" >/dev/null 2>&1; then
  echo "ERROR: SYCL compiler '$CXX_BIN' not found on PATH (and /opt/intel/oneapi/compiler/latest/bin/icpx missing)" >&2
  exit 1
fi

# Keep compiler scratch off RAM-backed tmpfs when the fast disk is available.
if [[ -z "${TMPDIR:-}" && -d /mnt/fast-ai && -w /mnt/fast-ai ]]; then
  mkdir -p /mnt/fast-ai/arcane-cache/tmp 2>/dev/null || true
  if [[ -d /mnt/fast-ai/arcane-cache/tmp && -w /mnt/fast-ai/arcane-cache/tmp ]]; then
    export TMPDIR=/mnt/fast-ai/arcane-cache/tmp
  fi
fi

OUT_DIR="$(dirname "$OUT")"
mkdir -p "$OUT_DIR"
TMP_OUT="${OUT}.build.$$"
ZEINFO_TMP="${TMP_OUT}.zeinfo.json"
BUILD_LOG="${TMP_OUT}.build.log"
OCLOC_WRAP_DIR=""
cleanup() {
  rm -f "$TMP_OUT" "$ZEINFO_TMP" "$BUILD_LOG"
  if [[ -n "$OCLOC_WRAP_DIR" && -d "$OCLOC_WRAP_DIR" ]]; then
    rm -rf "$OCLOC_WRAP_DIR"
  fi
}
trap cleanup EXIT

# NEO 26.44 staged ocloc + IGC 2.43.9 (paths under $NEO_DIR/root/usr/...).
NEO_OCLOC_ACTIVE=0
if [[ "$TARGET" != spir64 && "${B70_USE_NEO2644_OCLOC:-0}" == "1" ]]; then
  NEO_DIR="${B70_NEO2644_DIR:-/mnt/fast-ai/neo-26.44}"
  NEO_LIB_LOCAL="$NEO_DIR/root/usr/local/lib"
  NEO_LIB_SYS="$NEO_DIR/root/usr/lib/x86_64-linux-gnu"
  if [[ ! -x "$NEO_DIR/bin/ocloc" ]]; then
    echo "ERROR: B70_USE_NEO2644_OCLOC=1 but $NEO_DIR/bin/ocloc is not executable" >&2
    exit 1
  fi
  if [[ ! -d "$NEO_LIB_LOCAL" || ! -d "$NEO_LIB_SYS" ]]; then
    echo "ERROR: B70_USE_NEO2644_OCLOC=1 but NEO lib dirs missing ($NEO_LIB_LOCAL or $NEO_LIB_SYS)" >&2
    exit 1
  fi
  # Scope NEO LD_LIBRARY_PATH to ocloc only via a PATH wrapper, so icpx host tools
  # (clang, linkers, etc.) never load staged NEO shared libraries.
  OCLOC_WRAP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/xe-calib-ocloc.XXXXXX")"
  {
    printf '#!/usr/bin/env bash\n'
    printf 'export LD_LIBRARY_PATH=%q${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\n' "$NEO_LIB_LOCAL:$NEO_LIB_SYS"
    printf 'exec %q "$@"\n' "$NEO_DIR/bin/ocloc"
  } > "$OCLOC_WRAP_DIR/ocloc"
  chmod +x "$OCLOC_WRAP_DIR/ocloc"
  export PATH="$OCLOC_WRAP_DIR:$NEO_DIR/bin:$PATH"
  NEO_OCLOC_ACTIVE=1
fi

if [[ "$TARGET" != spir64 ]]; then
  OCLOC_BIN="$(command -v ocloc || true)"
  [[ -n "$OCLOC_BIN" ]] || { echo "ERROR: ocloc not found on PATH (icpx AOT link requires ocloc)" >&2; exit 1; }
  echo "==> ocloc: $OCLOC_BIN"
  if ! OCLOC_VERSION_OUT="$(ocloc --version 2>&1)"; then
    echo "ERROR: ocloc --version failed: $OCLOC_VERSION_OUT" >&2
    exit 1
  fi
  printf '%s\n' "$OCLOC_VERSION_OUT"
  if printf '%s\n' "$OCLOC_VERSION_OUT" | grep -E 'Spill memory used|spilled around' >/dev/null; then
    echo "ERROR: ocloc output reports spill memory usage" >&2
    exit 1
  fi
  if [[ "$NEO_OCLOC_ACTIVE" == "1" ]]; then
    if [[ "$OCLOC_BIN" != "$OCLOC_WRAP_DIR/ocloc" ]]; then
      echo "ERROR: resolved ocloc '$OCLOC_BIN' is not the staged NEO wrapper" >&2
      exit 1
    fi
    if ! [[ "$OCLOC_VERSION_OUT" =~ (^|[[:space:]])26\.44(\.|[[:space:]]|$) ]]; then
      echo "ERROR: B70_USE_NEO2644_OCLOC=1 requires ocloc version 26.44*, got: $OCLOC_VERSION_OUT" >&2
      exit 1
    fi
  fi
fi

FLAGS=(
  -fsycl -O2 -std=c++20
  -Wall -Wextra -Werror
  -fp-model=precise -ffp-contract=off
  -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
  -Wno-overriding-option
  "-DXE_CALIB_TARGET=\"$TARGET\""
  "-fsycl-targets=$SYCL_TARGET"
)

echo "==> Compiling xe_calib ($TARGET, jobs=$JOBS) -> $OUT"
printf '  %q ' "$CXX_BIN" "${FLAGS[@]}" "$SCRIPT_DIR/xe_calib.cpp" -o "$TMP_OUT"
printf '\n'
if ! "$CXX_BIN" "${FLAGS[@]}" "$SCRIPT_DIR/xe_calib.cpp" -o "$TMP_OUT" >"$BUILD_LOG" 2>&1; then
  cat "$BUILD_LOG" >&2
  echo "ERROR: icpx compilation failed" >&2
  exit 1
fi
cat "$BUILD_LOG"
if grep -E 'Spill memory used|spilled around' "$BUILD_LOG" >/dev/null; then
  echo "ERROR: icpx/ocloc combined output reported spill memory usage ('Spill memory used' or 'spilled around')" >&2
  exit 1
fi

if [[ "$TARGET" != spir64 ]]; then
  ZEINFO="${ARCANE_ZEINFO:-$REPO_ROOT/arcane/tests/arcane_zeinfo.py}"
  [[ -f "$ZEINFO" ]] || { echo "ERROR: arcane_zeinfo.py not found at $ZEINFO" >&2; exit 1; }
  if ! python3 "$ZEINFO" "$TMP_OUT" > "$ZEINFO_TMP"; then
    echo "ERROR: arcane_zeinfo.py failed on $TMP_OUT" >&2
    exit 1
  fi
  python3 - "$ZEINFO_TMP" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as fh:
    report = json.load(fh)
image_count = report.get("image_count", report.get("images"))
kernel_count = report.get("kernel_count", report.get("kernels"))
if type(image_count) is not int or image_count <= 0:
    raise SystemExit(f"FAIL: arcane_zeinfo image count must be positive int, got {image_count!r}")
if type(kernel_count) is not int or kernel_count <= 0:
    raise SystemExit(f"FAIL: arcane_zeinfo kernel count must be positive int, got {kernel_count!r}")
for name in ("spills", "private_kernels", "thread_buffer_kernels"):
    val = report.get(name)
    if type(val) is not int or val != 0:
        raise SystemExit(f"FAIL: arcane_zeinfo {name} must be exact integer 0, got {val!r}")
print(f"==> .ze_info gate: images={image_count} kernels={kernel_count} "
      f"spills=0 private=0 thread_buffer=0")
PY
  cp "$ZEINFO_TMP" "${OUT}.zeinfo.json"
fi

mv -f "$TMP_OUT" "$OUT"
chmod +x "$OUT"
echo "==> Built $OUT"
