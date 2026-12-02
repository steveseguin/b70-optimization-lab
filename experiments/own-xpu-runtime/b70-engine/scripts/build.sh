#!/usr/bin/env bash
# build.sh [out_path] — Compile universal multi-architecture Xe2 SYCL b70_engine for Intel Arc Pro B70.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-/tmp/b70-engine-build/b70_engine}"
mkdir -p "$(dirname "$OUT")"

set +u
source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1
set -u

avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
[ "$avail" -ge 5 ] || { echo "build: only $avail GiB host memory available (need >=5)" >&2; exit 3; }

if [ -z "${TMPDIR:-}" ] && [ -d /mnt/fast-ai/inkling-cache ]; then
  mkdir -p /mnt/fast-ai/inkling-cache/tmp
  export TMPDIR=/mnt/fast-ai/inkling-cache/tmp
fi

echo "==> Compiling b70_engine -> $OUT (intel_gpu_bmg_g31, strict IEEE)..."
icpx -fsycl -O2 -std=c++20 \
  -fp-model=precise -ffp-contract=off \
  -foffload-fp32-prec-div -foffload-fp32-prec-sqrt \
  -Wno-overriding-option \
  -fsycl-targets=intel_gpu_bmg_g31 \
  "$HERE/tools/b70_engine.cpp" -o "$OUT" 2>&1 \
  | grep -vE "Compilation from IR|Build succeeded|^$" || true

[ -x "$OUT" ] || { echo "ERROR: compilation failed ($OUT missing)" >&2; exit 1; }
ls -lh "$OUT"
echo "Built $OUT successfully."
