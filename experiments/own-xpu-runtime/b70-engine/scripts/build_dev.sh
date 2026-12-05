#!/usr/bin/env bash
# build_dev.sh [out_path] — Fast ~15-25s JIT (spir64) dev build of Arcane (no Inkling2, no AOT ocloc).
# Use SYCL_CACHE_PERSISTENT=1 at runtime so Level Zero caches only the ~30 kernels launched.
# Always run scripts/build.sh (full AOT intel_gpu_bmg_g31 + .ze_info/spill audit) as the merge gate!
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$HERE/build/arcane_dev}"
mkdir -p "$(dirname "$OUT")"

set +u
if [ "${SETVARS_COMPLETED:-0}" != "1" ]; then
  source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1
fi
set -u

echo "==> [dev JIT] Building $OUT (-fsycl-targets=spir64 -DB70_NO_INKLING -Wall -Wextra)..."
t0=$(date +%s)
icpx -fsycl -O2 -std=c++20 \
  -Wall -Wextra \
  -fp-model=precise -ffp-contract=off \
  -foffload-fp32-prec-div -foffload-fp32-prec-sqrt \
  -Wno-overriding-option \
  -DB70_NO_INKLING \
  -fsycl-targets=spir64 \
  ${B70_CFLAGS:-} \
  "$HERE/tools/b70_engine.cpp" -o "$OUT"
t1=$(date +%s)
ls -lh "$OUT"
echo "Built Arcane dev JIT ($OUT) in $((t1 - t0))s."
