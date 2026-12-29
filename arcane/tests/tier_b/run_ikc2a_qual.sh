#!/usr/bin/env bash
# SPDX-License-Identifier: MIT-0
# Wave-IKC2A orchestration: Tier B Q8P facade + all-48 ESIMD .zebin + Tier A / Tier B real-weight runners.
# Modeled on run_tier_b_g4.sh (Blueprint G4).
#
#   run_ikc2a_qual.sh
#
# Static/build part (all into $OUT):
#   1. libarcane_tier_b_q8p.so from arcane_tier_b_q8p.cpp (g++), ldd -r free of libsycl, libur_ and libze_loader.
#   2. tier_b_q8p_free_funcs.cpp with -fsycl-device-code-split=off -DTIER_B_Q8P_ALL_VARIANTS through
#      sycl-post-link (-save-offload-code) -> ocloc bmg_g31 -> all48.zebin; spill-check --require-zero-all
#      and clean combined ocloc stdout+stderr log (zero spill reports, zero errors).
#   3. tier_b_q8p_qual_runner (g++, -larcane_tier_b_q8p -lze_loader), ldd -r free of libsycl (and libur_).
#   4. tier_a_q8p_qual_runner (icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31), spill-check --require-zero-all.
# GPU part (only after every build/static gate above passes):
#   Tier A runner then Tier B runner, each solo on BDF (default 0000:43:00.0), with kernel-log fault
#   monitoring from before the first driver call. Any GPU fault or failed run aborts before the next launch;
#   the run passes only with TOTAL_NEW_GPU_FAULTS=0 and both runners exiting 0.
#
# Environment overrides:
#   OUT   (or IKC2A_OUT)   output directory     (default /tmp/ikc2a_qual)
#   BDF   (or IKC2A_BDF)   PCI address          (default 0000:43:00.0)
#   GGUF  (or IKC2A_GGUF)  Qwen3.5-9B Q8_0 GGUF (default /mnt/raid-models/.../Qwen3.5-9B-Q8_0.gguf)
#   ITERS                  burst size           (default 200)
#   REPS                   repetitions          (default 15)
#   B70_LOCKS              per-card lock dir    (default /tmp/b70-card-locks)
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TESTS=$(dirname "$HERE")
ARCANE=$(dirname "$TESTS")

FACADE=$ARCANE/src/tier_b/arcane_tier_b_q8p.cpp
FREE_FUNCS=$ARCANE/src/tier_b/tier_b_q8p_free_funcs.cpp
TIER_B_RUNNER_SRC=$HERE/tier_b_q8p_qual_runner.cpp
TIER_A_RUNNER_SRC=$HERE/tier_a_q8p_qual_runner.cpp
GATE=$TESTS/arcane_kernel_gate.py

OUT=${IKC2A_OUT:-${OUT:-/tmp/ikc2a_qual}}
BDF=${IKC2A_BDF:-0000:43:00.0}
GGUF=${IKC2A_GGUF:-/mnt/raid-models/models/nvme-offload-20261108/qwen35-9b-q8-gguf/Qwen3.5-9B-Q8_0.gguf}
LOCKS=${B70_LOCKS:-/tmp/b70-card-locks}
ITERS=${ITERS:-200}
REPS=${REPS:-15}
DEVICE=bmg_g31

# GPU fault signatures of the xe driver, matched against lower-case kernel messages.
FAULT_RE='fault response|cat error|engine reset|queue reset|gt[0-9]*:? *(trying )?reset|timed ?out job'
FAULT_RE+='|job[ _]timed ?out|gpu hang|core ?dump|wedged'

say() { printf '==> %s\n' "$*"; }
die() { printf 'run_ikc2a_qual: %s\n' "$*" >&2; exit 1; }

BDF=${BDF,,}
[[ $BDF =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]$ ]] || die "BDF '$BDF' is not a PCI address like 0000:43:00.0"
[[ $ITERS =~ ^[1-9][0-9]*$ && $REPS =~ ^[1-9][0-9]*$ ]] || die "ITERS and REPS must be positive integers"

# A function, so setvars.sh does not see this script's arguments. Sources setvars.sh --force; on bash 5.3 the
# upstream "(return 0)" subshell probe fails with rc=255 before touching the environment, so fall back to sourcing
# the same setvars.sh --force in dash and importing its environment.
load_oneapi() {
    set +eu
    if ! source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; then
        local env_blob kv
        env_blob=$(mktemp)
        if ! SETVARS_ARGS=--force dash -c '. /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 && exec env -0' > "$env_blob"; then
            rm -f "$env_blob"
            printf 'run_ikc2a_qual: oneAPI setvars.sh dash fallback failed\n' >&2
            exit 1
        fi
        while IFS= read -r -d '' kv; do
            case $kv in PWD=*|OLDPWD=*|SHLVL=*) ;; *) export "$kv" ;; esac
        done < "$env_blob"
        rm -f "$env_blob"
    fi
    set -eu
    if command -v icpx >/dev/null 2>&1; then
        # sycl-post-link and llvm-spirv live in <compiler>/bin/compiler.
        export PATH="$(dirname "$(command -v icpx)")/compiler:$PATH"
    fi
}
load_oneapi

for tool in python3 g++ gcc ldd flock timeout journalctl icpx ocloc sycl-post-link dash; do
    command -v "$tool" >/dev/null || die "$tool not found"
done
for f in "$FACADE" "$FREE_FUNCS" "$GATE" "$GGUF"; do
    [ -f "$f" ] || die "missing required file: $f"
done
[ -e "/sys/bus/pci/drivers/xe/$BDF" ] || die "the xe driver has no device at $BDF"

WORK=$OUT/work
RUNS=$WORK/runs

# ---- locks, before anything is removed or written ----------------------------------------------
mkdir -p "$OUT" "$LOCKS"
exec 8> "$OUT/.run_ikc2a_qual.lock"
flock -n 8 || die "another run is using $OUT"

# The lab numbers cards in PCI order among xe-bound cards.
card_number() {
    local path n=0
    for path in /sys/bus/pci/drivers/xe/????:??:??.?; do
        [ -e "$path" ] || continue
        if [ "${path##*/}" = "$BDF" ]; then echo "$n"; return 0; fi
        n=$((n + 1))
    done
    return 1
}
CARD=$(card_number) || die "no xe card number for $BDF"
exec 9> "$LOCKS/card$CARD.lock"
flock -n 9 || die "SKIPPED: card $CARD ($BDF) is locked by another job"

rm -rf "$WORK"
mkdir -p "$RUNS" "$WORK/offload"

RUNNER_PID= WATCHER_PID=
cleanup() {
    local rc=$?
    trap - EXIT
    trap '' INT TERM HUP
    for pid in "$RUNNER_PID" "$WATCHER_PID"; do
        [ -z "$pid" ] || kill -TERM "$pid" 2>/dev/null || true
    done
    for pid in "$RUNNER_PID" "$WATCHER_PID"; do
        [ -z "$pid" ] || wait "$pid" 2>/dev/null || true
    done
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

ICPX_VERSION=$(icpx --version | head -n 1)
OCLOC_VERSION=$(ocloc --version 2>&1 | tail -n 1)
say "$ICPX_VERSION; ocloc $OCLOC_VERSION; card $CARD $BDF; OUT=$OUT"

# ---- compile flags and helpers -----------------------------------------------------------------
HOST=(-O2 -std=c++20 -ffp-contract=off)
INCLUDES=(-I"$ARCANE/include" -I"$ARCANE/include/tier_b" -I"$ARCANE/include/loaders" -I"$ARCANE/include/runtime")
FP=(-fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
SYCL=(-fsycl -O2 -std=c++20 -Wall -Wextra -Werror -Wno-deprecated-declarations -Wno-overriding-option "${FP[@]}")
# Keep every declared parameter, so argument indices follow the source.
FREE=(-fsycl -O2 -std=c++20 -Wall -Wextra -Werror -Wno-overriding-option "${FP[@]}" -fno-sycl-dead-args-optimization)
OCLOC_OPTIONS=-ze-fp32-correctly-rounded-divide-sqrt

# no_sycl <pattern> <elf>: every symbol resolves (ldd -r) and no library matching <pattern> is in the dependency tree.
no_sycl() {
    local pattern=$1 file=$2 ldd_out bad rc=0
    ldd_out=$(ldd -r "$file" 2>&1) || { printf '%s\nldd failed\n' "$ldd_out"; return 1; }
    printf '%s\n' "$ldd_out"
    bad=$(grep -E "$pattern" <<< "$ldd_out") || rc=$?
    if [ "$rc" -eq 1 ]; then return 0; fi
    printf 'refused:\n%s\n' "$bad"
    return 1
}

check_spill_json() {  # check_spill_json <json> <all48|runner>
    python3 -B - "$1" "$2" << 'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as fh:
    report = json.load(fh)
ok = report.get("ok") is True and not report.get("ocloc_nonzero_spills")
if sys.argv[2] == "all48":
    ok = ok and not report.get("ocloc_spill_matches") and report.get("zeinfo", {}).get("spills") == 0
if not ok:
    print(json.dumps({k: v for k, v in report.items() if k != "zeinfo"}, indent=2), file=sys.stderr)
raise SystemExit(0 if ok else 1)
PY
}

# ---- 1. Tier B facade library (no SYCL, no Level Zero loader link) -------------------------------
say "building libarcane_tier_b_q8p.so"
g++ -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off "${INCLUDES[@]}" -fPIC -shared -fvisibility=hidden \
    -Wl,--no-undefined -Wl,-soname,libarcane_tier_b_q8p.so "$FACADE" -o "$OUT/libarcane_tier_b_q8p.so" -ldl \
    > "$WORK/facade_build.log" 2>&1 || { tail -n 40 "$WORK/facade_build.log" >&2; die "facade build failed"; }
no_sycl 'not found|undefined symbol|libsycl|libur_|libze_loader' "$OUT/libarcane_tier_b_q8p.so" \
    > "$WORK/facade_ldd.txt" || { cat "$WORK/facade_ldd.txt" >&2; die "facade ldd -r gate failed"; }
say "facade ldd -r clean (zero libsycl / libur_ / libze_loader)"

# ---- 2. All-48 ESIMD free functions -> sycl-post-link -> ocloc -> $OUT/all48.zebin ----------------
say "building tier_b_q8p_free_funcs.cpp (-fsycl-device-code-split=off -DTIER_B_Q8P_ALL_VARIANTS) through sycl-post-link"
icpx "${FREE[@]}" "${INCLUDES[@]}" -fsycl-device-code-split=off -DTIER_B_Q8P_ALL_VARIANTS \
    -fsycl-targets=spir64 -fPIC -shared -save-offload-code="$WORK/offload" "$FREE_FUNCS" \
    -o "$WORK/offload.so" > "$WORK/postlink.log" 2>&1 || {
    tail -n 60 "$WORK/postlink.log" >&2
    die "icpx / sycl-post-link rejected tier_b_q8p_free_funcs.cpp"
}

FOUND=()
while IFS= read -r -d '' f; do
    if grep -aq '__sycl_kernel_arcane_tb_' "$f"; then FOUND+=("$f"); fi
done < <(find "$WORK/offload" -type f -name '*.spv' -print0 | sort -z)
[ ${#FOUND[@]} -eq 1 ] || die "${#FOUND[@]} post-link SPIR-V images hold Q8P kernels, expected 1 (-fsycl-device-code-split=off)"
cp "${FOUND[0]}" "$WORK/all48.spv"

say "ocloc compile -device $DEVICE -> $OUT/all48.zebin"
rm -f "$OUT/all48.zebin" "$OUT/all48.zebin.bin"
ocloc compile -spirv_input -file "$WORK/all48.spv" -device "$DEVICE" -output "$OUT/all48.zebin" \
    -output_no_suffix -options "$OCLOC_OPTIONS" > "$WORK/ocloc_all48.log" 2>&1 || {
    cat "$WORK/ocloc_all48.log" >&2
    die "ocloc rejected the all48 SPIR-V image"
}
if [ -f "$OUT/all48.zebin.bin" ]; then mv "$OUT/all48.zebin.bin" "$OUT/all48.zebin"; fi
[ -s "$OUT/all48.zebin" ] || die "ocloc did not produce a non-empty $OUT/all48.zebin"

python3 -B "$GATE" spill-check "$OUT/all48.zebin" --require-zero-all \
    --ocloc-log "$WORK/ocloc_all48.log" --ocloc-exit 0 > "$WORK/all48_spill.json" || {
    cat "$WORK/all48_spill.json" >&2
    die "all48.zebin spill-check failed"
}
check_spill_json "$WORK/all48_spill.json" all48 || die "all48.zebin spill/ocloc log not clean"
python3 -B - "$OUT/all48.zebin" << 'PY' || die "all48.zebin does not hold exactly 48 free-function kernels"
import re
import sys

with open(sys.argv[1], "rb") as fh:
    names = set(re.findall(rb"__sycl_kernel_[A-Za-z0-9_]+", fh.read()))
print(f"all48.zebin distinct __sycl_kernel_* names: {len(names)}")
raise SystemExit(0 if len(names) == 48 else 1)
PY

# ---- 3. Tier B runner (no SYCL) and Tier A runner (SYCL AOT) --------------------------------------
[ -f "$TIER_B_RUNNER_SRC" ] || die "missing $TIER_B_RUNNER_SRC"
[ -f "$TIER_A_RUNNER_SRC" ] || die "missing $TIER_A_RUNNER_SRC"

say "building tier_b_q8p_qual_runner"
g++ "${HOST[@]}" -Wall -Wextra -Werror "${INCLUDES[@]}" "$TIER_B_RUNNER_SRC" -o "$OUT/tier_b_q8p_qual_runner" \
    -L"$OUT" -larcane_tier_b_q8p -lze_loader -Wl,-rpath,'$ORIGIN' > "$WORK/tier_b_runner_build.log" 2>&1 || {
    tail -n 40 "$WORK/tier_b_runner_build.log" >&2
    die "Tier B runner build failed"
}
no_sycl 'not found|undefined symbol|libsycl|libur_' "$OUT/tier_b_q8p_qual_runner" > "$WORK/tier_b_ldd.txt" || {
    cat "$WORK/tier_b_ldd.txt" >&2
    die "Tier B runner ldd -r found libsycl/libur_ or unresolved symbols"
}
grep -q 'libze_loader\.so\.1' "$WORK/tier_b_ldd.txt" || die "Tier B runner does not link libze_loader.so.1"
say "tier_b_q8p_qual_runner ldd -r clean (zero libsycl, links libze_loader)"

say "building tier_a_q8p_qual_runner (icpx -fsycl -fsycl-targets=intel_gpu_$DEVICE)"
icpx "${SYCL[@]}" -fsycl-targets=intel_gpu_$DEVICE "${INCLUDES[@]}" "$TIER_A_RUNNER_SRC" \
    -o "$OUT/tier_a_q8p_qual_runner" > "$WORK/tier_a_build.log" 2>&1 || {
    tail -n 60 "$WORK/tier_a_build.log" >&2
    die "Tier A runner build failed"
}
python3 -B "$GATE" spill-check "$OUT/tier_a_q8p_qual_runner" --require-zero-all \
    --ocloc-log "$WORK/tier_a_build.log" --ocloc-exit 0 > "$WORK/tier_a_spill.json" || {
    cat "$WORK/tier_a_spill.json" >&2
    die "Tier A runner spill-check failed"
}
check_spill_json "$WORK/tier_a_spill.json" runner || die "Tier A runner spill/ocloc log not clean"
say "all build and static spill/link gates passed"

# ---- kernel log fault monitoring ----------------------------------------------------------------
# fault_lines: from kernel messages on stdin, those that report a fault of this card or of no named card.
fault_lines() {
    local line lower cards
    while IFS= read -r line; do
        lower=${line,,}
        [[ $lower =~ $FAULT_RE ]] || continue
        if [[ $lower == *"coredump has been deleted"* ]]; then continue; fi
        cards=$(grep -oE '[0-9a-f]{4,}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]+' <<< "$lower" || true)
        if [ -n "$cards" ]; then
            grep -Fxq "$BDF" <<< "$cards" || continue
        else
            [[ $lower =~ (^|[^a-z0-9])(xe|drm|guc|gpu)([^a-z0-9]|$) ]] || continue
        fi
        printf '%s\n' "$line"
    done
    return 0
}
new_faults() {
    local log
    log=$(timeout --kill-after=2 5 journalctl -k --after-cursor="$INITIAL_CURSOR" --no-pager -q -o cat 2>/dev/null) || return 2
    fault_lines <<< "$log"
}
update_fault_count() {
    local faults
    faults=$(new_faults) || die "cannot read the kernel log"
    TOTAL_NEW_GPU_FAULTS=0
    if [ -n "$faults" ]; then
        TOTAL_NEW_GPU_FAULTS=$(sort -u <<< "$faults" | wc -l)
        sort -u <<< "$faults" > "$WORK/gpu_faults.txt"
    fi
}
watch_faults() {
    local faults
    while kill -0 "$1" 2>/dev/null; do
        if ! faults=$(new_faults) || [ -n "$faults" ]; then
            kill -TERM "$1" 2>/dev/null || true
            printf '%s\n' "${faults:-cannot read the kernel log during the run}" >&2
            return 2
        fi
        sleep 0.2
    done
}
run_watched() {  # run_watched <seconds> <command...>
    local secs=$1 rc=0
    shift
    timeout --kill-after=5 "$secs" "$@" 8>&- 9>&- &
    RUNNER_PID=$!
    watch_faults "$RUNNER_PID" 8>&- 9>&- &
    WATCHER_PID=$!
    wait "$RUNNER_PID" || rc=$?
    RUNNER_PID=
    wait "$WATCHER_PID" || { [ "$rc" -ne 0 ] || rc=2; }
    WATCHER_PID=
    return "$rc"
}
stop_on_fault() {  # stop_on_fault <phase> <rc>: fail and exit if any new fault or an abnormal exit
    local phase=$1 rc=$2
    sleep 1  # let a late fault reach the kernel log
    update_fault_count
    if [ "$TOTAL_NEW_GPU_FAULTS" -ne 0 ]; then
        cat "$WORK/gpu_faults.txt" >&2
        printf 'TOTAL_NEW_GPU_FAULTS=%s\n' "$TOTAL_NEW_GPU_FAULTS" >&2
        die "GPU fault detected during $phase; aborting all remaining launches"
    fi
    if [ "$rc" -ne 0 ]; then
        printf 'TOTAL_NEW_GPU_FAULTS=%s\n' "$TOTAL_NEW_GPU_FAULTS"
        die "$phase runner exited with code $rc (see $RUNS/$phase.log)"
    fi
}

[ -n "$(timeout --kill-after=2 5 journalctl -k -n 1 --no-pager -q 2>/dev/null)" ] ||
    die "cannot read the kernel log, so GPU faults could not be seen"
INITIAL_CURSOR=$(timeout --kill-after=2 5 journalctl -k -n 0 --show-cursor --no-pager 2>/dev/null | sed -n 's/^-- cursor: //p') || INITIAL_CURSOR=
[ -n "$INITIAL_CURSOR" ] || die "the kernel log gives no cursor, so GPU faults could not be told from older ones"
TOTAL_NEW_GPU_FAULTS=0

# ---- GPU runs: spec §4.4 order (Tier A first, Tier B x2, Tier A last), each solo on BDF --------
unset ZE_AFFINITY_MASK ONEAPI_DEVICE_SELECTOR
export B70_PROF=0

run_tier_a() {
    local tag=$1 rc=0
    say "running $tag (tier_a_q8p_qual_runner) solo on $BDF against $(basename "$GGUF")"
    run_watched 1800 "$OUT/tier_a_q8p_qual_runner" --gguf "$GGUF" --out-json "$RUNS/$tag.json" \
        --bdf "$BDF" --iters "$ITERS" --reps "$REPS" > "$RUNS/$tag.log" 2>&1 || rc=$?
    tail -n 20 "$RUNS/$tag.log"
    stop_on_fault "$tag" "$rc"
    [ -s "$RUNS/$tag.json" ] || die "$tag did not write $RUNS/$tag.json"
}

run_tier_b() {
    local tag=$1 rc=0
    say "running $tag (tier_b_q8p_qual_runner) solo on $BDF against $(basename "$GGUF")"
    run_watched 1800 "$OUT/tier_b_q8p_qual_runner" --gguf "$GGUF" --zebin "$OUT/all48.zebin" \
        --out-json "$RUNS/$tag.json" --bdf "$BDF" --iters "$ITERS" --reps "$REPS" > "$RUNS/$tag.log" 2>&1 || rc=$?
    tail -n 20 "$RUNS/$tag.log"
    stop_on_fault "$tag" "$rc"
    [ -s "$RUNS/$tag.json" ] || die "$tag did not write $RUNS/$tag.json"
}

run_tier_a tier_a_1
run_tier_b tier_b_1
run_tier_b tier_b_2
run_tier_a tier_a_2

# Convenience symlinks to primary runs for downstream scripts.
ln -sf tier_a_1.json "$RUNS/tier_a.json"
ln -sf tier_b_1.json "$RUNS/tier_b.json"

say "verifying cross-tier ok/teardown_ok, GGUF tensor hashes, and bit-exact output_fnv1a64 across all 4 runs"
python3 -B - "$RUNS/tier_a_1.json" "$RUNS/tier_b_1.json" "$RUNS/tier_b_2.json" "$RUNS/tier_a_2.json" << 'PY' || die "cross-tier equality / JSON integrity gate failed"
import json
import sys

SHARED_OPS = {"q8_planar_gemm", "rms_norm_q8_planar_qkv"}
paths = sys.argv[1:]
docs = []
for p in paths:
    with open(p, encoding="utf-8") as fh:
        d = json.load(fh)
    if d.get("ok") is not True or d.get("teardown_ok") is not True:
        raise SystemExit(f"FAIL {p}: ok={d.get('ok')} teardown_ok={d.get('teardown_ok')}")
    docs.append((p, d))

def tensors(d):
    return [(t["name"], t["k"], t["rows"], t["offset"], t["fnv1a64"]) for t in d["gguf"]["tensors"]]

def shared_hashes(d):
    out = {}
    for a in d["accuracy"]:
        if a["op"] in SHARED_OPS:
            key = (a["op"], a["projection"], a["domain"], a["m"], a["n"])
            if key in out:
                raise SystemExit(f"duplicate accuracy key {key}")
            out[key] = a["output_fnv1a64"]
    return out

ref_path, ref = docs[0]
ref_tensors = tensors(ref)
ref_hashes = shared_hashes(ref)
if len(ref_hashes) != 12:
    raise SystemExit(f"FAIL {ref_path}: expected 12 shared accuracy entries, got {len(ref_hashes)}")

for p, d in docs[1:]:
    if tensors(d) != ref_tensors:
        raise SystemExit(f"FAIL {p}: gguf.tensors differ from {ref_path}")
    got = shared_hashes(d)
    if got != ref_hashes:
        diffs = [k for k in sorted(set(got) | set(ref_hashes)) if got.get(k) != ref_hashes.get(k)]
        raise SystemExit(f"FAIL {p}: output_fnv1a64 mismatch vs {ref_path} on {diffs}")
print(f"cross-tier gate PASS: {len(docs)} runs, {len(ref_tensors)} tensor hashes, {len(ref_hashes)}/12 bit-exact output_fnv1a64")
PY

sleep 1
update_fault_count
printf 'TOTAL_NEW_GPU_FAULTS=%s\n' "$TOTAL_NEW_GPU_FAULTS"
[ "$TOTAL_NEW_GPU_FAULTS" -eq 0 ] || die "TOTAL_NEW_GPU_FAULTS=$TOTAL_NEW_GPU_FAULTS (required 0)"
say "PASS: Wave-IKC2A static gates, 4-process Tier A/B/B/A runs, and cross-tier equality on $BDF passed, TOTAL_NEW_GPU_FAULTS=0"
