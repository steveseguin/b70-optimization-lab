#!/usr/bin/env bash
# Tier B feasibility spike, end to end (docs/intel-xe-kernel-blueprint.md, section 2).
#
#   run_tier_b_spike.sh [--run-gpu | --no-gpu] [--iters N] [--reps R]
#
# Builds the free-function kernels to SPIR-V, compiles that with two ocloc releases, compares their
# argument ABI, builds both runners, then runs Tier A and Tier B on one card. --run-gpu is the default.
#
# Environment:
#   TIER_B_OUT        output directory                       (default /tmp/w52)
#   TIER_B_BDF        PCI address of the card to use         (default 0000:a3:00.0)
#   TIER_B_OCLOC22    the 26.22 ocloc                        (default /usr/bin/ocloc)
#   TIER_B_NEO44_DIR  staged 26.44 driver tree               (default /mnt/fast-ai/neo-26.44)
#   B70_LOCKS         per-card lock directory                (default /tmp/b70-card-locks)
#
# Exit code: 0 every gate passed, 1 a gate failed (see the results JSON), 2 the spike could not run.
# No GPU work starts unless every static gate passed. A compiler that demonstrably refuses the ESIMD free
# function is a recorded finding, not a failure; any other way of not getting that image fails a gate.
#
# The output directory and the card stay locked for the whole run, so take the card when it is free.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TESTS=$(dirname "$HERE")
OUT=${TIER_B_OUT:-/tmp/w52}
BDF=${TIER_B_BDF:-0000:a3:00.0}
OCLOC22=${TIER_B_OCLOC22:-/usr/bin/ocloc}
NEO44=${TIER_B_NEO44_DIR:-/mnt/fast-ai/neo-26.44}
LOCKS=${B70_LOCKS:-/tmp/b70-card-locks}
DEVICE=bmg_g31
SIMT_KERNEL=__sycl_kernel_tier_b_rms_norm_row
ESIMD_KERNEL=__sycl_kernel_tier_b_vec_scale_add
RUN_GPU=1 ITERS=200 REPS=15

# GPU fault signatures of the xe driver, matched against lower-case kernel messages.
FAULT_RE='fault response|cat error|engine reset|queue reset|gt[0-9]*:? *(trying )?reset|timed ?out job|core ?dump|wedged'

say() { printf '==> %s\n' "$*"; }
die() { printf 'run_tier_b_spike: %s\n' "$*" >&2; exit 2; }

while [ $# -gt 0 ]; do
    case $1 in
        --run-gpu) RUN_GPU=1 ;;
        --no-gpu) RUN_GPU=0 ;;
        --iters) ITERS=${2:?--iters needs a value}; shift ;;
        --reps) REPS=${2:?--reps needs a value}; shift ;;
        *) die "unknown option: $1" ;;
    esac
    shift
done

for tool in jq python3 g++ flock timeout journalctl; do
    command -v "$tool" > /dev/null || die "$tool not found"
done
BDF=${BDF,,}
[[ $BDF =~ ^[0-9a-f]{4}:[0-9a-f]{2}:[01][0-9a-f]\.[0-7]$ ]] || die "TIER_B_BDF '$BDF' is not a PCI address like 0000:03:00.0"

# A function, so that setvars.sh does not see this script's arguments.
load_oneapi() {
    set +eu
    # shellcheck disable=SC1091
    source "${ONEAPI_ROOT:-/opt/intel/oneapi}/setvars.sh" >/dev/null 2>&1
    set -eu
}
command -v icpx >/dev/null || load_oneapi
command -v icpx >/dev/null || die "icpx not found, even after setvars.sh"

WORK=$OUT/spike
RESULTS=$OUT/tier_b_spike_results.json
ESIMD_LOG=$OUT/esimd_ff_probe.log

# ---- locks, before anything is removed or written ----------------------------------------------
# Without these a second run would delete the images and results of an active one before noticing it.
mkdir -p "$OUT" "$LOCKS"
exec 8> "$OUT/.tier_b_spike.lock"
flock -n 8 || die "another run is using $OUT"

# The lab numbers cards in PCI order. The Level Zero order is checked against this before the first launch.
card_number() {
    local path n=0
    for path in /sys/bus/pci/drivers/xe/????:??:??.?; do
        [ -e "$path" ] || continue
        if [ "${path##*/}" = "$BDF" ]; then echo "$n"; return 0; fi
        n=$((n + 1))
    done
    return 1
}
if [ "$RUN_GPU" -eq 1 ]; then
    CARD=$(card_number) || die "the xe driver has no card at $BDF"
    exec 9> "$LOCKS/card$CARD.lock"
    flock -n 9 || die "SKIPPED: card $CARD ($BDF) is locked by another job"
fi

rm -rf "$WORK"
mkdir -p "$WORK/runs"
rm -f "$RESULTS" "$ESIMD_LOG"  # never leave an older run's result behind a failed one
GATES=$WORK/gates.txt
: > "$GATES"
FAILED_GATES=()
gate() {
    printf '%s\t%s\n' "$1" "$2" >> "$GATES"
    say "gate $1: $2"
    [ "$2" = pass ] || FAILED_GATES+=("$1")
}

# ---- both ocloc releases ---------------------------------------------------------------------
# Each runs with exactly its own libraries: a leaked LD_LIBRARY_PATH would silently make them the same.
ocloc22() { env -u LD_LIBRARY_PATH "$OCLOC22" "$@"; }
ocloc44() {
    env LD_LIBRARY_PATH="$NEO44/root/usr/local/lib:$NEO44/root/usr/lib/x86_64-linux-gnu" "$NEO44/bin/ocloc" "$@"
}
V22=$(ocloc22 --version 2>&1) || die "$OCLOC22 does not run: $V22"
V44=$(ocloc44 --version 2>&1) || die "$NEO44/bin/ocloc does not run: $V44"
V22=$(tail -n 1 <<< "$V22") V44=$(tail -n 1 <<< "$V44")
[[ $V22 == 26.22* ]] || die "system ocloc is '$V22', need 26.22*"
[[ $V44 == 26.44* ]] || die "staged ocloc is '$V44', need 26.44*"
[ "$V22" != "$V44" ] || die "both ocloc report $V22"
ICPX_VERSION=$(icpx --version | head -n 1)
say "$ICPX_VERSION; ocloc $V22 and $V44"

# ---- compile helpers ---------------------------------------------------------------------------
FP=(-fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt)
SYCL=(-fsycl -O2 -std=c++20 -Wall -Wextra -Werror -Wno-overriding-option "${FP[@]}")
# Keep every declared parameter, so argument indices follow the source.
FREE=("${SYCL[@]}" -fno-sycl-dead-args-optimization)
# What icpx itself passes for the precise divide and sqrt flags above.
OCLOC_OPTIONS=-ze-fp32-correctly-rounded-divide-sqrt

# to_zebin <22|44> <spv> <zebin> <log>: ocloc reports spills on stdout or stderr, so the log has both.
to_zebin() {
    rm -f "$3" "$3.bin"
    "ocloc$1" compile -spirv_input -file "$2" -device "$DEVICE" -output "$3" -output_no_suffix \
        -options "$OCLOC_OPTIONS" > "$4" 2>&1 || return 1
    if [ -f "$3.bin" ]; then mv "$3.bin" "$3"; fi  # some releases add .bin regardless
    [ -s "$3" ]
}

# abi_check <stem> <kernel>: 0 identical and spill-free, 1 not, 2 unreadable.
abi_check() {
    python3 "$HERE/check_tier_b_abi.py" "$WORK/$1_22.zebin" "$WORK/$1_44.zebin" \
        --label-a "$V22" --label-b "$V44" --kernel "$2" \
        --ocloc-log "$WORK/$1_22.log" --ocloc-log "$WORK/$1_44.log" \
        --json "$WORK/$1_abi.json" > /dev/null
}

record_abi() {
    local rc=0
    abi_check "$1" "$2" || rc=$?
    [ "$rc" -lt 2 ] || die "cannot compare the $1 images, see $WORK/$1_abi.json"
    gate "abi_$1" "$([ "$rc" -eq 0 ] && echo pass || echo fail)"
}

# ---- static gate -------------------------------------------------------------------------------
if python3 "$TESTS/arcane_kernel_gate.py" env-check --no-allowlist --root "$HERE" \
    "$HERE/tier_b_spike_kernels.hpp" > "$WORK/env_check.json"; then gate env_check pass; else gate env_check fail; fi

# ---- SIMT free function ------------------------------------------------------------------------
say "SIMT free function: SPIR-V, then both ocloc"
icpx "${FREE[@]}" -fsycl-device-only -fsycl-device-obj=spirv "$HERE/tier_b_free_funcs.cpp" -o "$WORK/simt.spv" ||
    die "icpx rejected the SIMT free function"
for v in 22 44; do
    to_zebin $v "$WORK/simt.spv" "$WORK/simt_$v.zebin" "$WORK/simt_$v.log" ||
        { cat "$WORK/simt_$v.log" >&2; die "ocloc $v rejected the SIMT free function"; }
done
record_abi simt "$SIMT_KERNEL"

# ---- ESIMD free function -----------------------------------------------------------------------
# Two routes. The raw device-only SPIR-V skips sycl-post-link, so the ESIMD intrinsics are never lowered;
# it is tried to record what ocloc says. The post-link image is the one that can be shipped.
logged() {
    local rc=0
    printf '$ %s\n' "$*" >> "$ESIMD_LOG"
    "$@" >> "$ESIMD_LOG" 2>&1 || rc=$?
    printf '[exit %d]\n\n' "$rc" >> "$ESIMD_LOG"
    return "$rc"
}
# True when a log holds a compiler error about the ESIMD free function itself. Only the text after "error:" counts,
# without file paths and our own macro: those mention ESIMD whatever the error is about.
esimd_refused() {
    local errors
    errors=$(sed -nE '/error: /{s/.*error: //; s#[^ ]*/[^ ]*##g; s/TIER_B_ENABLE_ESIMD_FREE_FUNC//g; p}' "$1")
    grep -Eiq "$ESIMD_KERNEL|esimd|free[ -]function|sub[ _-]?group[ _-]?size" <<< "$errors"
}
# postlink <directory> <log> <option...>: one build through sycl-post-link that keeps its device images.
postlink() {
    local dir=$1 log=$2
    shift 2
    rm -rf "$dir"
    mkdir -p "$dir"
    icpx "${FREE[@]}" "$@" -fsycl-targets=spir64 -fPIC -shared -save-offload-code="$dir" \
        "$HERE/tier_b_free_funcs.cpp" -o "$dir.so" > "$log" 2>&1
}
# Sets ESIMD to supported, unsupported_frontend, unsupported_ocloc or error_*. "unsupported" needs a control that
# worked (the same step on the SIMT kernel) and an error that names the ESIMD kernel or feature.
esimd_images() {
    local v rc f found=() macro=-DTIER_B_ENABLE_ESIMD_FREE_FUNC
    ESIMD_RAW=frontend_rejected
    if logged icpx "${FREE[@]}" $macro -fsycl-device-only -fsycl-device-obj=spirv "$HERE/tier_b_free_funcs.cpp" \
        -o "$WORK/esimd_raw.spv"; then
        ESIMD_RAW=accepted
        for v in 22 44; do
            rc=0
            to_zebin $v "$WORK/esimd_raw.spv" "$WORK/esimd_raw_$v.zebin" "$WORK/esimd_raw_$v.log" || rc=$?
            { echo "# ocloc $v on the device-only SPIR-V"; cat "$WORK/esimd_raw_$v.log"; echo "[exit $rc]"; echo; } >> "$ESIMD_LOG"
            [ "$rc" -eq 0 ] || ESIMD_RAW=ocloc_rejected
        done
    fi
    rc=0
    postlink "$WORK/offload" "$WORK/esimd_postlink.log" $macro || rc=$?
    { echo "# post-link build"; cat "$WORK/esimd_postlink.log"; echo "[exit $rc]"; echo; } >> "$ESIMD_LOG"
    if [ "$rc" -ne 0 ]; then
        ESIMD=error_build
        if [ "$rc" -eq 1 ] && esimd_refused "$WORK/esimd_postlink.log" &&
            postlink "$WORK/offload_control" "$WORK/simt_postlink.log"; then ESIMD=unsupported_frontend; fi
        return 0
    fi
    # Post-link puts SIMT and ESIMD kernels in separate images; take the one that has the ESIMD kernel.
    while IFS= read -r -d '' f; do
        if grep -aq "$ESIMD_KERNEL" "$f"; then found+=("$f"); fi
    done < <(find "$WORK/offload" -type f -name '*.spv' -print0 | sort -z)
    echo "# post-link images with $ESIMD_KERNEL: ${#found[@]}" >> "$ESIMD_LOG"
    ESIMD=error_image_not_found
    [ ${#found[@]} -eq 1 ] || return 0
    cp "${found[0]}" "$WORK/esimd.spv"
    for v in 22 44; do
        rc=0
        to_zebin $v "$WORK/esimd.spv" "$WORK/esimd_$v.zebin" "$WORK/esimd_$v.log" || rc=$?
        { echo "# ocloc $v on the post-link SPIR-V"; cat "$WORK/esimd_$v.log"; echo "[exit $rc]"; echo; } >> "$ESIMD_LOG"
        if [ "$rc" -ne 0 ]; then
            # Both ocloc took the SIMT kernel above, which is the control here.
            ESIMD=error_ocloc
            if esimd_refused "$WORK/esimd_$v.log"; then ESIMD=unsupported_ocloc; fi
            return 0
        fi
    done
    ESIMD=supported
}
say "ESIMD free function probe"
esimd_images
say "ESIMD free function: device-only route $ESIMD_RAW, post-link route $ESIMD (log: $ESIMD_LOG)"
STEMS=(simt)
case $ESIMD in
    supported)
        gate esimd_probe pass
        record_abi esimd "$ESIMD_KERNEL"
        STEMS+=(esimd) ;;
    unsupported_*)
        gate esimd_probe pass
        say "SKIPPED: ESIMD kernel, the compiler does not support it ($ESIMD)" ;;
    *) gate esimd_probe fail ;;
esac

# ---- runners -----------------------------------------------------------------------------------
say "Tier A runner"
icpx "${SYCL[@]}" -fsycl-targets=intel_gpu_$DEVICE "$HERE/tier_a_sycl_runner.cpp" -o "$WORK/tier_a_sycl_runner" \
    > "$WORK/tier_a_build.log" 2>&1 || { cat "$WORK/tier_a_build.log" >&2; die "Tier A build failed"; }
if python3 "$TESTS/arcane_kernel_gate.py" spill-check "$WORK/tier_a_sycl_runner" --require-zero-all \
    --ocloc-log "$WORK/tier_a_build.log" > "$WORK/tier_a_spill.json"; then gate tier_a_spill pass; else gate tier_a_spill fail; fi

say "Tier B runner (no SYCL)"
g++ -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off "$HERE/tier_b_l0_runner.cpp" \
    -o "$WORK/tier_b_l0_runner" -lze_loader -ldl || die "Tier B runner build failed"
ldd "$WORK/tier_b_l0_runner" > "$WORK/tier_b_ldd.txt" || die "ldd failed on the Tier B runner"
grep -q 'libze_loader\.so\.1' "$WORK/tier_b_ldd.txt" || die "Tier B runner does not link libze_loader.so.1"
if grep -E 'libsycl|libur_' "$WORK/tier_b_ldd.txt" >&2; then die "Tier B runner depends on the SYCL runtime"; fi
gate tier_b_no_sycl pass

# ---- results -----------------------------------------------------------------------------------
GPU_STATUS=skipped
write_results() {
    TB_ICPX=$ICPX_VERSION TB_V22=$V22 TB_V44=$V44 TB_BDF=$BDF TB_GPU=$GPU_STATUS TB_ESIMD=$ESIMD TB_ESIMD_RAW=$ESIMD_RAW \
        python3 - "$WORK" "$RESULTS" << 'PY'
import json
import os
from pathlib import Path
import sys

work, results = Path(sys.argv[1]), Path(sys.argv[2])
env = os.environ


def load(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


gates = dict(line.split("\t") for line in (work / "gates.txt").read_text().splitlines())
runs = {p.stem: load(p) for p in sorted((work / "runs").glob("*.json"))}
tier_a = [runs.pop(k) for k in ("tier_a_first", "tier_a_last") if runs.get(k)]
METRICS = ("single_submit_wait_us_median", "burst_host_submit_us_per_kernel", "burst_wall_us_per_kernel",
           "device_kernel_us")
overhead = []
for name, run in runs.items():
    if not run:
        continue
    row = {"run": name, "kernel": run["kernel"], "list_mode": run["list_mode"]}
    for metric in METRICS:
        base = [k[metric] for a in tier_a for k in a["kernels"] if "tier_b_" + k["kernel"] == run["kernel"]]
        if base and run[metric] is not None:
            mean = sum(base) / len(base)
            row[metric] = {"tier_a": mean, "tier_b": run[metric], "tier_b_minus_a_us": run[metric] - mean}
    overhead.append(row)
gpu = env["TB_GPU"]
report = {
    "ok": gpu in ("passed", "skipped") and all(v == "pass" for v in gates.values()),
    "gpu": gpu,
    "bdf": env["TB_BDF"],
    "toolchain": {"icpx": env["TB_ICPX"], "ocloc_a": env["TB_V22"], "ocloc_b": env["TB_V44"]},
    "gates": gates,
    "esimd_free_function": {"device_only_route": env["TB_ESIMD_RAW"], "post_link_route": env["TB_ESIMD"]},
    "abi": {stem: load(work / f"{stem}_abi.json") for stem in ("simt", "esimd")},
    "tier_a": tier_a,
    "tier_b": runs,
    "overhead": overhead,
    "notes": [
        "Timings are recorded, not a speed verdict: one process per arm, Tier A before and after Tier B.",
        "Tier A orders launches with an in-order queue, Tier B with an explicit event chain.",
        "Tier A device code comes from the ocloc that icpx finds on PATH.",
    ],
}
results.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
raise SystemExit(0 if report["ok"] else 1)
PY
}
finish() {
    local rc=0
    write_results || rc=$?
    say "results: $RESULTS"
    if [ "$rc" -eq 0 ]; then say "PASS"; else say "FAIL (see gates in the results)"; fi
    exit "$rc"
}

# Byte offsets of the explicit arguments, from the older release; both releases are pinned to them.
declare -A OFFSETS
for stem in "${STEMS[@]}"; do
    kernel=$SIMT_KERNEL
    [ "$stem" = simt ] || kernel=$ESIMD_KERNEL
    offsets=$(jq -er --arg k "$kernel" --arg v "$V22" \
        '[.kernels[$k][$v].payload_arguments[] | select(.is_implicit | not)] | sort_by(.arg_index) | map(.offset) | join(",")' \
        "$WORK/${stem}_abi.json") || die "cannot read the $stem argument offsets"
    [ -n "$offsets" ] || die "no explicit argument offsets for $stem"
    [[ $offsets =~ ^[0-9]+(,[0-9]+)*$ ]] || die "malformed $stem argument offsets: $offsets"
    OFFSETS[$stem]=$offsets
done

if [ ${#FAILED_GATES[@]} -gt 0 ]; then
    [ "$RUN_GPU" -eq 0 ] || GPU_STATUS=blocked_by_static_gate
    say "SKIPPED: GPU runs, failed static gates: ${FAILED_GATES[*]}"
    finish
fi
if [ "$RUN_GPU" -eq 0 ]; then
    say "SKIPPED: GPU runs (--no-gpu)"
    finish
fi

# ---- GPU runs ----------------------------------------------------------------------------------
unset ZE_AFFINITY_MASK ONEAPI_DEVICE_SELECTOR
ORDINAL=$("$WORK/tier_b_l0_runner" --list-devices | awk -v bdf="$BDF" '$2 == bdf {print $1; exit}')
[ -n "$ORDINAL" ] || die "no Level Zero device at $BDF"
export ZE_AFFINITY_MASK=$ORDINAL
# The mask must leave exactly this card; both runners check the address again.
[ "$("$WORK/tier_b_l0_runner" --list-devices)" = "0 $BDF" ] || die "ZE_AFFINITY_MASK=$ORDINAL does not isolate $BDF"
[ "$ORDINAL" = "$CARD" ] || die "$BDF is Level Zero device $ORDINAL but the locked card is $CARD"
say "card $CARD is $BDF"

START=$(date +%s)
# fault_lines: from kernel messages on stdin, those that report a fault of this card or of no named card.
# Other cards may belong to other jobs, so a line that names only another card is not ours.
fault_lines() {
    local line lower cards
    while IFS= read -r line; do
        lower=${line,,}
        [[ $lower =~ $FAULT_RE ]] || continue
        if [[ $lower == *"coredump has been deleted"* ]]; then continue; fi  # an old dump expired
        cards=$(grep -oE '[0-9a-f]{4,}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-9a-f]+' <<< "$lower" || true)
        if [ -n "$cards" ]; then
            grep -Fxq "$BDF" <<< "$cards" || continue
        else
            [[ $lower =~ (^|[^a-z0-9_])(xe|drm|guc)([^a-z0-9_]|$) ]] || continue
        fi
        printf '%s\n' "$line"
    done
    return 0
}
new_faults() {
    local log
    # Messages only: the host name in the usual prefix could look like a match.
    log=$(journalctl -k --since "@$START" --no-pager -q -o cat 2>/dev/null) || return 2
    fault_lines <<< "$log"
}
# An unreadable journal can also be an empty success, so a line has to come back.
[ -n "$(journalctl -k -n 1 --no-pager -q 2>/dev/null)" ] ||
    die "cannot read the kernel log, so GPU faults could not be seen"

GPU_STATUS=passed
# gpu_run <name> <command...>: 0 or 1 is the runner's own verdict. Anything else, or a fault, stops all launches.
gpu_run() {
    local name=$1 rc=0 faults
    shift
    timeout 600 "$@" --json "$WORK/runs/$name.json" --iters "$ITERS" --reps "$REPS" \
        > "$WORK/runs/$name.log" 2>&1 || rc=$?
    sleep 1  # let a late fault reach the kernel log
    faults=$(new_faults) || die "cannot read the kernel log after $name"
    if [ -n "$faults" ]; then
        printf '%s\n' "$faults" | tee "$WORK/runs/$name.faults" >&2
        gate "run_$name" fail
        gate gpu_faults fail
        GPU_STATUS=stopped_on_fault
        finish
    fi
    if [ "$rc" -eq 0 ]; then gate "run_$name" pass; return; fi
    tail -n 5 "$WORK/runs/$name.log" >&2
    gate "run_$name" fail
    if [ "$rc" -ne 1 ]; then
        GPU_STATUS=stopped_on_error
        finish
    fi
    GPU_STATUS=failed
}

DUMP=$WORK/tier_a.bin
gpu_run tier_a_first "$WORK/tier_a_sycl_runner" --expect-bdf "$BDF" --dump-out "$DUMP"
for stem in "${STEMS[@]}"; do
    kernel=$SIMT_KERNEL
    [ "$stem" = simt ] || kernel=$ESIMD_KERNEL
    for v in 22 44; do
        for mode in imm reg; do
            gpu_run "tier_b_${stem}_${v}_${mode}" "$WORK/tier_b_l0_runner" --zebin "$WORK/${stem}_$v.zebin" \
                --kernel "$kernel" --expect-bdf "$BDF" --compare-dump "$DUMP" --list-mode "$mode" \
                --expect-offsets "${OFFSETS[$stem]}"
        done
    done
done
gpu_run tier_a_last "$WORK/tier_a_sycl_runner" --expect-bdf "$BDF" --dump-out "$WORK/tier_a_last.bin"
if cmp -s "$DUMP" "$WORK/tier_a_last.bin"; then gate tier_a_repeat pass; else gate tier_a_repeat fail; fi
gate gpu_faults pass
finish
