#!/usr/bin/env bash
# Blueprint G4, end to end: Tier B facade against Tier A (docs/intel-xe-kernel-blueprint.md, section 7).
#
#   run_tier_b_g4.sh [--run-gpu | --no-gpu] [--iters N] [--reps R]
#
# Static part: CPU test and C header check of the facade, environment-read gate, the three free-function kernels
# compiled by two ocloc releases with an argument ABI and spill comparison, the facade library, both runners, and
# proof that the Tier B side links no SYCL. GPU part (the default): Tier A, then Tier B for each ocloc release and
# list mode, then Tier A again, on one card. The kernel log is watched from before the first driver call. Any GPU fault,
# runtime error or failed teardown ends the run at once: no further launch goes to a card in an unknown state.
#
# Environment:
#   TIER_B_OUT        output directory                       (default /tmp/w65)
#   TIER_B_BDF        PCI address of the card to use         (default 0000:a3:00.0)
#   TIER_B_OCLOC22    the 26.22 ocloc                        (default /usr/bin/ocloc)
#   TIER_B_NEO44_DIR  staged 26.44 driver tree               (default /mnt/fast-ai/neo-26.44)
#   B70_LOCKS         per-card lock directory                (default /tmp/b70-card-locks)
#
# Exit code: 0 every gate passed, 1 a gate failed (see $TIER_B_OUT/tier_b_g4_results.json), 2 it could not run or a
# tool or runner ended with a runtime error, 4 a runner could not drain the card or release its objects. "ok" in the
# results is true only for a complete run with the GPU part; --no-gpu passes with exit 0 and "static_ok" instead.
# No GPU work starts unless every static gate passed.
#
# The output directory and the card stay locked for the whole run, so take the card when it is free.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
TESTS=$(dirname "$HERE")
ARCANE=$(dirname "$TESTS")
KERNELS_HPP=$ARCANE/include/kernels/tier_b/tier_b_v0_kernels.hpp
HEADER=$ARCANE/include/tier_b/arcane_tier_b_v0.h
FREE_FUNCS=$ARCANE/src/tier_b/tier_b_v0_free_funcs.cpp
FACADE=$ARCANE/src/tier_b/arcane_tier_b_v0.cpp
ABI_CHECK=$TESTS/tier_b_spike/check_tier_b_abi.py

OUT=${TIER_B_OUT:-/tmp/w65}
BDF=${TIER_B_BDF:-0000:a3:00.0}
OCLOC22=${TIER_B_OCLOC22:-/usr/bin/ocloc}
NEO44=${TIER_B_NEO44_DIR:-/mnt/fast-ai/neo-26.44}
LOCKS=${B70_LOCKS:-/tmp/b70-card-locks}
DEVICE=bmg_g31
PREFIX=__sycl_kernel_arcane_tb_
SIMT_KERNELS=("${PREFIX}rms_norm_row" "${PREFIX}fused_residual_rms_norm")
ESIMD_KERNELS=("${PREFIX}vec_scale_add")
RUN_GPU=1 ITERS=200 REPS=15

# GPU fault signatures of the xe driver, matched against lower-case kernel messages.
FAULT_RE='fault response|cat error|engine reset|queue reset|gt[0-9]*:? *(trying )?reset|timed ?out job'
FAULT_RE+='|job[ _]timed ?out|gpu hang|core ?dump|wedged'

say() { printf '==> %s\n' "$*"; }
die() { printf 'run_tier_b_g4: %s\n' "$*" >&2; exit 2; }

# count <option> <values left> <value>: the value of an option that both runners accept, 1 to 100000.
count() {
    [ "$2" -ge 2 ] || die "$1 needs a value"
    [[ $3 =~ ^[1-9][0-9]{0,5}$ && $3 -le 100000 ]] || die "$1 needs a number from 1 to 100000, got '$3'"
}
while [ $# -gt 0 ]; do
    case $1 in
        --run-gpu) RUN_GPU=1 ;;
        --no-gpu) RUN_GPU=0 ;;
        --iters) count "$1" $# "${2-}"; ITERS=$2; shift ;;
        --reps) count "$1" $# "${2-}"; REPS=$2; shift ;;
        *) die "unknown option: $1" ;;
    esac
    shift
done

for tool in python3 gcc g++ ldd flock setsid timeout journalctl; do
    command -v "$tool" > /dev/null || die "$tool not found"
done
[ -f "$ABI_CHECK" ] || die "$ABI_CHECK not found"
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

WORK=$OUT/g4
RESULTS=$OUT/tier_b_g4_results.json

# ---- locks, before anything is removed or written ----------------------------------------------
# Without these a second run would delete the images and results of an active one before noticing it.
mkdir -p "$OUT" "$LOCKS"
exec 8> "$OUT/.tier_b_g4.lock"
flock -n 8 || die "another run is using $OUT"

# Background compilers. Each runs in its own process group, because icpx starts more processes, and every way out of
# this script ends and reaps those still running: none may write into $OUT once the lock is free. They also inherit the
# output lock, so that after a SIGKILL of this script, which nothing can trap, the lock lasts as long as they do.
BUILDS=()
SPAWNED=
RUNNER_PID= WATCHER_PID=
spawn() {  # spawn <log> <command...>: the process id, which is also the group id, is in $SPAWNED
    local log=$1
    shift
    setsid "$@" > "$log" 2>&1 9>&- &
    SPAWNED=$!
    BUILDS+=("$SPAWNED")
}
reap() {  # reap <pid>: the exit code of that build, which is then no longer ours to end
    local rc=0 pid left=()
    wait "$1" || rc=$?
    for pid in "${BUILDS[@]}"; do [ "$pid" = "$1" ] || left+=("$pid"); done
    BUILDS=("${left[@]}")
    return "$rc"
}
cleanup() {
    local rc=$? pid
    trap - EXIT
    trap '' INT TERM HUP
    for pid in "$RUNNER_PID" "$WATCHER_PID"; do
        [ -z "$pid" ] || kill -TERM "$pid" 2>/dev/null || true
    done
    for pid in "$WATCHER_PID" "$RUNNER_PID"; do
        [ -z "$pid" ] || wait "$pid" 2>/dev/null || true
    done
    # The process itself as well: it may not have reached its own group yet.
    for pid in "${BUILDS[@]}"; do kill -TERM -- "-$pid" "$pid" 2> /dev/null || true; done
    for pid in "${BUILDS[@]}"; do
        for _ in {1..50}; do
            kill -0 -- "-$pid" 2> /dev/null || break
            sleep 0.1
        done
        kill -KILL -- "-$pid" "$pid" 2> /dev/null || true
        wait "$pid" 2> /dev/null || true
    done
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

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
rm -f "$RESULTS"  # never leave an older run's result behind a failed one
GATES=$WORK/gates.txt
: > "$GATES"
FAILED_GATES=()
gate() {
    printf '%s\t%s\n' "$1" "$2" >> "$GATES"
    say "gate $1: $2"
    [ "$2" = pass ] || FAILED_GATES+=("$1")
}
# gate_run <gate> <log> <command...>: passes when the command succeeds; shows the end of the log when it does not.
# Exit code 2 means that the check itself could not run, and is remembered for this script's own exit code.
RUNTIME_ERROR=0
gate_run() {
    local name=$1 log=$2 rc=0
    shift 2
    "$@" > "$log" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ]; then gate "$name" pass; return; fi
    tail -n 20 "$log" >&2
    gate "$name" fail
    if [ "$rc" -eq 2 ]; then RUNTIME_ERROR=1; fi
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
ICPX_VERSION=$(icpx --version | head -n 1)
say "$ICPX_VERSION; ocloc $V22 and $V44"

# ---- compile helpers ---------------------------------------------------------------------------
HOST=(-O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off)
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

# build_images <stem> <kernel...>: both releases compile $WORK/<stem>.spv, then the argument ABI must be identical
# and every kernel free of spill, private, scratch and per-thread memory.
build_images() {
    local stem=$1 v k rc=0 only=()
    shift
    for v in 22 44; do
        to_zebin $v "$WORK/$stem.spv" "$WORK/${stem}_$v.zebin" "$WORK/${stem}_$v.log" ||
            { cat "$WORK/${stem}_$v.log" >&2; die "ocloc $v rejected the $stem kernels"; }
    done
    for k in "$@"; do only+=(--kernel "$k"); done
    python3 "$ABI_CHECK" "$WORK/${stem}_22.zebin" "$WORK/${stem}_44.zebin" --label-a "$V22" --label-b "$V44" \
        "${only[@]}" --ocloc-log "$WORK/${stem}_22.log" --ocloc-log "$WORK/${stem}_44.log" \
        --json "$WORK/${stem}_abi.json" > /dev/null || rc=$?
    [ "$rc" -lt 2 ] || die "cannot compare the $stem images, see $WORK/${stem}_abi.json"
    gate "abi_$stem" "$([ "$rc" -eq 0 ] && echo pass || echo fail)"
}

# ---- host gates --------------------------------------------------------------------------------
# The two slowest builds run beside the rest.
say "building the Tier A runner and the CPU test in the background"
spawn "$WORK/tier_a_build.log" icpx "${SYCL[@]}" -fsycl-targets=intel_gpu_$DEVICE "$HERE/tier_a_g4_runner.cpp" \
    -o "$WORK/tier_a_g4_runner"
TIER_A_BUILD=$SPAWNED
spawn "$WORK/facade_cpu_build.log" g++ -std=c++20 -O1 -g -Wall -Wextra -Werror -ffp-contract=off \
    -fsanitize=address,undefined -fno-sanitize-recover=all -DTIER_B_V0_HOST_ONLY -I"$ARCANE/include" \
    -o "$WORK/test_tier_b_facade_cpu" "$HERE/test_tier_b_facade_cpu.cpp" "$FACADE"
CPU_TEST_BUILD=$SPAWNED

say "C header, host-only macros, environment reads"
# The header asserts the size of its status type, so each of these is also an ABI check. -fshort-enums is the option
# that used to change it.
c_header() {
    local lang enums
    for lang in "c -std=c99" "c -std=c11" "c++ -std=c++20"; do
        for enums in -fno-short-enums -fshort-enums; do
            # shellcheck disable=SC2086
            gcc -x $lang $enums -fsyntax-only -Wall -Wextra -Werror "$HEADER" || return 1
        done
    done
}
gate_run c_header "$WORK/c_header.log" c_header
host_only() {
    local macro
    for macro in B70_SHARED_HOST_ONLY TIER_B_V0_HOST_ONLY; do
        g++ "${HOST[@]}" "-D$macro" -include "$KERNELS_HPP" -fsyntax-only -x c++ /dev/null || return 1
    done
}
gate_run host_only "$WORK/host_only.log" host_only
gate_run env_check "$WORK/env_check.json" python3 "$TESTS/arcane_kernel_gate.py" env-check --no-allowlist \
    "$KERNELS_HPP" "$HEADER" "$FREE_FUNCS" "$FACADE"
gate_run env_check_tree "$WORK/env_check_tree.json" python3 "$TESTS/arcane_kernel_gate.py" env-check --strict-allowlist

# ---- device images -----------------------------------------------------------------------------
say "SIMT free functions: SPIR-V, then both ocloc"
icpx "${FREE[@]}" -DTIER_B_V0_SIMT_ONLY -fsycl-device-only -fsycl-device-obj=spirv "$FREE_FUNCS" -o "$WORK/simt.spv" ||
    die "icpx rejected the SIMT free functions"
build_images simt "${SIMT_KERNELS[@]}"

# The ESIMD intrinsics are only lowered by sycl-post-link, so this goes through a full link that keeps its device
# images. Post-link puts SIMT and ESIMD kernels in separate images; take the one that has the ESIMD kernel.
say "ESIMD free function: SPIR-V through sycl-post-link, then both ocloc"
mkdir -p "$WORK/offload"
icpx "${FREE[@]}" -fsycl-targets=spir64 -fPIC -shared -save-offload-code="$WORK/offload" "$FREE_FUNCS" \
    -o "$WORK/offload.so" > "$WORK/esimd_postlink.log" 2>&1 ||
    { cat "$WORK/esimd_postlink.log" >&2; die "icpx rejected the ESIMD free function"; }
FOUND=()
while IFS= read -r -d '' f; do
    if grep -aq "${ESIMD_KERNELS[0]}" "$f"; then FOUND+=("$f"); fi
done < <(find "$WORK/offload" -type f -name '*.spv' -print0 | sort -z)
[ ${#FOUND[@]} -eq 1 ] || die "${#FOUND[@]} post-link images hold ${ESIMD_KERNELS[0]}, expected 1"
cp "${FOUND[0]}" "$WORK/esimd.spv"
build_images esimd "${ESIMD_KERNELS[@]}"

# ---- library and runners -----------------------------------------------------------------------
say "CPU test"
reap "$CPU_TEST_BUILD" || { cat "$WORK/facade_cpu_build.log" >&2; die "the CPU test does not build"; }
gate_run facade_cpu "$WORK/facade_cpu.log" "$WORK/test_tier_b_facade_cpu"

say "Tier A runner"
reap "$TIER_A_BUILD" || { cat "$WORK/tier_a_build.log" >&2; die "Tier A build failed"; }
gate_run tier_a_spill "$WORK/tier_a_spill.json" python3 "$TESTS/arcane_kernel_gate.py" spill-check \
    "$WORK/tier_a_g4_runner" --require-zero-all --ocloc-log "$WORK/tier_a_build.log"

say "facade library and Tier B runner (no SYCL)"
g++ "${HOST[@]}" -fPIC -shared -fvisibility=hidden -Wl,--no-undefined -Wl,-soname,libarcane_tier_b_v0.so "$FACADE" \
    -o "$WORK/libarcane_tier_b_v0.so" -ldl || die "the facade library does not build"
g++ "${HOST[@]}" "$HERE/tier_b_g4_runner.cpp" -o "$WORK/tier_b_g4_runner" -L"$WORK" -larcane_tier_b_v0 -lze_loader \
    -Wl,-rpath,"\$ORIGIN" || die "Tier B runner build failed"
# no_sycl <file>: every symbol resolves and nothing in the whole dependency tree is a SYCL library. One ldd run is both
# the evidence in the log and what is judged.
no_sycl() {
    local ldd_out bad rc=0
    ldd_out=$(ldd -r "$1" 2>&1) || { printf '%s\nldd failed\n' "$ldd_out"; return 1; }
    printf '%s\n' "$ldd_out"
    bad=$(grep -E 'not found|undefined symbol|libsycl|libur_' <<< "$ldd_out") || rc=$?
    [ "$rc" -eq 1 ] && return 0  # grep: no such line. 0 is a finding, 2 an error.
    printf 'refused:\n%s\n' "$bad"
    return 1
}
gate_run facade_no_sycl "$WORK/facade_ldd.txt" no_sycl "$WORK/libarcane_tier_b_v0.so"
gate_run runner_no_sycl "$WORK/tier_b_ldd.txt" no_sycl "$WORK/tier_b_g4_runner"
grep -q 'libze_loader\.so\.1' "$WORK/tier_b_ldd.txt" || die "Tier B runner does not link libze_loader.so.1"
if grep -q 'libze_loader' "$WORK/facade_ldd.txt"; then die "the facade library links the Level Zero loader"; fi
for v in 22 44; do
    gate_run "contract_$v" "$WORK/contract_$v.log" "$WORK/tier_b_g4_runner" --check-only \
        --zebin-simt "$WORK/simt_$v.zebin" --zebin-esimd "$WORK/esimd_$v.zebin"
done

# ---- results -----------------------------------------------------------------------------------
GPU_STATUS=skipped
RUNS=(tier_a_first tier_b_22_imm tier_b_22_reg tier_b_44_imm tier_b_44_reg tier_a_last)
write_results() {
    TB_RUNS="${RUNS[*]}" TB_ICPX=$ICPX_VERSION TB_V22=$V22 TB_V44=$V44 TB_BDF=$BDF TB_GPU=$GPU_STATUS python3 - "$WORK" "$RESULTS" << 'PY'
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


METRICS = ("single_us", "burst_submit_us_per_op", "burst_submit_us_per_launch", "burst_wall_us_per_op")
FUSED, UNFUSED = "fused_residual_rms_norm", "unfused_vec_then_rms"
OPS = {"rms_norm_row", "vec_scale_add", UNFUSED, FUSED}
expected = env["TB_RUNS"].split()
gates = dict(line.split("\t") for line in (work / "gates.txt").read_text().splitlines())


def run_problem(name):
    """Why a run is no evidence, or None: its JSON must be whole and its dump must hold every value."""
    run, dump = load(work / "runs" / f"{name}.json"), work / "runs" / f"{name}.bin"
    try:
        if run is None:
            return "JSON missing or unreadable"
        if run["tier"] != ("A" if name.startswith("tier_a") else "B") or {row["op"] for row in run["ops"]} != OPS:
            return "JSON incomplete"
        if not all(isinstance(row[m], (int, float)) for row in run["ops"] for m in METRICS):
            return "JSON incomplete"
        if not dump.is_file() or dump.stat().st_size != 4 * run["output_floats"] or not run["output_floats"]:
            return "dump missing or of the wrong size"
        if run["ok"] is not True:
            return "the runner reports a failure"
    except (KeyError, TypeError):
        return "JSON incomplete"
    return None if gates.get(f"run_{name}") == "pass" else "its gate did not pass"


problems = {name: why for name in expected if (why := run_problem(name))}
abi = {stem: load(work / f"{stem}_abi.json") for stem in ("simt", "esimd")}
abi_problems = [stem for stem, r in abi.items() if not isinstance(r, dict) or r.get("ok") is not True]
runs = {name: load(work / "runs" / f"{name}.json") for name in expected if problems.get(name) != "JSON incomplete"}
runs = {name: run for name, run in runs.items() if run}
tier_a = {k: runs.pop(k) for k in ("tier_a_first", "tier_a_last") if k in runs}


def by_op(run):
    return {row["op"]: row for row in run["ops"]}


def saved(ops):
    """What the fused launch saves against the two launches it replaces."""
    return {m: {"unfused": ops[UNFUSED][m], "fused": ops[FUSED][m], "saved_us": ops[UNFUSED][m] - ops[FUSED][m]}
            for m in METRICS if m != "burst_submit_us_per_launch"}


overhead, fusion = [], {name: saved(by_op(run)) for name, run in tier_a.items()}
for name, run in runs.items():
    fusion[name] = saved(by_op(run))
    for op, row in by_op(run).items():
        entry = {"run": name, "list_mode": run["list_mode"], "op": op, "launches": row["launches"]}
        for metric in METRICS:
            base = [by_op(a)[op][metric] for a in tier_a.values()]
            if base:
                mean = sum(base) / len(base)
                entry[metric] = {"tier_a": mean, "tier_b": row[metric], "tier_b_minus_a_us": row[metric] - mean}
        overhead.append(entry)
gpu = env["TB_GPU"]
static_ok = not abi_problems and all(v == "pass" for k, v in gates.items()
                                     if not k.startswith("run_") and k not in ("gpu_faults", "all_arms_identical"))
complete = all(gates.get(k) == "pass" for k in ("gpu_faults", "all_arms_identical")) and not problems
report = {
    "ok": gpu == "passed" and static_ok and complete and all(v == "pass" for v in gates.values()),
    "static_ok": static_ok,
    "gpu": gpu,
    "missing_or_failed_runs": {} if gpu == "skipped" else problems,
    "missing_or_failed_abi_reports": abi_problems,
    "bdf": env["TB_BDF"],
    "toolchain": {"icpx": env["TB_ICPX"], "ocloc_a": env["TB_V22"], "ocloc_b": env["TB_V44"]},
    "gates": gates,
    "abi": abi,
    "tier_a": tier_a,
    "tier_b": runs,
    "overhead": overhead,
    "fusion": fusion,
    "notes": [
        "Timings are recorded, not a speed verdict: one process per arm, Tier A before and after Tier B.",
        "Tier A orders launches with an in-order queue, Tier B with an explicit event chain.",
        "Tier A device code comes from the ocloc that icpx finds on PATH.",
        "The operations are synthetic and have no model consumer, so the family stays experimental.",
    ],
}
results.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
if overhead:
    print(f"{'run':<18}{'op':<26}{'single us A/B':>18}{'submit us/op A/B':>20}{'wall us/op A/B':>18}")
    for e in overhead:
        cells = [f"{e[m]['tier_a']:.2f}/{e[m]['tier_b']:.2f}" if m in e else "-"
                 for m in ("single_us", "burst_submit_us_per_op", "burst_wall_us_per_op")]
        print(f"{e['run']:<18}{e['op']:<26}{cells[0]:>18}{cells[1]:>20}{cells[2]:>18}")
for name, why in report["missing_or_failed_runs"].items():
    print(f"no evidence from {name}: {why}")
for stem in abi_problems:
    print(f"no passing ABI report for the {stem} kernels")
raise SystemExit(0 if report["ok"] or (gpu == "skipped" and static_ok) else 1)
PY
}
# finish [code]: writes the results and exits, with the given code if it is not 0. An error found on the way outranks
# the plain "a gate failed", and is never turned into it.
finish() {
    local code=${1:-0} rc=0
    if [ "$code" -le 1 ] && [ "$RUNTIME_ERROR" -eq 1 ]; then code=2; fi
    write_results || rc=$?
    if [ "$code" -eq 0 ] && [ "$rc" -ne 0 ]; then code=1; fi
    say "results: $RESULTS"
    if [ "$code" -ne 0 ]; then say "FAIL, exit $code (see gates in the results)"
    elif [ "$GPU_STATUS" = skipped ]; then say "PASS, static gates only"
    else say "PASS"; fi
    exit "$code"
}

if [ ${#FAILED_GATES[@]} -gt 0 ]; then
    [ "$RUN_GPU" -eq 0 ] || GPU_STATUS=blocked_by_static_gate
    say "SKIPPED: GPU runs, failed static gates: ${FAILED_GATES[*]}"
    finish
fi
if [ "$RUN_GPU" -eq 0 ]; then
    say "SKIPPED: GPU runs (--no-gpu)"
    finish
fi

# ---- kernel log --------------------------------------------------------------------------------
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
            [[ $lower =~ (^|[^a-z0-9])(xe|drm|guc|gpu)([^a-z0-9]|$) ]] || continue
        fi
        printf '%s\n' "$line"
    done
    return 0
}
new_faults() {
    local log
    # Messages only: the host name in the usual prefix could look like a match.
    log=$(journalctl -k --after-cursor="$CURSOR" --no-pager -q -o cat 2>/dev/null) || return 2
    fault_lines <<< "$log"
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
run_watched() {
    local rc=0
    # GNU timeout forwards TERM to the runner and sends KILL after one second if it is still alive.
    timeout --kill-after=1 "$@" &
    RUNNER_PID=$!
    watch_faults "$RUNNER_PID" 8>&- 9>&- &
    WATCHER_PID=$!
    wait "$RUNNER_PID" || rc=$?
    RUNNER_PID=
    wait "$WATCHER_PID" || { [ "$rc" -eq 4 ] || rc=2; }
    WATCHER_PID=
    return "$rc"
}
# stop_on_fault <phase> <exit code of the phase>: returns only when the kernel log is clean since the cursor.
stop_on_fault() {
    local phase=$1 rc=$2 faults code=1
    sleep 1  # let a late fault reach the kernel log
    faults=$(new_faults) || die "cannot read the kernel log after $phase"
    [ -n "$faults" ] || return 0
    printf '%s\n' "$faults" | tee "$WORK/runs/$phase.faults" >&2
    gate "run_$phase" fail
    gate gpu_faults fail
    GPU_STATUS=stopped_on_fault
    if [ "$rc" -eq 4 ]; then code=4; elif [ "$rc" -gt 1 ]; then code=2; fi
    say "SKIPPED: every launch after $phase, the kernel log reports a GPU fault"
    finish "$code"
}
# The cursor is taken before the first driver call, so a fault during enumeration counts too. An unreadable journal can
# also be an empty success, so a line has to come back.
[ -n "$(journalctl -k -n 1 --no-pager -q 2>/dev/null)" ] ||
    die "cannot read the kernel log, so GPU faults could not be seen"
CURSOR=$(journalctl -k -n 0 --show-cursor --no-pager 2>/dev/null | sed -n 's/^-- cursor: //p') || CURSOR=
[ -n "$CURSOR" ] || die "the kernel log gives no cursor, so GPU faults could not be told from older ones"

# ---- GPU runs ----------------------------------------------------------------------------------
unset ZE_AFFINITY_MASK ONEAPI_DEVICE_SELECTOR
# list_devices: sets DEVICES, one "<ordinal> <bdf>" line each. Enumeration opens the driver, so it is checked as well.
list_devices() {
    local rc=0
    run_watched 60 "$WORK/tier_b_g4_runner" --list-devices > "$WORK/runs/enumeration.log" || rc=$?
    stop_on_fault enumeration "$rc"
    [ "$rc" -eq 0 ] || die "device enumeration failed with exit code $rc"
    DEVICES=$(< "$WORK/runs/enumeration.log")
}
list_devices
ORDINAL=$(awk -v bdf="$BDF" '$2 == bdf {print $1; exit}' <<< "$DEVICES")
[ -n "$ORDINAL" ] || die "no Level Zero device at $BDF"
export ZE_AFFINITY_MASK=$ORDINAL
# The mask must leave exactly this card; both runners check the address again.
list_devices
[ "$DEVICES" = "0 $BDF" ] || die "ZE_AFFINITY_MASK=$ORDINAL does not isolate $BDF"
[ "$ORDINAL" = "$CARD" ] || die "$BDF is Level Zero device $ORDINAL but the locked card is $CARD"
say "card $CARD is $BDF"

GPU_STATUS=passed
# gpu_run <name> <command...>: 0 or 1 is the runner's own verdict on results it could compute, with the card released.
# Anything else, or a fault in the kernel log, ends the whole run before the next launch.
gpu_run() {
    local name=$1 rc=0
    shift
    run_watched 600 "$@" --json "$WORK/runs/$name.json" --dump-out "$WORK/runs/$name.bin" --iters "$ITERS" --reps "$REPS" \
        > "$WORK/runs/$name.log" 2>&1 || rc=$?
    stop_on_fault "$name" "$rc"
    if [ "$rc" -eq 0 ]; then gate "run_$name" pass; return; fi
    tail -n 5 "$WORK/runs/$name.log" >&2
    gate "run_$name" fail
    # A runner writes its JSON before it exits with 1. Without one, something else ended the process.
    if [ "$rc" -eq 1 ] && [ ! -s "$WORK/runs/$name.json" ]; then rc=2; fi
    case $rc in
        1) GPU_STATUS=failed; return ;;
        4) GPU_STATUS=stopped_on_teardown_failure ;;
        *) GPU_STATUS=stopped_on_error ;;
    esac
    say "SKIPPED: every launch after $name, which ended with exit code $rc"
    if [ "$rc" -eq 4 ]; then finish 4; else finish 2; fi
}

REFERENCE=$WORK/runs/tier_a_first.bin
for run in "${RUNS[@]}"; do
    case $run in
        tier_a_*) gpu_run "$run" "$WORK/tier_a_g4_runner" --expect-bdf "$BDF" ;;
        *)
            IFS=_ read -r _ _ v mode <<< "$run"
            gpu_run "$run" "$WORK/tier_b_g4_runner" --zebin-simt "$WORK/simt_$v.zebin" \
                --zebin-esimd "$WORK/esimd_$v.zebin" --expect-bdf "$BDF" --compare-dump "$REFERENCE" --list-mode "$mode"
            ;;
    esac
done

# All arms, byte for byte, independent of the runners' own comparison. A dump that is not there differs as well.
SAME=pass
for run in "${RUNS[@]}"; do
    cmp -s "$REFERENCE" "$WORK/runs/$run.bin" || { say "$run.bin is missing or differs from tier_a_first.bin"; SAME=fail; }
done
gate all_arms_identical "$SAME"
gate gpu_faults pass
finish
