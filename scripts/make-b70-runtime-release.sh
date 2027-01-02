#!/usr/bin/env bash
# make-b70-runtime-release.sh — Package ONE unified zero-oneAPI Intel Arc Pro B70 runtime tarball
# built around ONE single universal `bin/b70_engine` executable powering ALL architectures:
#   1) Flagship Inkling-2-Mini Mega-Win #62 (embedded single/TP2/TP4/DFlash2 + Wide B<=32/Split+Pipe,
#      with compatibility symlinks bin/ink_run -> b70_engine, bin/ink_run_multi -> b70_engine,
#      bin/inkling2 -> b70_engine, plus server.py, chat_template.jinja, configs/)
#   2) Universal Xe2 multi-arch engine (qwen4exp / gemma4 / qwen35 / qwen35moe / qwen3 / qwen3moe /
#      qwen2 / llama / phi3 with built-in native GGUF BPE tokenizer + serve/universal_server.py)
# sharing ONE copy of lib/ (Intel SYCL + Level Zero UR + UMF libs; zero oneAPI, zero llama.cpp!).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BRAND="arcane"
VERSION="v2.7-universal"
TAG="arcane-v2.7-universal"
INK_VER="native-v2.7"
INK_COMMIT="native-unified"
UNIV_VER="v2.7"
GPU_TARGET="bmg_g31"
OS_LABEL="ubuntu2404"
ARCH="x86_64"
INK_SRC_DIR=""
UNIV_BIN="$REPO_ROOT/arcane/build/b70_engine"
VOICE_BIN=""
VOICE_BIN_EXPLICIT=0
OUT_DIR="/tmp/arcane-v2.7-dist"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --brand) BRAND="$2"; shift 2 ;;
    --version) VERSION="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --ink-ver) INK_VER="$2"; shift 2 ;;
    --ink-commit) INK_COMMIT="$2"; shift 2 ;;
    --univ-ver) UNIV_VER="$2"; shift 2 ;;
    --ink-dir) INK_SRC_DIR="$2"; shift 2 ;;
    --univ-bin) UNIV_BIN="$2"; shift 2 ;;
    --voice-bin)
      if [[ $# -lt 2 || -z "$2" ]]; then echo "ERROR: --voice-bin requires a value" >&2; exit 2; fi
      VOICE_BIN="$2"; VOICE_BIN_EXPLICIT=1; shift 2 ;;
    --voice-bin=*)
      VOICE_BIN="${1#*=}"; VOICE_BIN_EXPLICIT=1
      if [[ -z "$VOICE_BIN" ]]; then echo "ERROR: --voice-bin requires a value" >&2; exit 2; fi
      shift 1 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$UNIV_BIN" && -f "$UNIV_BIN" ]] || { echo "ERROR: --univ-bin <path/to/arcane-or-b70_engine> required" >&2; exit 1; }
if [[ "$VOICE_BIN_EXPLICIT" -eq 1 && ! -f "$VOICE_BIN" ]]; then
  echo "ERROR: missing --voice-bin $VOICE_BIN" >&2
  exit 1
fi
for pair in "brand:$BRAND" "version:$VERSION" "tag:$TAG" "gpu_target:$GPU_TARGET" "os_label:$OS_LABEL" "arch:$ARCH"; do
  k="${pair%%:*}"; v="${pair#*:}"
  if [[ -z "$v" || "$v" == -* || ! "$v" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "ERROR: invalid --$k value '$v'" >&2
    exit 2
  fi
done

UNIV_SERVER="$REPO_ROOT/arcane/serve/universal_server.py"
[[ -f "$UNIV_SERVER" ]] || UNIV_SERVER="$REPO_ROOT/experiments/own-xpu-runtime/b70-engine/serve/universal_server.py"
[[ -f "$UNIV_SERVER" ]] || { echo "ERROR: missing $UNIV_SERVER" >&2; exit 1; }
# Bundle and verify dynamic-pack model libraries (#613); static builds are a no-op.
# Marker: pack_registry.hpp's pack_directory() throw string is only compiled under ARCANE_DYNAMIC_PACKS.
arcane_packs() {
  python3 - "$@" <<'PY'
import hashlib, shutil, sys
from pathlib import Path

mode, bin_arg, pack_arg = sys.argv[1:4]
dst_arg = sys.argv[4] if len(sys.argv) > 4 else ""
MARKER = b"B70_PACK_DIR must be an absolute directory without '..'"
NAMES = [
    "libarcane_qwen4.so", "libarcane_qwen35.so", "libarcane_lfm3.so",
    "libarcane_muse.so", "libarcane_other_models.so", "libarcane_mla_moe.so",
    "libarcane_inkling2.so", "libarcane_nemochonk.so", "libarcane_common.so",
]

def contains(path, needle):
    tail = b""
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            data = tail + chunk
            if needle in data:
                return True
            tail = data[-(len(needle) - 1):]
    return False

binary = Path(bin_arg)
if not contains(binary, MARKER):
    sys.exit(0)  # Static build: leave packaging unchanged.

pack_dir = Path(pack_arg)
def fail(msg):
    sys.exit(f"ERROR: dynamic-pack release pack check failed for {pack_dir}: {msg}")

hex64 = lambda s: len(s) == 64 and all(c in "0123456789abcdef" for c in s)
if pack_dir.is_symlink() or not pack_dir.is_dir():
    fail("missing packs/ directory beside the dynamic-pack engine binary")
manifest = pack_dir / "packs.manifest"
if manifest.is_symlink() or not manifest.is_file():
    fail("missing regular packs.manifest")
with manifest.open("rb") as f:
    raw = f.read(1025)
if len(raw) > 1024:
    fail("packs.manifest oversized")
try:
    text = raw.decode("ascii")
except UnicodeDecodeError:
    fail("packs.manifest is not ASCII")
lines = text.split("\n")
if lines and lines[-1] == "":
    lines.pop()
if not lines or not lines[0].startswith("abi_id=") or not hex64(lines[0][7:]):
    fail("packs.manifest has invalid abi_id")
abi_id = lines[0][7:]
if not contains(binary, abi_id.encode("ascii")):
    fail(f"packs.manifest abi_id {abi_id} does not match the engine binary")
hashes = {}
for line in lines[1:]:
    name, sep, digest = line.partition(" ")
    if not sep or name not in NAMES or name in hashes or not hex64(digest):
        fail(f"invalid packs.manifest entry: {line!r}")
    hashes[name] = digest
if len(hashes) != len(NAMES):
    fail("packs.manifest must list all 9 pack libraries")
for name in NAMES:
    p = pack_dir / name
    if p.is_symlink() or not p.is_file():
        fail(f"missing regular pack library {name}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != hashes[name]:
        fail(f"pack SHA-256 mismatch: {name}")
if mode == "verify":
    extras = sorted(p.name for p in pack_dir.iterdir() if p.name not in {"packs.manifest", *NAMES})
    if extras:
        fail(f"unexpected extra entries in packs/: {extras}")
if mode == "copy":
    if not dst_arg:
        fail("internal error: missing destination pack directory")
    dst = Path(dst_arg)
    dst.mkdir(parents=True, exist_ok=True)
    for name in ["packs.manifest", *NAMES]:
        shutil.copy2(pack_dir / name, dst / name)
        (dst / name).chmod(0o644 if name == "packs.manifest" else 0o755)
print(f"==> Dynamic packs verified ({pack_dir}, abi_id={abi_id[:12]}...)")
PY
}

INK_SERVE_SRC="$REPO_ROOT/arcane/serve/legacy_inkling2"
[[ -f "$INK_SERVE_SRC/server.py" ]] || INK_SERVE_SRC="$REPO_ROOT/experiments/own-xpu-runtime/inkling2/serve"
# The DFlash-2 draft head's default token shortlist: b70_engine looks for it beside the drafter, beside the binary and
# in <bin>/../share; without it a relocated binary drafts over the whole 200,058-token vocabulary (a larger head).
INK_DRAFT_VOCAB="$REPO_ROOT/arcane/share/dsp-vocab-freq.txt"
[[ -s "$INK_DRAFT_VOCAB" ]] || INK_DRAFT_VOCAB="$REPO_ROOT/experiments/own-xpu-runtime/inkling2/data/dsp-vocab-freq.txt"
[[ -s "$INK_DRAFT_VOCAB" ]] || { echo "ERROR: missing $INK_DRAFT_VOCAB" >&2; exit 1; }
if [[ -n "$INK_SRC_DIR" ]]; then
  [[ -d "$INK_SRC_DIR" ]] || { echo "ERROR: --ink-dir $INK_SRC_DIR not found" >&2; exit 1; }
fi

STAGE_BASE="$(mktemp -d /tmp/arcane-stage-XXXXXX)"
VDIR=""
cleanup() { rm -rf "$STAGE_BASE" ${VDIR:+"$VDIR"}; }
trap cleanup EXIT

PKG="${BRAND}-${VERSION}-${GPU_TARGET}-${OS_LABEL}-${ARCH}"
STAGE="$STAGE_BASE/$PKG"
mkdir -p "$STAGE/bin" "$STAGE/lib" "$STAGE/serve" "$STAGE/scripts" "$STAGE/configs" "$STAGE/share" "$OUT_DIR"

# 1) Copy the SINGLE unified Arcane binary + zero-overhead compatibility symlinks
cp -p "$UNIV_BIN" "$STAGE/bin/arcane"
chmod 0755 "$STAGE/bin/arcane"
ln -sf arcane "$STAGE/bin/b70_engine"
ln -sf arcane "$STAGE/bin/ink_run"
ln -sf arcane "$STAGE/bin/ink_run_multi"
ln -sf arcane "$STAGE/bin/inkling2"
arcane_packs copy "$STAGE/bin/arcane" "$(dirname "$(readlink -f "$UNIV_BIN")")/packs" "$STAGE/bin/packs"
# Wave-16D (PR #281): the GPU-free arcane_tokenizer CPU sidecar that arcane/scripts/build.sh writes beside the engine.
UNIV_TOK="$(dirname "$UNIV_BIN")/arcane_tokenizer"
if [[ -f "$UNIV_TOK" ]]; then
  cp -p "$UNIV_TOK" "$STAGE/bin/arcane_tokenizer"
  chmod 0755 "$STAGE/bin/arcane_tokenizer"
else
  echo "==> SKIPPED bin/arcane_tokenizer ($UNIV_TOK not present)"
fi
UNIV_VOICE="$VOICE_BIN"
if [[ -z "$UNIV_VOICE" ]]; then
  for cand in \
    "$(dirname "$(readlink -f "$UNIV_BIN")")/arcane-voice" \
    "$REPO_ROOT/arcane/build/voice/arcane-voice" \
    "$REPO_ROOT/arcane/voice/build/arcane-voice"; do
    if [[ -f "$cand" ]]; then
      UNIV_VOICE="$cand"
      break
    fi
  done
fi
if [[ -n "$UNIV_VOICE" && -f "$UNIV_VOICE" ]]; then
  cp -p "$UNIV_VOICE" "$STAGE/bin/arcane-voice"
  chmod 0755 "$STAGE/bin/arcane-voice"
  if [[ -f "$REPO_ROOT/arcane/voice/LICENSES.md" ]]; then
    cp -p "$REPO_ROOT/arcane/voice/LICENSES.md" "$STAGE/share/ARCANE-VOICE-LICENSES.md"
    chmod 0644 "$STAGE/share/ARCANE-VOICE-LICENSES.md"
  fi
else
  echo "==> SKIPPED bin/arcane-voice (not present; pass --voice-bin <path> to bundle)"
fi
if [[ -n "$INK_SRC_DIR" && -f "$INK_SRC_DIR/bin/tokhelper" ]]; then
  cp -p "$INK_SRC_DIR/bin/tokhelper" "$STAGE/bin/tokhelper"
  chmod 0755 "$STAGE/bin/tokhelper"
fi

# 2) ONE shared copy of the 9 redistributable Intel SYCL + Level Zero UR + UMF runtime libs
if [[ -n "$INK_SRC_DIR" && -f "$INK_SRC_DIR/lib/libsycl.so.9" ]]; then
  cp -p "$INK_SRC_DIR/lib/"* "$STAGE/lib/"
  chmod 0755 "$STAGE/lib/"*.so*
else
  # Prefer latest (matches current icpx 2026.3 builds); override via ONEAPI_COMP=... if packaging an older build.
  ONEAPI_COMP="${ONEAPI_COMP:-/opt/intel/oneapi/compiler/latest/lib}"
  [[ -d "$ONEAPI_COMP" ]] || ONEAPI_COMP="/opt/intel/oneapi/compiler/2026.1/lib"
  ONEAPI_UMF="${ONEAPI_UMF:-/opt/intel/oneapi/umf/latest/lib}"
  for lib in libsycl.so.9 libur_loader.so.0 libimf.so libsvml.so libirng.so libintlc.so.5; do
    cp -L "$ONEAPI_COMP/$lib" "$STAGE/lib/$lib"
    chmod 0755 "$STAGE/lib/$lib"
  done
  # oneAPI 2026.0/2026.1 ship separate UR Level Zero adapters; 2026.3 compiles them into libur_loader.so.0.
  for opt_lib in libur_adapter_level_zero.so.0 libur_adapter_level_zero_v2.so.0; do
    if [[ -f "$ONEAPI_COMP/$opt_lib" ]]; then
      cp -L "$ONEAPI_COMP/$opt_lib" "$STAGE/lib/$opt_lib"
      chmod 0755 "$STAGE/lib/$opt_lib"
    fi
  done
  cp -L "$ONEAPI_UMF/libumf.so.1" "$STAGE/lib/libumf.so.1"
  chmod 0755 "$STAGE/lib/libumf.so.1"
  cat > "$STAGE/lib/INTEL-RUNTIME-NOTICE.txt" <<'EON'
Redistributable Intel oneAPI DPC++/C++ Compiler & Unified Runtime libraries distributed under
the Intel Simplified Software License (Version October 2022) for zero-oneAPI Linux Arc Pro B70 execution.
EON
fi

# 3) Copy servers, UI, templates, and preset configs
if [[ -n "$INK_SRC_DIR" && -f "$INK_SRC_DIR/server.py" ]]; then
  cp -p "$INK_SRC_DIR/server.py" "$STAGE/server.py"
elif [[ -f "$INK_SERVE_SRC/server.py" ]]; then
  cp -p "$INK_SERVE_SRC/server.py" "$STAGE/server.py"
else
  echo "ERROR: missing server.py" >&2
  exit 1
fi
chmod 0755 "$STAGE/server.py"

if [[ -n "$INK_SRC_DIR" && -f "$INK_SRC_DIR/chat_template.jinja" ]]; then
  cp -p "$INK_SRC_DIR/chat_template.jinja" "$STAGE/chat_template.jinja"
fi
if [[ -n "$INK_SRC_DIR" && -f "$INK_SRC_DIR/chat.html" ]]; then
  cp -p "$INK_SRC_DIR/chat.html" "$STAGE/chat.html"
elif [[ -f "$INK_SERVE_SRC/chat.html" ]]; then
  cp -p "$INK_SERVE_SRC/chat.html" "$STAGE/chat.html"
fi
[[ -n "$INK_SRC_DIR" && -d "$INK_SRC_DIR/configs" ]] && cp -p "$INK_SRC_DIR/configs/"* "$STAGE/configs/" 2>/dev/null || true
[[ -n "$INK_SRC_DIR" && -f "$INK_SRC_DIR/scripts/run-server.sh" ]] && cp -p "$INK_SRC_DIR/scripts/run-server.sh" "$STAGE/scripts/run-server.sh"
cp -p "$UNIV_SERVER" "$STAGE/serve/universal_server.py"
chmod 0755 "$STAGE/serve/universal_server.py"
for helper in audio_helper_server.py tts_helper_server.py; do
  if [[ -f "$REPO_ROOT/arcane/serve/$helper" ]]; then
    cp -p "$REPO_ROOT/arcane/serve/$helper" "$STAGE/serve/$helper"
    chmod 0755 "$STAGE/serve/$helper"
  fi
done
for helper_mod in host_ram.py residency.py ws_stdlib.py realtime_bridge.py vision_shm_ring.py omni_vision_policy.py connect_exporters.py; do
  if [[ -f "$REPO_ROOT/arcane/serve/$helper_mod" ]]; then
    cp -p "$REPO_ROOT/arcane/serve/$helper_mod" "$STAGE/serve/$helper_mod"
    chmod 0644 "$STAGE/serve/$helper_mod"
  fi
done
if [[ -f "$STAGE/serve/residency.py" && ! -f "$STAGE/serve/host_ram.py" ]]; then
  echo "ERROR: serve/residency.py requires serve/host_ram.py" >&2; exit 1
fi
if [[ -f "$STAGE/serve/realtime_bridge.py" && ! -f "$STAGE/serve/ws_stdlib.py" ]]; then
  echo "ERROR: serve/realtime_bridge.py requires serve/ws_stdlib.py" >&2; exit 1
fi
for ex in tts_browser_demo.html arcane-studio.example.json arcane-studio.phase3.example.json; do
  if [[ -f "$REPO_ROOT/arcane/serve/examples/$ex" ]]; then
    mkdir -p "$STAGE/serve/examples"
    cp -p "$REPO_ROOT/arcane/serve/examples/$ex" "$STAGE/serve/examples/$ex"
    chmod 0644 "$STAGE/serve/examples/$ex"
  fi
done
cp -p "$INK_DRAFT_VOCAB" "$STAGE/share/dsp-vocab-freq.txt"
chmod 0644 "$STAGE/share/dsp-vocab-freq.txt"

# 4) Unified portable on-card.sh:
#    - Injects shared lib/ (zero Intel oneAPI install required)
#    - Locks single, split, TP=2, and TP=4 cards via flock
#    - Preserves full hardware card indices for Inkling-2-Mini mode (INK_SERVE / INK_TP2 / INK_TP4 /
#      INK_SPLIT / INK_SEQS / positional GGUF) and sets ONEAPI_DEVICE_SELECTOR for UniversalEngine isolation
cat > "$STAGE/scripts/on-card.sh" <<'EOF'
#!/usr/bin/env bash
# Unified portable on-card.sh <card> <command ...>
# Handles unified b70_engine across BOTH Inkling-2-Mini (1x/2x/4x TP, split, wide) and Universal models.
set -u
card_arg=${1:-}; shift || true
IFS=',' read -r -a card_list <<< "$card_arg"
[ "${#card_list[@]}" -ge 1 ] || { echo "on-card: missing card number" >&2; exit 2; }
for c in "${card_list[@]}"; do
  case "$c" in [0-9]) ;; *) echo "on-card: '$c' is not a card number" >&2; exit 2 ;; esac
done
card="${card_list[0]}"
LOCKS=${INK_LOCKS:-${XDG_RUNTIME_DIR:-/tmp}/b70-locks}
mkdir -p "$LOCKS"
if [ -n "${INK_CLAIM_FILE:-}" ] && [ -e "$INK_CLAIM_FILE" ]; then
  echo "on-card: cards are claimed ($(cat "$INK_CLAIM_FILE")); not starting" >&2
  exit 3
fi
avail=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
[ "$avail" -ge "${INK_MIN_MIB:-2500}" ] || { echo "on-card: only $avail MiB host memory available; not starting" >&2; exit 3; }

owned=""
child=""
cleanup_locks() {
  for o in $owned; do rm -f "$LOCKS/card$o.owner"; done
}
forward_sig() {
  if [ -n "$child" ]; then
    kill -TERM "$child" 2>/dev/null || true
    for _ in 1 2 3 4 5; do
      kill -0 "$child" 2>/dev/null || break
      sleep 1
    done
    if kill -0 "$child" 2>/dev/null; then
      kill -KILL "$child" 2>/dev/null || true
    fi
    wait "$child" 2>/dev/null || true
  fi
  cleanup_locks
  exit 143
}
trap forward_sig TERM INT HUP

for c in "${card_list[@]}"; do
  case " $owned " in *" $c "*) continue ;; esac
  exec {fd}> "$LOCKS/card$c.lock"
  flock -n "$fd" || { echo "on-card: card $c is busy" >&2; cleanup_locks; exit 4; }
  owned="${owned:+$owned }$c"
  echo "$$ $(date +%FT%T) $*" > "$LOCKS/card$c.owner"
done

for c in $([ -n "${INK_SPLIT:-}" ] && echo "${INK_SPLIT_CARDS:-${INK_SPLIT_CARD:-}}" | tr ',' ' '); do
  case " $owned " in *" $c "*) continue ;; esac
  case "$c" in [0-9]) ;; *) echo "on-card: split card '$c' is not a card number" >&2; cleanup_locks; exit 2 ;; esac
  exec {fd}> "$LOCKS/card$c.lock"
  flock -n "$fd" || { echo "on-card: card $c is busy" >&2; cleanup_locks; exit 4; }
  owned="$owned $c"
  echo "$$ $(date +%FT%T) (split part) $*" > "$LOCKS/card$c.owner"
done

cmd_base=$(basename "${1:-}")
if [ "$cmd_base" != "ink_run_multi" ]; then
  for tp_val in "${INK_TP2:-}" "${INK_TP4:-}"; do
    for c in $([ -n "$tp_val" ] && [ "$tp_val" != "0" ] && echo "$tp_val" | tr ',' ' '); do
      case " $owned " in *" $c "*) continue ;; esac
      case "$c" in [0-9]) ;; *) echo "on-card: tp card '$c' is not a card number" >&2; cleanup_locks; exit 2 ;; esac
      exec {fd}> "$LOCKS/card$c.lock"
      flock -n "$fd" || { echo "on-card: card $c is busy" >&2; cleanup_locks; exit 4; }
      owned="$owned $c"
      echo "$$ $(date +%FT%T) (tp peer) $*" > "$LOCKS/card$c.owner"
    done
  done
fi

PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -d "$PKG_ROOT/lib" ]; then
  case ":${LD_LIBRARY_PATH:-}:" in
    *":$PKG_ROOT/lib:"*) ;;
    *) export LD_LIBRARY_PATH="$PKG_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
  esac
fi

export ZES_ENABLE_SYSMAN=1 B70_CARD="$card" INK_CARD="$card"
ink_mode=0
case "$cmd_base" in
  ink_run|ink_run_multi|inkling2) ink_mode=1 ;;
esac
if [ -n "${INK_SERVE:-}" ] || [ -n "${INK_TP2:-}" ] || [ -n "${INK_TP4:-}" ] || [ -n "${INK_SPLIT:-}" ] || [ -n "${INK_SEQS:-}" ]; then
  ink_mode=1
fi
case "${2:-}" in
  --inkling2-single|--inkling2-wide|-multi-bench|*.gguf) ink_mode=1 ;;
esac

if { [ "$cmd_base" = "arcane" ] || [ "$cmd_base" = "b70_engine" ]; } && [ "$ink_mode" -eq 0 ]; then
  sel=""
  for c in "${card_list[@]}"; do
    sel="${sel:+$sel;}level_zero:$c"
  done
  export ONEAPI_DEVICE_SELECTOR="$sel"
fi

got_sig=0
trap 'got_sig=1' TERM INT HUP
"$@" <&0 &
child=$!
trap forward_sig TERM INT HUP
[ "$got_sig" -ne 0 ] && forward_sig
wait "$child"
rc=$?
cleanup_locks
exit $rc
EOF
chmod 0755 "$STAGE/scripts/on-card.sh"

# 5) Unified manifest.json (single unified b70_engine binary for ALL architectures!)
python3 - "$STAGE" "$VERSION" "$TAG" "$GPU_TARGET" "$OS_LABEL" "$ARCH" "$INK_VER" "$INK_COMMIT" "$UNIV_VER" <<'PY'
import hashlib, json, sys
from pathlib import Path

stage = Path(sys.argv[1])
version, tag, gpu_target, os_label, arch, ink_ver, ink_commit, univ_ver = sys.argv[2:]

def finfo(rel):
    p = stage / rel
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"path": rel, "bytes": p.stat().st_size, "sha256": h.hexdigest()}

engine_info = finfo("bin/arcane")
engine_blob = (stage / "bin" / "arcane").read_bytes()
ink_has_tp_sums = (b"tp_sums=partial" in engine_blob and b"INK_TP_EXACT" in engine_blob)
ink_has_one_card_dpas = (b"INK_NVFP4_DPAS_NONLOSSLESS" in engine_blob)
ink_has_nonlossless = (ink_has_tp_sums and ink_has_one_card_dpas)

ink_qualities = {
    "lossless": {"supported": True, "default": True, "kv_cache": "FP16"},
    "balanced": (
        {
            "supported": True, "lossless": False, "kv_cache": "FP16",
            "tp_2_4": "auto partial TP sums (Wave-15F; INK_TP_EXACT=1 keeps exact sums)",
            "one_card": "NVFP4 FP16 ESIMD DPAS at 4..8 rows (Wave-15L; INK_NVFP4_DPAS_NONLOSSLESS=0 disables)",
            "exact_paths": "wide/concurrent decoding, replicated experts, non-default TP placement",
        }
        if ink_has_nonlossless
        else {"supported": False, "fallback": "lossless", "kv_cache": "FP16"}
    ),
    "speed": (
        {"supported": True, "lossless": False, "kv_cache": "FP16", "same_as": "balanced"}
        if ink_has_nonlossless
        else {"supported": False, "fallback": "lossless", "kv_cache": "FP16"}
    ),
}

def probe_tool_dialects(server_py):
    import ast as _ast
    if not server_py.is_file():
        return []
    tree = _ast.parse(server_py.read_text(encoding="utf-8"))
    assigns = {}
    for stmt in tree.body:
        if isinstance(stmt, _ast.Assign):
            for t in stmt.targets:
                if isinstance(t, _ast.Name):
                    assigns[t.id] = stmt.value
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Call) and isinstance(node.func, _ast.Attribute) and node.func.attr == "add_argument":
            opts = {a.value for a in node.args if isinstance(a, _ast.Constant) and isinstance(a.value, str)}
            if "--tool-dialect" in opts:
                for kw in node.keywords:
                    if kw.arg == "choices":
                        v = assigns.get(kw.value.id, kw.value) if isinstance(kw.value, _ast.Name) else kw.value
                        if isinstance(v, (_ast.Tuple, _ast.List)):
                            vals = [e.value for e in v.elts if isinstance(e, _ast.Constant) and isinstance(e.value, str)]
                            return [d for d in vals if d not in ("auto", "off")]
    return []

probed_tool_dialects = probe_tool_dialects(stage / "serve" / "universal_server.py")

manifest = {
    "format": "b70-runtime-release-v1",
    "engine": "arcane",
    "brand": "Arcane",
    "former_name": "b70_engine",
    "unified_single_binary": True,
    "version": version,
    "tag": tag,
    "gpu_target": f"intel_gpu_{gpu_target}",
    "os": f"linux-{os_label}",
    "arch": arch,
    "glibc_min": "2.39",
    "sycl_runtime": "bundled (zero Intel oneAPI install required)",
    "sycl_bundled": True,
    "inkling_native_serve": True,
    "vmm_paged_kv": True,
    "batched_wide_mtp": True,
    "batched_wide_dflash2": True,
    "priority_prefill_preemption": True,
    "backends": {
        "inkling2": {
            "version": ink_ver,
            "source_commit": ink_commit,
            "architectures": ["inkling2", "inkling2_loop"],
            "binary": "bin/arcane",
            "wide_binary": "bin/arcane",
            "compat_symlinks": ["bin/b70_engine", "bin/ink_run", "bin/ink_run_multi", "bin/inkling2"],
            "server": "serve/universal_server.py",
            "legacy_server": "server.py",
            "draft_vocab": finfo("share/dsp-vocab-freq.txt"),
            # Wave-15F/15L: --mode balanced|speed are opt-in non-lossless arithmetic (can change tokens);
            # KV stays FP16 and lossless stays the default. Probed from the packaged bin/arcane binary.
            "qualities": ink_qualities,
        },
        "arcane-universal": {
            "version": univ_ver,
            "architectures": ["qwen4exp", "inkling2", "inkling2_loop", "muse-glimmer", "qwen35", "qwen35moe", "gemma4", "glm4moelite", "deepseek2", "deepseek41", "lfm3", "lfm2", "lfm2moe", "llama", "qwen2", "qwen3", "qwen3moe", "phi3", "minicpm5", "nemochonk"],
            "vision_architectures": ["muse-glimmer", "qwen4exp", "qwen35", "qwen35moe", "gemma4", "inkling2", "lfm2", "minicpm5"],
            "tool_dialects": probed_tool_dialects,
            "tensor_parallel": [1, 2, 4, 6],
            "expert_parallel": [1, 2, 3, 4, 5, 6, 7, 8],
            "wide_batch_max_slots": 64,
            "continuous_wide_batching": True,
            "multi_replica_dp": True,
            "mtp_max_depth": 7,
            "dflash_max_depth": 15,
            "mtp_adaptive": True,
            "vmm_paged_kv": True,
            "batched_wide_mtp": True,
            "batched_wide_dflash2": True,
            "priority_prefill_preemption": True,
            "native_tokenizer": (stage / "bin" / "arcane_tokenizer").is_file(),
            "arcane_voice": (stage / "bin" / "arcane-voice").is_file(),
            "studio_residency": (stage / "serve" / "residency.py").is_file(),
            "realtime_bridge": (stage / "serve" / "realtime_bridge.py").is_file(),
            "vision_shm_ring": (stage / "serve" / "vision_shm_ring.py").is_file(),
            "omni_vision_policy": (stage / "serve" / "omni_vision_policy.py").is_file(),
            "connect_exporters": (stage / "serve" / "connect_exporters.py").is_file(),
            "xmx_dpas_prefill": True,
            "local_tts_audio": (stage / "serve" / "tts_helper_server.py").is_file(),
            "local_asr_audio": (stage / "serve" / "audio_helper_server.py").is_file(),
            "supported_quants": ["XeBit4", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "Q4_0", "Q5_0", "Q3_K", "Q2_K", "Q2_0", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL", "PTQ1_0", "PQ2_0", "NVFP4", "MXFP4", "MXFP8", "F16", "BF16", "F32"],
            "binary": "bin/arcane",
            "compat_symlinks": ["bin/b70_engine"],
            "server": "serve/universal_server.py",
            "python_deps": "none (Python 3 stdlib only for core server; optional helpers in serve/)",
            "qualities": {
                "lossless": {"supported": True, "default": True, "lossless": True, "kv_cache": "FP16"},
                "balanced": {"supported": True, "lossless": False, "kv_cache": "arch-dependent (FP16 default on Muse/DeepSeek-V4.1/Inkling-2; optional Q8_0/FP4)"},
                "speed": {"supported": True, "lossless": False, "fallback": "balanced", "kv_cache": "arch-dependent (FP16 default on Muse/DeepSeek-V4.1/Inkling-2; optional Q8_0/FP4)"},
            },
        },
    },
    # Legacy server.py path (and pre-Wave-15L CLIs) only; native Inkling-2 modes: backends.inkling2.qualities.
    "qualities": {
        "lossless": {"supported": True, "default": True, "kv_cache": "FP16"},
        "balanced": {"supported": False, "fallback": "lossless", "native": "backends.inkling2.qualities.balanced"},
        "speed": {"supported": False, "fallback": "lossless", "native": "backends.inkling2.qualities.speed"},
    },
    "binaries": {
        "engine": engine_info,
        "arcane": engine_info,
        "universal": engine_info,
        "single": engine_info,
        "wide": engine_info,
        **({"tokenizer": finfo("bin/tokhelper")} if (stage / "bin" / "tokhelper").is_file() else {}),
        **({"native_tokenizer": finfo("bin/arcane_tokenizer")} if (stage / "bin" / "arcane_tokenizer").is_file() else {}),
        **({"voice": finfo("bin/arcane-voice")} if (stage / "bin" / "arcane-voice").is_file() else {}),
    },
    "server": {
        "inkling_entrypoint": finfo("server.py"),
        "universal_entrypoint": finfo("serve/universal_server.py"),
        **({"tts_helper": finfo("serve/tts_helper_server.py")} if (stage / "serve" / "tts_helper_server.py").is_file() else {}),
        **({"audio_helper": finfo("serve/audio_helper_server.py")} if (stage / "serve" / "audio_helper_server.py").is_file() else {}),
        **({"host_ram": finfo("serve/host_ram.py")} if (stage / "serve" / "host_ram.py").is_file() else {}),
        **({"residency": finfo("serve/residency.py")} if (stage / "serve" / "residency.py").is_file() else {}),
        **({"ws_stdlib": finfo("serve/ws_stdlib.py")} if (stage / "serve" / "ws_stdlib.py").is_file() else {}),
        **({"realtime_bridge": finfo("serve/realtime_bridge.py")} if (stage / "serve" / "realtime_bridge.py").is_file() else {}),
        **({"vision_shm_ring": finfo("serve/vision_shm_ring.py")} if (stage / "serve" / "vision_shm_ring.py").is_file() else {}),
        **({"omni_vision_policy": finfo("serve/omni_vision_policy.py")} if (stage / "serve" / "omni_vision_policy.py").is_file() else {}),
        **({"connect_exporters": finfo("serve/connect_exporters.py")} if (stage / "serve" / "connect_exporters.py").is_file() else {}),
        **({"tts_browser_demo": finfo("serve/examples/tts_browser_demo.html")} if (stage / "serve" / "examples" / "tts_browser_demo.html").is_file() else {}),
        **({"studio_config_example": finfo("serve/examples/arcane-studio.example.json")} if (stage / "serve" / "examples" / "arcane-studio.example.json").is_file() else {}),
        **({"studio_phase3_example": finfo("serve/examples/arcane-studio.phase3.example.json")} if (stage / "serve" / "examples" / "arcane-studio.phase3.example.json").is_file() else {}),
        **({"voice_licenses": finfo("share/ARCANE-VOICE-LICENSES.md")} if (stage / "share" / "ARCANE-VOICE-LICENSES.md").is_file() else {}),
        "on_card": finfo("scripts/on-card.sh"),
    },
}
(stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

(cd "$STAGE" && find . -type f ! -name 'SHA256SUMS.txt' -print0 | LC_ALL=C sort -z | sed -z 's|^\./||' | xargs -0 sha256sum > SHA256SUMS.txt)

TARBALL="$OUT_DIR/${PKG}.tar.gz"
tar -C "$STAGE_BASE" -czf "$TARBALL" -- "$PKG"
cp -p "$STAGE/manifest.json" "$OUT_DIR/manifest.json"
(cd "$OUT_DIR" && sha256sum "${PKG}.tar.gz" manifest.json > SHA256SUMS.txt)

# Strict zero-oneAPI verification across the unified Arcane binary + symlinks
VDIR="$(mktemp -d /tmp/arcane-verify-XXXXXX)"
tar -C "$VDIR" -xzf "$TARBALL"
UNP="$VDIR/$PKG"
(cd "$UNP" && sha256sum -c SHA256SUMS.txt >/dev/null)
arcane_packs verify "$UNP/bin/arcane" "$UNP/bin/packs"
bash -n "$UNP/scripts/on-card.sh"
python3 -m py_compile "$UNP/server.py" "$UNP/serve/universal_server.py" \
  "$UNP/serve/audio_helper_server.py" "$UNP/serve/tts_helper_server.py"
for helper_mod in host_ram.py residency.py ws_stdlib.py realtime_bridge.py vision_shm_ring.py omni_vision_policy.py connect_exporters.py; do
  if [[ -f "$UNP/serve/$helper_mod" ]]; then
    python3 -m py_compile "$UNP/serve/$helper_mod"
  fi
done
python3 -I - "$UNP/serve" <<'PY'
import importlib, json, sys
from pathlib import Path
serve_dir = Path(sys.argv[1])
sys.path.insert(0, str(serve_dir))
loaded = {}
for mod_name in ("host_ram", "residency", "ws_stdlib", "realtime_bridge", "vision_shm_ring", "omni_vision_policy", "connect_exporters"):
    if (serve_dir / f"{mod_name}.py").is_file():
        loaded[mod_name] = importlib.import_module(mod_name)
ex_dir = serve_dir / "examples"
if ex_dir.is_dir():
    for ex_json in sorted(ex_dir.glob("*.json")):
        json.loads(ex_json.read_text(encoding="utf-8"))
        if "residency" in loaded and ex_json.name.startswith("arcane-studio"):
            loaded["residency"].load_studio_config(ex_json)
PY
[[ -s "$UNP/serve/examples/tts_browser_demo.html" ]] || { echo "ERROR: missing serve/examples/tts_browser_demo.html" >&2; exit 1; }
cmp -s "$INK_DRAFT_VOCAB" "$UNP/share/dsp-vocab-freq.txt" || { echo "ERROR: share/dsp-vocab-freq.txt missing or differs" >&2; exit 1; }
python3 "$UNP/serve/universal_server.py" --help >/dev/null
for link in b70_engine ink_run ink_run_multi inkling2; do
  [[ -L "$UNP/bin/$link" && "$(readlink "$UNP/bin/$link")" == "arcane" && -x "$UNP/bin/$link" ]] || { echo "ERROR: missing or invalid symlink bin/$link" >&2; exit 1; }
done
check_bins=("$UNP/bin/arcane" "$UNP/lib/libur_loader.so.0")
for opt_lib in libur_adapter_level_zero.so.0 libur_adapter_level_zero_v2.so.0; do
  [[ -f "$UNP/lib/$opt_lib" ]] && check_bins+=("$UNP/lib/$opt_lib")
done
[[ -f "$UNP/bin/tokhelper" ]] && check_bins+=("$UNP/bin/tokhelper")
[[ -f "$UNP/bin/arcane_tokenizer" ]] && check_bins+=("$UNP/bin/arcane_tokenizer")
[[ -f "$UNP/bin/arcane-voice" ]] && check_bins+=("$UNP/bin/arcane-voice")
if [[ -d "$UNP/bin/packs" ]]; then
  for so in "$UNP"/bin/packs/*.so; do
    [[ -f "$so" ]] && check_bins+=("$so")
  done
fi
for b in "${check_bins[@]}"; do
  if ! ldd_out="$(env -u LD_LIBRARY_PATH LD_LIBRARY_PATH="$UNP/lib" ldd -r "$b" 2>&1)"; then
    echo "ERROR: ldd -r failed for $b: $ldd_out" >&2
    exit 1
  fi
  if grep -qE "not found|undefined symbol" <<< "$ldd_out"; then
    echo "ERROR: unresolved shared lib or symbol in $b: $ldd_out" >&2
    exit 1
  fi
  if grep -q "/opt/intel/oneapi" <<< "$ldd_out"; then
    echo "ERROR: host oneAPI leak in $b: $ldd_out" >&2
    exit 1
  fi
done
env -i PATH=/usr/bin:/bin LD_LIBRARY_PATH="$UNP/lib" "$UNP/bin/arcane" --help >/dev/null
env -i PATH=/usr/bin:/bin LD_LIBRARY_PATH="$UNP/lib" "$UNP/bin/b70_engine" --help >/dev/null
if [[ -f "$UNP/bin/arcane-voice" ]]; then
  env -i PATH=/usr/bin:/bin "$UNP/bin/arcane-voice" --help >/dev/null
fi
ls -lh "$TARBALL" "$OUT_DIR/manifest.json" "$OUT_DIR/SHA256SUMS.txt"
cat "$OUT_DIR/SHA256SUMS.txt"
echo "==> Unified single-binary zero-oneAPI Arcane verification PASSED cleanly!"
