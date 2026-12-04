#!/usr/bin/env bash
# make-b70-runtime-release.sh — Package ONE unified zero-oneAPI Intel Arc Pro B70 runtime tarball
# containing BOTH:
#   1) Flagship Inkling-2-Mini Xe2 engine (bin/ink_run, bin/ink_run_multi, server.py, configs/)
#   2) Universal Xe2 multi-arch engine (bin/b70_engine with built-in native GGUF BPE tokenizer,
#      serve/universal_server.py with continuous wide-batching & multi-replica DP) for
#      qwen4exp / gemma4 / qwen35 / qwen35moe / qwen3 / qwen3moe / qwen2 / llama / phi3
# sharing ONE copy of lib/ (Intel SYCL + Level Zero UR + UMF libs; zero oneAPI, zero llama.cpp!).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

VERSION="v0.9-universal"
TAG="b70-runtime-v0.9-universal"
INK_VER="win62"
INK_COMMIT="d2d1c7db82"
UNIV_VER="v0.9"
GPU_TARGET="bmg_g31"
OS_LABEL="ubuntu2404"
ARCH="x86_64"
INK_SRC_DIR=""
UNIV_BIN=""
OUT_DIR="/tmp/b70-runtime-dist"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --ink-ver) INK_VER="$2"; shift 2 ;;
    --ink-commit) INK_COMMIT="$2"; shift 2 ;;
    --univ-ver) UNIV_VER="$2"; shift 2 ;;
    --ink-dir) INK_SRC_DIR="$2"; shift 2 ;;
    --univ-bin) UNIV_BIN="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

[[ -n "$INK_SRC_DIR" && -d "$INK_SRC_DIR" ]] || { echo "ERROR: --ink-dir <unpacked inkling2 release dir> required" >&2; exit 1; }
[[ -n "$UNIV_BIN" && -f "$UNIV_BIN" ]] || { echo "ERROR: --univ-bin <path/to/b70_engine> required" >&2; exit 1; }

UNIV_SERVER="$REPO_ROOT/experiments/own-xpu-runtime/b70-engine/serve/universal_server.py"
[[ -f "$UNIV_SERVER" ]] || { echo "ERROR: missing $UNIV_SERVER" >&2; exit 1; }

for req in "$INK_SRC_DIR/bin/ink_run" "$INK_SRC_DIR/bin/ink_run_multi" \
           "$INK_SRC_DIR/server.py" "$INK_SRC_DIR/chat_template.jinja" "$INK_SRC_DIR/lib/libsycl.so.9"; do
  [[ -f "$req" ]] || { echo "ERROR: missing $req" >&2; exit 1; }
done

STAGE_BASE="$(mktemp -d /tmp/b70-runtime-stage-XXXXXX)"
VDIR=""
cleanup() { rm -rf "$STAGE_BASE" ${VDIR:+"$VDIR"}; }
trap cleanup EXIT

PKG="b70-runtime-${VERSION}-${GPU_TARGET}-${OS_LABEL}-${ARCH}"
STAGE="$STAGE_BASE/$PKG"
mkdir -p "$STAGE/bin" "$STAGE/lib" "$STAGE/serve" "$STAGE/scripts" "$STAGE/configs" "$OUT_DIR"

# 1) Copy ALL binaries (Inkling-2-Mini flagship + Universal Xe2 engine; b70_engine has native tokenizer)
cp -p "$INK_SRC_DIR/bin/ink_run" "$STAGE/bin/ink_run"
cp -p "$INK_SRC_DIR/bin/ink_run_multi" "$STAGE/bin/ink_run_multi"
if [[ -f "$INK_SRC_DIR/bin/tokhelper" ]]; then
  cp -p "$INK_SRC_DIR/bin/tokhelper" "$STAGE/bin/tokhelper"
fi
cp -p "$UNIV_BIN" "$STAGE/bin/b70_engine"
chmod 0755 "$STAGE/bin/"*

# 2) ONE shared copy of the 9 redistributable Intel SYCL + Level Zero UR + UMF runtime libs
cp -p "$INK_SRC_DIR/lib/"* "$STAGE/lib/"
chmod 0755 "$STAGE/lib/"*.so*

# 3) Copy servers, UI, templates, and preset configs
cp -p "$INK_SRC_DIR/server.py" "$STAGE/server.py"
cp -p "$INK_SRC_DIR/chat_template.jinja" "$STAGE/chat_template.jinja"
[[ -f "$INK_SRC_DIR/chat.html" ]] && cp -p "$INK_SRC_DIR/chat.html" "$STAGE/chat.html"
[[ -d "$INK_SRC_DIR/configs" ]] && cp -p "$INK_SRC_DIR/configs/"* "$STAGE/configs/"
[[ -f "$INK_SRC_DIR/scripts/run-server.sh" ]] && cp -p "$INK_SRC_DIR/scripts/run-server.sh" "$STAGE/scripts/run-server.sh"
cp -p "$UNIV_SERVER" "$STAGE/serve/universal_server.py"
chmod 0755 "$STAGE/serve/universal_server.py"

# 4) Unified portable on-card.sh:
#    - Injects shared lib/ (zero Intel oneAPI install required)
#    - Locks single, split, TP=2, and TP=4 cards via flock
#    - Sets ONEAPI_DEVICE_SELECTOR=level_zero:$card when launching b70_engine for strict single-card isolation
cat > "$STAGE/scripts/on-card.sh" <<'EOF'
#!/usr/bin/env bash
# Unified portable on-card.sh <card> <command ...>
# Handles ink_run (1x/2x/4x TP & split), ink_run_multi (wide/DP), and b70_engine (strict card isolation).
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
if [ "$cmd_base" != "ink_run_multi" ] && [ "$cmd_base" != "b70_engine" ]; then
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
if [ "$cmd_base" = "b70_engine" ]; then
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

# 5) Unified manifest.json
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

manifest = {
    "format": "b70-runtime-release-v1",
    "engine": "b70-runtime",
    "version": version,
    "tag": tag,
    "gpu_target": f"intel_gpu_{gpu_target}",
    "os": f"linux-{os_label}",
    "arch": arch,
    "glibc_min": "2.39",
    "sycl_runtime": "bundled (zero Intel oneAPI install required)",
    "sycl_bundled": True,
    "backends": {
        "inkling2": {
            "version": ink_ver,
            "source_commit": ink_commit,
            "architectures": ["inkling2_loop"],
            "binary": "bin/ink_run",
            "wide_binary": "bin/ink_run_multi",
            "server": "server.py",
            "qualities": {
                "lossless": {"supported": True, "default": True, "kv_cache": "FP16"},
                "balanced": {"supported": False, "fallback": "lossless"},
                "speed": {"supported": False, "fallback": "lossless"},
            },
        },
        "b70-universal": {
            "version": univ_ver,
            "architectures": ["llama", "qwen2", "qwen3", "qwen3moe", "phi3", "gemma4", "qwen35", "qwen35moe", "qwen4exp"],
            "tensor_parallel": [1, 2, 4],
            "wide_batch_max_slots": 32,
            "continuous_wide_batching": True,
            "multi_replica_dp": True,
            "mtp_max_depth": 7,
            "mtp_adaptive": True,
            "native_tokenizer": True,
            "xmx_dpas_prefill": True,
            "supported_quants": ["Q8_0", "Q4_K", "Q5_K", "Q6_K", "Q4_0", "Q5_0", "IQ4_XS", "IQ4_NL", "NVFP4", "F16", "BF16", "F32"],
            "binary": "bin/b70_engine",
            "server": "serve/universal_server.py",
            "python_deps": "none (Python 3 stdlib only)",
            "qualities": {
                "lossless": {"supported": True, "default": True, "kv_cache": "FP16"},
                "balanced": {"supported": True, "kv_cache": "Q8_0 (-47% KV VRAM & bandwidth)"},
                "speed": {"supported": True, "fallback": "balanced", "kv_cache": "Q8_0"},
            },
        },
    },
    "qualities": {
        "lossless": {"supported": True, "default": True, "kv_cache": "FP16"},
        "balanced": {"supported": False, "fallback": "lossless"},
        "speed": {"supported": False, "fallback": "lossless"},
    },
    "binaries": {
        "single": finfo("bin/ink_run"),
        "wide": finfo("bin/ink_run_multi"),
        "universal": finfo("bin/b70_engine"),
        **({"tokenizer": finfo("bin/tokhelper")} if (stage / "bin" / "tokhelper").is_file() else {}),
    },
    "server": {
        "inkling_entrypoint": finfo("server.py"),
        "universal_entrypoint": finfo("serve/universal_server.py"),
        "on_card": finfo("scripts/on-card.sh"),
    },
}
(stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

(cd "$STAGE" && find . -type f ! -name 'SHA256SUMS.txt' | sed 's|^\./||' | sort | xargs sha256sum > SHA256SUMS.txt)

TARBALL="$OUT_DIR/${PKG}.tar.gz"
tar -C "$STAGE_BASE" -czf "$TARBALL" "$PKG"
cp -p "$STAGE/manifest.json" "$OUT_DIR/manifest.json"
(cd "$OUT_DIR" && sha256sum "${PKG}.tar.gz" manifest.json > SHA256SUMS.txt)

# Strict zero-oneAPI verification across ALL 4 binaries
VDIR="$(mktemp -d /tmp/b70-runtime-verify-XXXXXX)"
tar -C "$VDIR" -xzf "$TARBALL"
UNP="$VDIR/$PKG"
(cd "$UNP" && sha256sum -c SHA256SUMS.txt >/dev/null)
bash -n "$UNP/scripts/on-card.sh"
python3 -m py_compile "$UNP/server.py" "$UNP/serve/universal_server.py"
python3 "$UNP/serve/universal_server.py" --help >/dev/null
check_bins=("$UNP/bin/ink_run" "$UNP/bin/ink_run_multi" "$UNP/bin/b70_engine" "$UNP/lib/libur_adapter_level_zero.so.0")
[[ -f "$UNP/bin/tokhelper" ]] && check_bins+=("$UNP/bin/tokhelper")
for b in "${check_bins[@]}"; do
  if env -u LD_LIBRARY_PATH LD_LIBRARY_PATH="$UNP/lib" ldd "$b" | grep -q "not found"; then
    echo "ERROR: unresolved shared lib in $b" >&2
    exit 1
  fi
done
ls -lh "$TARBALL" "$OUT_DIR/manifest.json" "$OUT_DIR/SHA256SUMS.txt"
cat "$OUT_DIR/SHA256SUMS.txt"
echo "==> Unified zero-oneAPI b70-runtime verification PASSED cleanly!"
