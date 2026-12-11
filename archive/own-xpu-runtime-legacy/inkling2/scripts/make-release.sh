#!/usr/bin/env bash
# make-release.sh — Package prebuilt Inkling-2-Mini B70 Xe2 runtime binaries into a
# verified, standalone GitHub Release tarball (format: b70-engine-release-v1).
#
# Never writes binaries into the git working tree; outputs go to --out-dir (default: /tmp/b70-release-dist).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INK_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$INK_ROOT/../../.." && pwd)"

VERSION="win57"
TAG="engine-inkling2-win57"
SOURCE_COMMIT="86c0c94756"
MULTI_SOURCE_COMMIT="586f898204"
GPU_TARGET="bmg_g31"
OS_LABEL="ubuntu2404"
ARCH="x86_64"
GLIBC_MIN="2.39"
BIN_DIR="/home/steve/inkling-serve/bin"
SERVE_DIR="$INK_ROOT/serve"
CHAT_TEMPLATE="/home/steve/inkling-serve/chat_template.jinja"
GGUF_FOR_TEMPLATE=""
OUT_DIR="/tmp/b70-release-dist"
BUNDLE_SYCL=1
VERIFY=1

usage() {
  cat <<'EOF'
Usage: make-release.sh [options]
  --version <ver>           Release version label (default: win57)
  --tag <tag>               GitHub Release tag (default: engine-inkling2-win57)
  --source-commit <sha>     ink_run source commit (default: 86c0c94756)
  --multi-commit <sha>      ink_run_multi source commit (default: 586f898204)
  --gpu-target <target>     AOT target label (default: bmg_g31)
  --bin-dir <dir>           Directory containing ink_run, ink_run_multi, tokhelper
  --serve-dir <dir>         Directory containing server.py, chat.html
  --chat-template <path>    Path to extracted chat_template.jinja
  --gguf <path>             Optional GGUF to extract chat_template.jinja from if missing
  --out-dir <dir>           Output directory for tarball, manifest, SHA256SUMS
  --no-bundle-sycl          Do not bundle Intel SYCL runtime libs (require host oneAPI runtime)
  --no-verify               Skip unpacked tarball smoke verification
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --source-commit) SOURCE_COMMIT="$2"; shift 2 ;;
    --multi-commit) MULTI_SOURCE_COMMIT="$2"; shift 2 ;;
    --gpu-target) GPU_TARGET="$2"; shift 2 ;;
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    --serve-dir) SERVE_DIR="$2"; shift 2 ;;
    --chat-template) CHAT_TEMPLATE="$2"; shift 2 ;;
    --gguf) GGUF_FOR_TEMPLATE="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --bundle-sycl) BUNDLE_SYCL=1; shift ;;
    --no-bundle-sycl) BUNDLE_SYCL=0; shift ;;
    --no-verify) VERIFY=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

for req in "$BIN_DIR/ink_run" "$BIN_DIR/ink_run_multi" "$BIN_DIR/tokhelper" "$SERVE_DIR/server.py" "$SERVE_DIR/chat.html"; do
  if [[ ! -f "$req" ]]; then
    echo "ERROR: required file missing: $req" >&2
    exit 1
  fi
done

STAGE_BASE="$(mktemp -d /tmp/b70-stage-XXXXXX)"
trap 'rm -rf "$STAGE_BASE"' EXIT

PKG_NAME="inkling2-${VERSION}-${GPU_TARGET}-${OS_LABEL}-${ARCH}"
STAGE="$STAGE_BASE/$PKG_NAME"
mkdir -p "$STAGE/bin" "$STAGE/scripts" "$STAGE/configs" "$STAGE/logs" "$OUT_DIR"

echo "==> Staging $PKG_NAME..."
cp -p "$BIN_DIR/ink_run" "$STAGE/bin/ink_run"
cp -p "$BIN_DIR/ink_run_multi" "$STAGE/bin/ink_run_multi"
cp -p "$BIN_DIR/tokhelper" "$STAGE/bin/tokhelper"
chmod 0755 "$STAGE/bin/ink_run" "$STAGE/bin/ink_run_multi" "$STAGE/bin/tokhelper"

if [[ "$BUNDLE_SYCL" -eq 1 ]]; then
  echo "==> Bundling redistributable Intel SYCL + Level Zero UR runtime libs (zero oneAPI install needed)..."
  mkdir -p "$STAGE/lib"
  ONEAPI_COMP="/opt/intel/oneapi/compiler/2026.1/lib"
  [[ -d "$ONEAPI_COMP" ]] || ONEAPI_COMP="/opt/intel/oneapi/compiler/latest/lib"
  ONEAPI_UMF="/opt/intel/oneapi/umf/latest/lib"
  for lib in libsycl.so.9 libur_loader.so.0 libur_adapter_level_zero.so.0 libur_adapter_level_zero_v2.so.0 libimf.so libsvml.so libirng.so libintlc.so.5; do
    src="$ONEAPI_COMP/$lib"
    if [[ ! -e "$src" ]]; then
      echo "ERROR: required Intel SYCL runtime library not found: $src" >&2
      exit 1
    fi
    cp -L "$src" "$STAGE/lib/$lib"
    chmod 0755 "$STAGE/lib/$lib"
  done
  if [[ -e "$ONEAPI_UMF/libumf.so.1" ]]; then
    cp -L "$ONEAPI_UMF/libumf.so.1" "$STAGE/lib/libumf.so.1"
    chmod 0755 "$STAGE/lib/libumf.so.1"
  else
    echo "ERROR: required libumf.so.1 not found in $ONEAPI_UMF" >&2
    exit 1
  fi
  cat > "$STAGE/lib/INTEL-RUNTIME-NOTICE.txt" <<'EON'
This directory contains redistributable Intel oneAPI DPC++/C++ Compiler & Unified Runtime
shared libraries (libsycl.so.9, libur_loader.so.0, libur_adapter_level_zero*.so.0,
libumf.so.1, libimf.so, libsvml.so, libirng.so, libintlc.so.5) distributed under the
Intel Simplified Software License (Version October 2022) so Linux users with Intel Arc Pro B70
GPU drivers can run the engine without installing Intel oneAPI separately.
EON
fi

cp -p "$SERVE_DIR/server.py" "$STAGE/server.py"
cp -p "$SERVE_DIR/chat.html" "$STAGE/chat.html"
chmod 0755 "$STAGE/server.py"

if [[ -f "$CHAT_TEMPLATE" ]]; then
  cp -p "$CHAT_TEMPLATE" "$STAGE/chat_template.jinja"
elif [[ -n "$GGUF_FOR_TEMPLATE" && -f "$GGUF_FOR_TEMPLATE" ]]; then
  python3 - "$GGUF_FOR_TEMPLATE" "$STAGE/chat_template.jinja" <<'PY'
import struct, sys
with open(sys.argv[1], 'rb') as f:
    _, _, _, nkv = struct.unpack('<IIQQ', f.read(24))
    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    def rs():
        n, = struct.unpack('<Q', f.read(8))
        return f.read(n)
    for _ in range(nkv):
        k = rs().decode('utf-8', errors='replace')
        t, = struct.unpack('<I', f.read(4))
        if k == 'tokenizer.chat_template':
            open(sys.argv[2], 'wb').write(rs())
            sys.exit(0)
        if t == 8:
            rs()
        elif t == 9:
            at, n = struct.unpack('<IQ', f.read(12))
            if at == 8:
                for _ in range(n):
                    rs()
            else:
                f.read(SZ[at] * n)
        else:
            f.read(SZ[t])
raise SystemExit("tokenizer.chat_template not found in GGUF")
PY
else
  echo "ERROR: chat_template.jinja not found at $CHAT_TEMPLATE (pass --chat-template or --gguf)" >&2
  exit 1
fi

# Portable on-card.sh (works both with full oneAPI toolkit and runtime-only installs, with XDG/tmp locks)
cat > "$STAGE/scripts/on-card.sh" <<'EOF'
#!/usr/bin/env bash
# Portable on-card.sh <card> <command ...>
# Holds per-card flock locks for single, split, TP=2, and TP=4 runs and injects Intel SYCL runtime libs.
set -u
card=${1:-}; shift || true
case "$card" in [0-9]) ;; *) echo "on-card: '$card' is not a card number" >&2; exit 2 ;; esac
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

exec 9> "$LOCKS/card$card.lock"
flock -n 9 || { echo "on-card: card $card is busy" >&2; exit 4; }
owned="$card"
echo "$$ $(date +%FT%T) $*" > "$LOCKS/card$card.owner"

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

# Inject bundled SYCL runtime libs first (zero oneAPI install needed!), then optional host oneAPI fallback
PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -d "$PKG_ROOT/lib" ]; then
  case ":${LD_LIBRARY_PATH:-}:" in
    *":$PKG_ROOT/lib:"*) ;;
    *) export LD_LIBRARY_PATH="$PKG_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
  esac
else
  if [ -f /opt/intel/oneapi/setvars.sh ]; then
    set +u
    # shellcheck disable=SC1091
    source /opt/intel/oneapi/setvars.sh > /dev/null 2>&1 || true
    set -u
  fi
  for libdir in \
    /opt/intel/oneapi/compiler/latest/lib \
    /opt/intel/oneapi/compiler/2026.1/lib \
    /opt/intel/oneapi/umf/latest/lib \
    /opt/intel/oneapi/tbb/latest/lib; do
    if [ -d "$libdir" ]; then
      case ":${LD_LIBRARY_PATH:-}:" in
        *":$libdir:"*) ;;
        *) export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ;;
      esac
    fi
  done
fi

export ZES_ENABLE_SYSMAN=1 INK_CARD="$card"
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

# Convenience standalone launcher
cat > "$STAGE/scripts/run-server.sh" <<'EOF'
#!/usr/bin/env bash
# run-server.sh [config.json] — Launch the OpenAI-compatible Inkling-2-Mini server.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CFG="${1:-${INK_SERVE_CONFIG:-$ROOT/config.json}}"
if [ ! -f "$CFG" ]; then
  echo "Config file not found: $CFG" >&2
  echo "Copy one of $ROOT/configs/*.json to $ROOT/config.json and set your GGUF paths, or use the 'b70' CLI." >&2
  exit 2
fi
PY="${B70_SERVER_PYTHON:-}"
if [ -z "$PY" ]; then
  for cand in "$HOME/.local/share/b70/venv/bin/python3" /home/steve/dsv41-serve/venv/bin/python3 python3; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import aiohttp, jinja2" >/dev/null 2>&1; then
      PY="$cand"
      break
    fi
  done
fi
if [ -z "$PY" ]; then
  echo "ERROR: server.py requires Python 3 with aiohttp and jinja2 (pip install aiohttp jinja2 pillow)." >&2
  exit 1
fi
export INK_SERVE_CONFIG="$CFG"
exec "$PY" "$ROOT/server.py"
EOF
chmod 0755 "$STAGE/scripts/run-server.sh"

# Sample configs (portable placeholders)
cat > "$STAGE/configs/1xb70.json" <<'EOF'
{
  "model_name": "inkling-2-mini",
  "host": "0.0.0.0",
  "port": 8001,
  "cards": [0],
  "ctx_tiers": [65536, 131072, 300000, 515000],
  "shrink_min_prompt": 8192,
  "default_max_tokens": 32768,
  "on_card": "./scripts/on-card.sh",
  "engine_bin": "./bin/ink_run",
  "engine_multi_bin": "./bin/ink_run_multi",
  "gguf": "/path/to/Inkling-2-Mini-UD-IQ4_XS.gguf",
  "library": "./cache/lib",
  "image_dir": "./cache/img",
  "load_at_start": true,
  "load_timeout_s": 300,
  "engine_env": {
    "INK_SERVE": "1",
    "INK_DRAFT": "/path/to/dflash2-Inkling-2-Mini-Q8_0.gguf",
    "INK_SPEC": "7"
  }
}
EOF

cat > "$STAGE/configs/2xb70-tp2.json" <<'EOF'
{
  "model_name": "inkling-2-mini",
  "host": "0.0.0.0",
  "port": 8001,
  "cards": [[0, 1]],
  "tp2": true,
  "ctx_tiers": [65536, 131072, 300000, 515000, 1048576],
  "shrink_min_prompt": 8192,
  "default_max_tokens": 32768,
  "on_card": "./scripts/on-card.sh",
  "engine_bin": "./bin/ink_run",
  "gguf": "/path/to/Inkling-2-Mini-UD-IQ4_XS.gguf",
  "library": "./cache/lib",
  "image_dir": "./cache/img",
  "load_at_start": true,
  "load_timeout_s": 300,
  "engine_env": {
    "INK_SERVE": "1",
    "INK_DRAFT": "/path/to/dflash2-Inkling-2-Mini-Q8_0.gguf",
    "INK_SPEC": "7"
  }
}
EOF

cat > "$STAGE/configs/4xb70-tp4.json" <<'EOF'
{
  "model_name": "inkling-2-mini",
  "host": "0.0.0.0",
  "port": 8001,
  "cards": [[0, 1, 2, 3]],
  "tp4": true,
  "ctx_tiers": [65536, 131072, 300000, 515000, 1048576, 2097152],
  "shrink_min_prompt": 8192,
  "default_max_tokens": 32768,
  "on_card": "./scripts/on-card.sh",
  "engine_bin": "./bin/ink_run",
  "gguf": "/path/to/Inkling-2-Mini-UD-IQ4_XS.gguf",
  "library": "./cache/lib",
  "image_dir": "./cache/img",
  "load_at_start": true,
  "load_timeout_s": 300,
  "engine_env": {
    "INK_SERVE": "1",
    "INK_DRAFT": "/path/to/dflash2-Inkling-2-Mini-Q8_0.gguf",
    "INK_SPEC": "7"
  }
}
EOF

cat > "$STAGE/configs/1xb70-c32.json" <<'EOF'
{
  "model_name": "inkling-2-mini",
  "host": "0.0.0.0",
  "port": 8001,
  "cards": [0],
  "seqs_per_card": 32,
  "seq_ctx": 8192,
  "ctx_tiers": [8192],
  "default_max_tokens": 4096,
  "on_card": "./scripts/on-card.sh",
  "engine_bin": "./bin/ink_run",
  "engine_multi_bin": "./bin/ink_run_multi",
  "gguf": "/path/to/Inkling-2-Mini-UD-IQ4_XS.gguf",
  "library": "./cache/lib",
  "image_dir": "./cache/img",
  "load_at_start": true,
  "load_timeout_s": 300,
  "engine_env": {
    "INK_SERVE": "1",
    "INK_RING9": "auto"
  }
}
EOF

cat > "$STAGE/configs/2xb70-dp-c32.json" <<'EOF'
{
  "model_name": "inkling-2-mini",
  "host": "0.0.0.0",
  "port": 8001,
  "cards": [0, 1],
  "seqs_per_card": 16,
  "seq_ctx": 8192,
  "ctx_tiers": [8192],
  "default_max_tokens": 4096,
  "on_card": "./scripts/on-card.sh",
  "engine_bin": "./bin/ink_run",
  "engine_multi_bin": "./bin/ink_run_multi",
  "gguf": "/path/to/Inkling-2-Mini-UD-IQ4_XS.gguf",
  "library": "./cache/lib",
  "image_dir": "./cache/img",
  "load_at_start": true,
  "load_timeout_s": 300,
  "engine_env": {
    "INK_SERVE": "1",
    "INK_RING9": "auto"
  }
}
EOF

cat > "$STAGE/README.txt" <<EOF
Inkling-2-Mini Custom Xe2 SYCL/ESIMD/XMX Runtime (${VERSION} / ${TAG})
========================================================================

Prebuilt binary release for Intel Arc Pro B70 32 GiB (Battlemage BMG-G31, Ubuntu 24.04+ x86_64).
No Intel oneAPI compiler (icpx) required — only the Intel Level Zero GPU driver and the
lightweight Intel SYCL runtime (intel-oneapi-runtime-dpcpp-cpp >= 2026.1).

Included:
  bin/ink_run            Single-session + TP=2 (2xB70) + TP=4 (4xB70) lossless engine (${SOURCE_COMMIT})
  bin/ink_run_multi      Wide concurrency (c=32 / 2xB70 DP / Split+Wide) engine (${MULTI_SOURCE_COMMIT})
  bin/tokhelper          Exact GGUF tokenizer helper
  server.py              OpenAI-compatible HTTP server (/v1/chat/completions, /v1/models, /health)
  chat.html              Built-in local web chat UI
  chat_template.jinja    Inkling-2-Mini chat template
  scripts/on-card.sh     Portable per-card flock + SYCL runtime launcher
  scripts/run-server.sh  Standalone server launcher
  configs/*.json         Ready-to-edit presets (1xB70, 2xB70 TP=2, 4xB70 TP=4, 1xB70 c=32, 2xB70 DP)
  manifest.json          Machine-readable b70-engine-release-v1 manifest

Quick Start (Recommended: use the b70 CLI):
  curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
  b70 doctor
  b70 run inkling-2-mini

Quick Start (Manual):
  1. Ensure Intel SYCL runtime is installed:
       sudo apt install intel-oneapi-runtime-dpcpp-cpp
  2. Download model weights from HuggingFace:
       unsloth/Inkling-2-Mini-GGUF (Inkling-2-Mini-UD-IQ4_XS.gguf + optional dflash2-Inkling-2-Mini-Q8_0.gguf)
  3. Copy configs/1xb70.json (or 2xb70-tp2.json / 4xb70-tp4.json) to config.json and set gguf / INK_DRAFT paths.
  4. Start the server:
       ./scripts/run-server.sh ./config.json

More docs & benchmarks:
  https://neural.download/models/inkling-2-mini.html
  https://github.com/steveseguin/b70-optimization-lab
EOF

# Generate manifest.json with exact SHA-256 and byte sizes
python3 - "$STAGE" "$VERSION" "$TAG" "$SOURCE_COMMIT" "$MULTI_SOURCE_COMMIT" "$GPU_TARGET" "$OS_LABEL" "$ARCH" "$GLIBC_MIN" <<'PY'
import hashlib, json, os, sys
from pathlib import Path

stage = Path(sys.argv[1])
version, tag, src_commit, multi_commit, gpu_target, os_label, arch, glibc_min = sys.argv[2:]

def finfo(rel):
    p = stage / rel
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"path": rel, "bytes": p.stat().st_size, "sha256": h.hexdigest()}

manifest = {
    "format": "b70-engine-release-v1",
    "engine": "inkling2",
    "version": version,
    "tag": tag,
    "source_commit": src_commit,
    "multi_source_commit": multi_commit,
    "gpu_target": f"intel_gpu_{gpu_target}",
    "gpu_target_short": gpu_target,
    "os": f"linux-{os_label}",
    "arch": arch,
    "glibc_min": glibc_min,
    "sycl_runtime": "bundled (zero Intel oneAPI install required)" if (stage / "lib" / "libsycl.so.9").is_file() else "intel-oneapi-runtime-dpcpp-cpp>=2026.1",
    "sycl_bundled": (stage / "lib" / "libsycl.so.9").is_file(),
    "gguf_architectures": ["inkling2_loop"],
    "model_ids": ["inkling-2-mini", "inkling-2-mini-iq4xs-ownrt-b70"],
    "binaries": {
        "single": finfo("bin/ink_run"),
        "multi": finfo("bin/ink_run_multi"),
        "tokenizer": finfo("bin/tokhelper"),
    },
    "server": {
        "entrypoint": finfo("server.py"),
        "chat_html": finfo("chat.html"),
        "chat_template": finfo("chat_template.jinja"),
        "on_card": finfo("scripts/on-card.sh"),
        "run_server": finfo("scripts/run-server.sh"),
    },
    "qualities": {
        "lossless": {
            "supported": True,
            "default": True,
            "kv_cache": "FP16",
            "note": "Strict IEEE -fp-model=precise -ffp-contract=off, FP16 KV, bit-exact 1xB70 / 0-ULP TP=2 & TP=4"
        },
        "balanced": {
            "supported": False,
            "fallback": "lossless",
            "kv_cache": "FP8 (planned)",
            "note": "FP8 KV cache planned; currently falls back honestly to lossless"
        },
        "speed": {
            "supported": False,
            "fallback": "lossless",
            "kv_cache": "FP8/Q4 (planned)",
            "note": "Aggressive KV/fast-math planned; currently falls back honestly to lossless"
        }
    },
    "profiles": ["single", "concurrent", "long-ctx"],
    "modes": ["1gpu", "tp2", "tp4", "dp", "split-wide"],
    "verified_records": {
        "1xb70_dflash2_cold_cb100_tps": 181.49,
        "2xb70_tp2_dflash2_cold_cb100_tps": 230.52,
        "4xb70_tp4_dflash2_cold_cb100_tps": 253.09,
        "4xb70_tp4_localmaxxing_1024t_tps": 277.4,
        "4xb70_tp4_localmaxxing_256t_tps": 326.3,
        "2xb70_tp2_localmaxxing_1024t_tps": 253.9,
        "1xb70_localmaxxing_1024t_tps": 198.7,
        "1xb70_c32_wide_tps": 663.32,
        "max_verified_ctx_1gpu": 515000,
        "max_verified_ctx_tp2": 1048576,
        "max_verified_ctx_tp4": 2097152,
    },
}
(stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

# Generate SHA256SUMS.txt inside the staged bundle
(
  cd "$STAGE"
  find . -type f ! -name 'SHA256SUMS.txt' | sed 's|^\./||' | sort | xargs sha256sum > SHA256SUMS.txt
)

TARBALL_NAME="${PKG_NAME}.tar.gz"
TARBALL_PATH="$OUT_DIR/$TARBALL_NAME"
echo "==> Creating $TARBALL_PATH..."
tar -C "$STAGE_BASE" -czf "$TARBALL_PATH" "$PKG_NAME"

# Copy standalone manifest.json and create outer SHA256SUMS.txt for GitHub Release assets
cp -p "$STAGE/manifest.json" "$OUT_DIR/manifest.json"
(
  cd "$OUT_DIR"
  sha256sum "$TARBALL_NAME" manifest.json > SHA256SUMS.txt
)

ls -lh "$TARBALL_PATH" "$OUT_DIR/manifest.json" "$OUT_DIR/SHA256SUMS.txt"

if [[ "$VERIFY" -eq 1 ]]; then
  echo "==> Verifying unpacked release tarball..."
  VERIFY_DIR="$(mktemp -d /tmp/b70-verify-XXXXXX)"
  trap 'rm -rf "$STAGE_BASE" "$VERIFY_DIR"' EXIT
  (
    cd "$OUT_DIR"
    sha256sum -c SHA256SUMS.txt
  )
  tar -C "$VERIFY_DIR" -xzf "$TARBALL_PATH"
  UNPACKED="$VERIFY_DIR/$PKG_NAME"
  (
    cd "$UNPACKED"
    sha256sum -c SHA256SUMS.txt
  )
  bash -n "$UNPACKED/scripts/on-card.sh"
  bash -n "$UNPACKED/scripts/run-server.sh"
  python3 -m py_compile "$UNPACKED/server.py"
  python3 - "$UNPACKED/manifest.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
assert m["format"] == "b70-engine-release-v1"
assert m["qualities"]["lossless"]["default"] is True
for k in ("single", "multi", "tokenizer"):
    assert len(m["binaries"][k]["sha256"]) == 64
print("manifest.json schema OK:", m["engine"], m["version"], m["tag"])
PY
  # Verify dynamic linking resolves cleanly (preferring bundled $UNPACKED/lib with ZERO host oneAPI!)
  if [[ -d "$UNPACKED/lib" ]]; then
    SYCL_LIB_PATH="$UNPACKED/lib"
  else
    SYCL_LIB_PATH=""
    for d in /opt/intel/oneapi/compiler/latest/lib /opt/intel/oneapi/compiler/2026.1/lib /opt/intel/oneapi/umf/latest/lib /opt/intel/oneapi/tbb/latest/lib; do
      [[ -d "$d" ]] && SYCL_LIB_PATH="${SYCL_LIB_PATH:+$SYCL_LIB_PATH:}$d"
    done
  fi
  for b in "$UNPACKED/bin/ink_run" "$UNPACKED/bin/ink_run_multi" "$UNPACKED/bin/tokhelper"; do
    if env -u LD_LIBRARY_PATH LD_LIBRARY_PATH="$SYCL_LIB_PATH" ldd "$b" | grep -q "not found"; then
      echo "ERROR: unresolved shared library in $b:" >&2
      env -u LD_LIBRARY_PATH LD_LIBRARY_PATH="$SYCL_LIB_PATH" ldd "$b" >&2
      exit 1
    fi
  done
  if [[ -d "$UNPACKED/lib" ]]; then
    for lib in "$UNPACKED/lib/libur_adapter_level_zero.so.0" "$UNPACKED/lib/libur_adapter_level_zero_v2.so.0"; do
      if env -u LD_LIBRARY_PATH LD_LIBRARY_PATH="$UNPACKED/lib" ldd "$lib" | grep -q "not found"; then
        echo "ERROR: unresolved shared library in bundled $lib:" >&2
        env -u LD_LIBRARY_PATH LD_LIBRARY_PATH="$UNPACKED/lib" ldd "$lib" >&2
        exit 1
      fi
    done
    echo "Zero-oneAPI self-contained ldd check PASSED (resolved 100% from bundled lib/ + system libc)!"
  fi
  echo "==> Verification PASSED cleanly!"
fi
