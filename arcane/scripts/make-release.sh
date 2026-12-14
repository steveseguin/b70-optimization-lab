#!/usr/bin/env bash
# make-release.sh — Package self-contained zero-oneAPI Universal Xe2 b70_engine release tarball.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
INK_MAKE="$ENG_ROOT/../archive/own-xpu-runtime-legacy/inkling2/scripts/make-release.sh"

VERSION="v0.9"
TAG="b70-universal-v0.9"
GPU_TARGET="bmg_g31"
OS_LABEL="ubuntu2404"
ARCH="x86_64"
ENGINE_BIN="/tmp/b70-engine-build/b70_engine"
TOKHELPER=""
OUT_DIR="/tmp/b70-universal-dist"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --engine-bin) ENGINE_BIN="$2"; shift 2 ;;
    --tokhelper) TOKHELPER="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

for f in "$ENGINE_BIN" "$ENG_ROOT/serve/universal_server.py"; do
  [[ -f "$f" ]] || { echo "ERROR: missing $f" >&2; exit 1; }
done

STAGE_BASE="$(mktemp -d /tmp/b70-univ-stage-XXXXXX)"
trap 'rm -rf "$STAGE_BASE"' EXIT

PKG="b70-universal-${VERSION}-${GPU_TARGET}-${OS_LABEL}-${ARCH}"
STAGE="$STAGE_BASE/$PKG"
mkdir -p "$STAGE/bin" "$STAGE/lib" "$STAGE/serve" "$STAGE/scripts" "$OUT_DIR"

cp -p "$ENGINE_BIN" "$STAGE/bin/b70_engine"
cp -p "$ENG_ROOT/serve/universal_server.py" "$STAGE/serve/universal_server.py"
chmod 0755 "$STAGE/bin/b70_engine" "$STAGE/serve/universal_server.py"
if [[ -f "$ENG_ROOT/serve/audio_helper_server.py" ]]; then
  cp -p "$ENG_ROOT/serve/audio_helper_server.py" "$STAGE/serve/audio_helper_server.py"
  chmod 0755 "$STAGE/serve/audio_helper_server.py"
fi
if [[ -f "$ENG_ROOT/serve/tts_helper_server.py" ]]; then
  cp -p "$ENG_ROOT/serve/tts_helper_server.py" "$STAGE/serve/tts_helper_server.py"
  chmod 0755 "$STAGE/serve/tts_helper_server.py"
fi
if [[ -f "$ENG_ROOT/serve/examples/tts_browser_demo.html" ]]; then
  mkdir -p "$STAGE/serve/examples"
  cp -p "$ENG_ROOT/serve/examples/tts_browser_demo.html" "$STAGE/serve/examples/tts_browser_demo.html"
  chmod 0644 "$STAGE/serve/examples/tts_browser_demo.html"
fi
if [[ -f "$TOKHELPER" ]]; then
  cp -p "$TOKHELPER" "$STAGE/bin/tokhelper"
  chmod 0755 "$STAGE/bin/tokhelper"
fi

# Bundle redistributable Intel SYCL + Level Zero UR runtime libs (zero oneAPI install needed!)
ONEAPI_COMP="/opt/intel/oneapi/compiler/2026.1/lib"
[[ -d "$ONEAPI_COMP" ]] || ONEAPI_COMP="/opt/intel/oneapi/compiler/latest/lib"
ONEAPI_UMF="/opt/intel/oneapi/umf/latest/lib"
for lib in libsycl.so.9 libur_loader.so.0 libur_adapter_level_zero.so.0 libur_adapter_level_zero_v2.so.0 libimf.so libsvml.so libirng.so libintlc.so.5; do
  cp -L "$ONEAPI_COMP/$lib" "$STAGE/lib/$lib"
  chmod 0755 "$STAGE/lib/$lib"
done
cp -L "$ONEAPI_UMF/libumf.so.1" "$STAGE/lib/libumf.so.1"
chmod 0755 "$STAGE/lib/libumf.so.1"

cat > "$STAGE/lib/INTEL-RUNTIME-NOTICE.txt" <<'EON'
Redistributable Intel oneAPI DPC++/C++ Compiler & Unified Runtime libraries distributed under
the Intel Simplified Software License (Version October 2022) for zero-oneAPI Linux Arc Pro B70 execution.
EON

cat > "$STAGE/scripts/on-card.sh" <<'EOF'
#!/usr/bin/env bash
# Portable multi-card on-card.sh <card|c0,c1,...> <command ...>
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
owned=""
cleanup() {
  for o in $owned; do rm -f "$LOCKS/card$o.owner"; done
}
trap 'cleanup; exit 143' TERM INT HUP
for c in "${card_list[@]}"; do
  case " $owned " in *" $c "*) continue ;; esac
  exec {fd}> "$LOCKS/card$c.lock"
  flock -n "$fd" || { echo "on-card: card $c is busy" >&2; cleanup; exit 4; }
  owned="${owned:+$owned }$c"
  echo "$$ $(date +%FT%T) $*" > "$LOCKS/card$c.owner"
done
PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LD_LIBRARY_PATH="$PKG_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sel=""
for c in "${card_list[@]}"; do
  sel="${sel:+$sel;}level_zero:$c"
done
export ONEAPI_DEVICE_SELECTOR="$sel"
export ZES_ENABLE_SYSMAN=1 B70_CARD="$card" INK_CARD="$card"
"$@"
rc=$?
cleanup
exit $rc
EOF
chmod 0755 "$STAGE/scripts/on-card.sh"

python3 - "$STAGE" "$VERSION" "$TAG" "$GPU_TARGET" "$OS_LABEL" "$ARCH" <<'PY'
import hashlib, json, sys
from pathlib import Path

stage = Path(sys.argv[1])
version, tag, gpu_target, os_label, arch = sys.argv[2:]

def finfo(rel):
    p = stage / rel
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"path": rel, "bytes": p.stat().st_size, "sha256": h.hexdigest()}

manifest = {
    "format": "b70-engine-release-v1",
    "engine": "b70-universal",
    "version": version,
    "tag": tag,
    "gpu_target": f"intel_gpu_{gpu_target}",
    "os": f"linux-{os_label}",
    "arch": arch,
    "glibc_min": "2.39",
    "sycl_runtime": "bundled (zero Intel oneAPI install required)",
    "sycl_bundled": True,
    "native_tokenizer": True,
    "tensor_parallel": [1, 2, 4],
    "wide_batch_max_slots": 32,
    "continuous_wide_batching": True,
    "multi_replica_dp": True,
    "mtp_max_depth": 7,
    "mtp_adaptive": True,
    "python_deps": "none (Python 3 stdlib only)",
    "gguf_architectures": ["llama", "qwen2", "qwen3", "qwen3moe", "phi3", "gemma4", "qwen35", "qwen35moe", "qwen4exp"],
    "supported_quants": ["Q8_0", "Q4_K", "Q5_K", "Q6_K", "Q4_0", "Q5_0", "IQ4_XS", "IQ4_NL", "NVFP4", "F16", "BF16", "F32"],
    "qualities": {
        "lossless": {"supported": True, "default": True, "kv_cache": "FP16"},
        "balanced": {"supported": True, "kv_cache": "Q8_0 (-47% KV VRAM & bandwidth)"},
        "speed": {"supported": True, "fallback": "balanced", "kv_cache": "Q8_0"}
    },
    "binaries": {
        "engine": finfo("bin/b70_engine"),
        **({"tokenizer": finfo("bin/tokhelper")} if (stage / "bin" / "tokhelper").is_file() else {}),
    },
    "server": {
        "entrypoint": finfo("serve/universal_server.py"),
        **({"audio_helper": finfo("serve/audio_helper_server.py")} if (stage / "serve/audio_helper_server.py").is_file() else {}),
        **({"tts_helper": finfo("serve/tts_helper_server.py")} if (stage / "serve/tts_helper_server.py").is_file() else {}),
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

# Smoke verify zero-oneAPI ldd
VDIR="$(mktemp -d /tmp/b70-univ-verify-XXXXXX)"
trap 'rm -rf "$STAGE_BASE" "$VDIR"' EXIT
tar -C "$VDIR" -xzf "$TARBALL"
UNP="$VDIR/$PKG"
(cd "$UNP" && sha256sum -c SHA256SUMS.txt >/dev/null)
bash -n "$UNP/scripts/on-card.sh"
python3 -m py_compile "$UNP/serve/universal_server.py"
if [[ -f "$UNP/serve/audio_helper_server.py" ]]; then
  python3 -m py_compile "$UNP/serve/audio_helper_server.py"
fi
if [[ -f "$UNP/serve/tts_helper_server.py" ]]; then
  python3 -m py_compile "$UNP/serve/tts_helper_server.py"
fi
for b in "$UNP/bin/b70_engine" "$UNP/lib/libur_adapter_level_zero.so.0"; do
  if env -u LD_LIBRARY_PATH LD_LIBRARY_PATH="$UNP/lib" ldd "$b" | grep -q "not found"; then
    echo "ERROR: unresolved shared lib in $b" >&2
    exit 1
  fi
done
ls -lh "$TARBALL" "$OUT_DIR/manifest.json" "$OUT_DIR/SHA256SUMS.txt"
echo "==> Zero-oneAPI b70-universal verification PASSED cleanly!"
