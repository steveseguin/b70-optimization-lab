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
    "libarcane_inkling2.so", "libarcane_common.so",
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
    fail("packs.manifest must list all 8 pack libraries")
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

STAGE_BASE="$(mktemp -d /tmp/b70-univ-stage-XXXXXX)"
trap 'rm -rf "$STAGE_BASE"' EXIT

PKG="b70-universal-${VERSION}-${GPU_TARGET}-${OS_LABEL}-${ARCH}"
STAGE="$STAGE_BASE/$PKG"
mkdir -p "$STAGE/bin" "$STAGE/lib" "$STAGE/serve" "$STAGE/scripts" "$OUT_DIR"

cp -p "$ENGINE_BIN" "$STAGE/bin/b70_engine"
cp -p "$ENG_ROOT/serve/universal_server.py" "$STAGE/serve/universal_server.py"
chmod 0755 "$STAGE/bin/b70_engine" "$STAGE/serve/universal_server.py"
arcane_packs copy "$STAGE/bin/b70_engine" "$(dirname "$(readlink -f "$ENGINE_BIN")")/packs" "$STAGE/bin/packs"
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
arcane_packs verify "$UNP/bin/b70_engine" "$UNP/bin/packs"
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
