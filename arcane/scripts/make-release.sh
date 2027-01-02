#!/usr/bin/env bash
# make-release.sh — Package self-contained zero-oneAPI Arcane Universal Xe2 release tarball.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENG_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BRAND="arcane"
VERSION="v2.12-universal"
TAG=""
GPU_TARGET="bmg_g31"
OS_LABEL="ubuntu2404"
ARCH="x86_64"
ENGINE_BIN="/tmp/b70-engine-build/b70_engine"
VOICE_BIN=""
VOICE_BIN_EXPLICIT=0
TOKHELPER=""
OUT_DIR=""

usage() {
  cat >&2 <<EOF
Usage: $(basename "$0") [--gpu-target <bmg_g31|bmg_g21|xe2_fat|spir64>] [--version <ver>] [--tag <tag>] [--engine-bin <path>] [--voice-bin <path>] [--out-dir <dir>] [--brand <brand>] [--tokhelper <path>]
  --gpu-target  AOT GPU target embedded in the release label and tarball name (default: bmg_g31).
                bmg_g31 = Arc Pro B70 (BMG-G31); bmg_g21 = B60/B50/B580/B570 (BMG-G21);
                xe2_fat = both BMG-G31 and BMG-G21 AOT images; spir64 = portable SPIR64.
  --voice-bin   Optional path to native arcane-voice binary (auto-discovered beside --engine-bin
                or under arcane/build/voice/arcane-voice when omitted).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --brand) BRAND="$2"; shift 2 ;;
    --version) VERSION="$2"; shift 2 ;;
    --tag) TAG="$2"; shift 2 ;;
    --engine-bin|--univ-bin) ENGINE_BIN="$2"; shift 2 ;;
    --voice-bin)
      if [[ $# -lt 2 || -z "$2" ]]; then echo "ERROR: --voice-bin requires a value" >&2; usage; exit 2; fi
      VOICE_BIN="$2"; VOICE_BIN_EXPLICIT=1; shift 2 ;;
    --voice-bin=*)
      VOICE_BIN="${1#*=}"; VOICE_BIN_EXPLICIT=1
      if [[ -z "$VOICE_BIN" ]]; then echo "ERROR: --voice-bin requires a value" >&2; usage; exit 2; fi
      shift 1 ;;
    --tokhelper) TOKHELPER="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --gpu-target)
      if [[ $# -lt 2 || -z "$2" ]]; then echo "ERROR: --gpu-target requires a value" >&2; usage; exit 2; fi
      GPU_TARGET="$2"; shift 2 ;;
    --gpu-target=*) GPU_TARGET="${1#*=}"; shift 1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2 ;;
  esac
done

case "$GPU_TARGET" in
  bmg_g31)
    SYCL_TARGET="intel_gpu_bmg_g31"
    GPU_LABEL="Intel Arc Pro B70 (BMG-G31)" ;;
  bmg_g21)
    SYCL_TARGET="intel_gpu_bmg_g21"
    GPU_LABEL="Intel Arc BMG-G21 (Arc Pro B60/B50, Arc B580/B570)" ;;
  xe2_fat)
    SYCL_TARGET="intel_gpu_bmg_g31,intel_gpu_bmg_g21"
    GPU_LABEL="Intel Arc Xe2 fat binary (BMG-G31 + BMG-G21)" ;;
  spir64)
    SYCL_TARGET="spir64"
    GPU_LABEL="Intel Xe portable SPIR64" ;;
  *)
    echo "ERROR: unsupported --gpu-target '$GPU_TARGET' (expected bmg_g31, bmg_g21, xe2_fat or spir64)" >&2
    usage
    exit 2 ;;
esac

if [[ -z "$VERSION" || "$VERSION" == -* || ! "$VERSION" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "ERROR: invalid --version value '$VERSION'" >&2
  exit 2
fi
[[ "$VERSION" == v* ]] || VERSION="v$VERSION"
TAG="${TAG:-${BRAND}-${VERSION}}"
OUT_DIR="${OUT_DIR:-/tmp/${BRAND}-${VERSION}-dist}"
for pair in "brand:$BRAND" "version:$VERSION" "tag:$TAG" "gpu_target:$GPU_TARGET" "os_label:$OS_LABEL" "arch:$ARCH"; do
  k="${pair%%:*}"; v="${pair#*:}"
  if [[ -z "$v" || "$v" == -* || ! "$v" =~ ^[A-Za-z0-9._-]+$ ]]; then
    echo "ERROR: invalid --$k value '$v'" >&2
    exit 2
  fi
done

REPO_ROOT="$(cd "$ENG_ROOT/.." && pwd)"
COMMIT_FULL="$(git -C "$REPO_ROOT" rev-parse --verify HEAD 2>/dev/null || echo unknown)"
# Optional tag provenance gate (#731): when ARCANE_CHECK_TAG is set, it MUST resolve strictly under
# refs/tags/ and its dereferenced commit MUST equal the packaged COMMIT_FULL or we refuse to package.
if [[ -n "${ARCANE_CHECK_TAG:-}" ]]; then
  if [[ "$ARCANE_CHECK_TAG" == -* || ! "$ARCANE_CHECK_TAG" =~ ^[A-Za-z0-9._/-]+$ || "$ARCANE_CHECK_TAG" == *..* ]]; then
    echo "ERROR: invalid ARCANE_CHECK_TAG '$ARCANE_CHECK_TAG' (#731)." >&2
    exit 2
  fi
  if TAG_COMMIT="$(git -C "$REPO_ROOT" rev-parse --verify "refs/tags/${ARCANE_CHECK_TAG}^{commit}" 2>/dev/null)"; then
    if [[ "$TAG_COMMIT" != "$COMMIT_FULL" ]]; then
      echo "ERROR: ARCANE_CHECK_TAG 'refs/tags/$ARCANE_CHECK_TAG' dereferences to $TAG_COMMIT != packaged COMMIT_FULL $COMMIT_FULL; refusing to package (#731)." >&2
      exit 1
    fi
    echo "==> Tag provenance verified: refs/tags/$ARCANE_CHECK_TAG^{commit} == COMMIT_FULL ($COMMIT_FULL)"
  else
    echo "ERROR: ARCANE_CHECK_TAG 'refs/tags/$ARCANE_CHECK_TAG' does not exist in $REPO_ROOT; refusing to package (#731)." >&2
    exit 1
  fi
fi

for f in "$ENGINE_BIN" "$ENG_ROOT/serve/universal_server.py"; do
  [[ -f "$f" ]] || { echo "ERROR: missing $f" >&2; exit 1; }
done
if [[ "$VOICE_BIN_EXPLICIT" -eq 1 && ! -f "$VOICE_BIN" ]]; then
  echo "ERROR: missing --voice-bin $VOICE_BIN" >&2
  exit 1
fi
# Verify real SYCL offload ELF target matches --gpu-target (skip non-offload test stubs).
check_gpu_offload_target() {
  local bin="$1"
  if ! python3 - "$bin" "$GPU_TARGET" <<'PY'
import sys
from pathlib import Path

bin_path, target = Path(sys.argv[1]), sys.argv[2]
data = bin_path.read_bytes()
if data[:4] != b"\x7fELF":
    sys.exit(0)
if b".tgkrnl" not in data and b"__CLANG_OFFLOAD_BUNDLE__" not in data:
    sys.exit(0)
has_g31 = b"intel_gpu_bmg_g31" in data or b"bmg_g31" in data
has_g21 = b"intel_gpu_bmg_g21" in data or b"bmg_g21" in data
has_spir = b"spir64" in data
if target == "bmg_g31" and not has_g31:
    sys.exit(f"ERROR: --gpu-target bmg_g31 but {bin_path} lacks bmg_g31 offload target")
if target == "bmg_g21" and not has_g21:
    sys.exit(f"ERROR: --gpu-target bmg_g21 but {bin_path} lacks bmg_g21 offload target")
if target == "xe2_fat" and not (has_g31 and has_g21):
    sys.exit(f"ERROR: --gpu-target xe2_fat requires both bmg_g31 and bmg_g21 offload targets in {bin_path}")
if target == "spir64" and not has_spir:
    sys.exit(f"ERROR: --gpu-target spir64 but {bin_path} lacks spir64 offload target")
PY
  then
    return 2
  fi
  return 0
}
check_gpu_offload_target "$ENGINE_BIN" || exit 2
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
    fail(f"packs.manifest must list all {len(NAMES)} pack libraries")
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

STAGE_BASE="$(mktemp -d /tmp/arcane-stage-XXXXXX)"
trap 'rm -rf "$STAGE_BASE"' EXIT

PKG="${BRAND}-${VERSION}-${GPU_TARGET}-${OS_LABEL}-${ARCH}"
STAGE="$STAGE_BASE/$PKG"
mkdir -p "$STAGE/bin" "$STAGE/lib" "$STAGE/serve" "$STAGE/scripts" "$STAGE/share" "$OUT_DIR"

cp -p "$ENGINE_BIN" "$STAGE/bin/arcane"
cp -p "$ENG_ROOT/serve/universal_server.py" "$STAGE/serve/universal_server.py"
chmod 0755 "$STAGE/bin/arcane" "$STAGE/serve/universal_server.py"
for link in b70_engine ink_run ink_run_multi inkling2; do
  ln -sf arcane "$STAGE/bin/$link"
done
arcane_packs copy "$STAGE/bin/arcane" "$(dirname "$(readlink -f "$ENGINE_BIN")")/packs" "$STAGE/bin/packs"
UNIV_TOK="$(dirname "$(readlink -f "$ENGINE_BIN")")/arcane_tokenizer"
if [[ -f "$UNIV_TOK" ]]; then
  cp -p "$UNIV_TOK" "$STAGE/bin/arcane_tokenizer"
  chmod 0755 "$STAGE/bin/arcane_tokenizer"
else
  echo "==> SKIPPED bin/arcane_tokenizer ($UNIV_TOK missing)"
fi
check_video_src_stamp() {
  local bin="$1" prefix="$2" tool="$3"
  local stamp="$bin.src_sha256"
  if [[ ! -f "$stamp" ]]; then
    echo "ERROR: missing build provenance stamp $stamp (rebuild $bin via arcane/scripts/build.sh)" >&2
    return 1
  fi
  local expected actual
  actual="$(cat "$stamp")"
  expected="$(cd "$ENG_ROOT" && LC_ALL=C find include/kernels/video src/models/${prefix}_* "$tool" -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | awk '{print $1}')"
  if [[ "$actual" != "$expected" ]]; then
    echo "ERROR: stale video binary $bin (stamp $actual != current sources $expected)" >&2
    return 1
  fi
}

UNIV_LTX25="$(dirname "$(readlink -f "$ENGINE_BIN")")/arcane_ltx25"
if [[ -f "$UNIV_LTX25" ]]; then
  check_gpu_offload_target "$UNIV_LTX25" || exit 2
  check_video_src_stamp "$UNIV_LTX25" "ltx25" "tools/arcane_ltx25.cpp" || exit 2
  cp -p "$UNIV_LTX25" "$STAGE/bin/arcane_ltx25"
  chmod 0755 "$STAGE/bin/arcane_ltx25"
else
  echo "==> SKIPPED bin/arcane_ltx25 ($UNIV_LTX25 missing)"
fi
UNIV_MINIMAX_H3="$(dirname "$(readlink -f "$ENGINE_BIN")")/arcane_minimax_h3"
if [[ -f "$UNIV_MINIMAX_H3" ]]; then
  check_gpu_offload_target "$UNIV_MINIMAX_H3" || exit 2
  check_video_src_stamp "$UNIV_MINIMAX_H3" "minimax_h3" "tools/arcane_minimax_h3.cpp" || exit 2
  cp -p "$UNIV_MINIMAX_H3" "$STAGE/bin/arcane_minimax_h3"
  chmod 0755 "$STAGE/bin/arcane_minimax_h3"
else
  echo "==> SKIPPED bin/arcane_minimax_h3 ($UNIV_MINIMAX_H3 missing)"
fi
UNIV_VOICE="$VOICE_BIN"
if [[ -z "$UNIV_VOICE" ]]; then
  for cand in \
    "$(dirname "$(readlink -f "$ENGINE_BIN")")/arcane-voice" \
    "$ENG_ROOT/build/voice/arcane-voice" \
    "$ENG_ROOT/voice/build/arcane-voice"; do
    if [[ -f "$cand" ]]; then
      UNIV_VOICE="$cand"
      break
    fi
  done
fi
if [[ -n "$UNIV_VOICE" && -f "$UNIV_VOICE" ]]; then
  cp -p "$UNIV_VOICE" "$STAGE/bin/arcane-voice"
  chmod 0755 "$STAGE/bin/arcane-voice"
  if [[ -f "$ENG_ROOT/voice/LICENSES.md" ]]; then
    cp -p "$ENG_ROOT/voice/LICENSES.md" "$STAGE/share/ARCANE-VOICE-LICENSES.md"
    chmod 0644 "$STAGE/share/ARCANE-VOICE-LICENSES.md"
  fi
else
  echo "==> SKIPPED bin/arcane-voice (not present; pass --voice-bin <path> to bundle)"
fi
if [[ -f "$ENG_ROOT/share/dsp-vocab-freq.txt" ]]; then
  cp -p "$ENG_ROOT/share/dsp-vocab-freq.txt" "$STAGE/share/dsp-vocab-freq.txt"
  chmod 0644 "$STAGE/share/dsp-vocab-freq.txt"
else
  echo "==> SKIPPED share/dsp-vocab-freq.txt (not present)"
fi
if [[ -f "$ENG_ROOT/serve/audio_helper_server.py" ]]; then
  cp -p "$ENG_ROOT/serve/audio_helper_server.py" "$STAGE/serve/audio_helper_server.py"
  chmod 0755 "$STAGE/serve/audio_helper_server.py"
fi
if [[ -f "$ENG_ROOT/serve/tts_helper_server.py" ]]; then
  cp -p "$ENG_ROOT/serve/tts_helper_server.py" "$STAGE/serve/tts_helper_server.py"
  chmod 0755 "$STAGE/serve/tts_helper_server.py"
fi
for helper_mod in host_ram.py residency.py ws_stdlib.py realtime_bridge.py vision_shm_ring.py omni_vision_policy.py connect_exporters.py; do
  if [[ -f "$ENG_ROOT/serve/$helper_mod" ]]; then
    cp -p "$ENG_ROOT/serve/$helper_mod" "$STAGE/serve/$helper_mod"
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
  if [[ -f "$ENG_ROOT/serve/examples/$ex" ]]; then
    mkdir -p "$STAGE/serve/examples"
    cp -p "$ENG_ROOT/serve/examples/$ex" "$STAGE/serve/examples/$ex"
    chmod 0644 "$STAGE/serve/examples/$ex"
  fi
done
if [[ -f "$TOKHELPER" ]]; then
  cp -p "$TOKHELPER" "$STAGE/bin/tokhelper"
  chmod 0755 "$STAGE/bin/tokhelper"
fi

# Bundle redistributable Intel SYCL + Level Zero UR runtime libs (zero oneAPI install needed!)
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

cat > "$STAGE/lib/INTEL-RUNTIME-NOTICE.txt" <<EON
Redistributable Intel oneAPI DPC++/C++ Compiler & Unified Runtime libraries distributed under
the Intel Simplified Software License (Version October 2022) for zero-oneAPI Linux execution on ${GPU_LABEL} (target ${GPU_TARGET}).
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

cat > "$STAGE/scripts/smoke-test.sh" <<'EOF'
#!/usr/bin/env bash
# smoke-test.sh — Offline integrity, zero-oneAPI linkage, and optional Card-0 smoke check.
set -euo pipefail
PKG_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
(cd "$PKG_ROOT" && sha256sum -c SHA256SUMS.txt >/dev/null)
[[ -f "$PKG_ROOT/bin/arcane" && ! -L "$PKG_ROOT/bin/arcane" && -x "$PKG_ROOT/bin/arcane" ]] || { echo "ERROR: bin/arcane missing or invalid" >&2; exit 1; }
for link in b70_engine ink_run ink_run_multi inkling2; do
  [[ -L "$PKG_ROOT/bin/$link" && "$(readlink "$PKG_ROOT/bin/$link")" == "arcane" && -x "$PKG_ROOT/bin/$link" ]] || { echo "ERROR: compat symlink bin/$link broken or wrong target" >&2; exit 1; }
done
bash -n "$PKG_ROOT/scripts/on-card.sh"
for py in "$PKG_ROOT"/serve/*.py; do
  [[ -f "$py" ]] && python3 -c 'import ast,sys; ast.parse(open(sys.argv[1],"rb").read())' "$py"
done
python3 -I -B - "$PKG_ROOT/serve" <<'PY'
import importlib, sys
from pathlib import Path
serve_dir = Path(sys.argv[1])
sys.path.insert(0, str(serve_dir))
for mod_name in ("host_ram", "residency", "ws_stdlib", "realtime_bridge", "vision_shm_ring", "omni_vision_policy", "connect_exporters", "audio_helper_server", "tts_helper_server"):
    if (serve_dir / f"{mod_name}.py").is_file():
        importlib.import_module(mod_name)
PY
check_bins=("$PKG_ROOT/bin/arcane" "$PKG_ROOT/lib/libur_loader.so.0")
for opt_lib in libur_adapter_level_zero.so.0 libur_adapter_level_zero_v2.so.0; do
  [[ -f "$PKG_ROOT/lib/$opt_lib" ]] && check_bins+=("$PKG_ROOT/lib/$opt_lib")
done
[[ -f "$PKG_ROOT/bin/arcane_tokenizer" ]] && check_bins+=("$PKG_ROOT/bin/arcane_tokenizer")
[[ -f "$PKG_ROOT/bin/arcane_ltx25" ]] && check_bins+=("$PKG_ROOT/bin/arcane_ltx25")
[[ -f "$PKG_ROOT/bin/arcane_minimax_h3" ]] && check_bins+=("$PKG_ROOT/bin/arcane_minimax_h3")
[[ -f "$PKG_ROOT/bin/arcane-voice" ]] && check_bins+=("$PKG_ROOT/bin/arcane-voice")
[[ -f "$PKG_ROOT/bin/tokhelper" ]] && check_bins+=("$PKG_ROOT/bin/tokhelper")
if [[ -d "$PKG_ROOT/bin/packs" ]]; then
  for so in "$PKG_ROOT"/bin/packs/*.so; do
    [[ -f "$so" ]] && check_bins+=("$so")
  done
fi
for b in "${check_bins[@]}"; do
  if ! ldd_out="$(env -u LD_LIBRARY_PATH LD_LIBRARY_PATH="$PKG_ROOT/lib" ldd -r "$b" 2>&1)"; then
    echo "ERROR: ldd -r failed for $b: $ldd_out" >&2; exit 1
  fi
  if grep -qE "not found|undefined symbol" <<< "$ldd_out"; then
    echo "ERROR: unresolved shared lib or symbol in $b: $ldd_out" >&2; exit 1
  fi
  if grep -q "/opt/intel/oneapi" <<< "$ldd_out"; then
    echo "ERROR: host oneAPI leak in $b: $ldd_out" >&2; exit 1
  fi
done
env -i PATH=/usr/bin:/bin LD_LIBRARY_PATH="$PKG_ROOT/lib" "$PKG_ROOT/bin/arcane" --help >/dev/null
env -i PATH=/usr/bin:/bin LD_LIBRARY_PATH="$PKG_ROOT/lib" "$PKG_ROOT/bin/b70_engine" --help >/dev/null
if [[ -f "$PKG_ROOT/bin/arcane_ltx25" ]]; then
  env -i PATH=/usr/bin:/bin LD_LIBRARY_PATH="$PKG_ROOT/lib" "$PKG_ROOT/bin/arcane_ltx25" --help >/dev/null
fi
if [[ -f "$PKG_ROOT/bin/arcane_minimax_h3" ]]; then
  env -i PATH=/usr/bin:/bin LD_LIBRARY_PATH="$PKG_ROOT/lib" "$PKG_ROOT/bin/arcane_minimax_h3" --help >/dev/null
fi
if [[ -f "$PKG_ROOT/bin/arcane-voice" ]]; then
  env -i PATH=/usr/bin:/bin "$PKG_ROOT/bin/arcane-voice" --help >/dev/null
fi
env -i PATH=/usr/bin:/bin python3 -I -B "$PKG_ROOT/serve/universal_server.py" --help >/dev/null
if [[ $# -eq 0 ]]; then
  echo "==> Arcane smoke-test PASSED cleanly!"
  exit 0
fi
if [[ "$1" == "--model" && $# -eq 2 && -n "$2" ]]; then
  exec "$PKG_ROOT/scripts/on-card.sh" 0 "$PKG_ROOT/bin/arcane" --card 0 --model "$2" --ctx 4096 --gen 16 --prompt "Hello"
fi
echo "Usage: smoke-test.sh [--model <gguf>]" >&2
exit 2
EOF
chmod 0755 "$STAGE/scripts/smoke-test.sh"

cat > "$STAGE/README.md" <<EOF
# Arcane Universal Xe2 Engine (\`${PKG}\`)

Zero-oneAPI Linux x86_64 release bundle for ${GPU_LABEL} (\`${SYCL_TARGET}\`, \`gpu_target=${GPU_TARGET}\`).

- **Primary binary:** \`bin/arcane\`
- **Compatibility symlinks:** \`bin/b70_engine\`, \`bin/ink_run\`, \`bin/ink_run_multi\`, \`bin/inkling2\` -> \`arcane\`
- **Quick check:** \`sha256sum -c SHA256SUMS.txt && bash scripts/smoke-test.sh\`
- **CLI example:** \`./scripts/on-card.sh 0 ./bin/arcane --model /path/to/model.gguf --card 0 --ctx 8192 --gen 64 --prompt "Hello"\`
- **Server:** \`python3 serve/universal_server.py --help\` (Python 3 stdlib only; Studio residency via \`--studio-config serve/examples/arcane-studio.phase3.example.json\`)
- **Native Voice (when bundled):** \`bin/arcane-voice --help\` (zero-dependency STT/TTS/VAD server; pair with \`universal_server.py --voice-server http://127.0.0.1:8002\`)
- **Precision contract:** \`--kv f16 --mode lossless\` is the default. \`--mode balanced\` and \`--mode speed\` are opt-in non-lossless modes.
EOF

REPO_COMMIT="$COMMIT_FULL"
python3 - "$STAGE" "$VERSION" "$TAG" "$GPU_TARGET" "$OS_LABEL" "$ARCH" "$REPO_COMMIT" "$BRAND" "$SYCL_TARGET" "$GPU_LABEL" <<'PY'
import hashlib, json, sys
from pathlib import Path

stage = Path(sys.argv[1])
version, tag, gpu_target, os_label, arch, repo_commit, brand, sycl_target, gpu_label = sys.argv[2:]

def finfo(rel):
    p = stage / rel
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"path": rel, "bytes": p.stat().st_size, "sha256": h.hexdigest()}

manifest = {
    "format": "b70-runtime-release-v1",
    "engine": brand,
    "brand": "Arcane",
    "former_name": "b70_engine",
    "version": version,
    "tag": tag,
    "git_commit": repo_commit,
    "gpu_target": sycl_target,
    "gpu_target_name": gpu_target,
    "gpu_label": gpu_label,
    "os": f"linux-{os_label}",
    "arch": arch,
    "glibc_min": "2.39",
    "sycl_runtime": "bundled (zero Intel oneAPI install required)",
    "sycl_bundled": True,
    "inkling_native_serve": True,
    "native_tokenizer": (stage / "bin" / "arcane_tokenizer").is_file(),
    "arcane_voice": (stage / "bin" / "arcane-voice").is_file(),
    "studio_residency": (stage / "serve" / "residency.py").is_file(),
    "realtime_bridge": (stage / "serve" / "realtime_bridge.py").is_file(),
    "vision_shm_ring": (stage / "serve" / "vision_shm_ring.py").is_file(),
    "omni_vision_policy": (stage / "serve" / "omni_vision_policy.py").is_file(),
    "connect_exporters": (stage / "serve" / "connect_exporters.py").is_file(),
    "ltx25": (stage / "bin" / "arcane_ltx25").is_file(),
    "minimax_h3": (stage / "bin" / "arcane_minimax_h3").is_file(),
    "tensor_parallel": [1, 2, 4, 6],
    "wide_batch_max_slots": 64,
    "continuous_wide_batching": True,
    "multi_replica_dp": True,
    "mtp_max_depth": 7,
    "mtp_adaptive": True,
    "python_deps": "none (Python 3 stdlib only)",
    "compat_symlinks": ["bin/b70_engine", "bin/ink_run", "bin/ink_run_multi", "bin/inkling2"],
    "gguf_architectures": [
        "qwen4exp", "inkling2", "inkling2_loop", "muse-glimmer", "qwen35", "qwen35moe",
        "gemma4", "glm4moelite", "deepseek2", "deepseek41", "lfm3", "lfm2", "lfm2moe",
        "llama", "qwen2", "qwen3", "qwen3moe", "phi3", "minicpm5", "nemochonk"
    ],
    "vision_architectures": [
        "muse-glimmer", "qwen4exp", "qwen35", "qwen35moe", "gemma4", "inkling2", "lfm2", "minicpm5"
    ],
    "supported_quants": [
        "XeBit4", "Q8_0", "Q4_K", "Q5_K", "Q6_K", "Q4_0", "Q5_0", "Q3_K", "Q2_K", "Q2_0",
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL",
        "PTQ1_0", "PQ2_0", "NVFP4", "MXFP4", "MXFP8", "F16", "BF16", "F32"
    ],
    "qualities": {
        "lossless": {"supported": True, "default": True, "lossless": True, "kv_cache": "FP16"},
        "balanced": {"supported": True, "lossless": False, "kv_cache": "arch-dependent (FP16 default on Muse/DeepSeek-V4.1/Inkling-2; optional Q8_0/FP4)"},
        "speed": {"supported": True, "lossless": False, "fallback": "balanced", "kv_cache": "arch-dependent (FP16 default on Muse/DeepSeek-V4.1/Inkling-2; optional Q8_0/FP4)"}
    },
    "binaries": {
        "engine": finfo("bin/arcane"),
        "arcane": finfo("bin/arcane"),
        **({"native_tokenizer": finfo("bin/arcane_tokenizer")} if (stage / "bin" / "arcane_tokenizer").is_file() else {}),
        **({"voice": finfo("bin/arcane-voice")} if (stage / "bin" / "arcane-voice").is_file() else {}),
        **({"ltx25": finfo("bin/arcane_ltx25")} if (stage / "bin" / "arcane_ltx25").is_file() else {}),
        **({"minimax_h3": finfo("bin/arcane_minimax_h3")} if (stage / "bin" / "arcane_minimax_h3").is_file() else {}),
        **({"tokenizer": finfo("bin/tokhelper")} if (stage / "bin" / "tokhelper").is_file() else {}),
    },
    "server": {
        "entrypoint": finfo("serve/universal_server.py"),
        **({"audio_helper": finfo("serve/audio_helper_server.py")} if (stage / "serve/audio_helper_server.py").is_file() else {}),
        **({"tts_helper": finfo("serve/tts_helper_server.py")} if (stage / "serve/tts_helper_server.py").is_file() else {}),
        **({"host_ram": finfo("serve/host_ram.py")} if (stage / "serve/host_ram.py").is_file() else {}),
        **({"residency": finfo("serve/residency.py")} if (stage / "serve/residency.py").is_file() else {}),
        **({"ws_stdlib": finfo("serve/ws_stdlib.py")} if (stage / "serve/ws_stdlib.py").is_file() else {}),
        **({"realtime_bridge": finfo("serve/realtime_bridge.py")} if (stage / "serve/realtime_bridge.py").is_file() else {}),
        **({"vision_shm_ring": finfo("serve/vision_shm_ring.py")} if (stage / "serve/vision_shm_ring.py").is_file() else {}),
        **({"omni_vision_policy": finfo("serve/omni_vision_policy.py")} if (stage / "serve/omni_vision_policy.py").is_file() else {}),
        **({"connect_exporters": finfo("serve/connect_exporters.py")} if (stage / "serve/connect_exporters.py").is_file() else {}),
        **({"tts_browser_demo": finfo("serve/examples/tts_browser_demo.html")} if (stage / "serve/examples/tts_browser_demo.html").is_file() else {}),
        **({"studio_config_example": finfo("serve/examples/arcane-studio.example.json")} if (stage / "serve/examples/arcane-studio.example.json").is_file() else {}),
        **({"studio_phase3_example": finfo("serve/examples/arcane-studio.phase3.example.json")} if (stage / "serve/examples/arcane-studio.phase3.example.json").is_file() else {}),
        **({"voice_licenses": finfo("share/ARCANE-VOICE-LICENSES.md")} if (stage / "share/ARCANE-VOICE-LICENSES.md").is_file() else {}),
        "on_card": finfo("scripts/on-card.sh"),
        "smoke_test": finfo("scripts/smoke-test.sh"),
    },
    "bundle_readme": finfo("README.md"),
}
(stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

(cd "$STAGE" && find . -type f ! -name 'SHA256SUMS.txt' -print0 | LC_ALL=C sort -z | sed -z 's|^\./||' | xargs -0 sha256sum > SHA256SUMS.txt)

TARBALL="$OUT_DIR/${PKG}.tar.gz"
tar -C "$STAGE_BASE" -czf "$TARBALL" -- "$PKG"
cp -p "$STAGE/manifest.json" "$OUT_DIR/manifest.json"
(cd "$OUT_DIR" && sha256sum "${PKG}.tar.gz" manifest.json > SHA256SUMS.txt)

# Smoke verify zero-oneAPI ldd
VDIR="$(mktemp -d /tmp/arcane-verify-XXXXXX)"
trap 'rm -rf "$STAGE_BASE" "$VDIR"' EXIT
tar -C "$VDIR" -xzf "$TARBALL"
UNP="$VDIR/$PKG"
(cd "$UNP" && sha256sum -c SHA256SUMS.txt >/dev/null)
[[ -f "$UNP/bin/arcane" && ! -L "$UNP/bin/arcane" ]] || { echo "ERROR: bin/arcane missing" >&2; exit 1; }
for link in b70_engine ink_run ink_run_multi inkling2; do
  [[ -L "$UNP/bin/$link" && "$(readlink "$UNP/bin/$link")" == "arcane" ]] || { echo "ERROR: compat symlink bin/$link missing or wrong target" >&2; exit 1; }
done
arcane_packs verify "$UNP/bin/arcane" "$UNP/bin/packs"
bash -n "$UNP/scripts/on-card.sh"
bash -n "$UNP/scripts/smoke-test.sh"
for video_bin in "$UNP/bin/arcane" "$UNP/bin/arcane_ltx25" "$UNP/bin/arcane_minimax_h3"; do
  if [[ -f "$video_bin" ]]; then
    check_gpu_offload_target "$video_bin" || exit 2
  fi
done
python3 -m py_compile "$UNP/serve/universal_server.py"
if [[ -f "$UNP/serve/audio_helper_server.py" ]]; then
  python3 -m py_compile "$UNP/serve/audio_helper_server.py"
fi
if [[ -f "$UNP/serve/tts_helper_server.py" ]]; then
  python3 -m py_compile "$UNP/serve/tts_helper_server.py"
fi
for helper_mod in host_ram.py residency.py ws_stdlib.py realtime_bridge.py vision_shm_ring.py omni_vision_policy.py connect_exporters.py; do
  if [[ -f "$UNP/serve/$helper_mod" ]]; then
    python3 -m py_compile "$UNP/serve/$helper_mod"
  fi
done
python3 -I -B - "$UNP/serve" <<'PY'
import importlib, json, sys
from pathlib import Path
serve_dir = Path(sys.argv[1])
sys.path.insert(0, str(serve_dir))
loaded = {}
for mod_name in ("host_ram", "residency", "ws_stdlib", "realtime_bridge", "vision_shm_ring", "omni_vision_policy", "connect_exporters", "audio_helper_server", "tts_helper_server"):
    if (serve_dir / f"{mod_name}.py").is_file():
        loaded[mod_name] = importlib.import_module(mod_name)
ex_dir = serve_dir / "examples"
if ex_dir.is_dir():
    for ex_json in sorted(ex_dir.glob("*.json")):
        json.loads(ex_json.read_text(encoding="utf-8"))
        if "residency" in loaded and ex_json.name.startswith("arcane-studio"):
            loaded["residency"].load_studio_config(ex_json)
PY
check_verify=("$UNP/bin/arcane" "$UNP/lib/libur_loader.so.0")
for opt_lib in libur_adapter_level_zero.so.0 libur_adapter_level_zero_v2.so.0; do
  [[ -f "$UNP/lib/$opt_lib" ]] && check_verify+=("$UNP/lib/$opt_lib")
done
[[ -f "$UNP/bin/arcane_tokenizer" ]] && check_verify+=("$UNP/bin/arcane_tokenizer")
[[ -f "$UNP/bin/arcane_ltx25" ]] && check_verify+=("$UNP/bin/arcane_ltx25")
[[ -f "$UNP/bin/arcane_minimax_h3" ]] && check_verify+=("$UNP/bin/arcane_minimax_h3")
[[ -f "$UNP/bin/arcane-voice" ]] && check_verify+=("$UNP/bin/arcane-voice")
[[ -f "$UNP/bin/tokhelper" ]] && check_verify+=("$UNP/bin/tokhelper")
if [[ -d "$UNP/bin/packs" ]]; then
  for so in "$UNP"/bin/packs/*.so; do
    [[ -f "$so" ]] && check_verify+=("$so")
  done
fi
for b in "${check_verify[@]}"; do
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
bash "$UNP/scripts/smoke-test.sh"
ls -lh "$TARBALL" "$OUT_DIR/manifest.json" "$OUT_DIR/SHA256SUMS.txt"
echo "==> Zero-oneAPI Arcane verification PASSED cleanly!"

GITHUB_REPO="$(git -C "$REPO_ROOT" config --get remote.origin.url 2>/dev/null | sed -E 's#^(https://github\.com/|git@github\.com:)##; s#\.git$##' || true)"
GITHUB_REPO="${GITHUB_REPO:-steveseguin/b70-optimization-lab}"
cat <<EOF

==> Post-package tag & provenance reminder (#731) — verify the tag before publishing $TARBALL:
  1. Create an ANNOTATED tag on the exact packaged COMMIT_FULL ($COMMIT_FULL) and verify it locally:
       git -C "$REPO_ROOT" tag -a -m "Arcane $TAG release" "$TAG" "$COMMIT_FULL"
       git -C "$REPO_ROOT" rev-parse --verify "$TAG^{commit}"   # MUST print: $COMMIT_FULL
       git -C "$REPO_ROOT" ls-remote --tags origin "refs/tags/$TAG" "refs/tags/$TAG^{}"   # peeled ^{} line MUST equal $COMMIT_FULL
     (Re-packaging with an existing local tag also enforces this: ARCANE_CHECK_TAG="$TAG" $0 ...)

  2. Verify GitHub API tag dereference (annotated tag object -> commit) after pushing:
       git -C "$REPO_ROOT" push origin "$TAG"
       OBJ_SHA="\$(gh api repos/$GITHUB_REPO/git/ref/tags/$TAG --jq .object.sha)"
       OBJ_TYPE="\$(gh api repos/$GITHUB_REPO/git/ref/tags/$TAG --jq .object.type)"
       if [ "\$OBJ_TYPE" = "tag" ]; then gh api "repos/$GITHUB_REPO/git/tags/\$OBJ_SHA" --jq .object.sha; else echo "\$OBJ_SHA"; fi
     # The resulting commit SHA MUST equal: $COMMIT_FULL (or simply: gh api repos/$GITHUB_REPO/commits/$TAG --jq .sha)

  3. Check release-critical video sources are present on the tag ref (local + GitHub):
       git -C "$REPO_ROOT" cat-file -e "$TAG:arcane/tools/arcane_ltx25.cpp" && git -C "$REPO_ROOT" cat-file -e "$TAG:arcane/tools/arcane_minimax_h3.cpp" && echo "local tag sources OK"
       gh api "repos/$GITHUB_REPO/contents/arcane/tools/arcane_ltx25.cpp?ref=$TAG" --jq .path
       gh api "repos/$GITHUB_REPO/contents/arcane/tools/arcane_minimax_h3.cpp?ref=$TAG" --jq .path
EOF
