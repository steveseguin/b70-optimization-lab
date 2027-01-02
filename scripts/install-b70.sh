#!/usr/bin/env bash
# install-b70.sh — Install the b70 CLI into ~/.local/bin/b70 (pure Python 3 stdlib, zero build step).
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
set -euo pipefail

B70_HOME="${B70_HOME:-$HOME/.local/share/b70}"
BIN_DIR="${B70_BIN_DIR:-$HOME/.local/bin}"
RAW_BASE="${B70_RAW_BASE:-https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main}"
# Keep the legacy cli/ and all previously activated generations in place.
# A process that already resolved a launcher can still import its own files.
mkdir -p -- "$B70_HOME/cli-generations" "$BIN_DIR"
GEN_ROOT="$(cd -- "$B70_HOME/cli-generations" && pwd -P)"
BIN_DIR="$(cd -- "$BIN_DIR" && pwd -P)"
GEN_DIR="$(mktemp -d "$GEN_ROOT/gen.XXXXXX")"
LINK_DIR=""
keep_generation=false
cleanup() {
  if [[ -n "$LINK_DIR" ]]; then
    rm -rf -- "$LINK_DIR"
  fi
  if [[ "$keep_generation" == false ]]; then
    rm -rf -- "$GEN_DIR"
  fi
}
trap cleanup EXIT

PKG_DIR="$GEN_DIR/b70_cli"
mkdir -- "$PKG_DIR"
modules=(__init__.py config.py dashboard.py doctor.py gguf.py gpu_profiles.py hardware.py catalog.py downloader.py planner.py daemon.py tokenizer.py cli.py main.py)

SCRIPT_DIR=""
if [[ -n "${BASH_SOURCE[0]:-}" ]]; then
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd || true)"
fi
LOCAL_CLI=""
if [[ -n "$SCRIPT_DIR" && -d "$SCRIPT_DIR/../cli/b70_cli" ]]; then
  LOCAL_CLI="$(cd "$SCRIPT_DIR/../cli" && pwd)"
fi

if [[ -n "$LOCAL_CLI" ]]; then
  echo "Installing b70 CLI from local checkout ($LOCAL_CLI)..."
  cp -f "$LOCAL_CLI/b70" "$GEN_DIR/b70"
  cp -f "$LOCAL_CLI/b70_cli/"*.py "$PKG_DIR/"
else
  echo "Downloading b70 CLI from $RAW_BASE..."
  curl -fsSL "$RAW_BASE/cli/b70" -o "$GEN_DIR/b70"
  for mod in "${modules[@]}"; do
    curl -fsSL "$RAW_BASE/cli/b70_cli/$mod" -o "$PKG_DIR/$mod"
  done
fi

# A partial or malformed package never reaches the active launcher.
for mod in "${modules[@]}"; do
  if [[ ! -f "$PKG_DIR/$mod" ]]; then
    echo "Incomplete b70 CLI: missing $mod" >&2
    exit 1
  fi
done
chmod 0755 "$GEN_DIR/b70"
python3 -I -B - "$GEN_DIR" <<'PY'
from pathlib import Path
import sys

pkg = Path(sys.argv[1])
for source in [pkg / "b70", *(pkg / "b70_cli").glob("*.py")]:
    compile(source.read_bytes(), str(source), "exec")
PY
validation_home="$GEN_DIR/.validation-home"
if ! version="$(HOME="$validation_home" B70_HOME="$validation_home" B70_MODELS_DIR= \
  python3 -I -B "$GEN_DIR/b70" --version)" || ! [[ "$version" =~ ^b70[[:space:]][0-9]+\.[0-9]+\.[0-9]+ ]]; then
  echo "Staged b70 CLI failed validation; no launcher was changed." >&2
  exit 1
fi
rm -rf -- "$validation_home"

# Create the new link on the destination filesystem. Keep the generation
# before the swap: an interruption just after publication must not delete it.
LINK_DIR="$(mktemp -d "$BIN_DIR/.b70-link.XXXXXX")"
ln -s -- "$GEN_DIR/b70" "$LINK_DIR/b70"
keep_generation=true
python3 -I -B - "$LINK_DIR/b70" "$BIN_DIR/b70" <<'PY'
import os
import sys

os.replace(sys.argv[1], sys.argv[2])
PY

echo "Installed b70 to $BIN_DIR/b70"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) echo "Add $BIN_DIR to your PATH: export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac
echo "Try the quickstart"
echo "  b70 doctor"
echo "  b70 list"
echo "  b70 pull qwen3.5-4b --vision"
echo "  b70 info qwen3.5-4b --ctx 8k"
echo '  b70 run qwen3.5-4b --ctx 8k --prompt "Explain a solar eclipse in one sentence."'
