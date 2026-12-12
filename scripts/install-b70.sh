#!/usr/bin/env bash
# install-b70.sh — Install the b70 CLI into ~/.local/bin/b70 (pure Python 3 stdlib, zero build step).
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
set -euo pipefail

B70_HOME="${B70_HOME:-$HOME/.local/share/b70}"
BIN_DIR="${B70_BIN_DIR:-$HOME/.local/bin}"
RAW_BASE="${B70_RAW_BASE:-https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main}"
CLI_DIR="$B70_HOME/cli"
PKG_DIR="$CLI_DIR/b70_cli"

mkdir -p "$PKG_DIR" "$BIN_DIR"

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
  cp -f "$LOCAL_CLI/b70" "$CLI_DIR/b70"
  cp -f "$LOCAL_CLI/b70_cli/"*.py "$PKG_DIR/"
else
  echo "Downloading b70 CLI from $RAW_BASE..."
  curl -fsSL "$RAW_BASE/cli/b70" -o "$CLI_DIR/b70"
  for mod in __init__.py config.py dashboard.py gguf.py gpu_profiles.py hardware.py catalog.py downloader.py planner.py daemon.py tokenizer.py main.py; do
    curl -fsSL "$RAW_BASE/cli/b70_cli/$mod" -o "$PKG_DIR/$mod"
  done
fi

chmod 0755 "$CLI_DIR/b70"
ln -sf "$CLI_DIR/b70" "$BIN_DIR/b70"

echo "Installed b70 to $BIN_DIR/b70"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) echo "Add $BIN_DIR to your PATH: export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac
echo "Next steps:"
echo "  b70 doctor"
echo "  b70 list"
echo "  b70 run inkling-2-mini"
