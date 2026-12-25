#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="$REPO_ROOT/gpui-app/Cargo.toml"
INSTALL_BIN_DIR="${XDG_BIN_HOME:-$HOME/.local/bin}"
INSTALL_APP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
BIN_PATH="$INSTALL_BIN_DIR/pern"
DESKTOP_PATH="$INSTALL_APP_DIR/com.pern.desktop.desktop"

echo "Building Pern GPUI (release)..."
cargo build --release --manifest-path "$MANIFEST" --bin pern-gpui

mkdir -p "$INSTALL_BIN_DIR" "$INSTALL_APP_DIR"
install -m 0755 "$REPO_ROOT/gpui-app/target/release/pern-gpui" "$BIN_PATH"

cat >"$DESKTOP_PATH" <<EOF
[Desktop Entry]
Type=Application
Name=Pern
Comment=Fast voice desktop assistant powered by your installed AI harnesses
Exec=$BIN_PATH
Terminal=false
Categories=Utility;AudioVideo;
StartupWMClass=com.pern.desktop
StartupNotify=false
EOF

echo
echo "Installed binary:  $BIN_PATH"
echo "Installed desktop: $DESKTOP_PATH"
echo
echo "Detected AI harnesses:"
FOUND_ANY=0
for cli in codex agy opencode; do
  if command -v "$cli" >/dev/null 2>&1; then
    echo "  - $cli ($(command -v "$cli"))"
    FOUND_ANY=1
  fi
done
if [ "$FOUND_ANY" -eq 0 ]; then
  echo "  - none found on PATH (install codex, agy, or opencode — or run ./scripts/setup-local-models.sh for offline mode)"
fi
echo
echo "Launch Pern anytime from your app launcher or by running: pern"
