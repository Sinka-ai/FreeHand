#!/usr/bin/env bash
# Packages the release `freehand-desktop` (Tauri v2) + `freehand` (CLI/TUI) binaries
# into a signed native macOS `Freehand.app` bundle.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUST_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VERSION="$(grep -m1 '^version = ' "$RUST_ROOT/Cargo.toml" | sed -E 's/version = "([^"]+)"/\1/')"

DESKTOP_BIN="$RUST_ROOT/target/release/freehand-desktop"
CLI_BIN="$RUST_ROOT/target/release/freehand"
ICNS="$RUST_ROOT/crates/freehand-desktop/icons/icon.icns"
APP_DIR="$RUST_ROOT/target/release/bundle/macos/Freehand.app"

echo "Building release binaries (v$VERSION)..."
(cd "$RUST_ROOT" && cargo build --release --locked --workspace)

rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"

cp "$DESKTOP_BIN" "$APP_DIR/Contents/MacOS/freehand-desktop"
cp "$CLI_BIN" "$APP_DIR/Contents/MacOS/freehand"
chmod +x "$APP_DIR/Contents/MacOS/freehand-desktop" "$APP_DIR/Contents/MacOS/freehand"
cp "$ICNS" "$APP_DIR/Contents/Resources/icon.icns"

cat > "$APP_DIR/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>English</string>
  <key>CFBundleDisplayName</key>
  <string>Freehand</string>
  <key>CFBundleExecutable</key>
  <string>freehand-desktop</string>
  <key>CFBundleIconFile</key>
  <string>icon.icns</string>
  <key>CFBundleIdentifier</key>
  <string>com.sinka-ai.freehand.rust</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Freehand</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>${VERSION}</string>
  <key>CFBundleVersion</key>
  <string>${VERSION}</string>
  <key>LSApplicationCategoryType</key>
  <string>public.app-category.developer-tools</string>
  <key>LSMinimumSystemVersion</key>
  <string>11.0</string>
  <key>NSMicrophoneUsageDescription</key>
  <string>Freehand uses the microphone for local voice input when you start dictation.</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
PLIST

# Ad-hoc sign inner binaries and outer app bundle for Apple Silicon AMFI / Gatekeeper consistency
codesign --force --sign - "$APP_DIR/Contents/MacOS/freehand"
codesign --force --sign - "$APP_DIR/Contents/MacOS/freehand-desktop"
codesign --force --deep --sign - "$APP_DIR"
codesign --verify --deep --strict "$APP_DIR"

echo "Packaged & ad-hoc signed Freehand.app v${VERSION} at: $APP_DIR"
du -sh "$APP_DIR"
