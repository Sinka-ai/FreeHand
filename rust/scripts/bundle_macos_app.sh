#!/usr/bin/env bash
# Packages the release `freehand-desktop` Tauri v2 binary into a native macOS `Freehand.app` bundle.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUST_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BIN="$RUST_ROOT/target/release/freehand-desktop"
ICNS="$RUST_ROOT/crates/freehand-desktop/icons/icon.icns"
APP_DIR="$RUST_ROOT/target/release/bundle/macos/Freehand.app"

if [[ ! -f "$BIN" ]]; then
  echo "Building release freehand-desktop first..."
  (cd "$RUST_ROOT" && cargo build --release -p freehand-desktop)
fi

rm -rf "$APP_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"

cp "$BIN" "$APP_DIR/Contents/MacOS/freehand-desktop"
chmod +x "$APP_DIR/Contents/MacOS/freehand-desktop"
cp "$ICNS" "$APP_DIR/Contents/Resources/icon.icns"

cat > "$APP_DIR/Contents/Info.plist" <<'PLIST'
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
  <string>com.microsoft.freehand.rust</string>
  <key>CFBundleInfoDictionaryVersion</key>
  <string>6.0</string>
  <key>CFBundleName</key>
  <string>Freehand</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>0.1.6</string>
  <key>CFBundleVersion</key>
  <string>0.1.6</string>
  <key>LSMinimumSystemVersion</key>
  <string>11.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
PLIST

echo "Packaged native Tauri v2 macOS app at: $APP_DIR"
du -sh "$APP_DIR"
