#!/usr/bin/env bash
# Builds all macOS release installers (.dmg, .pkg, -mac.zip, CLI .tar.gz, and SHA256SUMS.txt)
# for the Rust + Tauri v2 Freehand build.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUST_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VERSION="$(grep -m1 '^version = ' "$RUST_ROOT/Cargo.toml" | sed -E 's/version = "([^"]+)"/\1/')"
ARCH="$(uname -m)"
if [[ "$ARCH" == "arm64" ]]; then
  SHORT_ARCH="arm64"
  RUST_TARGET="aarch64-apple-darwin"
else
  SHORT_ARCH="x64"
  RUST_TARGET="x86_64-apple-darwin"
fi

"$SCRIPT_DIR/bundle_macos_app.sh"

APP_DIR="$RUST_ROOT/target/release/bundle/macos/Freehand.app"
CLI_BIN="$RUST_ROOT/target/release/freehand"
DIST_DIR="$RUST_ROOT/target/release/macos-dist"

rm -rf "$DIST_DIR"
mkdir -p "$DIST_DIR"

DMG_NAME="Freehand-${VERSION}-${SHORT_ARCH}.dmg"
PKG_NAME="Freehand-${VERSION}-${SHORT_ARCH}.pkg"
ZIP_NAME="Freehand-${VERSION}-${SHORT_ARCH}-mac.zip"
CLI_TAR_NAME="freehand-cli-${VERSION}-${RUST_TARGET}.tar.gz"

echo "1/4 Creating macOS ZIP ($ZIP_NAME)..."
ditto -c -k --sequesterRsrc --keepParent "$APP_DIR" "$DIST_DIR/$ZIP_NAME"

echo "2/4 Creating macOS DMG ($DMG_NAME) with /Applications drag target..."
DMG_STAGE="$(mktemp -d)"
cp -R "$APP_DIR" "$DMG_STAGE/Freehand.app"
ln -s /Applications "$DMG_STAGE/Applications"
hdiutil create \
  -volname "Freehand ${VERSION}" \
  -srcfolder "$DMG_STAGE" \
  -ov \
  -format UDZO \
  "$DIST_DIR/$DMG_NAME" >/dev/null
rm -rf "$DMG_STAGE"

echo "3/4 Creating native macOS PKG installer ($PKG_NAME)..."
PKG_STAGE="$(mktemp -d)"
PKG_ROOT="$PKG_STAGE/root"
PKG_SCRIPTS="$PKG_STAGE/scripts"
mkdir -p "$PKG_ROOT/Applications" "$PKG_SCRIPTS"
cp -R "$APP_DIR" "$PKG_ROOT/Applications/Freehand.app"

cat > "$PKG_SCRIPTS/postinstall" <<'POSTINSTALL'
#!/bin/sh
if [ -d "/Applications/Freehand.app" ]; then
  /usr/bin/xattr -cr "/Applications/Freehand.app" 2>/dev/null || true
  if [ -d "/usr/local/bin" ] && [ -w "/usr/local/bin" ] && [ ! -e "/usr/local/bin/freehand-rs" ]; then
    ln -s "/Applications/Freehand.app/Contents/MacOS/freehand" "/usr/local/bin/freehand-rs" 2>/dev/null || true
  fi
fi
exit 0
POSTINSTALL
chmod +x "$PKG_SCRIPTS/postinstall"

pkgbuild \
  --root "$PKG_ROOT" \
  --scripts "$PKG_SCRIPTS" \
  --identifier "com.sinka-ai.freehand.rust.pkg" \
  --version "$VERSION" \
  --install-location "/" \
  "$PKG_STAGE/component.pkg" >/dev/null

productbuild \
  --package "$PKG_STAGE/component.pkg" \
  "$DIST_DIR/$PKG_NAME" >/dev/null
rm -rf "$PKG_STAGE"

echo "4/4 Creating standalone CLI archive ($CLI_TAR_NAME)..."
CLI_STAGE="$(mktemp -d)"
cp "$CLI_BIN" "$CLI_STAGE/freehand"
codesign --force --sign - "$CLI_STAGE/freehand"
tar -C "$CLI_STAGE" -czf "$DIST_DIR/$CLI_TAR_NAME" freehand
rm -rf "$CLI_STAGE"

(
  cd "$DIST_DIR"
  shasum -a 256 "$DMG_NAME" "$PKG_NAME" "$ZIP_NAME" "$CLI_TAR_NAME" > SHA256SUMS.txt
)

echo "=== Built macOS Release Artifacts (v${VERSION}) ==="
ls -lh "$DIST_DIR"
cat "$DIST_DIR/SHA256SUMS.txt"
