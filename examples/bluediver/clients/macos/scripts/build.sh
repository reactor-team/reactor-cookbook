#!/bin/bash
# Build build/BlueDiver.app.
#   scripts/build.sh          build and sign
#   scripts/build.sh --run    also start it, against a runtime on this machine
#   scripts/build.sh --install  also copy it to /Applications, where the + button
#                               in System Settings looks first
#
# macOS ties the Screen Recording and Accessibility grants to the app's
# signature. With an Apple Development certificate in the keychain the app is
# signed with it and keeps its grants across builds. Without one the signature
# is ad hoc and changes with every build, so the grants have to be given again.
set -euo pipefail
cd "$(dirname "$0")/.."
BUNDLE_ID="${BLUEDIVER_BUNDLE_ID:-inc.reactor.bluediver}"
IDENTITY="${BLUEDIVER_SIGN_IDENTITY:-$(security find-identity -v -p codesigning | awk -F'"' '/Apple Development/ {print $2; exit}')}"
IDENTITY="${IDENTITY:--}"

# --disable-keychain: the package's one dependency is public, and without this
# SwiftPM asks the keychain for a GitHub password and waits for an answer.
swift build --disable-keychain -c release --product BlueDiver
BIN="$(swift build --disable-keychain -c release --product BlueDiver --show-bin-path)/BlueDiver"

APP=build/BlueDiver.app
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN" "$APP/Contents/MacOS/BlueDiver"
cp ../../shared/confirm_rules.json Resources/BlueDiver.icns Resources/BlueDiverMenu.svg "$APP/Contents/Resources/"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>$BUNDLE_ID</string>
  <key>CFBundleExecutable</key><string>BlueDiver</string>
  <key>CFBundleIconFile</key><string>BlueDiver.icns</string>
  <key>CFBundleName</key><string>BlueDiver</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSUIElement</key><true/>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSMicrophoneUsageDescription</key><string>BlueDiver listens for what you tell it to do.</string>
</dict></plist>
PLIST
codesign --force --sign "$IDENTITY" --timestamp=none --identifier "$BUNDLE_ID" "$APP"
codesign --verify --strict "$APP"
if [ "$IDENTITY" = "-" ]; then
  echo "Built $APP (ad hoc signature: its permissions must be given again after each build)"
else
  echo "Built $APP (signed: $IDENTITY)"
fi
if [ "${1:-}" = "--run" ]; then open "$APP" --args --local; fi
if [ "${1:-}" = "--install" ]; then
  if pgrep -qf "/Applications/BlueDiver.app/"; then
    echo "Quit BlueDiver from the menu bar, then run this again." >&2
    exit 1
  fi
  rm -rf /Applications/BlueDiver.app
  ditto "$APP" /Applications/BlueDiver.app
  codesign --verify --strict /Applications/BlueDiver.app
  echo "Installed /Applications/BlueDiver.app. Start it with: swift scripts/run.swift --installed"
fi
