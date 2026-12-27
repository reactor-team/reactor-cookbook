#!/bin/bash
# Run the tests. With Xcode installed this is plain `swift test`. With only the
# Command Line Tools, the compiler has to be told where the test macros are.
set -euo pipefail
cd "$(dirname "$0")/.."
TOOLS=$(xcode-select -p)
if [ -d "$TOOLS/usr/lib/swift/host/plugins/testing" ]; then
  set -- -Xswiftc -plugin-path -Xswiftc "$TOOLS/usr/lib/swift/host/plugins/testing" "$@"
fi
# --disable-keychain: the package's one dependency is public, and without this
# SwiftPM asks the keychain for a GitHub password and waits for an answer.
exec swift test --disable-keychain "$@"
