#!/bin/sh
set -eu
cd "$(dirname "$0")/../../.."
target=Sona.app/Contents/MacOS/studio
sdk=${SDKROOT:-/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk}
/usr/bin/clang -Wall -Wextra -O2 -isysroot "$sdk" -mmacosx-version-min=13.0 \
    narracut/studio/native/launcher.c -o "$target.new"
mv "$target.new" "$target"
codesign --force --sign - Sona.app
