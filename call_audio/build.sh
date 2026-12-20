#!/bin/sh
# Builds CallAudio.app. macOS may ask for permission again after a rebuild.
set -eu
cd "$(dirname "$0")"
mkdir -p CallAudio.app/Contents/MacOS
cp Info.plist CallAudio.app/Contents/
swiftc -O CallAudio.swift -o CallAudio.app/Contents/MacOS/CallAudio
codesign --force --sign - CallAudio.app
