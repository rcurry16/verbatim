#!/bin/sh
# Builds TitleWriter, which titles sessions with the model that comes with macOS.
set -eu
cd "$(dirname "$0")"
if [ "$(sw_vers -productVersion | cut -d. -f1)" -lt 26 ]; then
  echo "Titles need macOS 26 or later. Without them, a session's title is its first words." >&2
  exit 1
fi
swiftc -O -parse-as-library -target arm64-apple-macos26.0 TitleWriter.swift -o TitleWriter
