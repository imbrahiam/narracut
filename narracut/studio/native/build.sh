#!/bin/sh
# macOS arm64 host with the x86_64-pc-windows-gnu Rust target installed.
set -eu
cd "$(dirname "$0")"
rustc --edition 2024 --crate-type cdylib -O -C panic=abort -C strip=symbols peaks.rs -o peaks.dylib
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
rustc --edition 2024 --crate-type lib -O -C panic=abort --target x86_64-pc-windows-gnu --emit=obj peaks.rs -o "$tmp/peaks.obj"
root=$(rustc --print sysroot)
DYLD_LIBRARY_PATH="$root/lib" "$root/lib/rustlib/aarch64-apple-darwin/bin/rust-lld" -flavor link /dll /noentry /nodefaultlib /noimplib /export:sona_peaks /out:peaks.dll "$tmp/peaks.obj"
# Windows on ARM: needs the aarch64-pc-windows-msvc Rust target.
rustc --edition 2024 --crate-type lib -O -C panic=abort --target aarch64-pc-windows-msvc --emit=obj peaks.rs -o "$tmp/peaks-arm64.obj"
DYLD_LIBRARY_PATH="$root/lib" "$root/lib/rustlib/aarch64-apple-darwin/bin/rust-lld" -flavor link /machine:arm64 /dll /noentry /nodefaultlib /noimplib /export:sona_peaks /out:peaks-arm64.dll "$tmp/peaks-arm64.obj"
