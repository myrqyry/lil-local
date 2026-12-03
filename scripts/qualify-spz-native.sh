#!/usr/bin/env bash
# Opt-in qualification of a trusted, clean SPZ checkout; Linux, no dependency downloads.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
upstream="$(realpath "${1:?Usage: bash scripts/qualify-spz-native.sh /path/to/spz}")"
pin=d5abdee9b37c426a0b66b961c3d43b5857a24f4f
if [[ "$(git -C "$upstream" rev-parse HEAD)" != "$pin" || -n "$(git -C "$upstream" status --porcelain)" ]]; then
  echo "Expected clean upstream checkout at $pin" >&2
  exit 2
fi
pkg-config --exists zlib libzstd || { echo 'System zlib and zstd development libraries required' >&2; exit 2; }
scratch="$(mktemp -d "${TMPDIR:-/tmp}/lil-local-spz.XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
node "$root/scripts/qa/lgsc-sharp-fixture.mjs" "$scratch/sharp.ply"
cmake -S "$upstream" -B "$scratch/build" -DCMAKE_BUILD_TYPE=Release \
  -DSPZ_BUILD_TOOLS=OFF -DBUILD_SHARED_LIBS=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build "$scratch/build" --parallel 2
"${CXX:-g++}" -std=c++17 -O2 -DQUALIFY_SPZ -I"$upstream/src/cc" \
  "$root/scripts/qa/gaussian-sharp-bench.cpp" "$scratch/build/libspz.a" \
  -lz -lzstd -pthread -o "$scratch/bench"
for version in 3 4; do
  "$scratch/bench" "$scratch/sharp.ply" "$version"
done
printf 'PLY bytes: '; wc -c < "$scratch/sharp.ply"
printf 'gzip bytes: '; gzip -n -c "$scratch/sharp.ply" | wc -c
