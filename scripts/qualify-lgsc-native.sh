#!/usr/bin/env bash
# Opt-in qualification of a trusted upstream checkout, not a production decoder.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
upstream="$(realpath "${1:?Usage: bash scripts/qualify-lgsc-native.sh /path/to/lite-3Dgsplat-codec}")"
pin=a78ee6edeb17712d2b81936db41b9fd2bfac5b88
if [[ "$(git -C "$upstream" rev-parse HEAD)" != "$pin" || -n "$(git -C "$upstream" status --porcelain)" ]]; then
  echo "Expected clean upstream checkout at $pin" >&2
  exit 2
fi
scratch="$(mktemp -d "${TMPDIR:-/tmp}/lil-local-lgsc.XXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
node "$root/scripts/qa/lgsc-sharp-fixture.mjs" "$scratch/sharp.ply"
cmake -S "$upstream" -B "$scratch/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$scratch/build" --parallel 2
"${CXX:-g++}" -std=c++14 -O2 -I"$upstream/source" \
  "$root/scripts/qa/gaussian-sharp-bench.cpp" "$scratch/build/source/liblgsc.a" \
  "$scratch/build/dependencies/zlib-1.3.1/libz.a" -o "$scratch/bench"
for level in 0 1 2; do
  "$scratch/bench" "$scratch/sharp.ply" "$level"
done
printf 'PLY bytes: '; wc -c < "$scratch/sharp.ply"
printf 'gzip bytes: '; gzip -n -c "$scratch/sharp.ply" | wc -c
