# SPZ vs L-GSC native comparison — 2026-12-03

Candidate qualification only; not a runtime dependency or a default selection.
[SPZ](https://github.com/nianticlabs/spz), MIT,
commit `d5abdee9b37c426a0b66b961c3d43b5857a24f4f`.
Built Release with system zlib 1.3 and zstd 1.5.5, no downloads during build.

## Reproduce

With a clean checkout at the pinned revision and Node 24, CMake, C++17,
pkg-config, zlib and zstd development libraries on Linux, run
`bash scripts/qualify-spz-native.sh /path/to/spz`.
The L-GSC script and SPZ script now share the same fixture and error
checker (the native library is selected at compile time). SPZ's XYZW
quaternions are converted from/to PLY WXYZ; RDF coordinates are explicitly
requested on both sides. This fixture is degree zero.

## Results

Initial single runs, native in-memory encode/decode; no inference,
rendering, network transfer, container metadata or startup measured.
Peak process RSS includes the different input/output allocations and is
not an isolated codec memory measurement.

| Codec | bytes | encode ms | decode ms | peak KiB | position error | relative scale error | opacity error | sRGB channel error | rotation error degrees |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SPZ 3 | 583948 | 56.6349 | 8.68079 | 24796 | .00012207 | .0317414 | .00196081 | .00368663 | .0902394 |
| SPZ 4 | 468856 | 23.7806 | 5.75419 | 45032 | .00012207 | .0317414 | .00196081 | .00368663 | .0902394 |
| L-GSC 0 | 1474105 | 178.539 | 44.2634 | 56932 | .00000470877 | .000103479 | .000179728 | .000121768 | .0575995 |
| L-GSC 1 | 967071 | 141.58 | 47.5366 | 56688 | .0000302196 | .00165992 | .00288664 | .00195804 | .801433 |
| L-GSC 2 | 967070 | 159.016 | 44.5251 | 56592 | .0000302196 | .00165992 | .00288664 | .00195804 | .801433 |

Both clean reproduction scripts completed successfully and reproduced
all sizes and attribute error maxima after consolidating the harness.
SPZ v4 repeat encode/decode 23.363/5.809 ms; L-GSC level 2 repeat
132.846/41.609 ms. Raw PLY 5,600,797 bytes and deterministic gzip
3,095,440 bytes. Every run recovered 100,000 uniquely matched centers.

## Interpretation and remaining work

SPZ 4 is the compact candidate (91.6% smaller than PLY, 51.5% smaller
than L-GSC 2), while L-GSC offers more precise scales and positions.
SPZ quantization uses fixed-point positions, so test large scene
extents, near-camera splats, complex orientation, SH coefficients
and rendered error on real data before choosing defaults. SPZ 4 uses
Zstd streams; v3 uses gzip. The upstream SPZ includes a WASM build
route; no local Emscripten toolchain qualified here. SPZ loading and
L-GSC loading both need explicit resource limits and hostile-input
qualification before arbitrary files are accepted. Native benchmarks
are not proof of WebAssembly latency or peak memory.

Keep a common versioned metadata envelope and coordinate conventions
independent of the codec payload; preserve SHARP camera and counts.
No production codec, browser integration, OBS integration, new
dependencies or upstream code vendoring in this checkpoint.
