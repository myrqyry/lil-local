# Qualcomm L-GSC native candidate — 2026-12-03

Scope: opt-in research qualification, not a shipped codec or runtime dependency.
Upstream: https://github.com/qualcomm/lite-3Dgsplat-codec,
Apache-2.0, commit `a78ee6edeb17712d2b81936db41b9fd2bfac5b88`.
No upstream source, model weights or generated binary is vendored.

## Reproduce (Linux, Node 24, CMake and C++14)

Use an explicit clean checkout at the pinned commit, then run
`bash scripts/qualify-lgsc-native.sh /path/to/lite-3Dgsplat-codec`.
The script performs no downloads and builds in a temporary directory.
It uses the actual SHARP PLY writer with a deterministic synthetic scene
(100,000 Gaussians), then extracts the trusted fixture's vertex attributes
and calls the native in-memory APIs at all three levels. The raw fixture
reader is test-only and must not be used for arbitrary input. The assertion
matches decoded centers to the original grid rather than assuming ordering;
it checks count, shape, uniqueness, finite values and attribute error bounds.

## Initial measurements (one run, Linux desktop, Release)

Original PLY 5,600,797 bytes; gzip 3,095,450 bytes (includes gzip filename).
Times cover the in-memory codec calls; RSS is process high-water mark,
including fixture and both input/output arrays, not incremental codec memory.

| Level | Bytes | Encode ms | Decode ms | Peak KiB | Max position error | Max relative scale error | Max opacity error | Max sRGB channel error | Max rotation error (deg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1474105 | 178.539 | 44.2634 | 56932 | 0.00000470877 | 0.000103479 | 0.000179728 | 0.000121768 | 0.0575995 |
| 1 | 967071 | 141.58 | 47.5366 | 56688 | 0.0000302196 | 0.00165992 | 0.00288664 | 0.00195804 | 0.801433 |
| 2 | 967070 | 159.016 | 44.5251 | 56592 | 0.0000302196 | 0.00165992 | 0.00288664 | 0.00195804 | 0.801433 |

All three recovered 100,000 unique matching centers and passed the error
budget. Levels 1/2 were practically identical on this degree-zero fixture.
Sizes exclude an application container for SHARP-specific camera metadata.
A second clean build through the checked-in script exited 0 with exactly
the same compressed sizes and errors. Encode/decode times were 165/44,
126/40 and 127/39 ms respectively; deterministic gzip without filename
was 3,095,440 bytes.

## Integration boundaries

- SHARP stores linear RGB, positive scales and probability opacity in memory;
  the PLY writer converts to sRGB DC, log scales and logit opacity, wxyz
  rotations. The benchmark uses that exact PLY convention, not raw model
  tensors. Preserve camera, original total count, and coordinate conventions
  in a versioned envelope if building a shared adapter.
- Upstream PLY parsing treats properties of all elements as vertex fields
  and reads each as four-byte float; SHARP's extra camera elements make this
  path unsuitable. Use the direct array API and preserve metadata independently.
- Upstream decoder reads lengths via raw pointers without a remaining-size
  parameter and can resize buffers from stream values. Do not pass untrusted
  input through it until parser bounds, resource caps and failure propagation
  are hardened and tested; use vector overloads for ownership.
- No Emscripten executable was found in PATH. No WASM, browser worker,
  malformed-input qualification, rendered quality, SPZ comparison, real
  SHARP inference, OBS or Renderloom integration is established.
- Next candidate work: compare SPZ on this same scene and a representative
  real asset; qualify a bounded decoder and explicit metadata envelope before
  exposing a browser/local storage API. Keep codec work off render threads.
