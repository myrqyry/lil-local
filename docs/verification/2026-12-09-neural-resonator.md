# Neural Resonator — local browser qualification

The catalog's Generate music task includes a local Neural Resonator. Choose the two converted ONNX files using the file inputs. Draw a polygon or import a 64 x 64 PGM mask, move the strike position, set material controls and generate an audible two-second strike. Export the mask for use in lll.sound. No weights are bundled, uploaded or downloaded. The models are prepared by the pinned upstream converter in the Sound repository (tools/neural-resonator/export.py).

Inference uses a dedicated worker and the locally packaged, explicit WASM ONNX runtime. The worker validates the hashes of both model assets and caches the encoder output. It terminates on unmount. This is offline strike synthesis, not live audio processing or WebGPU inference.

Production Chromium smoke test: real converted weights, zero external network requests, WAV output of 192044 bytes with 6886 nonzero samples, default impulse energy 0.0091071 and changed-density energy 0.011217. PGM export was accepted by Sound's real Qt editor. Reproduce with node scripts/neural-resonator-browser-smoke.mjs /path/to/models after building the playground. Raster/coefficient unit tests and full pnpm verify passed. Model redistribution rights are not established separately from the upstream code license.
