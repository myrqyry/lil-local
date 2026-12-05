# Optional Symphonia worker module

Pinned source snapshot of Droplette's common decoder at commit
78dbc5af, with reduced WAV/PCM, native FLAC, MP3, Ogg/Vorbis and ID3
features. No AAC, Opus or MP4 edit-list path. Symphonia 0.6.1 is
MPL-2.0; see LICENSE-MPL-2.0 and Cargo.lock for dependencies. Upstream
source: https://github.com/pdeljanov/Symphonia/tree/v0.6.1.
No binary is distributed or fetched by this package. Check all
transitive notices and source-distribution obligations before shipping
a generated module.

Build from this directory:
```sh
rustup target add wasm32-unknown-unknown
cargo build --release --locked --lib --target wasm32-unknown-unknown
cargo test --release --locked
```

The result is target/wasm32-unknown-unknown/release/symphonia_probe.wasm.
Supply its bytes explicitly to the worker API. No sibling repository
or network dependency exists at runtime. The build requires the
pinned crates to be locally available or fetched during development.

The test fixtures are synthetic. short.ogg is a 440 Hz, 0.2 s,
16 kHz mono tone from Meristem's verified fixture; short.pcm16 is
independent SoundFile output rounded/clipped to little-endian PCM16.
unsupported-opus.ogg is a 48 kHz synthetic tone encoded as Opus.
The mono16k and stereo48k fixtures are the deterministic NumPy seed
42 noise from Droplette's 30-case qualify_formats.py matrix.

Run from the Lil Local root (set CHROMIUM_PATH if needed):
```sh
N=packages/nemotron-asr/native/symphonia-audio
W="$N/target/wasm32-unknown-unknown/release/symphonia_probe.wasm"
node scripts/portable-audio-browser-smoke.mjs "$W" "$N/fixtures/mono16k.ogg"
node scripts/portable-audio-browser-smoke.mjs "$W" "$N/fixtures/stereo48k.ogg"
node scripts/portable-audio-browser-smoke.mjs "$W" "$N/fixtures/short.ogg" "$N/fixtures/short.pcm16"
```

The short fixture intentionally compares against independent PCM16
instead of Chromium: tested Chromium returned only 2,944 of the
3,200 source frames, while SoundFile and Symphonia both returned
3,200. This is a narrow observed discrepancy, not a claim about
all Chromium versions or all Ogg files. Other two fixtures matched
Chromium frame counts and float PCM within 2.39e-7.
