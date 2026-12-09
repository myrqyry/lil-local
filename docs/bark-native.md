# Bark Small — optional native speech bridge

Bark Small is available in the speech catalog as a **native** runtime
option. It reuses the existing LLL.Sound Bark worker via Voxa's local
speech API rather than loading a second model into the browser.
The native worker must already be installed and configured.

From this checkout:

```sh
pnpm --filter playground build
LIL_LOCAL_BARK=1 pnpm --filter playground preview --host 127.0.0.1
```

Development mode can also be enabled explicitly:

```sh
LIL_LOCAL_BARK=1 pnpm --filter playground dev --host 127.0.0.1
```

The fixed upstream is the existing Voxa backend at
http://127.0.0.1:8000/api/bark-tts. Open the local Vite address shown in
the terminal, search for Bark Small, and select Connect local Bark.
Choose an advertised voice, enter a short prompt, adjust seed and
sampling temperatures if desired, and generate speech. The original
WAV can be played, stopped or downloaded. Changing the speaker or
stopping discards the previous result. Generation is whole-utterance,
not streaming. Prompts are limited to the native worker's supported
English text and punctuation; Unicode languages remain unqualified.
The Stop control aborts the browser request; the local bridge closes
its upstream request, leaving the native service's disconnect handling
responsible for terminating any active inference.

The bridge is opt-in, restricted to local HTTP origins and loopback
clients, and exposes only two fixed paths (status and speech). It
rejects foreign origins and arbitrary destinations, bounds the request
and response size, and requires a valid non-silent 24 kHz mono PCM16
WAV. No public-hosted access, cloud fallback, model download or browser
WASM/WebGPU execution is claimed. GitHub Pages and other static hosting
do not provide this bridge. No existing services are restarted by
lil-local.

Verification: the focused client and bridge tests cover route admission,
voice discovery, invalid voice and sampling inputs, WAV bounds and
invalid audio. The real browser smoke test uses the actual installed
Voxa/Sound backend, selects both configured speaker histories, validates
distinct PCM, downloads a WAV, plays and stops audio, cancels a request
and generates again. External requests are blocked. This tests the
browser media element, not physical loudspeaker output or subjective
speaker consistency. Run from the repository root after building:

```sh
LIL_LOCAL_BARK=1 node scripts/bark-native-browser-smoke.mjs
```

The smoke requires both official history presets to be configured.
