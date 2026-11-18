# Gemma 4 native tools: constrained decoding versus prompt-only JSON

Actual LiteRT-LM 0.19.0 JavaScript SDK exposes
ConversationConfig.enableConstrainedDecoding, preface.tools (schema subset),
and Message.tool_calls. The existing shared worker only projects text and
reasoning from Message; it does not yet transmit tool calls or configure tools.
This isolated experiment uses the exact installed SDK directly in a classic
worker, with matched local WASM, existing NVIDIA Turing WebGPU and local
SHA-pinned Gemma 4 artifacts. It does not alter or bypass the production
validator, execute actions, or change application preferences.

Declared two function tools: speak(text: required string), and
pause_youtube_video(no arguments). Each trial creates a fresh conversation;
thinking disabled, 8192 engine tokens, output budget 256, sampler temperature
.2, k 64, p .95, seed 7. System asks the model to use only the relevant provided
tool. Native nonstreaming sendMessage returns parsed tool_calls.

Initial full E2B test explicitly named the requested tool in each user prompt.
Both cases returned correct native calls with constrained decoding enabled
and disabled. Constrained latencies 2717 / 1973 ms, unconstrained 610 / 277 ms.
Next removed explicit function names from the user prompts, retaining exactly
the two declared tools and system instruction.

| Model | Request | Constraint enabled | Constraint disabled |
| --- | --- | --- | --- |
| Full E2B | What is 17 times 19? | speak(text="17 times 19 is 323.") / 2676 ms | same / 581 ms |
| Full E2B | Pause the YouTube video now. | pause_youtube_video({}) / 1876 ms | same / 256 ms |
| E4B GPU | What is 17 times 19? | speak(text="17 times 19 is 323.") / 3107 ms | same / 741 ms |
| E4B GPU | Pause the YouTube video now. | pause_youtube_video({}) / 2471 ms | same / 419 ms |

8/8 native calls correctly selected and typed in the second experiment.
The SDK returned objects, not prompt-generated arbitrary JSON text.
These tests do not prove that constraints are always enforced, nor that
constrained decoding is necessary (the unconstrained controls also passed).
They do establish functional native tool-call support with the exact
two local instruction-tuned model files. Timings include conversation
creation and first request, not model load. Order was fixed (constrained
before unconstrained), so differences include initialization/caching effects.

Scope is only two tools, two simple requests, text input, thinking off.
Need to qualify multiple tools/calls, semantic and authorization validation,
no-action and ordinary-text responses, streaming, cancellation, multimodal
and thinking combinations before adopting native tools in production.
Native tool results still need strict existing action validation and
execution authority; never dispatch raw unvalidated model proposals.
No arbitrary response JSON schema guarantee is established here.

Reproduce:

    ESBUILD_PATH=/path/to/esbuild PLAYWRIGHT_PATH=/path/to/playwright node scripts/qa/gemma4-native-tools.cjs /path/to/gemma-4-E2B-it.litertlm

Or use gemma-4-E4B-it-gpu.litertlm. Harness verifies file SHA-256,
blocks nonlocal browser requests, asserts the actual selected calls,
uses temporary build directory and closes the browser/worker.
Raw initial logs are in the local directory named in
/tmp/lil-native-tools-dir. No weights or SDK downloads needed.

Saved reproduction harness reran the full E2B four-case test successfully
(exit 0), including SHA and exact call/argument assertions. Constrained
latencies 1828/1455 ms; unconstrained 478/253 ms. No production files changed.
