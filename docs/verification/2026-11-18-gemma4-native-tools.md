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

## Shared production worker and playground integration

Implemented native one-shot function proposals in the existing
LiteRtLmWorkerClient and litertlm.worker. Public generateWithTools(prompt,
tools, signal?, options?) resolves { text, toolCalls } with the SDK's native
complete message. SDK preface.tools and enableConstrainedDecoding are
passed through; default constraints true. Names must be declared, arguments
must be objects; whole batch is returned only when inference completes.
No generated JSON repair, tool dispatch, or automatic tool execution.
Ordinary text streaming remains unchanged. The typed packed-consumer
fixture imports the API via the narrow public litertlm entrypoint.
Reject tools on text-only API, empty declarations, constraint-only use,
unsupported MediaPipe generation configuration, and retained native chat
or replayed history with the one-shot tool API. Text pipeline exposes the
same SDK constraint option, rejects unsupported arbitrary jsonSchema and
requires a handler for tool calls rather than losing them.

Actual production worker test uses the original QA harness --shared mode
and public generateWithTools, with GPU vision, CPU audio, one image slot,
same pinned SDK/weights. Both models passed all four natural requests
(two tools x constraint enabled/disabled), then ordinary text Paris.
Timing includes conversation initialization and generation, not model load:

| Model | Math constrained / unconstrained | Pause constrained / unconstrained |
| --- | --- | --- |
| E2B | 1837 / 481 ms | 1448 / 254 ms |
| E4B GPU | 2375 / 698 ms | 1769 / 403 ms |

The E2B playground now has the same opt-in, one-shot tool proposal mode as
the E4B GPU path. Editable declarations live in generation settings;
no tool implementation is executed. Only these qualified variants display
the option. The panel orders image before text and audio after text, and
explicitly passes enableThinking true/false on each new native conversation.
The normal chat controls and default artifact remain unchanged.

Mocked regressions cover batching multiple complete calls, ordinary replies
without calls, invalid/undeclared calls, cancelled generation and late
completion. Real tool qualification remains limited to two declarations,
single calls, text requests and thinking off. Multiple calls, mixed
modality plus tool requests, thinking plus tools, native streaming tool
deltas, tool-response continuation and full JSON schema enforcement are
not yet qualified. Consumer authorization and action validation remain
mandatory.

Reproduce the shared worker tests using the earlier command plus --shared.
Real local browser logs: /tmp/lil-shared-tools-e2b.log and
/tmp/lil-shared-tools-e4b.log. No new weights, SDK or dependency changes.

Production-built Gemma playground smoke with LIL_LOCAL_GEMMA_TOOLS_PROBE=1
passed both variants (Chrome Beta X11 / NVIDIA Turing). Exact SHA checked,
local WASM, actual user file input and Generate button; ordinary text Paris,
native second turn turquoise railway mushroom, PNG Yellow, actual WAV
contained banana (E2B "A secret word is banana.", E4B "The secret word is
banana."). Then enabled the native tool mode, supplied the same two-tool
declarations and ordinary text requests, observed the structured result
objects for speech with 323 and pause with {}, switched back to chat with
empty history, unloaded. E2B load 12261 ms; E4B 6436 ms. Tool mode never
executed the proposed actions. This is a real UI path, not merely the
direct SDK experiment. SDK logs emitted existing diagnostic warnings.
The built UI run preceded final pipeline-only guard/manifest documentation
changes; worker/UI behavior tested is unchanged. Logs:
 /tmp/lil-tool-ui-e2b.log and /tmp/lil-tool-ui-e4b.log.

Reproduce with the pinned local model, headed Chrome and variant full or
gpu-e4b, plus LIL_LOCAL_GEMMA_TOOLS_PROBE=1 pnpm test:gemma4:browser.

Final pnpm verify completed successfully: 872 Vitest tests, packed public
consumer, boundaries, conversion and qualification gates, type checking,
and builds. Existing bundle-size / dynamic import build warnings remain.
No external publication or downstream dependency update in this checkpoint.
