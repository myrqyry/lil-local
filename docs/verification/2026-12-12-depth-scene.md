# Local Depth Scene and Image Blaster interoperability

Inspired by [Image Blaster](https://github.com/neilsonnn/image-blaster), pinned
upstream source commit `4acb43ba126a12358f71838d1b1a05e856b10eaf` (MIT).
Lil Local uses its own existing depth engine and first-party rendering/export
code; no upstream code, viewer dependencies, model weights or cloud SDKs
are added to Lil Local.

## Use

Open Depth Anything V2 Small in the model catalog, select a still image,
and analyze it locally. After successful inference, **Depth Scene** uses the
paired source pixels and normalized depth values. Choose the near/far ordering
explicitly (the existing DA2 result reports unknown ordering) and select
Build 3D surface. Adjust the discontinuity threshold and rebuild as desired.
Orbit, pitch, zoom, reset view, and switch between triangle surface and point
cloud. Download the selected representation as GLB. The export contains
positions, linear RGB vertex colors, indices for mesh mode, an unlit material,
and provenance (model ID, requested execution backend as reported by the depth
result, timestamp, source dimensions, chosen ordering and assumed camera).
No request is made for another model or an external inference service.
If WebGL 2 is unavailable, the export remains usable.

The sampler is bounded to 128 samples on the longest source axis by default.
Source-to-depth UV mapping is respected; invalid coverage, shapes, and
nonfinite values are rejected. Nonopaque source samples are excluded instead
of inventing opaque pixels. Triangles do not cross depth discontinuities above
the selected threshold. The 60-degree vertical pinhole camera and distance
range 1–3 are assumptions in arbitrary units. The output is a single-view
visible surface, not a watertight object, calibrated measurement, full world,
Gaussian splat, or reconstruction of unseen surfaces. The default view is
frontal and orbit can expose holes and discontinuities.

The exact still-image output and decoded source pixels are captured together.
A new file, model change or stop clears the old result; camera frames do
not gain a misleading still-image export. Assets are explicitly downloaded,
not persisted in a new browser storage namespace.

## Verified browser path

`node scripts/depth-scene-browser-smoke.mjs PINNED_Q8_MODEL_DIR OUTPUT_DIR`

Run after the normal playground build. Supply the three pinned Q8 files from
the repository asset catalog. The smoke verifies their exact SHA-256 and byte
counts, serves them to the actual browser request through a local fixture
route, rejects all other external browser requests, and uses a synthetic
384×256 PNG. Actual Depth Anything V2 Q8/WASM inference produces the source
depth map. No private images or provider API keys.

Observed Chromium result:
- 10,880 colored points, 20,866 surface triangles.
- Mesh GLB 512,860 bytes; point GLB 262,320 bytes.
- Relative Z range -3 to -1.029014. No metric claim.
- Rendered canvas changes with orbit and point/mesh selection. Exported
  buffers, indices, vertex colors, bounds and metadata independently
  checked. New source selection removes prior scene. Zero page exceptions.
- All three exact pinned files consumed, no external browser requests
  forwarded (model URLs were fulfilled from verified local copies).

Red/green five geometry/export tests; playground typecheck and 291 tests
passed. Full repository `pnpm verify` passed, including 1,020 Vitest passes
across 32 invocations, boundary/compatibility/conversion/qualification gates
and builds. Existing build warnings remain. No hardware inference speed
or production WebGPU qualification is claimed.

## Image Blaster local import

A separate upstream checkout and all model/browser evidence are on the
Windows experiment drive. The upstream project helper can initialize a
project without cloud generation. To use a Lil Local mesh as a local asset,
create an ordinary project, place the reference image under its source
directory, and create an object directory with durable object identity
(object.json) and the indexed GLB:

```text
worlds/<project>/
  project.json
  source/0-scene.png
  output/visible-surface/
    object.json
    1-visible-surface.glb
    1-visible-surface.png
```

Describe it as a single-view relative-depth surface, not an independent
generated rigid object or a Marble world. Use the original project helper's
schema; its state derives completed local asset status from the actual
file, not an invented provider job. No fake world.json or request metadata.

The actual project-state helper found one completed local object and one
source image, with has_world=false and has_sfx=false. Upstream Three.js
GLTFLoader independently decoded the mesh and point GLBs, including all
10,880 positions/colors and 62,598 mesh indices, with correct primitive types.
The production Image Blaster build opened the local project in Chromium,
fetched the imported GLB with HTTP 200, and rendered visible surface geometry
with no external requests or page exceptions. The default fly camera frames
only part of this large surface; adjust placement/camera in the viewer rather
than assume the imported relief is a navigable generated world.

The upstream app's npm lock is stale; npm ci failed with mismatched versions.
The root frozen Bun lock installed 342 packages with install scripts disabled
in the separate Windows experiment clone. Upstream typecheck and production
build passed. Its test suite ran 11 passing tests and two failed assertions for
missing World Labs and FAL API keys, intentionally not supplied. No fake
credentials or skipped assertions. No provider requests were made.

## Scope remaining

True environment completion (including occluded regions), SHARP or other
splat generation/visualization, independently reconstructed objects, clean
plate inpainting, and ambient/SFX generation need separate real local model
and license qualification. This feature does not change inference runtime
ownership, global package installs, OBS integration, or active servers.
