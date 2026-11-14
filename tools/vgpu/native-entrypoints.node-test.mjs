import test from "node:test";
import assert from "node:assert/strict";
import { extractNativeEntryPoints, checkNativeEntryPoints, assertNativeShaderLink } from "./native-entrypoints.mjs";

const native = `
const compute = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
  label: Some("preprocess"),
  module: &shader,
  entry_point: Some("preprocess"),
});
vertex: wgpu::VertexState {
  module: &shader,
  entry_point: Some("vs_main"),
},
fragment: Some(wgpu::FragmentState {
  module: &shader,
  entry_point: Some("fs_main"),
}),
`;

const reflected = [
  { name: "preprocess", stage: "compute", workgroupSize: [16, 16, 1] },
  { name: "vs_main", stage: "vertex" },
  { name: "fs_main", stage: "fragment" },
  { name: "unused_optional", stage: "compute" },
];

test("discovers Rust pipeline entries and stages without confusing labels", () => {
  assert.deepEqual(extractNativeEntryPoints(native), [
    { name: "preprocess", stage: "compute" },
    { name: "vs_main", stage: "vertex" },
    { name: "fs_main", stage: "fragment" },
  ]);
});

test("accepts native entrypoints backed by WGSL with optional extra kernels", () => {
  const result = checkNativeEntryPoints(native, reflected);
  assert.equal(result.pipelines, 3);
  assert.deepEqual(result.unused, ["unused_optional"]);
});

test("rejects renamed or missing WGSL entrypoints requested by Rust", () => {
  assert.throws(
    () => checkNativeEntryPoints(native, reflected.filter((e) => e.name !== "preprocess")),
    /preprocess.*missing/i,
  );
});

test("rejects WGSL entrypoint stage mismatches", () => {
  assert.throws(
    () => checkNativeEntryPoints(native, reflected.map((e) => e.name === "preprocess" ? {...e, stage:"fragment"} : e)),
    /preprocess.*compute.*fragment/i,
  );
});

test("fails closed for a Rust pipeline whose entry point cannot be discovered", () => {
  const invalid = native.replace('entry_point: Some("preprocess")', 'entry_point: shader_entry');
  assert.throws(() => checkNativeEntryPoints(invalid, reflected), /unrecognized.*entry_point/i);
});

test("rejects entirely missing pipeline discovery", () => {
  assert.throws(() => checkNativeEntryPoints('const x = 1;', reflected), /no.*pipeline.*entry/i);
  assert.throws(() => checkNativeEntryPoints(native.replace('entry_point: Some("fs_main")','entry_point: Some("nope")'), reflected), /nope.*missing/i);
});

test("detects duplicate reflected names and invalid compute workgroup sizes", () => {
  assert.throws(() => checkNativeEntryPoints(native, [...reflected, {name:"preprocess",stage:"compute"}]), /duplicate.*preprocess/i);
  assert.throws(() => checkNativeEntryPoints(native, reflected.map((e) => e.name === "preprocess" ? {...e, workgroupSize: [0,16,1]} : e)), /preprocess.*workgroup/i);
});

test("asserts the Rust pipeline's shader source is the tested file", () => {
  const source = 'let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { source: wgpu::ShaderSource::Wgsl(include_str!("shaders.wgsl").into()), });';
  assert.doesNotThrow(() => assertNativeShaderLink(source));
  assert.throws(() => assertNativeShaderLink(source.replace("shaders.wgsl", "other.wgsl")), /shaders\.wgsl/);
});
