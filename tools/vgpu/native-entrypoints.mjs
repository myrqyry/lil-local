/**
 * Developer-only guard for the native Pix2Pix wgpu ShaderModule's entrypoints.
 * The deliberately narrow parser accepts literal Some("...") entry points
 * inside the concrete pipeline descriptor kinds used by this Rust source.
 * Unknown descriptor shapes fail closed rather than silently skipping checks.
 */
const STAGES = Object.freeze({
  ComputePipelineDescriptor: "compute",
  VertexState: "vertex",
  FragmentState: "fragment",
});

export function extractNativeEntryPoints(source) {
  if (typeof source !== "string") throw new Error("Rust source must be text");
  const entries = [];
  const descriptor = /wgpu::(ComputePipelineDescriptor|VertexState|FragmentState)\s*\{([^}]*)\}/g;
  for (const match of source.matchAll(descriptor)) {
    const body = match[2];
    const declaration = body.match(/\bentry_point\s*:\s*Some\s*\(\s*"([^"]+)"\s*\)/);
    if (!declaration) {
      if (/\bentry_point\s*:/.test(body)) {
        throw new Error(`unrecognized entry_point in wgpu::${match[1]}`);
      }
      continue;
    }
    entries.push({ name: declaration[1], stage: STAGES[match[1]] });
  }
  // Each native entry point must have a recognized owning descriptor.
  const entryFieldCount = [...source.matchAll(/\bentry_point\s*:/g)].length;
  if (entries.length !== entryFieldCount) {
    throw new Error(`unrecognized entry_point: parsed ${entries.length} of ${entryFieldCount} fields`);
  }
  if (!entries.length) throw new Error("no native pipeline entry points found");
  return entries;
}

export function checkNativeEntryPoints(rustSource, reflectedEntries) {
  const nativeEntries = extractNativeEntryPoints(rustSource);
  if (!Array.isArray(reflectedEntries)) {
    throw new Error("WGSL reflection entry points missing");
  }

  const shader = new Map();
  for (const entry of reflectedEntries) {
    if (shader.has(entry.name)) {
      throw new Error(`duplicate WGSL entry point ${entry.name}`);
    }
    shader.set(entry.name, entry);
  }

  const requested = new Set();
  for (const native of nativeEntries) {
    requested.add(native.name);
    const found = shader.get(native.name);
    if (!found) throw new Error(`${native.name} missing from WGSL reflection`);
    if (found.stage !== native.stage) {
      throw new Error(`${native.name} expected ${native.stage} stage, got ${found.stage}`);
    }
    if (native.stage === "compute" &&
        (!Array.isArray(found.workgroupSize) ||
          found.workgroupSize.length !== 3 ||
          !found.workgroupSize.every((n) => Number.isInteger(n) && n > 0))) {
      throw new Error(`${native.name} has invalid compute workgroup size`);
    }
  }

  return {
    pipelines: nativeEntries.length,
    unused: reflectedEntries.filter((e) => !requested.has(e.name)).map((e) => e.name),
  };
}

/** Guard that the checked WGSL file is what Rust actually includes. */
export function assertNativeShaderLink(rustSource) {
  if (!/source\s*:\s*wgpu::ShaderSource::Wgsl\(\s*include_str!\(\s*"shaders\.wgsl"\s*\)\.into\(\)\s*\)/.test(rustSource)) {
    throw new Error('Rust must include shaders.wgsl in its wgpu ShaderModule');
  }
}
