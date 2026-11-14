// Optional independent validation. Never runs in the browser or changes the Rust engine.
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import { prepareShader } from "@vgpu/wgsl/prepare";
import { init } from "vgpu/node";
import { assertNativeShaderLink, checkNativeEntryPoints } from "./native-entrypoints.mjs";

const projectRoot = resolve(dirname(fileURLToPath(import.meta.url)), "../..");
const nativeRoot = resolve(projectRoot, "packages/pix2pix-webgpu/native/src");
const wgslSource = await readFile(resolve(nativeRoot, "shaders.wgsl"), "utf8");
const rustSource = await readFile(resolve(nativeRoot, "lib.rs"), "utf8");

let gpu;
try {
  assertNativeShaderLink(rustSource);
  // A broken in-memory WGSL call must be rejected; the checked-in shader is untouched.
  const source = process.argv.includes("--negative-control")
    ? wgslSource + "\nfn vgpu_negative_control() -> f32 { return missing_pix2pix_function(); }\n"
    : wgslSource;
  const artifact = prepareShader(source, "pix2pix/shaders.wgsl");
  const result = checkNativeEntryPoints(rustSource, artifact.reflection.entryPoints);

  // Actual Dawn shader-module compilation, not mocked GPU command tests.
  gpu = await init();
  const module = gpu.gpu.createShaderModule({ code: artifact.wgsl, label: "lil-local:pix2pix" });
  const compilation = await module.getCompilationInfo();
  const errors = compilation.messages.filter((message) => message.type === "error");
  if (errors.length) {
    throw new Error(errors.map((message) => `WGSL line ${message.lineNum}: ${message.message}`).join("; "));
  }
  console.log(`PIX2PIX_VGPU_VALIDATION pass entries=${result.pipelines} unused=${result.unused.length} (${result.unused.join(", ") || "none"})`);
} catch (error) {
  console.error("PIX2PIX_VGPU_VALIDATION fail", error?.message ?? error);
  process.exitCode = 1;
} finally {
  gpu?.dispose();
}
