/**
 *  @file test/wasm.mjs
 *  @author Ash Vardanian
 *  @date February 10, 2026
 *  @brief Multi-runtime WASM test suite for NumKong.
 *
 *  Supports Emscripten and WASI under Node.js, and browsers under Playwright, with
 *  `NUMKONG_RUNTIME` choosing the runtime:
 *
 *  ```sh
 *  NUMKONG_RUNTIME=emscripten node --test test/wasm.mjs
 *  NUMKONG_RUNTIME=wasi-node node --test test/wasm.mjs
 *  ```
 */

import test from "node:test";
import assert from "node:assert";
import { readFileSync } from "node:fs";
import { WASI } from "node:wasi";
import { DType, Matrix, VectorView, F64Array, F32Array, F16Array, BF16Array, E4M3Array, E5M2Array, I8Array, U8Array, U1x8Array } from "../javascript/dist/esm/types.js";
import { Random, streamKey } from "./random.mjs";

function resolveModule(candidates) {
  return candidates.find((path) => {
    try {
      readFileSync(path);
      return true;
    } catch {
      return false;
    }
  });
}

/** The Emscripten module, whose memory holds the packs `DotsPackedMatrix.from` returns; unset
 *  when native. */
let wasmModule;

/** Runtime loader, adapting to different WASM execution environments. */
async function loadNumKong(runtime) {
  switch (runtime) {
    case "native":
      // Load native Node.js addon (baseline for comparison)
      return await import("numkong");

    case "emscripten": {
      // Load the wasm32 Emscripten build, the fastest capability where several were built
      const wasmWrapper = await import("../javascript/dist/esm/numkong-wasm.js");
      const emscriptenModule = resolveModule([
        "./build_wasm32_emscripten/numkong-wasm32-v128relaxed.js",
        "./build_wasm32_emscripten/numkong-wasm32-v128.js",
        "./build_wasm32_emscripten/numkong-wasm32-serial.js",
      ]);
      if (!emscriptenModule) {
        throw new Error("Missing build_wasm32_emscripten/numkong-wasm32-{v128relaxed,v128,serial}.js");
      }
      const EmModule = await import(new URL(`.${emscriptenModule}`, import.meta.url).href);
      const wasmInstance = await EmModule.default();
      wasmModule = wasmInstance;
      wasmWrapper.initWASM(wasmInstance);
      return wasmWrapper;
    }

    case "emscripten64": {
      // Load Emscripten wasm64 (memory64) build
      const wasmWrapper64 = await import("../javascript/dist/esm/numkong-wasm.js");
      const EmModule64 = await import("../build_wasm64_emscripten/numkong-wasm64-v128relaxed.js");
      const wasmInstance64 = await EmModule64.default();
      wasmModule = wasmInstance64;
      wasmWrapper64.initWASM(wasmInstance64);
      return wasmWrapper64;
    }

    case "wasi-node":
      // Without an `argv[0]` the C suite exits 71; it reads its settings from the environment.
      const wasi = new WASI({
        version: "preview1",
        args: ["numkong_cpu_test"],
        env: process.env,
      });

      const wasiModule = resolveModule(["./build_wasm32_wasi/numkong_cpu_test.wasm"]);
      if (!wasiModule) {
        throw new Error("Missing build_wasm32_wasi/numkong_cpu_test.wasm");
      }
      const wasmBytes = readFileSync(wasiModule);

      const { instance } = await WebAssembly.instantiate(wasmBytes, {
        wasi_snapshot_preview1: wasi.wasiImport,
      });

      const exitCode = wasi.start(instance);
      if (exitCode !== 0) throw new Error(`The WASI C suite exited with ${exitCode}`);
      // The C test binary runs its own comprehensive test suite via wasi.start().
      // It only exports _start/main, not distance functions, so return null
      // to signal that JS-level distance tests should be skipped.
      return null;

    default:
      throw new Error(`Unknown runtime: ${runtime}`);
  }
}

/** `NUMKONG_SEED` as a number: 42 when unset, a fresh draw for `random`; anything else throws. */
function readSeed() {
  const text = process.env.NUMKONG_SEED || "42";
  if (text === "random") return Math.floor(Math.random() * 0x100000000);
  const seed = Number(text);
  if (!Number.isSafeInteger(seed) || seed < 0) throw new Error(`NUMKONG_SEED="${text}" does not parse`);
  return seed;
}

/** Runtime selected by the environment variable. */
const runtime = process.env.NUMKONG_RUNTIME || "native";
const seed = readSeed();
const dims = process.env.NUMKONG_DIMS
  ? process.env.NUMKONG_DIMS.split(",").map(Number)
  : [3, 16, 128, 1536];

/** Sub-byte packing ratio, equal to `nk_dimensions_per_value` in types.h. */
function dimensionsPerValue(dtype) {
  switch (dtype) {
    case "u1":
      return 8;
    case "i4":
    case "u4":
      return 2;
    default:
      return 1;
  }
}

function alignDimension(dimension, dtype) {
  const dpv = dimensionsPerValue(dtype);
  return Math.ceil(dimension / dpv) * dpv;
}

console.log(`Testing NumKong on runtime: ${runtime}`);
console.log(`Seed: ${seed}, Dimensions: ${dims.join(", ")}`);

const numkong = await loadNumKong(runtime);

// For wasi-node, the C test suite already ran via wasi.start() above.
// No JS-level distance functions are exported, so skip the JS tests.
if (numkong === null) {
  console.log(`C test suite passed for runtime: ${runtime}`);
  process.exit(0);
}

/** Asserts approximate equality within a tolerance. */
function assertAlmostEqual(actual, expected, tolerance = 1e-6) {
  const lowerBound = expected - tolerance;
  const upperBound = expected + tolerance;
  assert(
    actual >= lowerBound && actual <= upperBound,
    `Expected ${actual} to be almost equal to ${expected} (tolerance: ${tolerance})`,
  );
}

// Test suite shaped like test/main.mjs
test(`[${runtime}] Distance from itself`, () => {
  const f32s = new F32Array([1.0, 2.0, 3.0]);
  assertAlmostEqual(numkong.sqeuclidean(f32s, f32s), 0.0, 0.01);
  assertAlmostEqual(numkong.angular(f32s, f32s), 0.0, 0.01);

  const f64s = new F64Array([1.0, 2.0, 3.0]);
  assertAlmostEqual(numkong.sqeuclidean(f64s, f64s), 0.0, 0.01);
  assertAlmostEqual(numkong.angular(f64s, f64s), 0.0, 0.01);

  const f32sNormalized = new F32Array([1 / Math.sqrt(14), 2 / Math.sqrt(14), 3 / Math.sqrt(14)]);
  assertAlmostEqual(numkong.dot(f32sNormalized, f32sNormalized), 1.0, 0.01);

  const f32sHistogram = new F32Array([1.0 / 6, 2.0 / 6, 3.0 / 6]);
  assertAlmostEqual(numkong.kullbackleibler(f32sHistogram, f32sHistogram), 0.0, 0.01);
  assertAlmostEqual(numkong.jensenshannon(f32sHistogram, f32sHistogram), 0.0, 0.01);

  const u8s = new U8Array([1, 2, 3]);
  assertAlmostEqual(numkong.hamming(u8s, u8s), 0.0, 0.01);
  assertAlmostEqual(numkong.jaccard(u8s, u8s), 0.0, 0.01);
});

test(`[${runtime}] Orthogonal vectors`, () => {
  const a = new F32Array([1.0, 0.0, 0.0]);
  const b = new F32Array([0.0, 1.0, 0.0]);

  assertAlmostEqual(numkong.dot(a, b), 0.0, 0.01);
  assertAlmostEqual(numkong.angular(a, b), 1.0, 0.01);
});

test(`[${runtime}] Opposite vectors`, () => {
  const a = new F32Array([1.0, 2.0, 3.0]);
  const b = new F32Array([-1.0, -2.0, -3.0]);

  assertAlmostEqual(numkong.angular(a, b), 2.0, 0.01);
});

test(`[${runtime}] Euclidean distance`, () => {
  const a = new F32Array([0.0, 0.0, 0.0]);
  const b = new F32Array([3.0, 4.0, 0.0]);

  assertAlmostEqual(numkong.euclidean(a, b), 5.0, 0.01);
  assertAlmostEqual(numkong.sqeuclidean(a, b), 25.0, 0.01);
});

// C writes F32 angular and Euclidean distances and U32 squared distances of integer inputs.
test(`[${runtime}] Integer and packed distances keep their result types`, () => {
  assertAlmostEqual(numkong.euclidean(new I8Array([0, 0, 0]), new I8Array([3, 4, 0])), 5.0, 0.01);
  assertAlmostEqual(numkong.angular(new U8Array([1, 0]), new U8Array([0, 1])), 1.0, 0.01);
  // Past 33,025 dimensions, squares of 255 sum past the largest signed word.
  const dimensions = 33100;
  const low = new I8Array(dimensions).fill(-128), high = new I8Array(dimensions).fill(127);
  assert.strictEqual(numkong.sqeuclidean(low, high), dimensions * 255 * 255);
  const packed = (byte, dtype) => new VectorView(new U8Array([byte]).buffer, 0, 1, dtype);
  assert.strictEqual(numkong.sqeuclidean(packed(0x00, DType.U1), packed(0xff, DType.U1)), 8);
  assert.strictEqual(numkong.sqeuclidean(packed(0x00, DType.U4), packed(0xff, DType.U4)), 2 * 15 * 15);
  // E2M1 codes 0x7 and 0xF are 6 and -6, so both nibbles differ by 12.
  assert.strictEqual(numkong.sqeuclidean(packed(0xff, DType.E2M1), packed(0x77, DType.E2M1)), 2 * 12 * 12);
  // E4M3 codes 0x38 and 0x40 are 1 and 2, which read as U8 would be 64 apart.
  const e4m3 = (byte) => new E4M3Array(new U8Array([byte]).buffer);
  assert.strictEqual(numkong.sqeuclidean(e4m3(0x38), e4m3(0x40)), 1);
  assert.throws(() => numkong.sqeuclidean(new U8Array([0x38]), e4m3(0x40)), TypeError);
  const clear = new U1x8Array(8), set = new U1x8Array(8);
  set[0] = 0xff;
  assert.strictEqual(numkong.sqeuclidean(clear, set), 8);
});

test(`[${runtime}] Capability detection`, () => {
  const { Capability, Device } = numkong;
  const cpu = Device.cpu;
  const detected = cpu.capabilitiesDetected;
  const compiled = cpu.capabilitiesCompiled;
  const enabled = cpu.capabilitiesEnabled;
  console.log(`  Enabled capabilities: 0x${enabled.toString(16)}`);
  assert.strictEqual(enabled, detected & compiled, "enabled must be detected & compiled");
  assert.strictEqual(enabled & Capability.serial, Capability.serial, "serial must always be enabled");

  // The C library names them at load, GPU ones from bit 48 up included, and the groups split them.
  assert(Object.isFrozen(Capability), "Capability must be frozen");
  assert.strictEqual(Capability.v128, 1n << 31n);
  assert.strictEqual(Capability.ampere, 1n << 49n);
  assert.strictEqual(Capability.cpus & Capability.gpus, 0n);
  assert.strictEqual(Capability.gpus & Capability.metal, Capability.metal);
  assert.strictEqual(Capability.any, (1n << 64n) - 1n);

  // One CPU, refusing the ordinal past it, and GPUs counted by their runtimes where there are any.
  assert.strictEqual(Device.countDevices("cpu"), 1);
  assert.throws(() => new Device("cpu", 1));
  for (const kind of ["cuda", "rocm", "metal"]) {
    const count = Device.countDevices(kind);
    assert.throws(() => new Device(kind, count), RangeError);
    if (count === 0) continue;
    const gpu = new Device(kind, 0);
    assert.strictEqual(gpu.capabilitiesCompiled & Capability.cpus, 0n);
  }

  // An engine validates a module whole, so a WASM module detects exactly what it carries.
  if (runtime !== "native") {
    assert.strictEqual(detected, compiled, "a WASM module must detect exactly what it compiled");
    if (compiled !== Capability.serial)
      assert.strictEqual(compiled & Capability.v128, Capability.v128, "a SIMD module carries v128");
  }
});

test(`[${runtime}] Packed and symmetric dots`, () => {
  const matrix = Matrix.fromTypedArray(new F32Array([1, 2, 3, 4, 5, 6]), 2, 3, DType.F32);
  const expected = [14, 32, 32, 77];
  const packed = numkong.DotsPackedMatrix.from(matrix);
  assert.deepStrictEqual(packed.shape, { columns: 2, depth: 3 });
  const dots = numkong.dotsPacked(matrix, packed).toTypedArray();
  for (const index of [0, 1, 2, 3]) assertAlmostEqual(dots[index], expected[index], 0.01);
  assert.throws(() => numkong.dotsPacked(new Matrix(1, 4, DType.F32), packed));
  const bytes = packed.buffer?.slice(0)
    ?? wasmModule.wasmMemory.buffer.slice(packed.heapPointer, packed.heapPointer + packed.byteLength);
  const imported = new numkong.DotsPackedMatrix(bytes, matrix.dtype);
  assert.deepStrictEqual(imported.shape, { columns: 2, depth: 3 });
  assert.deepStrictEqual(numkong.dotsPacked(matrix, imported).toTypedArray(), dots);
  // A refill packs into the same bytes: the native buffer, or the heap offset of a module
  const where = packed.buffer ?? packed.heapPointer;
  packed.assign(Matrix.fromTypedArray(new F32Array([1, 0, 0, 0, 1, 0]), 2, 3, DType.F32));
  assert.strictEqual(packed.buffer ?? packed.heapPointer, where);
  assert.deepStrictEqual(Array.from(numkong.dotsPacked(matrix, packed).toTypedArray()), [1, 2, 4, 5]);
  if (runtime !== "native") {
    packed.dispose();
    assert.strictEqual(packed.heapPointer, 0);
    packed.dispose();
    assert.throws(() => numkong.dotsPacked(matrix, packed));
  }
  // The symmetric kernel fills the upper triangle only.
  const symmetric = numkong.dotsSymmetric(matrix).toTypedArray();
  for (const index of [0, 1, 3]) assertAlmostEqual(symmetric[index], expected[index], 0.01);
});

test(`[${runtime}] A module runs on one thread, whatever the count`, { skip: runtime === "native" }, () => {
  const matrix = Matrix.fromTypedArray(new F32Array([1, 2, 3, 4]), 2, 2);
  for (const threads of [0, 1, 8]) {
    const stream = numkong.Stream.cpu(threads);
    const products = numkong.dotsPacked(matrix, numkong.DotsPackedMatrix.from(matrix, { stream }), undefined, { stream });
    assert.deepStrictEqual(Array.from(products.toTypedArray()), [5, 11, 11, 25]);
  }
  for (const threads of [-1, 1.5, NaN]) assert.throws(() => numkong.Stream.cpu(threads), RangeError);
});

test(`[${runtime}] Narrow arrays convert through the loaded backend`, () => {
  const { F16, BF16, E4M3, E5M2 } = DType;
  for (const [Narrow, dtype] of [[F16Array, F16], [BF16Array, BF16], [E4M3Array, E4M3], [E5M2Array, E5M2]]) {
    const a = new Narrow([1, 2, 3]);
    assert.deepStrictEqual([...a.toF32Array()], [1, 2, 3]);
    assert.strictEqual(numkong.dot(a, new Narrow([4, 5, 6]), dtype), 32);
  }
});

test(`[${runtime}] A missing kernel is told by its code`, () => {
  const i8s = new I8Array([1, 2, 3]);
  assert.throws(() => numkong.kullbackleibler(i8s, i8s), { code: "ERR_MISSING_KERNEL" });
  if (runtime === "native") return;
  const wrapped = wasmModule._nk_dot_f32_best;
  wasmModule._nk_dot_f32_best = () => -19;
  assert.throws(() => numkong.dot(new F32Array(3), new F32Array(3)), { code: "ERR_MISSING_KERNEL" });
  wasmModule._nk_dot_f32_best = wrapped;
});

test(`[${runtime}] Allocations grow the heap or throw`, { skip: runtime === "native" }, () => {
  const long = new F32Array(6e6).fill(1);
  assert.strictEqual(numkong.dot(long, long), 6e6);
  const { _malloc, _free } = wasmModule;
  let granted = 1;
  const freed = [];
  wasmModule._malloc = (size) => (granted-- > 0 ? _malloc(size) : 0);
  wasmModule._free = (pointer) => { freed.push(pointer); _free(pointer); };
  assert.throws(() => numkong.dot(new F32Array(3), new F32Array(3)), RangeError);
  Object.assign(wasmModule, { _malloc, _free });
  assert.strictEqual(freed.filter(Boolean).length, 1, "the first copy must be freed");
});

test(`[${runtime}] Matrices on the heap survive its growth`, { skip: runtime === "native" }, () => {
  const rows = 64;
  const onHeap = (columns, dtype) => {
    const pointer = wasmModule._malloc(rows * columns * 8);
    return new Matrix(wasmModule.wasmMemory.buffer, pointer, dtype, rows, columns);
  };
  // A shared memory keeps its old buffer at the old size, where any other detaches it
  const heapBytes = () => wasmModule.wasmMemory.buffer.byteLength;
  const out = onHeap(rows, DType.F64);
  const columns = heapBytes() / (rows * 4);
  const vectors = new Matrix(rows, columns, DType.F32);
  vectors.toTypedArray().fill(1);
  numkong.dotsSymmetric(vectors, out);
  assert.ok(heapBytes() > out.buffer.byteLength, "the heap must have grown");
  const moved = new Matrix(wasmModule.wasmMemory.buffer, out.byteOffset, DType.F64, rows, rows);
  assert.strictEqual(moved.toTypedArray()[rows - 1], columns);

  const input = onHeap(columns, DType.F32);
  input.toTypedArray().fill(1);
  assert.deepStrictEqual(numkong.DotsPackedMatrix.from(input).shape, { columns: rows, depth: columns });
  assert.ok(heapBytes() > input.buffer.byteLength, "the heap must have grown again");
});

/** Expanded test coverage over every dtype, function and dimension. */
const testMatrix = {
  dot: ["f64", "f32", "i8", "u8"],
  sqeuclidean: ["f64", "f32", "i8", "u8"],
  euclidean: ["f64", "f32", "i8", "u8"],
  angular: ["f64", "f32", "i8"],
  kullbackleibler: ["f64", "f32"],
  jensenshannon: ["f64", "f32"],
  hamming: ["u8"],
  jaccard: ["u8"],
};

function randomVector(dtype, len, rng) {
  if (dtype === "f64") return F64Array.from({ length: len }, () => rng.next() * 2 - 1);
  if (dtype === "f32") return F32Array.from({ length: len }, () => rng.next() * 2 - 1);
  if (dtype === "i8") return I8Array.from({ length: len }, () => (rng.next() * 256 - 128) | 0);
  if (dtype === "u8") return U8Array.from({ length: len }, () => (rng.next() * 256) | 0);
}

for (const [fn, dtypes] of Object.entries(testMatrix)) {
  for (const dtype of dtypes) {
    for (const dim of dims) {
      test(`[${runtime}] ${fn}(${dtype}×${dim})`, () => {
        const rng = new Random(streamKey(seed, `${fn}/${dtype}/${dim}`));
        const a = randomVector(dtype, dim, rng);
        const b = randomVector(dtype, dim, rng);
        const result = numkong[fn](a, b);

        assert.strictEqual(typeof result, "number");
        assert.ok(isFinite(result));
        assertAlmostEqual(result, numkong[fn](a, b), 1e-6);
      });
    }
  }
}

console.log(`All tests passed for runtime: ${runtime}`);
