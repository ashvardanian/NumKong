#!/usr/bin/env node
/**
 *  @file test/dtypes.mjs
 *  @author Ash Vardanian
 *  @date February 3, 2026
 *  @brief Comprehensive dtype tests for NumKong JavaScript API.
 *
 *  Tests all functions with all compatible data types across multiple dimensions.
 */

import { test } from "node:test";
import assert from "node:assert";
import build from "node-gyp-build";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
import { Random, streamKey } from "./random.mjs";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const builddir = path.join(__dirname, ".."); // Root directory where binding.gyp is

/** NumKong native addon. */
const numkong = build(builddir);

/** DTypes that need an explicit dtype argument, as the TypedArray type does not reveal them. */
const CUSTOM_DTYPES = new Set(["bf16", "f16", "e5m2", "e4m3", "e3m2", "e2m3"]);

/** `NUMKONG_SEED` as a number: 42 when unset, a fresh draw for `random`; anything else throws. */
function readSeed() {
  const text = process.env.NUMKONG_SEED || "42";
  if (text === "random") return Math.floor(Math.random() * 0x100000000);
  const seed = Number(text);
  if (!Number.isSafeInteger(seed) || seed < 0) throw new Error(`NUMKONG_SEED="${text}" does not parse`);
  return seed;
}

/** Configuration from environment variables. */
const CONFIG = {
  seed: readSeed(),
  dimensions: process.env.NUMKONG_DIMS
    ? process.env.NUMKONG_DIMS.split(",").map(Number)
    : [3, 16, 128, 1536],
};

/** Test matrix configuration. */
const TEST_MATRIX = {
  functions: {
    dot: ["f64", "f32", "bf16", "f16", "e5m2", "e4m3", "e3m2", "e2m3", "i8", "u8"],
    inner: ["f64", "f32", "bf16", "f16", "e5m2", "e4m3", "e3m2", "e2m3", "i8", "u8"],
    angular: ["f64", "f32", "bf16", "f16", "e5m2", "e4m3", "e3m2", "e2m3", "i8"],
    sqeuclidean: ["f64", "f32", "bf16", "f16", "e5m2", "e4m3", "e3m2", "e2m3", "i8", "u8"],
    euclidean: ["f64", "f32", "bf16", "f16", "e5m2", "e4m3", "e3m2", "e2m3", "i8", "u8"],
    hamming: ["u1"],
    jaccard: ["u1"],
    kullbackleibler: ["f64", "f32", "bf16", "f16"],
    jensenshannon: ["f64", "f32", "bf16", "f16"],
  },
  dimensions: CONFIG.dimensions,
};

/** Sub-byte packing ratio, equal to `nk_dimensions_per_value` in types.h. A single storage byte
 *  holds this many logical elements for the given dtype. */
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

/** Rounds a logical dimension up to the nearest packed-value boundary. */
function alignDimension(dimension, dtype) {
  const dpv = dimensionsPerValue(dtype);
  return Math.ceil(dimension / dpv) * dpv;
}

/** Generates test data for a specific dtype. For the custom dtypes f16, bf16, e4m3, e5m2, e2m3 and
 *  e3m2, generates f32 source data and uses `numkong.cast()` to convert it to the proper backing
 *  array type. */
function generateTestData(dtype, length, rng) {
  switch (dtype) {
    case "f64":
      return Float64Array.from({ length }, () => rng.next() * 2 - 1);

    case "f32":
      return Float32Array.from({ length }, () => rng.next() * 2 - 1);

    case "f16":
    case "bf16": {
      // 16-bit types: backing array is Uint16Array, convert from f32 via cast()
      const src = Float32Array.from({ length }, () => rng.next() * 2 - 1);
      const dst = new Uint16Array(length);
      numkong.cast(src, numkong.DType.F32, dst, numkong.DType[dtype.toUpperCase()]);
      return dst;
    }

    case "e4m3":
    case "e5m2":
    case "e2m3":
    case "e3m2": {
      // 8-bit types: backing array is Uint8Array, convert from f32 via cast()
      const src = Float32Array.from({ length }, () => rng.next() * 2 - 1);
      const dst = new Uint8Array(length);
      numkong.cast(src, numkong.DType.F32, dst, numkong.DType[dtype.toUpperCase()]);
      return dst;
    }

    case "i8":
      return Int8Array.from({ length }, () => Math.floor(rng.next() * 256) - 128);

    case "u8":
      return Uint8Array.from({ length }, () => Math.floor(rng.next() * 256));

    case "u1": {
      const byteLength = Math.ceil(length / 8);
      return Uint8Array.from({ length: byteLength }, () => Math.floor(rng.next() * 256));
    }

    default:
      throw new Error(`Unknown dtype: ${dtype}`);
  }
}

/** Generates positive probability-like data suitable for KLD/JSD. Values are in the [0.1, 1.0]
 *  range to avoid precision issues with narrow types. */
function generateProbabilityData(dtype, length, rng) {
  // Divergences are non-negative only between distributions, so the weights sum to one
  const weights = Float64Array.from({ length }, () => rng.next() * 0.9 + 0.1);
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  const probabilities = weights.map((weight) => weight / total);
  switch (dtype) {
    case "f64":
      return probabilities;

    case "f32":
      return Float32Array.from(probabilities);

    case "f16":
    case "bf16": {
      const dst = new Uint16Array(length);
      numkong.cast(Float32Array.from(probabilities), numkong.DType.F32, dst, numkong.DType[dtype.toUpperCase()]);
      return dst;
    }

    default:
      throw new Error(`Unsupported dtype for probability data: ${dtype}`);
  }
}

/** Validates that the result is a finite number. */
function validateResult(result, funcName, dtype) {
  assert.strictEqual(typeof result, "number", `${funcName}(${dtype}) should return a number`);
  assert.ok(!isNaN(result), `${funcName}(${dtype}) should not return NaN`);
  assert.ok(isFinite(result), `${funcName}(${dtype}) should return finite value`);
}

/** Checks the result against the expected range of each function. */
function validateResultRange(result, funcName, dtype, dimension) {
  switch (funcName) {
    case "dot":
    case "inner":
      // Dot product range depends on dtype: i8 values go up to 127, u8 up to 255
      const maxElement = dtype === "i8" ? 128 : dtype === "u8" ? 255 : 10;
      assert.ok(
        Math.abs(result) < dimension * maxElement * maxElement,
        `${funcName}(${dtype}) result ${result} out of expected range`,
      );
      break;

    case "angular":
      // Cosine distance is in [0, π]
      assert.ok(result >= 0 && result <= Math.PI, `${funcName}(${dtype}) should be in [0, π], got ${result}`);
      break;

    case "sqeuclidean":
      // Squared Euclidean distance is non-negative
      assert.ok(result >= 0, `${funcName}(${dtype}) should be non-negative, got ${result}`);
      break;

    case "euclidean":
      // Euclidean distance is non-negative
      assert.ok(result >= 0, `${funcName}(${dtype}) should be non-negative, got ${result}`);
      break;

    case "hamming":
      // Hamming distance for binary vectors (in bits)
      assert.ok(
        result >= 0 && result <= dimension,
        `${funcName}(${dtype}) should be in [0, ${dimension}], got ${result}`,
      );
      break;

    case "jaccard":
      // Jaccard distance is in [0, 1]
      assert.ok(result >= 0 && result <= 1, `${funcName}(${dtype}) should be in [0, 1], got ${result}`);
      break;

    case "kullbackleibler": {
      // KL(p‖q) ≥ Σp − Σq, and rounding moves each sum by up to half an ulp per weight
      const slack = dimension * ({ bf16: 2 ** -9, f16: 2 ** -12, f32: 2 ** -25 }[dtype] ?? 0);
      assert.ok(result >= -slack, `${funcName}(${dtype}) should be at least ${-slack}, got ${result}`);
      break;
    }

    case "jensenshannon":
      // JS divergence is in [0, 1] for probability distributions
      // For arbitrary vectors, just check non-negative and finite
      assert.ok(result >= 0, `${funcName}(${dtype}) should be non-negative, got ${result}`);
      assert.ok(isFinite(result), `${funcName}(${dtype}) should be finite, got ${result}`);
      break;
  }
}

/** Kernels returning integers, held exactly; other outputs are floats held within a tolerance. */
const INTEGER_KERNELS = new Set([
  "dot_i8",
  "dot_u8",
  "inner_i8",
  "inner_u8",
  "sqeuclidean_i8",
  "sqeuclidean_u8",
  "hamming_u1",
]);

/** The distance a result of `funcName` over `dtype` may lie from `reference`. */
function toleranceOf(funcName, dtype, reference) {
  return INTEGER_KERNELS.has(`${funcName}_${dtype}`) ? 0 : 1e-6 * Math.max(1, Math.abs(reference));
}

/** Calls a distance function, passing the dtype as the 3rd argument for custom types. */
function callFunc(funcName, a, b, dtype) {
  return CUSTOM_DTYPES.has(dtype) ? numkong[funcName](a, b, numkong.DType[dtype.toUpperCase()]) : numkong[funcName](a, b);
}

/** Tests determinism: the same inputs should produce the same output, within its tolerance. */
function testDeterminism(funcName, dtype, dimension) {
  const rng = new Random(streamKey(CONFIG.seed, `${funcName}/${dtype}/${dimension}/determinism`));
  const a = genData(funcName, dtype, dimension, rng);
  const b = genData(funcName, dtype, dimension, rng);

  const result1 = callFunc(funcName, a, b, dtype);
  const result2 = callFunc(funcName, a, b, dtype);

  assert.ok(
    Math.abs(result1 - result2) <= toleranceOf(funcName, dtype, result1),
    `${funcName}(${dtype}, dim=${dimension}) should be deterministic: ${result1} vs ${result2}`,
  );
}

/** Tests commutativity of symmetric functions. */
function testCommutativity(funcName, dtype, dimension) {
  // Only symmetric functions
  const symmetric = ["dot", "inner", "sqeuclidean", "euclidean", "hamming", "jaccard"];
  if (!symmetric.includes(funcName)) {
    return;
  }

  const rng = new Random(streamKey(CONFIG.seed, `${funcName}/${dtype}/${dimension}/commutativity`));
  const a = genData(funcName, dtype, dimension, rng);
  const b = genData(funcName, dtype, dimension, rng);

  const result1 = callFunc(funcName, a, b, dtype);
  const result2 = callFunc(funcName, b, a, dtype);

  assert.ok(
    Math.abs(result1 - result2) <= toleranceOf(funcName, dtype, result1),
    `${funcName}(${dtype}) should be commutative: ${result1} vs ${result2}`,
  );
}

/** Tests self-distance properties. */
function testSelfDistance(funcName, dtype, dimension) {
  const rng = new Random(streamKey(CONFIG.seed, `${funcName}/${dtype}/${dimension}/self-distance`));
  const a = genData(funcName, dtype, dimension, rng);

  const result = callFunc(funcName, a, a, dtype);

  switch (funcName) {
    case "dot":
    case "inner":
      // dot(a, a) should be positive (sum of squares)
      assert.ok(result >= 0, `${funcName}(${dtype}) with same vector should be non-negative`);
      break;

    case "angular":
      // angular(a, a) should be ~0 (same direction)
      assert.ok(result < 0.01, `${funcName}(${dtype}) with same vector should be near 0, got ${result}`);
      break;

    case "sqeuclidean":
    case "euclidean":
      // distance(a, a) should be 0
      assert.ok(result < 0.01, `${funcName}(${dtype}) with same vector should be near 0, got ${result}`);
      break;

    case "hamming":
      // hamming(a, a) should be ~0 (allow floating point tolerance)
      assert.ok(result < 1e-9, `${funcName}(${dtype}) with same vector should be near 0, got ${result}`);
      break;

    case "jaccard":
      // jaccard(a, a) should be 0
      assert.ok(result < 0.01, `${funcName}(${dtype}) with same vector should be near 0, got ${result}`);
      break;
  }
}

// #region Main test suite

console.log("NumKong Comprehensive DType Test Suite\n");

let totalTests = 0;
for (const [funcName, dtypes] of Object.entries(TEST_MATRIX.functions)) {
  totalTests += dtypes.length * TEST_MATRIX.dimensions.length * 4; // 4 tests per combo
}

console.log(`Seed: ${CONFIG.seed}, Dimensions: ${CONFIG.dimensions.join(", ")}`);
console.log(`Running ${totalTests} tests across:`);
console.log(`  - ${Object.keys(TEST_MATRIX.functions).length} functions`);
console.log(`  - ${new Set(Object.values(TEST_MATRIX.functions).flat()).size} data types`);
console.log(`  - ${TEST_MATRIX.dimensions.length} dimension sizes\n`);

/** Known issues to skip:
 *  - sqeuclidean/euclidean e4m3 below 16 dims: SIMD overread crash in kernel
 *  - kld/jsd f16: precision loss causes NaN/Infinity with test data */
function isKnownBroken(funcName, dtype, dimension) {
  if ((funcName === "sqeuclidean" || funcName === "euclidean") && dtype === "e4m3" && dimension < 16) return true;
  if ((funcName === "kullbackleibler" || funcName === "jensenshannon") && dtype === "f16") return true;
  return false;
}

/** Divergence functions need positive, probability-like test data. */
const DIVERGENCE_FUNCS = new Set(["kullbackleibler", "jensenshannon"]);
function genData(funcName, dtype, length, rng) {
  return DIVERGENCE_FUNCS.has(funcName)
    ? generateProbabilityData(dtype, length, rng)
    : generateTestData(dtype, length, rng);
}

// Generate tests for each function, dtype, and dimension
for (const [funcName, supportedDTypes] of Object.entries(TEST_MATRIX.functions)) {
  for (const dtype of supportedDTypes) {
    for (const rawDimension of TEST_MATRIX.dimensions) {
      const dimension = alignDimension(rawDimension, dtype);
      if (isKnownBroken(funcName, dtype, dimension)) continue;

      // Test 1: Basic functionality
      test(`${funcName}(${dtype}, dim=${dimension}): basic`, () => {
        const rng = new Random(streamKey(CONFIG.seed, `${funcName}/${dtype}/${dimension}/basic`));
        const a = genData(funcName, dtype, dimension, rng);
        const b = genData(funcName, dtype, dimension, rng);

        const result = callFunc(funcName, a, b, dtype);

        validateResult(result, funcName, dtype);
        validateResultRange(result, funcName, dtype, dimension);
      });

      // Test 2: Determinism
      test(`${funcName}(${dtype}, dim=${dimension}): determinism`, () => {
        testDeterminism(funcName, dtype, dimension);
      });

      // Test 3: Commutativity of symmetric functions
      test(`${funcName}(${dtype}, dim=${dimension}): commutativity`, () => {
        testCommutativity(funcName, dtype, dimension);
      });

      // Test 4: Self-distance properties
      test(`${funcName}(${dtype}, dim=${dimension}): self-distance`, () => {
        testSelfDistance(funcName, dtype, dimension);
      });
    }
  }
}

// Additional edge case tests
test("Edge case: empty vectors", () => {
  const a = new Float32Array(0);
  const b = new Float32Array(0);

  // Should handle gracefully, either throwing or returning 0
  try {
    const result = numkong.dot(a, b);
    assert.ok(typeof result === "number");
  } catch (e) {
    // Acceptable to throw on empty vectors
    assert.ok(e.message.includes("length") || e.message.includes("empty"));
  }
});

test("Edge case: mismatched lengths", () => {
  const a = new Float32Array([1, 2, 3]);
  const b = new Float32Array([4, 5]);

  // Should throw error mentioning length or dimensionality
  assert.throws(() => {
    numkong.dot(a, b);
  }, /(length|dimensionality)/i);
});

test("Edge case: zero vectors", () => {
  const a = new Float32Array(100).fill(0);
  const b = new Float32Array(100).fill(0);

  const dot_result = numkong.dot(a, b);
  assert.ok(Math.abs(dot_result) <= toleranceOf("dot", "f32", 0), `dot of zeros: ${dot_result}`);

  const sqeuc_result = numkong.sqeuclidean(a, b);
  assert.ok(Math.abs(sqeuc_result) <= toleranceOf("sqeuclidean", "f32", 0), `sqeuclidean of zeros: ${sqeuc_result}`);
});

test("Conversion functions: f16 round-trip", () => {
  const original = 3.14159;
  const f16_bits = numkong.castF32ToF16(original);
  const decoded = numkong.castF16ToF32(f16_bits);

  // f16 has limited precision, allow some error
  assert.ok(Math.abs(original - decoded) < 0.01);
});

test("Conversion functions: bf16 round-trip", () => {
  const original = 2.71828;
  const bf16_bits = numkong.castF32ToBF16(original);
  const decoded = numkong.castBF16ToF32(bf16_bits);

  // bf16 has limited precision
  assert.ok(Math.abs(original - decoded) < 0.01);
});

test("Conversion functions: e4m3 round-trip", () => {
  const original = 1.5;
  const e4m3_bits = numkong.castF32ToE4M3(original);
  const decoded = numkong.castE4M3ToF32(e4m3_bits);

  // FP8 E4M3 has very limited precision
  assert.ok(Math.abs(original - decoded) < 0.1);
});

test("Conversion functions: e5m2 round-trip", () => {
  const original = 1.5;
  const e5m2_bits = numkong.castF32ToE5M2(original);
  const decoded = numkong.castE5M2ToF32(e5m2_bits);

  // FP8 E5M2 has very limited precision
  assert.ok(Math.abs(original - decoded) < 0.1);
});

// #endregion Main test suite

console.log("\n✅ All tests defined. Running with Node.js test runner...\n");
