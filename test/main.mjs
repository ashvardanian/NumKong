/**
 *  @file test/main.mjs
 *  @author Ash Vardanian
 *  @date October 17, 2023
 *  @brief Tests for the NumKong JavaScript bindings.
 *
 *  The builds are expected to run only on Node.js, but Deno tests pass as well. Bun supports
 *  `node:assert` but not `node:test`, and loading both through `require` would make the tests
 *  compatible with Bun:
 *
 *  ```js
 *  const isBun = typeof Bun !== "undefined";
 *  let assert, test;
 *  if (isBun) {
 *    assert = require('node:assert');
 *    test = require('bun:test');
 *  } else {
 *    assert = require('node:assert');
 *    test = require('node:test');
 *  }
 *  ```
 *
 *  An ES module has no `require`, though, so that fails with:
 *
 *  ```text
 *  require is not defined in ES module scope, you can use import instead
 *  ```
 *
 *  @see {@link https://bun.sh/docs/runtime/nodejs-apis | Bun: Node.js compatibility}
 *  @see {@link https://bun.sh/guides/util/detect-bun | Bun: Detect the Bun runtime}
 */
import test from "node:test";
import assert from "node:assert";

import * as numkong from "numkong";
import { relaxedProbe, simd128Probe } from "../javascript/dist/esm/wasm-probes.js";
import { Random } from "./random.mjs";

/** Asserts approximate equality within a tolerance. */
function assertAlmostEqual(actual, expected, tolerance = 1e-6) {
  const lowerBound = expected - tolerance;
  const upperBound = expected + tolerance;
  assert(actual >= lowerBound && actual <= upperBound, `Expected ${actual} to be almost equal to ${expected}`);
}

test("Random matches the C++ SplitMix64 for seed 42", () => {
  const rng = new Random(42n);
  const outputs = Array.from({ length: 4 }, () => rng.next64().map((half) => half.toString(16).padStart(8, "0")).join(""));
  assert.deepStrictEqual(outputs, ["bdd732262feb6e95", "28efe333b266f103", "47526757130f9f52", "581ce1ff0e4ae394"]);
});

test("Distance from itself", () => {
  const f32s = new numkong.F32Array([1.0, 2.0, 3.0]);
  assertAlmostEqual(numkong.sqeuclidean(f32s, f32s), 0.0, 0.01);
  assertAlmostEqual(numkong.angular(f32s, f32s), 0.0, 0.01);

  const f64s = new numkong.F64Array([1.0, 2.0, 3.0]);
  assertAlmostEqual(numkong.sqeuclidean(f64s, f64s), 0.0, 0.01);
  assertAlmostEqual(numkong.angular(f64s, f64s), 0.0, 0.01);

  const f32sNormalized = new numkong.F32Array([1 / Math.sqrt(14), 2 / Math.sqrt(14), 3 / Math.sqrt(14)]);
  assertAlmostEqual(numkong.dot(f32sNormalized, f32sNormalized), 1.0, 0.01);

  const f32sHistogram = new numkong.F32Array([1.0 / 6, 2.0 / 6, 3.0 / 6]);
  assertAlmostEqual(numkong.kullbackleibler(f32sHistogram, f32sHistogram), 0.0, 0.01);
  assertAlmostEqual(numkong.jensenshannon(f32sHistogram, f32sHistogram), 0.0, 0.01);

  const u8s = new numkong.U8Array([1, 2, 3]);
  assertAlmostEqual(numkong.hamming(u8s, u8s), 0.0, 0.01);
  assertAlmostEqual(numkong.jaccard(u8s, u8s), 0.0, 0.01);
});

test("toBinary packs element 0 into the least significant bit", () => {
  const signs = new numkong.F32Array([1.5, -2.3, 0.0, 3.1, -1.0, 2.0, 0.5, -0.5, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0]);
  const packed = numkong.toBinary(signs);
  assert.deepStrictEqual(Array.from(packed), [0x69, 0x81]);

  const bits = new numkong.U1x8Array(signs.length);
  signs.forEach((value, index) => bits.setBit(index, value > 0 ? 1 : 0));
  assert.deepStrictEqual(Array.from(packed), Array.from(bits));
});

test("Squared Euclidean Distance", () => {
  const f64sOne = new numkong.F64Array([1.0, 2.0, 3.0]);
  const f64sTwo = new numkong.F64Array([4.0, 5.0, 6.0]);
  assertAlmostEqual(numkong.sqeuclidean(f64sOne, f64sTwo), 27.0, 0.01);

  const f32sOne = new numkong.F32Array([1.0, 2.0, 3.0]);
  const f32sTwo = new numkong.F32Array([4.0, 5.0, 6.0]);
  assertAlmostEqual(numkong.sqeuclidean(f32sOne, f32sTwo), 27.0, 0.01);

  const u8sOne = new numkong.U8Array([1, 2, 3]);
  const u8sTwo = new numkong.U8Array([4, 5, 6]);
  assertAlmostEqual(numkong.sqeuclidean(u8sOne, u8sTwo), 27.0, 0.01);

  const i8sOne = new numkong.I8Array([1, 2, 3]);
  const i8sTwo = new numkong.I8Array([4, 5, 6]);
  assertAlmostEqual(numkong.sqeuclidean(i8sOne, i8sTwo), 27.0, 0.01);
});

test("Narrow Arrays & Packed Dtypes", () => {
  // E4M3 codes 0x38 and 0x40 are 1 and 2, which read as U8 would be 64 apart.
  const e4m3 = (byte) => new numkong.E4M3Array(new numkong.U8Array([byte]).buffer);
  assert.strictEqual(numkong.sqeuclidean(e4m3(0x38), e4m3(0x40)), 1);
  assert.throws(() => numkong.sqeuclidean(new numkong.U8Array([0x38]), e4m3(0x40)), TypeError);
  const vector = (byte, dtype) => new numkong.VectorView(new numkong.U8Array([byte]).buffer, 0, 1, dtype);
  const { E4M3, U8 } = numkong.DType;
  assert.strictEqual(numkong.sqeuclidean(vector(0x38, E4M3), vector(0x40, E4M3)), 1);
  assert.throws(() => numkong.sqeuclidean(vector(0x38, U8), vector(0x40, E4M3)), TypeError);
  assert.strictEqual(numkong.kernelOutputDType("dots", numkong.DType.U1), numkong.DType.U32);
  const clear = new numkong.U1x8Array(8), set = new numkong.U1x8Array(8);
  set[0] = 0xff;
  assert.strictEqual(numkong.sqeuclidean(clear, set), 8);
  const packed = (byte) => new numkong.U8Array([byte]);
  assert.strictEqual(numkong.sqeuclidean(packed(0x00), packed(0xff), numkong.DType.U4), 2 * 15 * 15);
  // E2M1 codes 0x7 and 0xF are 6 and -6, so both nibbles differ by 12.
  assert.strictEqual(numkong.sqeuclidean(packed(0xff), packed(0x77), numkong.DType.E2M1), 2 * 12 * 12);
});

test("Euclidean Distance", () => {
  const f64sOne = new numkong.F64Array([1.0, 2.0, 3.0]);
  const f64sTwo = new numkong.F64Array([4.0, 5.0, 6.0]);
  assertAlmostEqual(numkong.euclidean(f64sOne, f64sTwo), 5.2, 0.01);

  const f32sOne = new numkong.F32Array([1.0, 2.0, 3.0]);
  const f32sTwo = new numkong.F32Array([4.0, 5.0, 6.0]);
  assertAlmostEqual(numkong.euclidean(f32sOne, f32sTwo), 5.2, 0.01);

  const u8sOne = new numkong.U8Array([1, 2, 3]);
  const u8sTwo = new numkong.U8Array([4, 5, 6]);
  assertAlmostEqual(numkong.euclidean(u8sOne, u8sTwo), 5.2, 0.01);

  const i8sOne = new numkong.I8Array([1, 2, 3]);
  const i8sTwo = new numkong.I8Array([4, 5, 6]);
  assertAlmostEqual(numkong.euclidean(i8sOne, i8sTwo), 5.2, 0.01);
});

test("Dot Product", () => {
  const f64sOne = new numkong.F64Array([1.0, 2.0, 3.0]);
  const f64sTwo = new numkong.F64Array([4.0, 5.0, 6.0]);
  assertAlmostEqual(numkong.dot(f64sOne, f64sTwo), 32.0, 0.01);

  const f32sOne = new numkong.F32Array([1.0, 2.0, 3.0]);
  const f32sTwo = new numkong.F32Array([4.0, 5.0, 6.0]);
  assertAlmostEqual(numkong.dot(f32sOne, f32sTwo), 32.0, 0.01);

  const u8sOne = new numkong.U8Array([1, 2, 3]);
  const u8sTwo = new numkong.U8Array([4, 5, 6]);
  assertAlmostEqual(numkong.dot(u8sOne, u8sTwo), 32.0, 0.01);

  const i8sOne = new numkong.I8Array([1, 2, 3]);
  const i8sTwo = new numkong.I8Array([4, 5, 6]);
  assertAlmostEqual(numkong.dot(i8sOne, i8sTwo), 32.0, 0.01);
});

test("Angular Distance", () => {
  const f64sOne = new numkong.F64Array([1.0, 2.0, 3.0]);
  const f64sTwo = new numkong.F64Array([4.0, 5.0, 6.0]);
  assertAlmostEqual(numkong.angular(f64sOne, f64sTwo), 0.03, 0.01);

  const f32sOne = new numkong.F32Array([1.0, 2.0, 3.0]);
  const f32sTwo = new numkong.F32Array([4.0, 5.0, 6.0]);
  assertAlmostEqual(numkong.angular(f32sOne, f32sTwo), 0.03, 0.01);

  const u8sOne = new numkong.U8Array([1, 2, 3]);
  const u8sTwo = new numkong.U8Array([4, 5, 6]);
  assertAlmostEqual(numkong.angular(u8sOne, u8sTwo), 0.03, 0.01);

  const i8sOne = new numkong.I8Array([1, 2, 3]);
  const i8sTwo = new numkong.I8Array([4, 5, 6]);
  assertAlmostEqual(numkong.angular(i8sOne, i8sTwo), 0.03, 0.01);
});

test("Kullback-Leibler", () => {
  const f64sOne = new numkong.F64Array([1.0 / 6, 2.0 / 6, 3.0 / 6]);
  const f64sTwo = new numkong.F64Array([4.0 / 17, 5.0 / 17, 6.0 / 17]);
  assertAlmostEqual(numkong.kullbackleibler(f64sOne, f64sTwo), 0.16, 0.01);

  const f32sOne = new numkong.F32Array([1.0 / 6, 2.0 / 6, 3.0 / 6]);
  const f32sTwo = new numkong.F32Array([4.0 / 17, 5.0 / 17, 6.0 / 17]);
  assertAlmostEqual(numkong.kullbackleibler(f32sOne, f32sTwo), 0.16, 0.01);
});

test("Kullback-Leibler over integers has no kernel", () => {
  const i8s = new numkong.I8Array([1, 2, 3]);
  assert.throws(() => numkong.kullbackleibler(i8s, i8s), { code: "ERR_MISSING_KERNEL" });
});

test("Jensen-Shannon", () => {
  const f64sOne = new numkong.F64Array([1.0 / 6, 2.0 / 6, 3.0 / 6]);
  const f64sTwo = new numkong.F64Array([4.0 / 17, 5.0 / 17, 6.0 / 17]);
  assertAlmostEqual(numkong.jensenshannon(f64sOne, f64sTwo), 0.095, 0.01);

  const f32sOne = new numkong.F32Array([1.0 / 6, 2.0 / 6, 3.0 / 6]);
  const f32sTwo = new numkong.F32Array([4.0 / 17, 5.0 / 17, 6.0 / 17]);
  assertAlmostEqual(numkong.jensenshannon(f32sOne, f32sTwo), 0.095, 0.01);
});

test("Matrix construction and toTypedArray", () => {
  const matrix = new numkong.Matrix(2, 3, numkong.DType.F32);
  assert.strictEqual(matrix.rows, 2);
  assert.strictEqual(matrix.columns, 3);
  assert.strictEqual(matrix.rowStride, 3 * 4); // 3 columns * 4 bytes
  const arr = matrix.toTypedArray();
  assert(arr instanceof numkong.F32Array);
  assert.strictEqual(arr.length, 6);
});

test("Matrix.fromTypedArray", () => {
  const data = new numkong.F32Array([1, 2, 3, 4, 5, 6]);
  const matrix = numkong.Matrix.fromTypedArray(data, 2, 3);
  assert.strictEqual(matrix.rows, 2);
  assert.strictEqual(matrix.columns, 3);
  const arr = matrix.toTypedArray();
  assertAlmostEqual(arr[0], 1.0, 0.001);
  assertAlmostEqual(arr[5], 6.0, 0.001);
});

test("Vector resize within capacity, reserve, and clear", () => {
  const v = new numkong.Vector(8, numkong.DType.F32); // capacity 8
  assert.strictEqual(v.capacity, 8);
  assert.strictEqual(v.resize(4), true);
  assert.strictEqual(v.length, 4);
  assert.strictEqual(v.capacity, 8); // capacity unchanged by resize
  assert.strictEqual(v.toTypedArray().length, 4);
  assert.strictEqual(v.resize(9), false); // beyond capacity, unchanged
  assert.strictEqual(v.length, 4);
  assert.strictEqual(v.reserve(32), true); // grow, may reallocate
  assert(v.capacity >= 32);
  assert.strictEqual(v.resize(32), true);
  assert.strictEqual(v.length, 32);
  v.clear();
  assert.strictEqual(v.length, 0);
  assert(v.capacity >= 32); // capacity retained
});

test("Vector reserve preserves contents", () => {
  const v = numkong.Vector.fromTypedArray(new numkong.F32Array([1, 2, 3, 4]));
  assert.strictEqual(v.reserve(64), true);
  assert(v.capacity >= 64);
  assert.strictEqual(v.length, 4);
  assert.deepStrictEqual(Array.from(v.toTypedArray()), [1, 2, 3, 4]);
});

test("Matrix resize within capacity, reserve, and clear", () => {
  const m = new numkong.Matrix(4, 4, numkong.DType.F32); // capacity 16
  assert.strictEqual(m.capacity, 16);
  assert.strictEqual(m.resize(2, 4), true);
  assert.strictEqual(m.rows, 2);
  assert.strictEqual(m.columns, 4);
  assert.strictEqual(m.rowStride, 4 * 4); // C-contiguous strides re-derived
  assert.strictEqual(m.toTypedArray().length, 8);
  assert.strictEqual(m.resize(5, 4), false); // 20 > 16, unchanged
  assert.strictEqual(m.rows, 2);
  assert.strictEqual(m.reserve(64), true);
  assert(m.capacity >= 64);
  assert.strictEqual(m.resize(8, 8), true);
  assert.strictEqual(m.rows, 8);
  m.clear();
  assert.strictEqual(m.rows, 0);
  assert.strictEqual(m.columns, 0);
});

test("Packed GEMM (dotsPacked)", () => {
  // A is 4×3, B is 5×3, so the result A × Bᵀ should be 4×5
  const aData = new numkong.F32Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
  const bData = new numkong.F32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1]);

  const matA = numkong.Matrix.fromTypedArray(aData, 4, 3, numkong.DType.F32);
  const matB = numkong.Matrix.fromTypedArray(bData, 5, 3, numkong.DType.F32);

  const packed = numkong.DotsPackedMatrix.from(matB);
  assert.deepStrictEqual(packed.shape, { columns: 5, depth: 3 });

  const result = numkong.dotsPacked(matA, packed);
  assert.strictEqual(result.rows, 4);
  assert.strictEqual(result.columns, 5);

  const resultArr = result.toTypedArray();

  // Manual A × Bᵀ computation:
  // Row 0 of A = [1,2,3], dots with each row of B:
  //   [1,0,0]=1, [0,1,0]=2, [0,0,1]=3, [1,1,0]=3, [1,1,1]=6
  assertAlmostEqual(resultArr[0], 1.0, 0.01);
  assertAlmostEqual(resultArr[1], 2.0, 0.01);
  assertAlmostEqual(resultArr[2], 3.0, 0.01);
  assertAlmostEqual(resultArr[3], 3.0, 0.01);
  assertAlmostEqual(resultArr[4], 6.0, 0.01);
  // Row 1 of A = [4,5,6]:
  //   [1,0,0]=4, [0,1,0]=5, [0,0,1]=6, [1,1,0]=9, [1,1,1]=15
  assertAlmostEqual(resultArr[5], 4.0, 0.01);
  assertAlmostEqual(resultArr[6], 5.0, 0.01);
  assertAlmostEqual(resultArr[7], 6.0, 0.01);
  assertAlmostEqual(resultArr[8], 9.0, 0.01);
  assertAlmostEqual(resultArr[9], 15.0, 0.01);
});

test("Packed GEMM with pre-allocated out", () => {
  const aData = new numkong.F32Array([1, 2, 3, 4, 5, 6]);
  const bData = new numkong.F32Array([1, 0, 0, 0, 1, 0]);
  const matA = numkong.Matrix.fromTypedArray(aData, 2, 3, numkong.DType.F32);
  const matB = numkong.Matrix.fromTypedArray(bData, 2, 3, numkong.DType.F32);

  const packed = numkong.DotsPackedMatrix.from(matB);
  const out = new numkong.Matrix(2, 2, numkong.DType.F64);
  const result = numkong.dotsPacked(matA, packed, out);
  assert.strictEqual(result, out); // same object returned
  const arr = result.toTypedArray();
  assertAlmostEqual(arr[0], 1.0, 0.01); // [1,2,3]·[1,0,0]
  assertAlmostEqual(arr[1], 2.0, 0.01); // [1,2,3]·[0,1,0]
  assertAlmostEqual(arr[2], 4.0, 0.01); // [4,5,6]·[1,0,0]
  assertAlmostEqual(arr[3], 5.0, 0.01); // [4,5,6]·[0,1,0]
});

test("assign refills a pack in its own buffer", () => {
  const a = numkong.Matrix.fromTypedArray(new numkong.F32Array([1, 2, 3, 4, 5, 6]), 2, 3);
  const packed = numkong.DotsPackedMatrix.from(numkong.Matrix.fromTypedArray(new numkong.F32Array([1, 0, 0, 0, 1, 0]), 2, 3));
  const buffer = packed.buffer;
  packed.assign(numkong.Matrix.fromTypedArray(new numkong.F32Array([0, 0, 1, 1, 1, 1]), 2, 3));
  assert.strictEqual(packed.buffer, buffer);
  assert.deepStrictEqual(Array.from(numkong.dotsPacked(a, packed).toTypedArray()), [3, 6, 6, 15]);
  assert.throws(() => packed.assign(new numkong.Matrix(2, 300, numkong.DType.F32)), RangeError);
});

test("Matmul gradients (DotsPackedMatrix.fromTransposed, dotsPackedGradients)", () => {
  // For c = a @ b.T, the gradients are dA = dC @ b and dB = dC.T @ a
  const a = numkong.Matrix.fromTypedArray(new numkong.BF16Array([1, 2, 3, 4, 5, 6]), 2, 3, numkong.DType.BF16);
  const b = numkong.Matrix.fromTypedArray(new numkong.BF16Array([1, 0, 2, 0, 1, 1]), 2, 3, numkong.DType.BF16);
  const cGradient = numkong.Matrix.fromTypedArray(new numkong.F32Array([1, 2, 3, 4]), 2, 2);
  const packed = numkong.DotsPackedMatrix.fromTransposed(b);
  assert.deepStrictEqual(packed.shape, { columns: 3, depth: 2 });
  const { aGradient, bGradient } = numkong.dotsPackedGradients(a, packed, cGradient);
  assert.deepStrictEqual(Array.from(aGradient.toTypedArray()), [1, 2, 4, 3, 4, 10]);
  assert.deepStrictEqual(Array.from(bGradient.toTypedArray()), [13, 17, 21, 18, 24, 30]);
});

test("Symmetric GEMM (dotsSymmetric) — upper triangle", () => {
  // 4x3 matrix of vectors
  const mData = new numkong.F32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1]);
  const mat = numkong.Matrix.fromTypedArray(mData, 4, 3, numkong.DType.F32);
  const result = numkong.dotsSymmetric(mat);
  assert.strictEqual(result.rows, 4);
  assert.strictEqual(result.columns, 4);

  const arr = result.toTypedArray();
  // Diagonal = self-dot-products
  assertAlmostEqual(arr[0 * 4 + 0], 1.0, 0.01); // [1,0,0]·[1,0,0]
  assertAlmostEqual(arr[1 * 4 + 1], 1.0, 0.01); // [0,1,0]·[0,1,0]
  assertAlmostEqual(arr[2 * 4 + 2], 1.0, 0.01); // [0,0,1]·[0,0,1]
  assertAlmostEqual(arr[3 * 4 + 3], 3.0, 0.01); // [1,1,1]·[1,1,1]

  // Upper triangle only
  assertAlmostEqual(arr[0 * 4 + 1], 0.0, 0.01); // [1,0,0]·[0,1,0]
  assertAlmostEqual(arr[0 * 4 + 2], 0.0, 0.01); // [1,0,0]·[0,0,1]
  assertAlmostEqual(arr[0 * 4 + 3], 1.0, 0.01); // [1,0,0]·[1,1,1]
  assertAlmostEqual(arr[1 * 4 + 2], 0.0, 0.01); // [0,1,0]·[0,0,1]
  assertAlmostEqual(arr[1 * 4 + 3], 1.0, 0.01); // [0,1,0]·[1,1,1]
  assertAlmostEqual(arr[2 * 4 + 3], 1.0, 0.01); // [0,0,1]·[1,1,1]
});

test("Symmetric with rowsBegin/rowsEnd partitioning", () => {
  const mData = new numkong.F32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1]);
  const mat = numkong.Matrix.fromTypedArray(mData, 4, 3, numkong.DType.F32);

  // Compute full result for reference
  const full = numkong.dotsSymmetric(mat);
  const fullArr = full.toTypedArray();

  // Compute rows 0-1 and rows 2-3 separately into same out
  const out = new numkong.Matrix(4, 4, numkong.DType.F64);
  numkong.dotsSymmetric(mat, out, { rowsBegin: 0, rowsEnd: 2 });
  numkong.dotsSymmetric(mat, out, { rowsBegin: 2, rowsEnd: 4 });
  const outArr = out.toTypedArray();

  // Verify upper triangle matches full computation
  for (let i = 0; i < 4; i++) {
    for (let j = i; j < 4; j++) {
      assertAlmostEqual(outArr[i * 4 + j], fullArr[i * 4 + j], 0.01);
    }
  }
});

test("angularsPacked — valid range", () => {
  const aData = new numkong.F32Array([1, 2, 3, 4, 5, 6]);
  const bData = new numkong.F32Array([1, 0, 0, 0, 1, 0]);
  const matA = numkong.Matrix.fromTypedArray(aData, 2, 3, numkong.DType.F32);
  const matB = numkong.Matrix.fromTypedArray(bData, 2, 3, numkong.DType.F32);
  const packed = numkong.DotsPackedMatrix.from(matB);
  const result = numkong.angularsPacked(matA, packed);
  const arr = result.toTypedArray();
  for (let i = 0; i < arr.length; i++) {
    assert(arr[i] >= -0.01, `Angular distance should be non-negative, got ${arr[i]}`);
    assert(arr[i] <= 1.01, `Angular distance should be <= 1, got ${arr[i]}`);
  }
});

test("euclideansPacked — non-negative", () => {
  const aData = new numkong.F32Array([1, 2, 3, 4, 5, 6]);
  const bData = new numkong.F32Array([1, 0, 0, 0, 1, 0]);
  const matA = numkong.Matrix.fromTypedArray(aData, 2, 3, numkong.DType.F32);
  const matB = numkong.Matrix.fromTypedArray(bData, 2, 3, numkong.DType.F32);
  const packed = numkong.DotsPackedMatrix.from(matB);
  const result = numkong.euclideansPacked(matA, packed);
  const arr = result.toTypedArray();
  for (let i = 0; i < arr.length; i++) {
    assert(arr[i] >= -0.01, `Euclidean distance should be non-negative, got ${arr[i]}`);
  }
});

test("A CPU stream shares packing, packed and symmetric calls between its threads", () => {
  const rows = 130, columns = 8;
  const mat = numkong.Matrix.fromTypedArray(numkong.F32Array.from({ length: rows * columns }, (_, i) => (i % 13) - 6), rows, columns);
  const packed = numkong.DotsPackedMatrix.from(mat);
  const products = numkong.dotsPacked(mat, packed).toTypedArray();
  const gram = numkong.dotsSymmetric(mat).toTypedArray();
  const depth = 200, weights = 100; // several tiles of either gradient
  const narrow = (rows) => numkong.Matrix.fromTypedArray(new numkong.BF16Array(Array.from({ length: rows * depth }, (_, i) => (i % 7) - 3)), rows, depth, numkong.DType.BF16);
  const wide = narrow(rows), transposed = numkong.DotsPackedMatrix.fromTransposed(narrow(weights));
  const cGradient = numkong.Matrix.fromTypedArray(numkong.F32Array.from({ length: rows * weights }, (_, i) => (i % 11) - 5), rows, weights);
  const gradients = numkong.dotsPackedGradients(wide, transposed, cGradient);
  for (const threads of [0, 1, 4]) {
    const stream = numkong.Stream.cpu(threads);
    const shared = numkong.DotsPackedMatrix.from(mat, { stream });
    assert.deepStrictEqual(new numkong.U8Array(shared.buffer), new numkong.U8Array(packed.buffer));
    assert.deepStrictEqual(numkong.dotsPacked(mat, shared, undefined, { stream }).toTypedArray(), products);
    assert.deepStrictEqual(numkong.dotsSymmetric(mat, undefined, { stream }).toTypedArray(), gram);
    const sharedGradients = numkong.dotsPackedGradients(wide, transposed, cGradient, undefined, { stream });
    assert.deepStrictEqual(sharedGradients.aGradient.toTypedArray(), gradients.aGradient.toTypedArray());
    assert.deepStrictEqual(sharedGradients.bGradient.toTypedArray(), gradients.bGradient.toTypedArray());
  }
  for (const threads of [-1, 1.5, NaN, 2 ** 32]) assert.throws(() => numkong.Stream.cpu(threads), RangeError);
  assert(numkong.Stream.cpu().threads >= 1);
  assert.throws(() => numkong.dotsPacked(mat, packed, undefined, { stream: { threads: 4 } }), TypeError);
});

test("angularsSymmetric — diagonal zero, upper triangle valid", () => {
  const mData = new numkong.F32Array([1, 2, 3, 4, 5, 6, 7, 8, 9]);
  const mat = numkong.Matrix.fromTypedArray(mData, 3, 3, numkong.DType.F32);
  const result = numkong.angularsSymmetric(mat);
  const arr = result.toTypedArray();
  // Diagonal should be 0, the distance from self
  assertAlmostEqual(arr[0 * 3 + 0], 0.0, 0.01);
  assertAlmostEqual(arr[1 * 3 + 1], 0.0, 0.01);
  assertAlmostEqual(arr[2 * 3 + 2], 0.0, 0.01);
  // Upper triangle should have valid angular distances [0, 1]
  for (let i = 0; i < 3; i++) {
    for (let j = i + 1; j < 3; j++) {
      assert(
        arr[i * 3 + j] >= -0.01 && arr[i * 3 + j] <= 1.01,
        `Angular symmetric [${i},${j}] = ${arr[i * 3 + j]} out of range`,
      );
    }
  }
});

test("euclideansSymmetric — diagonal zero, upper triangle non-negative", () => {
  const mData = new numkong.F32Array([1, 2, 3, 4, 5, 6, 7, 8, 9]);
  const mat = numkong.Matrix.fromTypedArray(mData, 3, 3, numkong.DType.F32);
  const result = numkong.euclideansSymmetric(mat);
  const arr = result.toTypedArray();
  // Diagonal should be 0
  assertAlmostEqual(arr[0 * 3 + 0], 0.0, 0.01);
  assertAlmostEqual(arr[1 * 3 + 1], 0.0, 0.01);
  assertAlmostEqual(arr[2 * 3 + 2], 0.0, 0.01);
  // Upper triangle should be non-negative
  for (let i = 0; i < 3; i++) {
    for (let j = i + 1; j < 3; j++) {
      assert(arr[i * 3 + j] >= -0.01, `Euclidean symmetric [${i},${j}] = ${arr[i * 3 + j]} should be non-negative`);
    }
  }
});

test("Cast compatibility with Matrix.toTypedArray", () => {
  const data = new numkong.F32Array([1.0, 2.0, 3.0, 4.0]);
  const matrix = numkong.Matrix.fromTypedArray(data, 2, 2, numkong.DType.F32);
  const arr = matrix.toTypedArray();
  assert(arr instanceof numkong.F32Array);

  // Cast to bf16 via existing cast pipeline
  const target = new numkong.U16Array(4);
  numkong.cast(arr, numkong.DType.F32, target, numkong.DType.BF16);
  // Cast back to verify round-trip
  const back = new numkong.F32Array(4);
  numkong.cast(target, numkong.DType.BF16, back, numkong.DType.F32);
  assertAlmostEqual(back[0], 1.0, 0.1);
  assertAlmostEqual(back[3], 4.0, 0.1);
});

test("Packed operations reject mismatched sizes", () => {
  const packed = numkong.DotsPackedMatrix.from(new numkong.Matrix(2, 3, numkong.DType.F32));
  const wrongOut = new numkong.Matrix(1, 3, numkong.DType.F64);
  assert.throws(() => numkong.dotsPacked(new numkong.Matrix(1, 4, numkong.DType.F32), packed));
  assert.throws(() => numkong.dotsPacked(new numkong.Matrix(1, 3, numkong.DType.F32), packed, wrongOut));
});

test("dotsPackSize", () => {
  const size = numkong.dotsPackSize(5, 3, numkong.DType.F32);
  assert(size > 0, "Packed size should be positive");
  assert(typeof size === "number", "Packed size should be a number");
});

test("WASM SIMD probes validate", () => {
  // The loader and the in-module `nk_has_*` probes carry these bytes; Node 22 has both.
  assert(WebAssembly.validate(simd128Probe), "The SIMD128 probe should validate");
  assert(WebAssembly.validate(relaxedProbe), "The Relaxed SIMD probe should validate");
});
