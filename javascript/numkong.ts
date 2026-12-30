/**
 *  @file javascript/numkong.ts
 *  @author Ash Vardanian
 *  @date January 18, 2024
 *  @brief Portable mixed-precision BLAS-like vector math library.
 *
 *  NumKong provides SIMD-accelerated distance metrics and vector operations for x86, ARM, RISC-V,
 *  and WASM platforms. The library automatically detects and uses the best available SIMD
 *  instruction set at runtime.
 *
 *  @example
 *  ```typescript
 *  import { dot, euclidean, DType, F32Array, F16Array } from 'numkong';
 *
 *  // Auto-detected types
 *  const a = new F32Array([1, 2, 3]);
 *  const b = new F32Array([4, 5, 6]);
 *  dot(a, b);        // 32
 *  euclidean(a, b);  // 5.196...
 *
 *  // Custom types with explicit dtype
 *  const c = new F16Array([1, 2, 3]);
 *  const d = new F16Array([4, 5, 6]);
 *  dot(c, d, DType.F16); // 32
 *  ```
 *
 *  @packageDocumentation
 */

import build from "node-gyp-build";
import { createRequire } from "node:module";
import * as path from "node:path";
import { existsSync } from "node:fs";
import { getFileName, getRoot } from "bindings";
import { setConversionFunctions, F64Array, F32Array, F16Array, BF16Array, E4M3Array, E5M2Array, I32Array, I8Array, U32Array, U16Array, U8Array, U1x8Array, TensorBase, VectorBase, VectorView, Vector, MatrixBase, Matrix, DotsPackedShape, DType, dtypeName, dimensionsToValues, kernelOutputDType, requireMatrix, KernelFamily, MissingKernelError } from "./types.js";

function loadNativeAddon(): any {
  // Duplicate-libomp guard. We ship our own `libomp.dylib` next to
  // `numkong.node` in each `@numkong/darwin-*` package, but another OpenMP
  // runtime (e.g. one loaded by another native addon) may already be
  // resident. `KMP_DUPLICATE_LIB_OK=TRUE` tells LLVM libomp / Intel
  // libiomp5 to coexist; it must be in `process.env` before the `require()`
  // below triggers the addon's `dlopen`, since libomp's constructor reads
  // the env during dependency resolution and is too late to influence
  // afterwards. Left unguarded because the variable is harmless on
  // platforms / runtimes (GCC libgomp) that don't recognize it, and a user
  // who set it to something else is respected by `??=`. See
  // `python/numkong/__init__.py` for the Python analog.
  process.env.KMP_DUPLICATE_LIB_OK ??= "TRUE";

  // Tier 1: platform-specific optional dependency (@numkong/<os>-<arch>)
  try {
    const req = createRequire(path.join(getDirName(), "noop.js"));
    return req(`@numkong/${process.platform}-${process.arch}`);
  } catch { }

  // Tier 2: node-gyp-build fallback (local dev, unsupported platform, build-from-source)
  try {
    return build(getBuildDir(getDirName()));
  } catch { }

  return null;
}

/** The compiled module, typing the casts `types.ts` installs and leaving the kernels open. */
let addon: Parameters<typeof setConversionFunctions>[0] & { [member: string]: any } = loadNativeAddon();

if (addon) {
  setConversionFunctions({
    f16ToF32: addon.f16ToF32,
    f32ToF16: addon.f32ToF16,
    bf16ToF32: addon.bf16ToF32,
    f32ToBF16: addon.f32ToBF16,
    e4m3ToF32: addon.e4m3ToF32,
    f32ToE4M3: addon.f32ToE4M3,
    e5m2ToF32: addon.e5m2ToF32,
    f32ToE5M2: addon.f32ToE5M2,
  });
} else {
  throw new Error(
    "NumKong native addon not found. Install with `npm install numkong` (which fetches " +
    "the prebuilt binary), or build from source with `npm run install`. " +
    "For WASM, import from 'numkong/wasm' instead."
  );
}

export { F64Array, F32Array, F16Array, BF16Array, E4M3Array, E5M2Array, I32Array, I8Array, U32Array, U16Array, U8Array, U1x8Array, TensorBase, VectorBase, VectorView, Vector, MatrixBase, Matrix, kernelOutputDType };
export type { DotsPackedShape, MissingKernelError };

/** Convert a single FP16 value, as uint16 bits, to FP32. */
export const f16ToF32 = addon.f16ToF32;
/** Convert a single FP32 value to FP16, returning uint16 bits. */
export const f32ToF16 = addon.f32ToF16;
/** Convert a single BF16 value, as uint16 bits, to FP32. */
export const bf16ToF32 = addon.bf16ToF32;
/** Convert a single FP32 value to BF16, returning uint16 bits. */
export const f32ToBF16 = addon.f32ToBF16;
/** Convert a single E4M3 value, as uint8 bits, to FP32. */
export const e4m3ToF32 = addon.e4m3ToF32;
/** Convert a single FP32 value to E4M3, returning uint8 bits. */
export const f32ToE4M3 = addon.f32ToE4M3;
/** Convert a single E5M2 value, as uint8 bits, to FP32. */
export const e5m2ToF32 = addon.e5m2ToF32;
/** Convert a single FP32 value to E5M2, returning uint8 bits. */
export const f32ToE5M2 = addon.f32ToE5M2;
/** Bulk conversion between different numeric types; modifies the destination array in place. */
export const cast = addon.cast;

export { DType };

/** Numeric arrays supported by distance metrics with auto-detected dtype.
 *
 *  These standard TypedArrays are auto-detected by the N-API binding. */
export type NumericArray = F64Array | F32Array | I8Array | U8Array;

/** Extended array types supported by distance metrics with explicit dtype parameter.
 *
 *  Includes U16Array, the backing type for F16Array and BF16Array, in addition to the
 *  auto-detected types. Pass a `DType` as the third argument to distance functions when using
 *  custom types. */
export type DistanceArray = F64Array | F32Array | I8Array | U8Array | U16Array;

/** Union type for all array types, including custom types for conversions. */
export type ScalarArray =
  | F64Array
  | F32Array
  | F16Array
  | BF16Array
  | E4M3Array
  | E5M2Array
  | I8Array
  | U8Array
  | U1x8Array;

/** Which runtime a device belongs to, as the `nk_<kind>_*` C functions name it. */
export type DeviceKind = 'cpu' | 'cuda' | 'rocm' | 'metal';

/** The device kinds, in the order the addon numbers them. */
const deviceKinds: readonly DeviceKind[] = ['cpu', 'cuda', 'rocm', 'metal'];

/** The addon's number for `kind`, throwing for an unknown one. */
function deviceKindIndex(kind: DeviceKind): number {
  const index = deviceKinds.indexOf(kind);
  if (index < 0) throw new TypeError(`Unknown device kind: ${kind}`);
  return index;
}

/**
 *  One device NumKong can run kernels on: the host CPU, or a GPU by its runtime's own ordinal, the
 *  one `cudaSetDevice` or `hipSetDevice` takes, or the position in Metal's device list.
 *
 *  Prefer {@link Device.capabilitiesEnabled} unless you specifically mean one of the raw axes:
 *  {@link Device.capabilitiesDetected} describes the device and says nothing about whether a kernel
 *  was compiled into this build, so a prebuild whose ISA probes failed still reports your CPU's
 *  full feature set while containing no SIMD kernels at all.
 *
 *  @example
 *  ```ts
 *  import { Device, Capability } from 'numkong';
 *
 *  const cpu = Device.cpu;
 *  if (cpu.capabilitiesEnabled & Capability.haswell) console.log('AVX2 kernels in use');
 *  ```
 */
export class Device {
  /**
   *  @param kind - The runtime the device belongs to.
   *  @param ordinal - The runtime's own index of the device, below {@link Device.countDevices}.
   *  @throws Without a device of `kind`, or past the last one.
   */
  constructor(readonly kind: DeviceKind, readonly ordinal: number = 0) {
    if (!Number.isInteger(ordinal) || ordinal < 0 || ordinal >= Device.countDevices(kind))
      throw new RangeError(`No ${kind} device at ordinal ${ordinal}`);
  }

  /** The host CPU, which every build has. */
  static get cpu(): Device {
    return new Device('cpu', 0);
  }

  /** How many devices of `kind` the process sees: one CPU, or the GPUs its runtime counts, zero
   *  without one. */
  static countDevices(kind: DeviceKind): number {
    return addon.countDevices(deviceKindIndex(kind));
  }

  /** The capabilities this device runs, compiled in or not, as a bitmask. */
  get capabilitiesDetected(): bigint {
    return addon.capabilitiesDetected(deviceKindIndex(this.kind), this.ordinal);
  }

  /** The capabilities compiled into this build, on a GPU only those whose code this device runs,
   *  as a bitmask. */
  get capabilitiesCompiled(): bigint {
    return addon.capabilitiesCompiled(deviceKindIndex(this.kind), this.ordinal);
  }

  /** The capabilities this device's kernel calls run within: detected and compiled at once, as a
   *  bitmask. On the CPU the library settles it as it loads, and it always includes
   *  `Capability.serial`. */
  get capabilitiesEnabled(): bigint {
    return addon.capabilitiesEnabled(deviceKindIndex(this.kind), this.ordinal);
  }
}

/** Lowercase capability names, like `haswell`, `neon` or `ampere`, mapped to their bits, and the
 *  `cpus`, `gpus` and `any` groups to theirs. */
export const Capability: Readonly<Record<string, bigint>> = Object.freeze(addon.Capability);

/** The dtype of the custom arrays, which extend `U8Array` and would read as U8. */
function narrowDType(array: DistanceArray): DType | undefined {
  if (array instanceof E4M3Array) return DType.E4M3;
  if (array instanceof E5M2Array) return DType.E5M2;
  if (array instanceof U1x8Array) return DType.U1;
  return undefined;
}

/** Calls the addon's `kernel` for the dtype both inputs share, given or named by their types. */
function distance(kernel: string, a: DistanceArray | TensorBase, b: DistanceArray | TensorBase, dtype?: DType): number {
  if (a instanceof TensorBase) {
    if (a.dtype !== (b as TensorBase).dtype) throw new TypeError('Input arrays must have the same dtype');
    return addon[kernel](a.toTypedArray(), (b as TensorBase).toTypedArray(), a.dtype);
  }
  if (dtype === undefined) {
    dtype = narrowDType(a);
    if (dtype !== narrowDType(b as DistanceArray)) throw new TypeError('Input arrays must have the same dtype');
  }
  return dtype !== undefined ? addon[kernel](a, b, dtype) : addon[kernel](a, b);
}

/**
 *  Computes the squared Euclidean distance between two vectors.
 *  @param a - The first vector, as TypedArray or TensorBase.
 *  @param b - The second vector, matching the type and length of `a`.
 *  @param dtype - Optional dtype for custom types, e.g. `DType.F16`, `DType.BF16`, `DType.E4M3`.
 *  @returns The squared Euclidean distance between `a` and `b`.
 */
export function sqeuclidean(a: NumericArray, b: NumericArray): number;
export function sqeuclidean(a: DistanceArray, b: DistanceArray, dtype: DType): number;
export function sqeuclidean(a: TensorBase, b: TensorBase): number;
export function sqeuclidean(a: DistanceArray | TensorBase, b: DistanceArray | TensorBase, dtype?: DType): number {
  return distance('sqeuclidean', a, b, dtype);
}

/**
 *  Computes the Euclidean distance between two vectors.
 *  @param a - The first vector, as TypedArray or TensorBase.
 *  @param b - The second vector, matching the type and length of `a`.
 *  @param dtype - Optional dtype for custom types, e.g. `DType.F16`, `DType.BF16`, `DType.E4M3`.
 *  @returns The Euclidean distance between `a` and `b`.
 */
export function euclidean(a: NumericArray, b: NumericArray): number;
export function euclidean(a: DistanceArray, b: DistanceArray, dtype: DType): number;
export function euclidean(a: TensorBase, b: TensorBase): number;
export function euclidean(a: DistanceArray | TensorBase, b: DistanceArray | TensorBase, dtype?: DType): number {
  return distance('euclidean', a, b, dtype);
}

/**
 *  Computes the angular distance between two vectors.
 *  @param a - The first vector, as TypedArray or TensorBase.
 *  @param b - The second vector, matching the type and length of `a`.
 *  @param dtype - Optional dtype for custom types, e.g. `DType.F16`, `DType.BF16`, `DType.E4M3`.
 *  @returns The angular distance between `a` and `b`.
 */
export function angular(a: NumericArray, b: NumericArray): number;
export function angular(a: DistanceArray, b: DistanceArray, dtype: DType): number;
export function angular(a: TensorBase, b: TensorBase): number;
export function angular(a: DistanceArray | TensorBase, b: DistanceArray | TensorBase, dtype?: DType): number {
  return distance('angular', a, b, dtype);
}

/**
 *  Computes the dot product of two vectors.
 *  @param a - The first vector, as TypedArray or TensorBase.
 *  @param b - The second vector, matching the type and length of `a`.
 *  @param dtype - Optional dtype for custom types, e.g. `DType.F16`, `DType.BF16`, `DType.E4M3`.
 *  @returns The dot product of `a` and `b`.
 */
export function dot(a: NumericArray, b: NumericArray): number;
export function dot(a: DistanceArray, b: DistanceArray, dtype: DType): number;
export function dot(a: TensorBase, b: TensorBase): number;
export function dot(a: DistanceArray | TensorBase, b: DistanceArray | TensorBase, dtype?: DType): number {
  return distance('dot', a, b, dtype);
}

/**
 *  Computes the bitwise Hamming distance between two vectors.
 *
 *  Both vectors are treated as bit-packed, u1 dtype, where each byte holds 8 bits.
 *
 *  Use {@link toBinary} to convert numeric arrays to bit-packed format.
 *
 *  @param a - The first bit-packed vector, as U8Array, U1x8Array, or TensorBase.
 *  @param b - The second bit-packed vector, matching the length of `a`.
 *  @returns The Hamming distance, the number of differing bits, between `a` and `b`.
 */
export const hamming = (a: U8Array | U1x8Array | TensorBase, b: U8Array | U1x8Array | TensorBase): number => {
  if (a instanceof TensorBase) return addon.hamming(a.toTypedArray(), (b as TensorBase).toTypedArray());
  return addon.hamming(a, b);
};

/**
 *  Computes the bitwise Jaccard distance between two vectors.
 *
 *  Both vectors are treated as bit-packed, u1 dtype, where each byte holds 8 bits.
 *
 *  Use {@link toBinary} to convert numeric arrays to bit-packed format.
 *
 *  @param a - The first bit-packed vector, as U8Array, U1x8Array, or TensorBase.
 *  @param b - The second bit-packed vector, matching the length of `a`.
 *  @returns The Jaccard distance, 1 minus the Jaccard similarity, between `a` and `b`.
 */
export const jaccard = (a: U8Array | U1x8Array | TensorBase, b: U8Array | U1x8Array | TensorBase): number => {
  if (a instanceof TensorBase) return addon.jaccard(a.toTypedArray(), (b as TensorBase).toTypedArray());
  return addon.jaccard(a, b);
};

/**
 *  Computes the Kullback-Leibler divergence between two probability distributions.
 *
 *  Both vectors must represent valid probability distributions, non-negative and summing to 1.
 *  Supports f64 and f32, auto-detected, and f16 and bf16 with an explicit dtype.
 *
 *  @param a - The first probability distribution, as F32Array, F64Array, or TensorBase.
 *  @param b - The second probability distribution, matching the type and length of `a`.
 *  @param dtype - Optional dtype for custom types, e.g. `DType.F16`, `DType.BF16`.
 *  @returns The Kullback-Leibler divergence KL(a || b) = Σ a[i] · log(a[i] / b[i]).
 */
export function kullbackleibler(a: F64Array | F32Array, b: F64Array | F32Array): number;
export function kullbackleibler(a: F64Array | F32Array | U16Array, b: F64Array | F32Array | U16Array, dtype: DType): number;
export function kullbackleibler(a: TensorBase, b: TensorBase): number;
export function kullbackleibler(a: F64Array | F32Array | U16Array | TensorBase, b: F64Array | F32Array | U16Array | TensorBase, dtype?: DType): number {
  return distance('kullbackleibler', a, b, dtype);
}

/**
 *  Computes the Jensen-Shannon distance between two probability distributions.
 *
 *  Both vectors must represent valid probability distributions, non-negative and summing to 1.
 *  Supports f64 and f32, auto-detected, and f16 and bf16 with an explicit dtype.
 *  Jensen-Shannon is the square root of the symmetrized KL divergence:
 *  d_JS(a, b) = √(0.5 × (KL(a‖m) + KL(b‖m))), where m = (a + b) / 2.
 *
 *  @param a - The first probability distribution, as F32Array, F64Array, or TensorBase.
 *  @param b - The second probability distribution, matching the type and length of `a`.
 *  @param dtype - Optional dtype for custom types, e.g. `DType.F16`, `DType.BF16`.
 *  @returns The Jensen-Shannon distance between `a` and `b`.
 */
export function jensenshannon(a: F64Array | F32Array, b: F64Array | F32Array): number;
export function jensenshannon(a: F64Array | F32Array | U16Array, b: F64Array | F32Array | U16Array, dtype: DType): number;
export function jensenshannon(a: TensorBase, b: TensorBase): number;
export function jensenshannon(a: F64Array | F32Array | U16Array | TensorBase, b: F64Array | F32Array | U16Array | TensorBase, dtype?: DType): number {
  return distance('jensenshannon', a, b, dtype);
}

/**
 *  Quantizes a numeric vector into a bit-packed binary representation.
 *
 *  Converts each element to a single bit, 1 for positive values and 0 for non-positive ones, with
 *  element 0 in the least significant bit of byte 0, matching {@link U1x8Array} and the C
 *  `nk_u1x8_t`. This is the required format for {@link hamming} and {@link jaccard} distance
 *  functions. Dimension count must be a multiple of 8, the dimensions per byte.
 *
 *  @param vector - The vector to quantize and pack.
 *  @returns A bit-packed array where each byte contains 8 binary values.
 *
 *  @example
 *  ```ts
 *  const vec = new F32Array([1.5, -2.3, 0.0, 3.1, -1.0, 2.0, 0.5, -0.5]);
 *  const binary = toBinary(vec);
 *  // Result: U8Array([0b01101001]) = [0x69]
 *  //   bits 7..0: [0, 1, 1, 0, 1, 0, 0, 1] for elements [+, -, 0, +, -, +, +, -]
 *
 *  // Use with Hamming distance
 *  const a = toBinary(new F32Array([1, 2, 3, 4, 5, 6, 7, 8]));
 *  const b = toBinary(new F32Array([1, -2, 3, 4, 5, 6, 7, 8]));
 *  const dist = hamming(a, b); // Counts differing bits
 *  ```
 */
export const toBinary = (vector: F32Array | F64Array | I8Array): U8Array => {
  const packedVector = new U8Array(dimensionsToValues(DType.U1, vector.length));

  for (let i = 0; i < vector.length; i++) {
    if (vector[i] > 0) {
      packedVector[i >>> 3] |= 1 << (i & 7);
    }
  }

  return packedVector;
};

/**
 *  Queries the packed buffer's byte count for a matrix with the given __[columns,depth]__ and
 *  dtype, matching what `DotsPackedMatrix.from` allocates.
 *  @param columns - Number of vectors being packed, the matrix rows.
 *  @param depth - Dimensionality per vector, the matrix columns.
 *  @param dtype - Element dtype of the source matrix.
 *  @returns The byte count of the packed buffer.
 */
export function dotsPackSize(columns: number, depth: number, dtype: DType): number {
  return addon.dotsPackSize(columns, depth, dtype);
}

/** Where a call runs: the threads of {@link Stream.cpu}, or without one the calling thread. */
export class Stream {
  private constructor(readonly threads: number) {}

  /**
   *  A CPU stream, whose threads share each call that takes it, the calling one included.
   *  @param threads - How many, where 0 is every core the affinity mask of the process allows.
   *  @throws For anything but a non-negative integer.
   */
  static cpu(threads: number = 0): Stream {
    if (threads >>> 0 !== threads) throw new RangeError(`Invalid thread count: ${threads}`);
    return new Stream(threads || addon.concurrency());
  }
}

/** Opaque packed matrix container, whose sizes `shape` reads from its header.
 *
 *  Packed layout is not indexable — this is a data container for packed GEMM kernels. `buffer` is
 *  a garbage-collected `ArrayBuffer`, exactly the pack's bytes. */
export class DotsPackedMatrix {
  constructor(readonly buffer: ArrayBuffer, readonly dtype: DType) {
    if (buffer.byteLength < 64) throw new RangeError('Packed buffer is shorter than its header');
  }

  /**
   *  Packs a Matrix for use with packed GEMM-like operations, such as `dotsPacked`.
   *  @param matrix - The matrix to pack, __[rows,columns]__ shaped.
   *  @param options - Optional CPU `stream` whose threads share the call.
   *  @returns The packed matrix, sized via `dotsPackSize`.
   */
  static from(matrix: Matrix, options?: { stream?: Stream }): DotsPackedMatrix {
    const packed = new DotsPackedMatrix(new ArrayBuffer(dotsPackSize(matrix.rows, matrix.columns, matrix.dtype)), matrix.dtype);
    packed.assign(matrix, options);
    return packed;
  }

  /**
   *  Packs the transpose of a Matrix into the layout `from` writes for it, without a copy, like
   *  a weight W of y = x @ W.T for `dotsPackedGradients`.
   *  @param matrix - The matrix whose transpose to pack, __[depth,columns]__ shaped.
   *  @param options - Optional CPU `stream` whose threads share the call.
   *  @returns The packed matrix of __[columns,depth]__, sized via `dotsPackSize`.
   */
  static fromTransposed(matrix: Matrix, options?: { stream?: Stream }): DotsPackedMatrix {
    const packed = new DotsPackedMatrix(new ArrayBuffer(dotsPackSize(matrix.columns, matrix.rows, matrix.dtype)), matrix.dtype);
    packed.assignTransposed(matrix, options);
    return packed;
  }

  /**
   *  Packs another Matrix into this pack's buffer, which stays where it is.
   *  @param matrix - The matrix to pack, __[rows,columns]__ shaped, of this pack's dtype.
   *  @param options - Optional CPU `stream` whose threads share the call.
   *  @throws A `RangeError` when its pack is longer than the buffer.
   */
  assign(matrix: Matrix, options?: { stream?: Stream }): void {
    if (matrix.dtype !== this.dtype) throw new TypeError(`Expected a ${dtypeName(this.dtype)} Matrix`);
    addon.dotsPack(matrix.toTypedArray(), matrix.rows, matrix.columns, matrix.rowStride, matrix.dtype, streamThreads(options), this.buffer);
  }

  /**
   *  Packs the transpose of another Matrix into this pack's buffer, as `fromTransposed` packs.
   *  @param matrix - The matrix whose transpose to pack, __[depth,columns]__ shaped, of this pack's
   *      dtype.
   *  @param options - Optional CPU `stream` whose threads share the call.
   *  @throws A `RangeError` when its pack is longer than the buffer.
   */
  assignTransposed(matrix: Matrix, options?: { stream?: Stream }): void {
    if (matrix.dtype !== this.dtype) throw new TypeError(`Expected a ${dtypeName(this.dtype)} Matrix`);
    addon.dotsPackTransposed(matrix.toTypedArray(), matrix.columns, matrix.rows, matrix.rowStride, matrix.dtype, streamThreads(options), this.buffer);
  }

  /** The packed columns and depth, read from the pack. */
  get shape(): DotsPackedShape { return addon.dotsPackedShape(this.buffer, this.dtype); }

  toString(): string {
    return `DotsPackedMatrix(${dtypeName(this.dtype)})`;
  }

  [Symbol.for('nodejs.util.inspect.custom')](): string {
    return this.toString();
  }
}

/** The threads of a call: those of its CPU stream, or one without it. */
function streamThreads(options?: { stream?: Stream }): number {
  const stream = options?.stream;
  if (stream !== undefined && !(stream instanceof Stream)) throw new TypeError('Expected a Stream');
  return stream?.threads ?? 1;
}

function packedOperation(compiledName: string, family: KernelFamily, a: Matrix, packed: DotsPackedMatrix, out?: Matrix, options?: { stream?: Stream }): Matrix {
  const outDType = kernelOutputDType(family, a.dtype);
  out ??= new Matrix(a.rows, packed.shape.columns, outDType);
  if (packed.dtype !== a.dtype || out.dtype !== outDType || out.rows !== a.rows)
    throw new Error('Incompatible packed matrix dtype or output shape');
  if (packed.buffer.byteLength < dotsPackSize(out.columns, a.columns, packed.dtype))
    throw new RangeError('Packed buffer is too short');
  addon[compiledName](
    a.toTypedArray(), packed.buffer, out.toTypedArray(),
    a.rows, out.columns, a.columns,
    a.rowStride, out.rowStride,
    a.dtype, streamThreads(options),
  );
  return out;
}

function symmetricOperation(compiledName: string, family: KernelFamily, vectors: Matrix, out?: Matrix, options?: { rowsBegin?: number; rowsEnd?: number; stream?: Stream }): Matrix {
  const outDType = kernelOutputDType(family, vectors.dtype);
  out ??= new Matrix(vectors.rows, vectors.rows, outDType);
  requireMatrix(out, outDType, vectors.rows, vectors.rows);
  addon[compiledName](
    vectors.toTypedArray(), out.toTypedArray(),
    vectors.rows, vectors.columns,
    vectors.rowStride, out.rowStride,
    options?.rowsBegin ?? 0, options?.rowsEnd ?? vectors.rows,
    vectors.dtype, streamThreads(options),
  );
  return out;
}

/**
 *  Computes the dot products between every row of `a` and every packed vector in `packed`.
 *  @param a - The query matrix, __[rows,columns]__ shaped, columns matching packed's depth.
 *  @param packed - The packed matrix produced by `DotsPackedMatrix.from`.
 *  @param out - Optional output matrix to write into, __[a.rows,columns]__ shaped.
 *  @param options - Optional CPU `stream` whose threads share the call.
 *  @returns The distance matrix: `out` when given, otherwise a newly allocated Matrix.
 */
export function dotsPacked(a: Matrix, packed: DotsPackedMatrix, out?: Matrix, options?: { stream?: Stream }): Matrix {
  return packedOperation('dotsPacked', 'dots', a, packed, out, options);
}

/**
 *  Computes both gradients of c = a @ b.T in float32: the gradient of `a` narrows `cGradient` into
 *  the dtype of `a` and multiplies it by the transposed pack, and the gradient of `b` sums the
 *  float32 `cGradient` times `a` over the rows.
 *  @param a - The forward's bfloat16 or float16 input, __[rows,depth]__ shaped.
 *  @param bTransposed - `b` packed by `DotsPackedMatrix.fromTransposed` in the dtype of `a`.
 *  @param cGradient - The float32 gradient of `c`, __[rows,columns]__ shaped.
 *  @param out - Optional float32 outputs, `aGradient` __[rows,depth]__ and `bGradient`
 *      __[columns,depth]__.
 *  @param options - Optional CPU `stream` whose threads share the call.
 *  @returns The gradients of `a` and `b`: the given ones, otherwise newly allocated Matrices.
 */
export function dotsPackedGradients(a: Matrix, bTransposed: DotsPackedMatrix, cGradient: Matrix, out?: { aGradient?: Matrix; bGradient?: Matrix }, options?: { stream?: Stream }): { aGradient: Matrix; bGradient: Matrix } {
  const { columns: depth, depth: columns } = bTransposed.shape;
  if (a.dtype !== bTransposed.dtype || a.columns !== depth) {
    throw new Error(`a must have the dtype and ${depth} columns of the transposed pack`);
  }
  requireMatrix(cGradient, DType.F32, a.rows, columns);
  const aGradient = out?.aGradient ?? new Matrix(a.rows, depth, DType.F32);
  const bGradient = out?.bGradient ?? new Matrix(columns, depth, DType.F32);
  requireMatrix(aGradient, DType.F32, a.rows, depth);
  requireMatrix(bGradient, DType.F32, columns, depth);
  addon.dotsPackedGradients(
    a.toTypedArray(), bTransposed.buffer, cGradient.toTypedArray(),
    aGradient.toTypedArray(), bGradient.toTypedArray(),
    a.rows, columns, depth,
    a.rowStride, cGradient.rowStride, aGradient.rowStride, bGradient.rowStride,
    a.dtype, streamThreads(options),
  );
  return { aGradient, bGradient };
}

/**
 *  Computes the angular distances between every row of `a` and every packed vector in `packed`.
 *  @param a - The query matrix, __[rows,columns]__ shaped, columns matching packed's depth.
 *  @param packed - The packed matrix produced by `DotsPackedMatrix.from`.
 *  @param out - Optional output matrix to write into, __[a.rows,columns]__ shaped.
 *  @param options - Optional CPU `stream` whose threads share the call.
 *  @returns The distance matrix: `out` when given, otherwise a newly allocated Matrix.
 */
export function angularsPacked(a: Matrix, packed: DotsPackedMatrix, out?: Matrix, options?: { stream?: Stream }): Matrix {
  return packedOperation('angularsPacked', 'angulars', a, packed, out, options);
}

/**
 *  Computes the Euclidean distances between every row of `a` and every packed vector in `packed`.
 *  @param a - The query matrix, __[rows,columns]__ shaped, columns matching packed's depth.
 *  @param packed - The packed matrix produced by `DotsPackedMatrix.from`.
 *  @param out - Optional output matrix to write into, __[a.rows,columns]__ shaped.
 *  @param options - Optional CPU `stream` whose threads share the call.
 *  @returns The distance matrix: `out` when given, otherwise a newly allocated Matrix.
 */
export function euclideansPacked(a: Matrix, packed: DotsPackedMatrix, out?: Matrix, options?: { stream?: Stream }): Matrix {
  return packedOperation('euclideansPacked', 'euclideans', a, packed, out, options);
}

/**
 *  Computes the all-pairs dot products between every row of `vectors` and every other row.
 *  @param vectors - The matrix of vectors, __[rows,columns]__ shaped.
 *  @param out - Optional output matrix to write into, __[vectors.rows,vectors.rows]__ shaped.
 *  @param options - Optional row range: `rowsBegin` and `rowsEnd` restrict which rows of the
 *      symmetric matrix are computed, defaulting to all rows. A CPU `stream` shares the call
 *      between its threads.
 *  @returns The distance matrix: `out` when given, otherwise a newly allocated Matrix.
 */
export function dotsSymmetric(vectors: Matrix, out?: Matrix, options?: { rowsBegin?: number; rowsEnd?: number; stream?: Stream }): Matrix {
  return symmetricOperation('dotsSymmetric', 'dots', vectors, out, options);
}

/**
 *  Computes the all-pairs angular distances between every row of `vectors` and every other row.
 *  @param vectors - The matrix of vectors, __[rows,columns]__ shaped.
 *  @param out - Optional output matrix to write into, __[vectors.rows,vectors.rows]__ shaped.
 *  @param options - Optional row range: `rowsBegin` and `rowsEnd` restrict which rows of the
 *      symmetric matrix are computed, defaulting to all rows. A CPU `stream` shares the call
 *      between its threads.
 *  @returns The distance matrix: `out` when given, otherwise a newly allocated Matrix.
 */
export function angularsSymmetric(vectors: Matrix, out?: Matrix, options?: { rowsBegin?: number; rowsEnd?: number; stream?: Stream }): Matrix {
  return symmetricOperation('angularsSymmetric', 'angulars', vectors, out, options);
}

/**
 *  Computes the all-pairs Euclidean distances between every row of `vectors` and every other row.
 *  @param vectors - The matrix of vectors, __[rows,columns]__ shaped.
 *  @param out - Optional output matrix to write into, __[vectors.rows,vectors.rows]__ shaped.
 *  @param options - Optional row range: `rowsBegin` and `rowsEnd` restrict which rows of the
 *      symmetric matrix are computed, defaulting to all rows. A CPU `stream` shares the call
 *      between its threads.
 *  @returns The distance matrix: `out` when given, otherwise a newly allocated Matrix.
 */
export function euclideansSymmetric(vectors: Matrix, out?: Matrix, options?: { rowsBegin?: number; rowsEnd?: number; stream?: Stream }): Matrix {
  return symmetricOperation('euclideansSymmetric', 'euclideans', vectors, out, options);
}

/**
 *  Finds the directory where the native build of the numkong module is located.
 *  @param dir - The directory to start the search from.
 */
function getBuildDir(dir: string) {
  if (existsSync(path.join(dir, "build"))) return dir;
  if (existsSync(path.join(dir, "prebuilds"))) return dir;
  if (path.basename(dir) === ".next") {
    // special case for next.js on custom node (not vercel)
    const sideways = path.join(dir, "..", "node_modules", "numkong");
    if (existsSync(sideways)) return getBuildDir(sideways);
  }
  const parent = path.dirname(dir);
  if (parent === dir) throw new Error("Could not find native build for numkong");
  return getBuildDir(parent);
}

function getDirName() {
  try {
    if (__dirname) return __dirname;
  } catch (e) { }
  // Fall back to cwd, which is typically the project root in dev and CI.
  // This helps runtimes like Deno and Bun where the `bindings` module's
  // V8 stack-trace hack may not resolve correctly.
  try {
    const cwd = process.cwd();
    if (existsSync(path.join(cwd, "build")) || existsSync(path.join(cwd, "prebuilds")))
      return cwd;
  } catch (e) { }
  return getRoot(getFileName());
}
