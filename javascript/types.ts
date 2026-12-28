/**
 *  @file javascript/types.ts
 *  @author Ash Vardanian
 *  @date February 3, 2026
 *  @brief Custom TypedArray classes for non-native numeric types.
 *
 *  This file provides TypedArray wrappers for numeric types not natively supported by JavaScript,
 *  using NumKong's SIMD-optimized conversion functions from the C library.
 */

/** Conversion functions from the compiled native module, set by `numkong.ts` once it loads. */
let conversionFunctions: {
  castF16ToF32: (bits: number) => number;
  castF32ToF16: (value: number) => number;
  castBF16ToF32: (bits: number) => number;
  castF32ToBF16: (value: number) => number;
  castE4M3ToF32: (bits: number) => number;
  castF32ToE4M3: (value: number) => number;
  castE5M2ToF32: (bits: number) => number;
  castF32ToE5M2: (value: number) => number;
  cast: (src: TypedArray, srcType: DType, dst: TypedArray, dstType: DType) => void;
};

/** Installs the native conversion functions; `numkong.ts` calls it once the module loads. */
export function setConversionFunctions(fns: typeof conversionFunctions) {
  conversionFunctions = fns;
}

/** Reads a pack's shape with the loaded backend, the native module or the WASM one. */
let packedShapeReader: (packed: DotsPackedMatrix) => DotsPackedShape;

/** Installs the loaded backend's pack shape reader; `numkong.ts` and `initWasm` call it. */
export function setPackedShapeReader(reader: typeof packedShapeReader) {
  packedShapeReader = reader;
}

/** Any TypedArray a NumKong buffer can view. */
export type TypedArray = Float64Array | Float32Array | Int32Array | Int8Array | Uint8Array | Uint16Array | Uint32Array;

/** Numeric data type enum, valued as the native library numbers its dtypes. */
export enum DType {
  F64 = 1 << 10,
  F32 = 1 << 11,
  F16 = 1 << 12,
  BF16 = 1 << 13,
  E4M3 = 1 << 14,
  E5M2 = 1 << 15,
  E2M3 = 1 << 18,
  E3M2 = 1 << 19,
  E2M1 = 1 << 24,
  I8 = 1 << 2,
  U8 = 1 << 6,
  I4 = 1 << 16,
  U4 = 1 << 17,
  U1 = 1 << 1,
  I32 = 1 << 4,
  U32 = 1 << 8,
}

/** Lowercase dtype names, as the WASM kernel symbols spell them. */
const dtypeNames: Readonly<Record<DType, string>> = {
  [DType.F64]: 'f64', [DType.F32]: 'f32', [DType.F16]: 'f16', [DType.BF16]: 'bf16',
  [DType.E4M3]: 'e4m3', [DType.E5M2]: 'e5m2', [DType.E2M3]: 'e2m3', [DType.E3M2]: 'e3m2', [DType.E2M1]: 'e2m1',
  [DType.I8]: 'i8', [DType.U8]: 'u8', [DType.I4]: 'i4', [DType.U4]: 'u4', [DType.U1]: 'u1', [DType.I32]: 'i32',
  [DType.U32]: 'u32',
};

/** Convert a DType enum value to its string representation. */
export function dtypeToString(d: DType): string { return dtypeNames[d]; }

/** Logical dimensions packed into one storage value, mirroring `nk_dimensions_per_value`. */
export function dimensionsPerValue(dtype: DType): number {
  if (dtype === DType.U1) return 8;
  return dtype === DType.I4 || dtype === DType.U4 || dtype === DType.E2M1 ? 2 : 1;
}

/** Storage values holding `dimensions`, which must be a multiple of {@link dimensionsPerValue}. */
export function dimensionsToValues(dtype: DType, dimensions: number): number {
  const perValue = dimensionsPerValue(dtype);
  if (dimensions % perValue !== 0) throw new RangeError('dimension count must be a multiple of the values per byte');
  return dimensions / perValue;
}

/** Infer the DType from a TypedArray instance. */
function inferDType(arr: TypedArray): DType {
  if (arr instanceof Float64Array) return DType.F64;
  if (arr instanceof Float32Array) return DType.F32;
  if (arr instanceof Int32Array) return DType.I32;
  if (arr instanceof Int8Array) return DType.I8;
  if (arr instanceof Uint8Array) return DType.U8;
  if (arr instanceof Uint16Array) return DType.F16;
  if (arr instanceof Uint32Array) return DType.U32;
  throw new Error(`Cannot infer dtype from ${(arr as any).constructor.name}`);
}

/** Abstract base class for all tensor types.
 *
 *  All fields are embedded, with zero dynamic allocation. DType is a numeric enum, so a switch over
 *  it compares integers. Mirrors the C++ pattern: buffer + byteOffset + dtype. */
export abstract class TensorBase {
  // Mutable so subclasses can `reserve()` a larger buffer; `tryResize()`/`clear()` leave it alone.
  buffer: ArrayBuffer;
  byteOffset: number;
  readonly dtype: DType;

  protected constructor(buffer: ArrayBuffer, byteOffset: number, dtype: DType) {
    this.buffer = buffer;
    this.byteOffset = byteOffset;
    this.dtype = dtype;
  }

  abstract get length(): number;
  abstract get rank(): number;

  /** Bytes per element for this tensor's dtype. */
  get bytesPerElement(): number {
    switch (this.dtype) {
      case DType.F64: return 8;
      case DType.F32: case DType.I32: case DType.U32: return 4;
      case DType.F16: case DType.BF16: return 2;
      default: return 1;
    }
  }

  /** Total byte length of the tensor data. */
  get byteLength(): number { return this.length * this.bytesPerElement; }
}

/** Abstract rank-1 tensor base class. */
export abstract class VectorBase extends TensorBase {
  // Mutable so owning Vectors can `tryResize()`/`clear()` within capacity.
  length: number;

  protected constructor(buffer: ArrayBuffer, byteOffset: number, length: number, dtype: DType) {
    super(buffer, byteOffset, dtype);
    this.length = length;
  }

  get rank(): 1 { return 1; }
}

/** Non-owning rank-1 tensor view (like std::span<T>).
 *
 *  Zero-copy wrapper for existing memory. Ideal for cross-module WASM interop where data already
 *  lives on the WASM heap. */
export class VectorView extends VectorBase {
  constructor(buffer: ArrayBuffer, byteOffset: number, length: number, dtype: DType) {
    super(buffer, byteOffset, length, dtype);
  }

  toString(): string {
    return `VectorView(${this.length}, ${dtypeToString(this.dtype)})`;
  }

  [Symbol.for('nodejs.util.inspect.custom')](): string {
    return this.toString();
  }

  /** Create a VectorView from any TypedArray, inferring or accepting dtype. */
  static from(arr: TypedArray, dtype?: DType): VectorView {
    const d = dtype ?? inferDType(arr);
    return new VectorView(arr.buffer as ArrayBuffer, arr.byteOffset, arr.length, d);
  }
}

/** Owning rank-1 tensor (like std::vector<T>).
 *
 *  Allocates its own ArrayBuffer. Use for storing results or when you need independent ownership of
 *  the data. */
export class Vector extends VectorBase {
  constructor(length: number, dtype: DType);
  constructor(buffer: ArrayBuffer, length: number, dtype: DType);
  constructor(lengthOrBuffer: number | ArrayBuffer, dtypeOrLength: DType | number, dtype?: DType) {
    if (typeof lengthOrBuffer === 'number') {
      const length = lengthOrBuffer;
      const dt = dtypeOrLength as DType;
      let bpe: number;
      switch (dt) {
        case DType.F64: bpe = 8; break;
        case DType.F32: case DType.I32: case DType.U32: bpe = 4; break;
        case DType.F16: case DType.BF16: bpe = 2; break;
        default: bpe = 1; break;
      }
      super(new ArrayBuffer(length * bpe), 0, length, dt);
    } else {
      super(lengthOrBuffer, 0, dtypeOrLength as number, dtype!);
    }
  }

  toString(): string {
    return `Vector(${this.length}, ${dtypeToString(this.dtype)})`;
  }

  [Symbol.for('nodejs.util.inspect.custom')](): string {
    return this.toString();
  }

  /** Create an owning Vector by copying data from a TypedArray. */
  static fromTypedArray(arr: TypedArray, dtype?: DType): Vector {
    const d = dtype ?? inferDType(arr);
    return new Vector((arr.buffer as ArrayBuffer).slice(arr.byteOffset, arr.byteOffset + arr.byteLength), arr.length, d);
  }

  /** Create an owning Vector by copying data from any TensorBase. */
  static fromView(view: TensorBase): Vector {
    return new Vector(view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength), view.length, view.dtype);
  }

  /** Return a TypedArray view over this Vector's owned buffer, zero-copy. */
  toTypedArray(): TypedArray {
    switch (this.dtype) {
      case DType.F64: return new Float64Array(this.buffer, 0, this.length);
      case DType.F32: return new Float32Array(this.buffer, 0, this.length);
      case DType.I32: return new Int32Array(this.buffer, 0, this.length);
      case DType.U32: return new Uint32Array(this.buffer, 0, this.length);
      case DType.F16: case DType.BF16: return new Uint16Array(this.buffer, 0, this.length);
      case DType.I8: return new Int8Array(this.buffer, 0, this.length);
      default: return new Uint8Array(this.buffer, 0, this.length);
    }
  }

  /** Allocated element capacity (>= length) — the ceiling `tryResize` honors. */
  get capacity(): number {
    return Math.floor((this.buffer.byteLength - this.byteOffset) / this.bytesPerElement);
  }

  /**
   *  Resize within capacity without moving storage — `toTypedArray()` views stay valid.
   *  @returns false, length unchanged, if `length` is negative or exceeds `capacity()`.
   */
  tryResize(length: number): boolean {
    if (length < 0 || length > this.capacity) return false;
    this.length = length;
    return true;
  }

  /** Grow the allocated capacity to at least `elements`, reallocating and copying the live
   *  elements. A no-op when already large enough; otherwise it invalidates any TypedArray already
   *  returned by `toTypedArray()`, which keeps pointing at the old buffer. */
  reserve(elements: number): boolean {
    if (elements <= this.capacity) return true;
    const grown = new ArrayBuffer(elements * this.bytesPerElement);
    new Uint8Array(grown).set(new Uint8Array(this.buffer, this.byteOffset, this.length * this.bytesPerElement));
    this.buffer = grown;
    this.byteOffset = 0;
    return true;
  }

  /** Reset to length 0 while keeping the allocated capacity. */
  clear(): void {
    this.length = 0;
  }
}

/** Abstract rank-2 tensor base class.
 *
 *  All 4 dimension fields are embedded — no dynamic allocation.
 *  Strides are in bytes to match the C API directly. */
export abstract class MatrixBase extends TensorBase {
  // Mutable so owning Matrices can `tryResize()`/`clear()` within capacity.
  rows: number;
  columns: number;
  rowStride: number;
  colStride: number;

  protected constructor(
    buffer: ArrayBuffer, byteOffset: number, dtype: DType,
    rows: number, columns: number, rowStride: number, colStride: number,
  ) {
    super(buffer, byteOffset, dtype);
    this.rows = rows;
    this.columns = columns;
    this.rowStride = rowStride;
    this.colStride = colStride;
  }

  get length(): number { return this.rows * this.columns; }
  get rank(): 2 { return 2; }
}

/** Owning rank-2 tensor, row-major and C-contiguous by default.
 *
 *  Strides are byte strides. Default for C-contiguous layout:
 *  rowStride = columns * bytesPerElement, colStride = bytesPerElement. */
export class Matrix extends MatrixBase {
  constructor(rows: number, columns: number, dtype: DType);
  constructor(buffer: ArrayBuffer, byteOffset: number, dtype: DType, rows: number, columns: number, rowStride?: number, colStride?: number);
  constructor(
    rowsOrBuffer: number | ArrayBuffer,
    colsOrByteOffset: number,
    dtype: DType,
    rows?: number,
    columns?: number,
    rowStride?: number,
    colStride?: number,
  ) {
    if (typeof rowsOrBuffer === 'number') {
      const r = rowsOrBuffer;
      const c = colsOrByteOffset;
      let bpe: number;
      switch (dtype) {
        case DType.F64: bpe = 8; break;
        case DType.F32: case DType.I32: case DType.U32: bpe = 4; break;
        case DType.F16: case DType.BF16: bpe = 2; break;
        default: bpe = 1; break;
      }
      super(new ArrayBuffer(r * c * bpe), 0, dtype, r, c, c * bpe, bpe);
    } else {
      const r = rows!;
      const c = columns!;
      let bpe: number;
      switch (dtype) {
        case DType.F64: bpe = 8; break;
        case DType.F32: case DType.I32: case DType.U32: bpe = 4; break;
        case DType.F16: case DType.BF16: bpe = 2; break;
        default: bpe = 1; break;
      }
      super(rowsOrBuffer, colsOrByteOffset, dtype, r, c, rowStride ?? c * bpe, colStride ?? bpe);
    }
  }

  toString(): string {
    return `Matrix(${this.rows}\u00d7${this.columns}, ${dtypeToString(this.dtype)})`;
  }

  [Symbol.for('nodejs.util.inspect.custom')](): string {
    return this.toString();
  }

  static fromTypedArray(array: TypedArray, rows: number, columns: number, dtype?: DType): Matrix {
    const d = dtype ?? inferDType(array);
    const buf = (array.buffer as ArrayBuffer).slice(array.byteOffset, array.byteOffset + array.byteLength);
    return new Matrix(buf, 0, d, rows, columns);
  }

  toTypedArray(): TypedArray {
    switch (this.dtype) {
      case DType.F64: return new Float64Array(this.buffer, this.byteOffset, this.rows * this.columns);
      case DType.F32: return new Float32Array(this.buffer, this.byteOffset, this.rows * this.columns);
      case DType.I32: return new Int32Array(this.buffer, this.byteOffset, this.rows * this.columns);
      case DType.U32: return new Uint32Array(this.buffer, this.byteOffset, this.rows * this.columns);
      case DType.F16: case DType.BF16: return new Uint16Array(this.buffer, this.byteOffset, this.rows * this.columns);
      case DType.I8: return new Int8Array(this.buffer, this.byteOffset, this.rows * this.columns);
      default: return new Uint8Array(this.buffer, this.byteOffset, this.rows * this.columns);
    }
  }

  row(index: number): VectorView {
    return new VectorView(this.buffer, this.byteOffset + index * this.rowStride, this.columns, this.dtype);
  }

  /** Allocated element capacity (>= rows*columns) — the ceiling `tryResize` honors. */
  get capacity(): number {
    return Math.floor((this.buffer.byteLength - this.byteOffset) / this.bytesPerElement);
  }

  /**
   *  Resize within capacity without moving storage (`row()`/`toTypedArray()` views stay valid),
   *  re-deriving C-contiguous strides.
   *  @returns false, unchanged, if either extent is negative or `rows*columns` exceeds
   *  `capacity()`.
   */
  tryResize(rows: number, columns: number): boolean {
    if (rows < 0 || columns < 0 || rows * columns > this.capacity) return false;
    this.rows = rows;
    this.columns = columns;
    this.rowStride = columns * this.bytesPerElement;
    this.colStride = this.bytesPerElement;
    return true;
  }

  /** Grow the allocated capacity to at least `elements`, reallocating and copying the live
   *  rows*columns elements. A no-op when already large enough; otherwise it invalidates any prior
   *  `toTypedArray()` / `row()` view. Intended for the C-contiguous owning layout. */
  reserve(elements: number): boolean {
    if (elements <= this.capacity) return true;
    const grown = new ArrayBuffer(elements * this.bytesPerElement);
    new Uint8Array(grown).set(new Uint8Array(this.buffer, this.byteOffset, this.rows * this.columns * this.bytesPerElement));
    this.buffer = grown;
    this.byteOffset = 0;
    return true;
  }

  /** Reset to an empty 0x0 matrix while keeping the allocated capacity. */
  clear(): void {
    this.rows = 0;
    this.columns = 0;
  }
}

/** Logical shape of a {@link DotsPackedMatrix}. */
export interface DotsPackedShape {
  /** Packed vectors, one per result column. */
  columns: number;
  /** Dimensions per vector, bits for binary vectors. */
  depth: number;
}

/** Opaque packed matrix container, whose sizes `shape` reads from its header.
 *
 *  Packed layout is not indexable — this is a data container for packed GEMM kernels. `buffer` is
 *  a garbage-collected `ArrayBuffer`, exactly the pack's bytes. */
export class DotsPackedMatrix {
  constructor(readonly buffer: ArrayBuffer, readonly dtype: DType) {
    if (buffer.byteLength < 64) throw new RangeError('Packed buffer is shorter than its header');
  }

  /** The packed columns and depth, read from the pack. */
  get shape(): DotsPackedShape { return packedShapeReader(this); }

  toString(): string {
    return `DotsPackedMatrix(${dtypeToString(this.dtype)})`;
  }

  [Symbol.for('nodejs.util.inspect.custom')](): string {
    return this.toString();
  }
}

/** The error a call throws when no kernel serves its dtype under the capabilities it may use,
 *  told apart by its `code` in Node's own convention. */
export interface MissingKernelError extends Error {
  code: 'ERR_MISSING_KERNEL';
}

/** Kernel family identifiers for output dtype resolution. */
export type KernelFamily = 'dots' | 'angulars' | 'euclideans';

/** Determines the output dtype for a given kernel family and input dtype, mirroring
 *  `nk_kernel_output_dtype` from C. */
export function outputDType(family: KernelFamily, input: DType): DType {
  switch (input) {
    case DType.F64: return DType.F64;
    case DType.F32: return DType.F64;
    case DType.F16: case DType.BF16: case DType.E4M3: case DType.E5M2: case DType.E2M3: case DType.E3M2:
    case DType.E2M1:
      return DType.F32;
    case DType.I8: case DType.I4: return family === 'dots' ? DType.I32 : DType.F32;
    case DType.U8: case DType.U4: case DType.U1: return family === 'dots' ? DType.U32 : DType.F32;
    default: return DType.F32;
  }
}

/** IEEE 754 half-precision float, f16.
 *
 *  - 16-bit floating point: 1 sign bit, 5 exponent bits, 10 mantissa bits.
 *  - Range: ~±65504, precision: ~3-4 decimal digits.
 *  - Common in GPU inference, model compression, and mixed-precision training.
 *  - Supported natively on Apple Silicon, NVIDIA GPUs as fp16, and AMD GPUs. */
export class Float16Array extends Uint16Array {
  constructor(length: number | ArrayLike<number> | ArrayBufferLike, byteOffset?: number, arrayLength?: number) {
    if (typeof length === 'number') {
      super(length);
    } else if (ArrayBuffer.isView(length) || length instanceof ArrayBuffer) {
      super(length as any, byteOffset, arrayLength);
    } else {
      // Convert from array-like of numbers
      const src = length as ArrayLike<number>;
      const arr = new Uint16Array(src.length);
      if (conversionFunctions) {
        for (let i = 0; i < src.length; i++) {
          arr[i] = conversionFunctions.castF32ToF16(src[i]);
        }
      }
      super(arr);
    }
  }

  /**
   *  Converts the entire f16 array to f32.
   *  @returns Float32Array with decoded values
   */
  toFloat32Array(): Float32Array {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    const result = new Float32Array(this.length);
    for (let i = 0; i < this.length; i++) {
      result[i] = conversionFunctions.castF16ToF32(this[i]);
    }
    return result;
  }

  /**
   *  Gets the f32 value at the specified index.
   *  @param index - Array index
   *  @returns Decoded f32 value
   */
  getFloat32(index: number): number {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    return conversionFunctions.castF16ToF32(this[index]);
  }

  /**
   *  Sets the value at the specified index from an f32 value.
   *  @param index - Array index
   *  @param value - f32 value to encode and store
   */
  setFloat32(index: number, value: number): void {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    this[index] = conversionFunctions.castF32ToF16(value);
  }

  toString(): string {
    if (!conversionFunctions) return `Float16Array(${this.length})`;
    const limit = Math.min(this.length, 20);
    const parts: string[] = [];
    for (let i = 0; i < limit; i++) {
      const f = conversionFunctions.castF16ToF32(this[i]);
      parts.push(`${f} [0x${this[i].toString(16).padStart(4, '0')}]`);
    }
    const suffix = this.length > 20 ? ', ...' : '';
    return `Float16Array(${this.length}) [${parts.join(', ')}${suffix}]`;
  }

  [Symbol.for('nodejs.util.inspect.custom')](): string {
    return this.toString();
  }
}

/** Brain float 16, bf16.
 *
 *  - 16-bit floating point: 1 sign bit, 8 exponent bits, 7 mantissa bits.
 *  - Range: same as f32, ~±3.4e38, precision: ~2-3 decimal digits.
 *  - Designed by Google for TPUs, optimized for ML training with a wider range than f16.
 *  - Supported on Google TPUs, Intel Sapphire Rapids, AMD Genoa, ARM Neoverse V2.
 *  - Truncated f32, top 16 bits, making conversion very cheap. */
export class BFloat16Array extends Uint16Array {
  constructor(length: number | ArrayLike<number> | ArrayBufferLike, byteOffset?: number, arrayLength?: number) {
    if (typeof length === 'number') {
      super(length);
    } else if (ArrayBuffer.isView(length) || length instanceof ArrayBuffer) {
      super(length as any, byteOffset, arrayLength);
    } else {
      const src = length as ArrayLike<number>;
      const arr = new Uint16Array(src.length);
      if (conversionFunctions) {
        for (let i = 0; i < src.length; i++) {
          arr[i] = conversionFunctions.castF32ToBF16(src[i]);
        }
      }
      super(arr);
    }
  }

  toFloat32Array(): Float32Array {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    const result = new Float32Array(this.length);
    for (let i = 0; i < this.length; i++) {
      result[i] = conversionFunctions.castBF16ToF32(this[i]);
    }
    return result;
  }

  getFloat32(index: number): number {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    return conversionFunctions.castBF16ToF32(this[index]);
  }

  setFloat32(index: number, value: number): void {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    this[index] = conversionFunctions.castF32ToBF16(value);
  }

  toString(): string {
    if (!conversionFunctions) return `BFloat16Array(${this.length})`;
    const limit = Math.min(this.length, 20);
    const parts: string[] = [];
    for (let i = 0; i < limit; i++) {
      const f = conversionFunctions.castBF16ToF32(this[i]);
      parts.push(`${f} [0x${this[i].toString(16).padStart(4, '0')}]`);
    }
    const suffix = this.length > 20 ? ', ...' : '';
    return `BFloat16Array(${this.length}) [${parts.join(', ')}${suffix}]`;
  }

  [Symbol.for('nodejs.util.inspect.custom')](): string {
    return this.toString();
  }
}

/** FP8 E4M3, 4-bit exponent and 3-bit mantissa.
 *
 *  - 8-bit floating point: 1 sign bit, 4 exponent bits, 3 mantissa bits.
 *  - Range: ~±448, precision: ~1 decimal digit.
 *  - Optimized for forward pass inference with higher precision than E5M2.
 *  - Supported on NVIDIA Hopper H100 GPUs, AMD Instinct MI300. */
export class E4M3Array extends Uint8Array {
  constructor(length: number | ArrayLike<number> | ArrayBufferLike, byteOffset?: number, arrayLength?: number) {
    if (typeof length === 'number') {
      super(length);
    } else if (ArrayBuffer.isView(length) || length instanceof ArrayBuffer) {
      super(length as any, byteOffset, arrayLength);
    } else {
      const src = length as ArrayLike<number>;
      const arr = new Uint8Array(src.length);
      if (conversionFunctions) {
        for (let i = 0; i < src.length; i++) {
          arr[i] = conversionFunctions.castF32ToE4M3(src[i]);
        }
      }
      super(arr);
    }
  }

  toFloat32Array(): Float32Array {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    const result = new Float32Array(this.length);
    for (let i = 0; i < this.length; i++) {
      result[i] = conversionFunctions.castE4M3ToF32(this[i]);
    }
    return result;
  }

  getFloat32(index: number): number {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    return conversionFunctions.castE4M3ToF32(this[index]);
  }

  setFloat32(index: number, value: number): void {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    this[index] = conversionFunctions.castF32ToE4M3(value);
  }

  toString(): string {
    if (!conversionFunctions) return `E4M3Array(${this.length})`;
    const limit = Math.min(this.length, 20);
    const parts: string[] = [];
    for (let i = 0; i < limit; i++) {
      const f = conversionFunctions.castE4M3ToF32(this[i]);
      parts.push(`${f} [0x${this[i].toString(16).padStart(2, '0')}]`);
    }
    const suffix = this.length > 20 ? ', ...' : '';
    return `E4M3Array(${this.length}) [${parts.join(', ')}${suffix}]`;
  }

  [Symbol.for('nodejs.util.inspect.custom')](): string {
    return this.toString();
  }
}

/** FP8 E5M2, 5-bit exponent and 2-bit mantissa.
 *
 *  - 8-bit floating point: 1 sign bit, 5 exponent bits, 2 mantissa bits.
 *  - Range: ~±57344, precision: <1 decimal digit.
 *  - Optimized for backward pass training with wider range than E4M3.
 *  - Supported on NVIDIA Hopper H100 GPUs, AMD Instinct MI300. */
export class E5M2Array extends Uint8Array {
  constructor(length: number | ArrayLike<number> | ArrayBufferLike, byteOffset?: number, arrayLength?: number) {
    if (typeof length === 'number') {
      super(length);
    } else if (ArrayBuffer.isView(length) || length instanceof ArrayBuffer) {
      super(length as any, byteOffset, arrayLength);
    } else {
      const src = length as ArrayLike<number>;
      const arr = new Uint8Array(src.length);
      if (conversionFunctions) {
        for (let i = 0; i < src.length; i++) {
          arr[i] = conversionFunctions.castF32ToE5M2(src[i]);
        }
      }
      super(arr);
    }
  }

  toFloat32Array(): Float32Array {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    const result = new Float32Array(this.length);
    for (let i = 0; i < this.length; i++) {
      result[i] = conversionFunctions.castE5M2ToF32(this[i]);
    }
    return result;
  }

  getFloat32(index: number): number {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    return conversionFunctions.castE5M2ToF32(this[index]);
  }

  setFloat32(index: number, value: number): void {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    this[index] = conversionFunctions.castF32ToE5M2(value);
  }

  toString(): string {
    if (!conversionFunctions) return `E5M2Array(${this.length})`;
    const limit = Math.min(this.length, 20);
    const parts: string[] = [];
    for (let i = 0; i < limit; i++) {
      const f = conversionFunctions.castE5M2ToF32(this[i]);
      parts.push(`${f} [0x${this[i].toString(16).padStart(2, '0')}]`);
    }
    const suffix = this.length > 20 ? ', ...' : '';
    return `E5M2Array(${this.length}) [${parts.join(', ')}${suffix}]`;
  }

  [Symbol.for('nodejs.util.inspect.custom')](): string {
    return this.toString();
  }
}

/** Bit-packed binary array, dtype u1.
 *
 *  - 1-bit per element, packed into bytes: 8 bits per byte, least significant bit first.
 *  - Dimension count must be a multiple of 8, the values per byte.
 *  - Used for binary embeddings, hashing, and Hamming/Jaccard distances.
 *  - Common in semantic search with binary quantization, as in Cohere and Voyage embeddings. */
export class BinaryArray extends Uint8Array {
  private _bitLength: number;

  constructor(bitLength: number) {
    super(dimensionsToValues(DType.U1, bitLength));
    this._bitLength = bitLength;
  }

  /**
   *  Gets the bit value at the specified index.
   *  @param index - Bit index (0 to bitLength-1)
   *  @returns 0 or 1
   */
  getBit(index: number): number {
    if (index < 0 || index >= this._bitLength) {
      throw new RangeError('Index out of bounds');
    }
    const byteIndex = index >>> 3;  // index / 8
    const bitIndex = index & 7;
    return (this[byteIndex] >>> bitIndex) & 1;
  }

  /**
   *  Sets the bit value at the specified index.
   *  @param index - Bit index (0 to bitLength-1)
   *  @param value - 0 or 1
   */
  setBit(index: number, value: number): void {
    if (index < 0 || index >= this._bitLength) {
      throw new RangeError('Index out of bounds');
    }
    const byteIndex = index >>> 3;
    const bitIndex = index & 7;
    if (value) {
      this[byteIndex] |= (1 << bitIndex);
    } else {
      this[byteIndex] &= ~(1 << bitIndex);
    }
  }

  /** Returns the logical bit length of the array. */
  get bitLength(): number {
    return this._bitLength;
  }

  /**
   *  Creates a BinaryArray from a Float32Array (positive values = 1, else 0).
   *  @param vector - Source floating-point vector
   *  @returns Binary array with quantized values
   */
  static fromFloat32Array(vector: Float32Array): BinaryArray {
    const binary = new BinaryArray(vector.length);
    for (let i = 0; i < vector.length; i++) {
      if (vector[i] > 0) {
        binary.setBit(i, 1);
      }
    }
    return binary;
  }

  /**
   *  Creates a BinaryArray from a Float64Array (positive values = 1, else 0).
   *  @param vector - Source floating-point vector
   *  @returns Binary array with quantized values
   */
  static fromFloat64Array(vector: Float64Array): BinaryArray {
    const binary = new BinaryArray(vector.length);
    for (let i = 0; i < vector.length; i++) {
      if (vector[i] > 0) {
        binary.setBit(i, 1);
      }
    }
    return binary;
  }

  toString(): string {
    const limit = Math.min(this.length, 20);
    const parts: string[] = [];
    for (let i = 0; i < limit; i++) {
      parts.push(`0b${this[i].toString(2).padStart(8, '0')}`);
    }
    const suffix = this.length > 20 ? ', ...' : '';
    return `BinaryArray(${this._bitLength}) [${parts.join(', ')}${suffix}]`;
  }

  [Symbol.for('nodejs.util.inspect.custom')](): string {
    return this.toString();
  }
}

/** Type guard to check if an object is a Float16Array. */
export function isFloat16Array(obj: any): obj is Float16Array {
  return obj instanceof Float16Array;
}

/** Type guard to check if an object is a BFloat16Array. */
export function isBFloat16Array(obj: any): obj is BFloat16Array {
  return obj instanceof BFloat16Array;
}

/** Type guard to check if an object is an E4M3Array. */
export function isE4M3Array(obj: any): obj is E4M3Array {
  return obj instanceof E4M3Array;
}

/** Type guard to check if an object is an E5M2Array. */
export function isE5M2Array(obj: any): obj is E5M2Array {
  return obj instanceof E5M2Array;
}

/** Type guard to check if an object is a BinaryArray. */
export function isBinaryArray(obj: any): obj is BinaryArray {
  return obj instanceof BinaryArray;
}
