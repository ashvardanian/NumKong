/**
 *  @file javascript/types.ts
 *  @author Ash Vardanian
 *  @date February 3, 2026
 *  @brief Custom TypedArray classes for non-native numeric types.
 *
 *  This file provides TypedArray wrappers for numeric types not natively supported by JavaScript,
 *  using NumKong's SIMD-optimized conversion functions from the C library.
 */

/** The loaded backend's conversion functions, the native module's or the WASM one's. */
let conversionFunctions: {
  f16ToF32: (bits: number) => number;
  f32ToF16: (value: number) => number;
  bf16ToF32: (bits: number) => number;
  f32ToBF16: (value: number) => number;
  e4m3ToF32: (bits: number) => number;
  f32ToE4M3: (value: number) => number;
  e5m2ToF32: (bits: number) => number;
  f32ToE5M2: (value: number) => number;
};

/** Installs the loaded backend's conversion functions; `numkong.ts` and `initWASM` call it. */
export function setConversionFunctions(fns: typeof conversionFunctions) {
  conversionFunctions = fns;
}

/** The platform's typed arrays, under the scalar names the library's own arrays carry. */
export const F64Array = Float64Array;
export type F64Array = Float64Array;
export const F32Array = Float32Array;
export type F32Array = Float32Array;
export const I32Array = Int32Array;
export type I32Array = Int32Array;
export const I8Array = Int8Array;
export type I8Array = Int8Array;
export const U32Array = Uint32Array;
export type U32Array = Uint32Array;
export const U16Array = Uint16Array;
export type U16Array = Uint16Array;
export const U8Array = Uint8Array;
export type U8Array = Uint8Array;

/** Any TypedArray a NumKong buffer can view. */
export type TypedArray = F64Array | F32Array | I32Array | I8Array | U8Array | U16Array | U32Array;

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
export function dtypeName(d: DType): string { return dtypeNames[d]; }

/** Bytes in one storage value. */
function bytesPerValue(dtype: DType): number {
  switch (dtype) {
    case DType.F64: return 8;
    case DType.F32: case DType.I32: case DType.U32: return 4;
    case DType.F16: case DType.BF16: return 2;
    default: return 1;
  }
}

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
  if (arr instanceof F64Array) return DType.F64;
  if (arr instanceof F32Array) return DType.F32;
  if (arr instanceof I32Array) return DType.I32;
  if (arr instanceof I8Array) return DType.I8;
  if (arr instanceof U8Array) return DType.U8;
  if (arr instanceof U16Array) return DType.F16;
  if (arr instanceof U32Array) return DType.U32;
  throw new Error(`Cannot infer dtype from ${(arr as any).constructor.name}`);
}

/** Abstract base class for all tensor types.
 *
 *  All fields are embedded, with zero dynamic allocation. DType is a numeric enum, so a switch over
 *  it compares integers. Mirrors the C++ pattern: buffer + byteOffset + dtype. */
export abstract class TensorBase {
  // Mutable so subclasses can `reserve()` a larger buffer; `resize()`/`clear()` leave it alone.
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
  get bytesPerElement(): number { return bytesPerValue(this.dtype); }

  /** Total byte length of the tensor data. */
  get byteLength(): number { return this.length * this.bytesPerElement; }

  /** Return a TypedArray view over the tensor's own buffer, zero-copy. */
  toTypedArray(): TypedArray {
    switch (this.dtype) {
      case DType.F64: return new F64Array(this.buffer, this.byteOffset, this.length);
      case DType.F32: return new F32Array(this.buffer, this.byteOffset, this.length);
      case DType.I32: return new I32Array(this.buffer, this.byteOffset, this.length);
      case DType.U32: return new U32Array(this.buffer, this.byteOffset, this.length);
      case DType.F16: case DType.BF16: return new U16Array(this.buffer, this.byteOffset, this.length);
      case DType.I8: return new I8Array(this.buffer, this.byteOffset, this.length);
      default: return new U8Array(this.buffer, this.byteOffset, this.length);
    }
  }
}

/** Abstract rank-1 tensor base class. */
export abstract class VectorBase extends TensorBase {
  // Mutable so owning Vectors can `resize()`/`clear()` within capacity.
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
    return `VectorView(${this.length}, ${dtypeName(this.dtype)})`;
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
      super(new ArrayBuffer(length * bytesPerValue(dt)), 0, length, dt);
    } else {
      super(lengthOrBuffer, 0, dtypeOrLength as number, dtype!);
    }
  }

  toString(): string {
    return `Vector(${this.length}, ${dtypeName(this.dtype)})`;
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

  /** Allocated element capacity (>= length) — the ceiling `resize` honors. */
  get capacity(): number {
    return Math.floor((this.buffer.byteLength - this.byteOffset) / this.bytesPerElement);
  }

  /**
   *  Resize within capacity without moving storage — `toTypedArray()` views stay valid.
   *  @returns false, length unchanged, if `length` is negative or exceeds `capacity()`.
   */
  resize(length: number): boolean {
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
    new U8Array(grown).set(new U8Array(this.buffer, this.byteOffset, this.length * this.bytesPerElement));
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
 *  All 3 dimension fields are embedded — no dynamic allocation.
 *  The row stride is in bytes to match the C API directly. */
export abstract class MatrixBase extends TensorBase {
  // Mutable so owning Matrices can `resize()`/`clear()` within capacity.
  rows: number;
  columns: number;
  rowStride: number;

  protected constructor(
    buffer: ArrayBuffer, byteOffset: number, dtype: DType,
    rows: number, columns: number, rowStride: number,
  ) {
    super(buffer, byteOffset, dtype);
    this.rows = rows;
    this.columns = columns;
    this.rowStride = rowStride;
  }

  get length(): number { return this.rows * this.columns; }
  get rank(): 2 { return 2; }
}

/** Owning rank-2 tensor, row-major and C-contiguous by default.
 *
 *  The row stride is in bytes, by default `columns * bytesPerElement`. */
export class Matrix extends MatrixBase {
  constructor(rows: number, columns: number, dtype: DType);
  constructor(buffer: ArrayBuffer, byteOffset: number, dtype: DType, rows: number, columns: number, rowStride?: number);
  constructor(
    rowsOrBuffer: number | ArrayBuffer,
    colsOrByteOffset: number,
    dtype: DType,
    rows?: number,
    columns?: number,
    rowStride?: number,
  ) {
    if (typeof rowsOrBuffer === 'number') {
      const stride = colsOrByteOffset * bytesPerValue(dtype);
      super(new ArrayBuffer(rowsOrBuffer * stride), 0, dtype, rowsOrBuffer, colsOrByteOffset, stride);
    } else {
      super(rowsOrBuffer, colsOrByteOffset, dtype, rows!, columns!, rowStride ?? columns! * bytesPerValue(dtype));
    }
  }

  toString(): string {
    return `Matrix(${this.rows}\u00d7${this.columns}, ${dtypeName(this.dtype)})`;
  }

  [Symbol.for('nodejs.util.inspect.custom')](): string {
    return this.toString();
  }

  static fromTypedArray(array: TypedArray, rows: number, columns: number, dtype?: DType): Matrix {
    const d = dtype ?? inferDType(array);
    const buf = (array.buffer as ArrayBuffer).slice(array.byteOffset, array.byteOffset + array.byteLength);
    return new Matrix(buf, 0, d, rows, columns);
  }

  row(index: number): VectorView {
    return new VectorView(this.buffer, this.byteOffset + index * this.rowStride, this.columns, this.dtype);
  }

  /** Allocated element capacity (>= rows*columns) — the ceiling `resize` honors. */
  get capacity(): number {
    return Math.floor((this.buffer.byteLength - this.byteOffset) / this.bytesPerElement);
  }

  /**
   *  Resize within capacity without moving storage (`row()`/`toTypedArray()` views stay valid),
   *  re-deriving the C-contiguous stride.
   *  @returns false, unchanged, if either extent is negative or `rows*columns` exceeds
   *  `capacity()`.
   */
  resize(rows: number, columns: number): boolean {
    if (rows < 0 || columns < 0 || rows * columns > this.capacity) return false;
    this.rows = rows;
    this.columns = columns;
    this.rowStride = columns * this.bytesPerElement;
    return true;
  }

  /** Grow the allocated capacity to at least `elements`, reallocating and copying the live
   *  rows*columns elements. A no-op when already large enough; otherwise it invalidates any prior
   *  `toTypedArray()` / `row()` view. Intended for the C-contiguous owning layout. */
  reserve(elements: number): boolean {
    if (elements <= this.capacity) return true;
    const grown = new ArrayBuffer(elements * this.bytesPerElement);
    new U8Array(grown).set(new U8Array(this.buffer, this.byteOffset, this.rows * this.columns * this.bytesPerElement));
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

/** Throws unless `matrix` has the dtype and shape a kernel reads or writes. */
export function requireMatrix(matrix: Matrix, dtype: DType, rows: number, columns: number): void {
  if (matrix.dtype !== dtype || matrix.rows !== rows || matrix.columns !== columns)
    throw new Error(`Expected a ${dtypeName(dtype)} [${rows},${columns}] Matrix`);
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
export function kernelOutputDType(family: KernelFamily, input: DType): DType {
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
export class F16Array extends U16Array {
  constructor(length: number | ArrayLike<number> | ArrayBufferLike, byteOffset?: number, arrayLength?: number) {
    if (typeof length === 'number') {
      super(length);
    } else if (ArrayBuffer.isView(length) || length instanceof ArrayBuffer) {
      super(length as any, byteOffset, arrayLength);
    } else {
      // Convert from array-like of numbers
      const src = length as ArrayLike<number>;
      const arr = new U16Array(src.length);
      if (conversionFunctions) {
        for (let i = 0; i < src.length; i++) {
          arr[i] = conversionFunctions.f32ToF16(src[i]);
        }
      }
      super(arr);
    }
  }

  /**
   *  Converts the entire f16 array to f32.
   *  @returns F32Array with decoded values
   */
  toF32Array(): F32Array {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    const result = new F32Array(this.length);
    for (let i = 0; i < this.length; i++) {
      result[i] = conversionFunctions.f16ToF32(this[i]);
    }
    return result;
  }

  /**
   *  Gets the f32 value at the specified index.
   *  @param index - Array index
   *  @returns Decoded f32 value
   */
  getF32(index: number): number {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    return conversionFunctions.f16ToF32(this[index]);
  }

  /**
   *  Sets the value at the specified index from an f32 value.
   *  @param index - Array index
   *  @param value - f32 value to encode and store
   */
  setF32(index: number, value: number): void {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    this[index] = conversionFunctions.f32ToF16(value);
  }

  toString(): string {
    if (!conversionFunctions) return `F16Array(${this.length})`;
    const limit = Math.min(this.length, 20);
    const parts: string[] = [];
    for (let i = 0; i < limit; i++) {
      const f = conversionFunctions.f16ToF32(this[i]);
      parts.push(`${f} [0x${this[i].toString(16).padStart(4, '0')}]`);
    }
    const suffix = this.length > 20 ? ', ...' : '';
    return `F16Array(${this.length}) [${parts.join(', ')}${suffix}]`;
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
export class BF16Array extends U16Array {
  constructor(length: number | ArrayLike<number> | ArrayBufferLike, byteOffset?: number, arrayLength?: number) {
    if (typeof length === 'number') {
      super(length);
    } else if (ArrayBuffer.isView(length) || length instanceof ArrayBuffer) {
      super(length as any, byteOffset, arrayLength);
    } else {
      const src = length as ArrayLike<number>;
      const arr = new U16Array(src.length);
      if (conversionFunctions) {
        for (let i = 0; i < src.length; i++) {
          arr[i] = conversionFunctions.f32ToBF16(src[i]);
        }
      }
      super(arr);
    }
  }

  toF32Array(): F32Array {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    const result = new F32Array(this.length);
    for (let i = 0; i < this.length; i++) {
      result[i] = conversionFunctions.bf16ToF32(this[i]);
    }
    return result;
  }

  getF32(index: number): number {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    return conversionFunctions.bf16ToF32(this[index]);
  }

  setF32(index: number, value: number): void {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    this[index] = conversionFunctions.f32ToBF16(value);
  }

  toString(): string {
    if (!conversionFunctions) return `BF16Array(${this.length})`;
    const limit = Math.min(this.length, 20);
    const parts: string[] = [];
    for (let i = 0; i < limit; i++) {
      const f = conversionFunctions.bf16ToF32(this[i]);
      parts.push(`${f} [0x${this[i].toString(16).padStart(4, '0')}]`);
    }
    const suffix = this.length > 20 ? ', ...' : '';
    return `BF16Array(${this.length}) [${parts.join(', ')}${suffix}]`;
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
export class E4M3Array extends U8Array {
  constructor(length: number | ArrayLike<number> | ArrayBufferLike, byteOffset?: number, arrayLength?: number) {
    if (typeof length === 'number') {
      super(length);
    } else if (ArrayBuffer.isView(length) || length instanceof ArrayBuffer) {
      super(length as any, byteOffset, arrayLength);
    } else {
      const src = length as ArrayLike<number>;
      const arr = new U8Array(src.length);
      if (conversionFunctions) {
        for (let i = 0; i < src.length; i++) {
          arr[i] = conversionFunctions.f32ToE4M3(src[i]);
        }
      }
      super(arr);
    }
  }

  toF32Array(): F32Array {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    const result = new F32Array(this.length);
    for (let i = 0; i < this.length; i++) {
      result[i] = conversionFunctions.e4m3ToF32(this[i]);
    }
    return result;
  }

  getF32(index: number): number {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    return conversionFunctions.e4m3ToF32(this[index]);
  }

  setF32(index: number, value: number): void {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    this[index] = conversionFunctions.f32ToE4M3(value);
  }

  toString(): string {
    if (!conversionFunctions) return `E4M3Array(${this.length})`;
    const limit = Math.min(this.length, 20);
    const parts: string[] = [];
    for (let i = 0; i < limit; i++) {
      const f = conversionFunctions.e4m3ToF32(this[i]);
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
export class E5M2Array extends U8Array {
  constructor(length: number | ArrayLike<number> | ArrayBufferLike, byteOffset?: number, arrayLength?: number) {
    if (typeof length === 'number') {
      super(length);
    } else if (ArrayBuffer.isView(length) || length instanceof ArrayBuffer) {
      super(length as any, byteOffset, arrayLength);
    } else {
      const src = length as ArrayLike<number>;
      const arr = new U8Array(src.length);
      if (conversionFunctions) {
        for (let i = 0; i < src.length; i++) {
          arr[i] = conversionFunctions.f32ToE5M2(src[i]);
        }
      }
      super(arr);
    }
  }

  toF32Array(): F32Array {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    const result = new F32Array(this.length);
    for (let i = 0; i < this.length; i++) {
      result[i] = conversionFunctions.e5m2ToF32(this[i]);
    }
    return result;
  }

  getF32(index: number): number {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    return conversionFunctions.e5m2ToF32(this[index]);
  }

  setF32(index: number, value: number): void {
    if (!conversionFunctions) {
      throw new Error('Conversion functions not initialized');
    }
    this[index] = conversionFunctions.f32ToE5M2(value);
  }

  toString(): string {
    if (!conversionFunctions) return `E5M2Array(${this.length})`;
    const limit = Math.min(this.length, 20);
    const parts: string[] = [];
    for (let i = 0; i < limit; i++) {
      const f = conversionFunctions.e5m2ToF32(this[i]);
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
export class U1x8Array extends U8Array {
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
   *  Creates a U1x8Array from an F32Array (positive values = 1, else 0).
   *  @param vector - Source floating-point vector
   *  @returns Binary array with quantized values
   */
  static fromF32Array(vector: F32Array): U1x8Array {
    const binary = new U1x8Array(vector.length);
    for (let i = 0; i < vector.length; i++) {
      if (vector[i] > 0) {
        binary.setBit(i, 1);
      }
    }
    return binary;
  }

  /**
   *  Creates a U1x8Array from an F64Array (positive values = 1, else 0).
   *  @param vector - Source floating-point vector
   *  @returns Binary array with quantized values
   */
  static fromF64Array(vector: F64Array): U1x8Array {
    const binary = new U1x8Array(vector.length);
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
    return `U1x8Array(${this._bitLength}) [${parts.join(', ')}${suffix}]`;
  }

  [Symbol.for('nodejs.util.inspect.custom')](): string {
    return this.toString();
  }
}

/** Type guard to check if an object is an F16Array. */
export function isF16Array(obj: any): obj is F16Array {
  return obj instanceof F16Array;
}

/** Type guard to check if an object is a BF16Array. */
export function isBF16Array(obj: any): obj is BF16Array {
  return obj instanceof BF16Array;
}

/** Type guard to check if an object is an E4M3Array. */
export function isE4M3Array(obj: any): obj is E4M3Array {
  return obj instanceof E4M3Array;
}

/** Type guard to check if an object is an E5M2Array. */
export function isE5M2Array(obj: any): obj is E5M2Array {
  return obj instanceof E5M2Array;
}

/** Type guard to check if an object is a U1x8Array. */
export function isU1x8Array(obj: any): obj is U1x8Array {
  return obj instanceof U1x8Array;
}
