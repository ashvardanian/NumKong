/**
 *  @file javascript/numkong-wasm.ts
 *  @author Ash Vardanian
 *  @date February 6, 2026
 *  @brief WASM wrapper for NumKong, providing an N-API compatible interface.
 *
 *  This module wraps the Emscripten-compiled WASM module to provide the same TypeScript API as the
 *  native N-API bindings. It handles:
 *  - Zero-copy TensorBase interop for cross-module WASM sharing.
 *  - TypedArray type detection and dispatch.
 *  - Result extraction from the WASM heap.
 *  - Error handling.
 *  - Both wasm32 and wasm64/memory64 modes.
 *
 *  @packageDocumentation
 */

import { TensorBase, Matrix, DotsPackedMatrix, DotsPackedShape, DType, dtypeToString, dimensionsPerValue, outputDType, KernelFamily, MissingKernelError, setPackedShapeReader } from './types.js';

/** Emscripten module interface.
 *
 *  In wasm64, the memory64 mode, pointer/size params and returns become bigint. We use `any` for
 *  pointer arguments to support both modes uniformly. */
interface EmscriptenModule {
  _malloc(size: any): any;
  _free(ptr: any): void;
  wasmMemory: { buffer: ArrayBuffer };

  // Distance functions - all use `any` for pointer/size args, wasm32 as number, wasm64 as bigint.
  _nk_dot_f32_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_angular_f32_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_sqeuclidean_f32_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_euclidean_f32_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_dot_f64_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_angular_f64_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_sqeuclidean_f64_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_euclidean_f64_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_dot_f16_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_angular_f16_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_sqeuclidean_f16_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_euclidean_f16_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_dot_bf16_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_angular_bf16_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_sqeuclidean_bf16_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_euclidean_bf16_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_dot_i8_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_angular_i8_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_sqeuclidean_i8_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_euclidean_i8_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_dot_u8_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_angular_u8_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_sqeuclidean_u8_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_euclidean_u8_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_hamming_u1_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_hamming_u8_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_jaccard_u1_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_jaccard_u16_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_kld_f32_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_kld_f64_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_jsd_f32_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_jsd_f64_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_capabilities_detected_cpu(capabilities: any): number;
  _nk_capabilities_compiled_cpu(capabilities: any): number;
  _nk_capabilities_enabled_cpu(capabilities: any): number;
  _nk_capabilities_name(capabilities: any, buffer: any, capacity: any): any;
  _nk_status_name(status: number): any;

  [key: string]: any;
}

/** A pointer or an `nk_size_t`, both pointer-width, as raw C functions take them: number in
 *  wasm32, bigint in wasm64. */
type WasmWord = number | bigint;

let Module: EmscriptenModule | null = null;

/** Bytes in a pointer or an `nk_size_t`: 4 in wasm32 and 8 in memory64, set in {@link initWasm}.
 *
 *  In memory64 mode, Emscripten wraps `_malloc`/`_free` to accept and return a plain number, but
 *  raw C function exports take both pointers and sizes as BigInt, an i64. */
let wasmWordBytes = 4;

/** Pre-allocated 8-byte result buffer for f64, f32, i32 and u32, allocated once in
 *  {@link initWasm}. It is always a plain number from the Emscripten-wrapped `_malloc`, converted
 *  to `WasmWord` for C calls. */
let resultPtr: number = 0;

/** Heap views, created from the `wasmMemory` buffer. */
let HEAP32: Int32Array;
let HEAPU8: Uint8Array;
let HEAPU32: Uint32Array;
let HEAPF32: Float32Array;
let HEAPF64: Float64Array;

/** Every CPU capability, `nk_cap_cpus_k`, the bits below 48: kernel calls pass it, and the library
 *  clamps it to the ones this host runs. */
const cpus: bigint = (1n << 48n) - 1n;

/** Convert a pointer, e.g. from `_malloc` or `byteOffset`, or a size to the word raw C function
 *  exports take. */
function toWasmWord(n: number): WasmWord {
  return wasmWordBytes === 8 ? BigInt(n) : n;
}

/** Read the `nk_size_t` a C function wrote at heap offset `ptr`. */
function readWasmWord(ptr: number): number {
  const buffer = requireModule().wasmMemory.buffer;
  const view = new DataView(buffer, ptr, wasmWordBytes);
  return wasmWordBytes === 8 ? Number(view.getBigUint64(0, true)) : view.getUint32(0, true);
}

/** An `Error` with the `'ERR_MISSING_KERNEL'` code, for a call no kernel serves. */
function missingKernelError(message: string): MissingKernelError {
  return Object.assign(new Error(message), { code: 'ERR_MISSING_KERNEL' as const });
}

/** Throws the `nk_status_name` text of `status`, an `nk_status_t`, unless it is a success. */
function checkStatus(status: number): void {
  if (status === 0) return;
  // The C string is decoded by hand, as the module exports `wasmMemory` but not `UTF8ToString`.
  const module = requireModule();
  const text = new Uint8Array(module.wasmMemory.buffer, Number(module._nk_status_name(status)));
  const name = new TextDecoder().decode(text.subarray(0, text.indexOf(0)));
  throw name === 'nk_missing_kernel_k' ? missingKernelError(name) : new Error(name);
}

/** Runs a C query writing one `nk_capability_t` through its pointer argument, and returns it. */
function queryCapabilities(fnName: string): bigint {
  const module = requireModule();
  checkStatus(module[fnName](toWasmWord(resultPtr)));
  return new DataView(module.wasmMemory.buffer).getBigUint64(resultPtr, true);
}

/**
 *  Initializes the WASM backend with an Emscripten module instance.
 *  @param wasmModule - The Emscripten-compiled WASM module to use.
 */
export function initWasm(wasmModule: EmscriptenModule): void {
  Module = wasmModule;
  setPackedShapeReader(dotsPackedShape);

  // Create heap views from the WASM memory buffer
  const buffer = wasmModule.wasmMemory.buffer;
  HEAP32 = new Int32Array(buffer);
  HEAPU8 = new Uint8Array(buffer);
  HEAPU32 = new Uint32Array(buffer);
  HEAPF32 = new Float32Array(buffer);
  HEAPF64 = new Float64Array(buffer);

  // Only a memory64 export accepts BigInt for every pointer and size; a wasm32 one throws on them.
  const probe = wasmModule._malloc(8);
  try {
    wasmModule._nk_dot_f32_best(BigInt(probe), BigInt(probe), 0n, BigInt(probe), 1n, 0n);
    wasmWordBytes = 8;
  } catch {
    wasmWordBytes = 4;
  }
  wasmModule._free(probe);

  // Pre-allocate an 8-byte result buffer (never freed during module lifetime)
  // _malloc always returns number (Emscripten-wrapped in both modes)
  resultPtr = wasmModule._malloc(8);

  // 1024 is `NUMKONG_CAPABILITIES_NAME_CAPACITY`; bits past `cpus` are GPUs.
  const any = (1n << 64n) - 1n;
  const names: Record<string, bigint> = {};
  const namePtr = wasmModule._malloc(1024);
  let gpus = 0n;
  for (let bit = 1n; bit <= any; bit <<= 1n) {
    const length = Number(wasmModule._nk_capabilities_name(bit, toWasmWord(namePtr), toWasmWord(1024)));
    if (!length) continue;
    names[String.fromCharCode(...HEAPU8.subarray(namePtr, namePtr + length))] = bit;
    if (bit > cpus) gpus |= bit;
  }
  wasmModule._free(namePtr);
  Capability = Object.freeze({ ...names, cpus, gpus, any });
}

/** Type information for dispatching */
interface TypeInfo {
  dtype: DType;
  bytesPerElement: number;
  heapView: 'HEAP32' | 'HEAPU8' | 'HEAPU32' | 'HEAPF32' | 'HEAPF64';
  resultType: 'f32' | 'f64' | 'i32' | 'u32';
}

/** Detect dtype from TypedArray constructor */
function detectType(arr: any): TypeInfo {
  if (arr instanceof Float64Array) {
    return { dtype: DType.F64, bytesPerElement: 8, heapView: 'HEAPF64', resultType: 'f64' };
  } else if (arr instanceof Float32Array) {
    return { dtype: DType.F32, bytesPerElement: 4, heapView: 'HEAPF32', resultType: 'f64' };
  } else if (arr instanceof Int8Array) {
    return { dtype: DType.I8, bytesPerElement: 1, heapView: 'HEAPU8', resultType: 'i32' };
  }

  // E4M3Array, E5M2Array and BinaryArray extend Uint8Array, so they are told apart first
  const constructorName = arr.constructor.name;

  if (constructorName === 'Float16Array') {
    return { dtype: DType.F16, bytesPerElement: 2, heapView: 'HEAPU8', resultType: 'f32' };
  } else if (constructorName === 'BFloat16Array') {
    return { dtype: DType.BF16, bytesPerElement: 2, heapView: 'HEAPU8', resultType: 'f32' };
  } else if (constructorName === 'E4M3Array') {
    return { dtype: DType.E4M3, bytesPerElement: 1, heapView: 'HEAPU8', resultType: 'f32' };
  } else if (constructorName === 'E5M2Array') {
    return { dtype: DType.E5M2, bytesPerElement: 1, heapView: 'HEAPU8', resultType: 'f32' };
  } else if (constructorName === 'BinaryArray') {
    return { dtype: DType.U1, bytesPerElement: 1, heapView: 'HEAPU8', resultType: 'u32' };
  } else if (arr instanceof Uint8Array) {
    return { dtype: DType.U8, bytesPerElement: 1, heapView: 'HEAPU8', resultType: 'u32' };
  }

  throw new Error(`Unsupported array type: ${constructorName}`);
}

/** Get TypeInfo from a DType enum value. */
function typeInfoFromDType(dtype: DType): TypeInfo {
  switch (dtype) {
    case DType.F64: return { dtype, bytesPerElement: 8, heapView: 'HEAPF64', resultType: 'f64' };
    case DType.F32: return { dtype, bytesPerElement: 4, heapView: 'HEAPF32', resultType: 'f64' };
    case DType.F16: return { dtype, bytesPerElement: 2, heapView: 'HEAPU8', resultType: 'f32' };
    case DType.BF16: return { dtype, bytesPerElement: 2, heapView: 'HEAPU8', resultType: 'f32' };
    case DType.E4M3: case DType.E5M2: case DType.E2M3: case DType.E3M2: case DType.E2M1:
      return { dtype, bytesPerElement: 1, heapView: 'HEAPU8', resultType: 'f32' };
    case DType.I8: case DType.I4: return { dtype, bytesPerElement: 1, heapView: 'HEAPU8', resultType: 'i32' };
    case DType.U8: case DType.U4: return { dtype, bytesPerElement: 1, heapView: 'HEAPU8', resultType: 'u32' };
    case DType.U1: return { dtype, bytesPerElement: 1, heapView: 'HEAPU8', resultType: 'u32' };
    default: throw new Error(`Unsupported dtype: ${dtype}`);
  }
}

/** Flat struct carrying the fields needed for distance dispatch, avoiding the VectorView
 *  constructor chain for raw TypedArrays. */
interface ResolvedInput {
  buffer: ArrayBuffer;
  byteOffset: number;
  length: number;
  byteLength: number;
  typeInfo: TypeInfo;
}

/** Resolve an input that may be a TensorBase or a TypedArray into a uniform ResolvedInput for
 *  distance dispatch. */
function resolveInput(a: TensorBase | any): ResolvedInput {
  if (a instanceof TensorBase) {
    return {
      buffer: a.buffer, byteOffset: a.byteOffset,
      length: a.length, byteLength: a.byteLength,
      typeInfo: typeInfoFromDType(a.dtype),
    };
  }
  const typeInfo = detectType(a);
  return {
    buffer: a.buffer, byteOffset: a.byteOffset,
    length: a.length, byteLength: a.length * typeInfo.bytesPerElement,
    typeInfo,
  };
}

/** Allocate WASM memory and copy the data into it, returning a number byte-offset from
 *  Emscripten-wrapped `_malloc`. */
function allocAndCopyResolved(buffer: ArrayBuffer, byteOffset: number, byteLength: number): number {
  if (!Module) throw new Error('WASM module not initialized');
  const ptr = Module._malloc(byteLength);
  const src = new Uint8Array(buffer, byteOffset, byteLength);
  HEAPU8.set(src, ptr);
  return ptr;
}

/** Read result from WASM heap. ptr is a number byte-offset. */
function readResult(ptr: number, resultType: 'f32' | 'f64' | 'i32' | 'u32'): number {
  if (!Module) throw new Error('WASM module not initialized');

  switch (resultType) {
    case 'f64':
      return HEAPF64[ptr / 8];
    case 'f32':
      return HEAPF32[ptr / 4];
    case 'i32':
      return HEAP32[ptr / 4];
    case 'u32':
      return HEAPU32[ptr / 4];
  }
}

/** Generic distance function wrapper.
 *  Uses zero-copy when arrays already live on the WASM heap. */
function distance(metric: string, a: TensorBase | any, b: TensorBase | any): number {
  if (!Module) {
    throw new Error('WASM module not initialized. Call initWasm() first.');
  }

  const resolvedA = resolveInput(a);
  const resolvedB = resolveInput(b);

  if (resolvedA.length !== resolvedB.length) {
    throw new Error(`Array length mismatch: ${resolvedA.length} !== ${resolvedB.length}`);
  }

  if (resolvedA.typeInfo.dtype !== resolvedB.typeInfo.dtype) {
    throw new TypeError('Input arrays must have the same dtype');
  }

  const n = resolvedA.length * dimensionsPerValue(resolvedA.typeInfo.dtype);

  // Zero-copy: if the buffer IS the WASM memory, byteOffset is the pointer (number)
  const isOnHeapA = resolvedA.buffer === Module.wasmMemory.buffer;
  const isOnHeapB = resolvedB.buffer === Module.wasmMemory.buffer;
  const aOff = isOnHeapA ? resolvedA.byteOffset : allocAndCopyResolved(resolvedA.buffer, resolvedA.byteOffset, resolvedA.byteLength);
  const bOff = isOnHeapB ? resolvedB.byteOffset : allocAndCopyResolved(resolvedB.buffer, resolvedB.byteOffset, resolvedB.byteLength);

  try {
    // Call C function
    const fnName = `_nk_${metric}_${dtypeToString(resolvedA.typeInfo.dtype)}_best` as keyof EmscriptenModule;
    const fn = Module[fnName] as any;

    if (!fn || typeof fn !== 'function') {
      throw missingKernelError(`Function ${fnName} not available in WASM module`);
    }

    checkStatus(fn(toWasmWord(aOff), toWasmWord(bOff), toWasmWord(n), toWasmWord(resultPtr), cpus, toWasmWord(0)));

    // C writes F32 angular and Euclidean distances and U32 squared distances of integer inputs
    const { resultType } = resolvedA.typeInfo;
    const integer = resultType === 'i32' || resultType === 'u32';
    if (!integer || metric === 'dot') return readResult(resultPtr, resultType);
    return readResult(resultPtr, metric === 'sqeuclidean' ? 'u32' : 'f32');
  } finally {
    // _free is Emscripten-wrapped: always takes number
    if (!isOnHeapA) Module._free(aOff);
    if (!isOnHeapB) Module._free(bOff);
  }
}

/**
 *  Computes the squared Euclidean distance between two vectors.
 *  @param a - The first vector, as TypedArray or TensorBase.
 *  @param b - The second vector, matching the type and length of `a`.
 *  @returns The squared Euclidean distance between `a` and `b`.
 */
export function sqeuclidean(a: TensorBase | any, b: TensorBase | any): number {
  return distance('sqeuclidean', a, b);
}

/**
 *  Computes the Euclidean distance between two vectors.
 *  @param a - The first vector, as TypedArray or TensorBase.
 *  @param b - The second vector, matching the type and length of `a`.
 *  @returns The Euclidean distance between `a` and `b`.
 */
export function euclidean(a: TensorBase | any, b: TensorBase | any): number {
  return distance('euclidean', a, b);
}

/**
 *  Computes the angular distance between two vectors.
 *  @param a - The first vector, as TypedArray or TensorBase.
 *  @param b - The second vector, matching the type and length of `a`.
 *  @returns The angular distance between `a` and `b`.
 */
export function angular(a: TensorBase | any, b: TensorBase | any): number {
  return distance('angular', a, b);
}

/**
 *  Computes the dot product of two vectors.
 *  @param a - The first vector, as TypedArray or TensorBase.
 *  @param b - The second vector, matching the type and length of `a`.
 *  @returns The dot product of `a` and `b`.
 */
export function dot(a: TensorBase | any, b: TensorBase | any): number {
  return distance('dot', a, b);
}

/** Alias for {@link dot}. */
export const inner = dot;

/**
 *  Computes the bitwise Hamming distance between two vectors.
 *
 *  Both vectors are treated as bit-packed, u1 dtype, where each byte holds 8 bits.
 *
 *  @param a - The first bit-packed vector, as Uint8Array, BinaryArray, or TensorBase.
 *  @param b - The second bit-packed vector, matching the length of `a`.
 *  @returns The Hamming distance, the number of differing bits, between `a` and `b`.
 */
export function hamming(a: TensorBase | Uint8Array | any, b: TensorBase | Uint8Array | any): number {
  if (!Module) {
    throw new Error('WASM module not initialized');
  }

  // Extract flat fields; for raw TypedArrays treat as u1 (binary/bit-packed)
  const bufferA = a.buffer as ArrayBuffer, offsetA = a.byteOffset as number, lengthA = a.length as number;
  const bufferB = b.buffer as ArrayBuffer, offsetB = b.byteOffset as number, lengthB = b.length as number;
  const byteLengthA = a instanceof TensorBase ? a.byteLength : lengthA;
  const byteLengthB = b instanceof TensorBase ? b.byteLength : lengthB;

  if (lengthA !== lengthB) {
    throw new Error(`Array length mismatch: ${lengthA} !== ${lengthB}`);
  }

  const isOnHeapA = bufferA === Module.wasmMemory.buffer;
  const isOnHeapB = bufferB === Module.wasmMemory.buffer;
  const aOff = isOnHeapA ? offsetA : allocAndCopyResolved(bufferA, offsetA, byteLengthA);
  const bOff = isOnHeapB ? offsetB : allocAndCopyResolved(bufferB, offsetB, byteLengthB);

  try {
    const fn = Module._nk_hamming_u1_best as any;

    if (!fn || typeof fn !== 'function') {
      throw missingKernelError('Function _nk_hamming_u1_best not available in WASM module');
    }

    checkStatus(fn(toWasmWord(aOff), toWasmWord(bOff), toWasmWord(lengthA * dimensionsPerValue(DType.U1)),
                   toWasmWord(resultPtr), cpus, toWasmWord(0)));

    return readResult(resultPtr, 'u32');
  } finally {
    if (!isOnHeapA) Module._free(aOff);
    if (!isOnHeapB) Module._free(bOff);
  }
}

/**
 *  Computes the bitwise Jaccard distance between two vectors.
 *
 *  Both vectors are treated as bit-packed, u1 dtype, where each byte holds 8 bits.
 *
 *  @param a - The first bit-packed vector, as Uint8Array, BinaryArray, or TensorBase.
 *  @param b - The second bit-packed vector, matching the length of `a`.
 *  @returns The Jaccard distance, 1 minus the Jaccard similarity, between `a` and `b`.
 */
export function jaccard(a: TensorBase | Uint8Array | any, b: TensorBase | Uint8Array | any): number {
  if (!Module) {
    throw new Error('WASM module not initialized');
  }

  // Extract flat fields; for raw TypedArrays treat as u1 (binary/bit-packed)
  const bufferA = a.buffer as ArrayBuffer, offsetA = a.byteOffset as number, lengthA = a.length as number;
  const bufferB = b.buffer as ArrayBuffer, offsetB = b.byteOffset as number, lengthB = b.length as number;
  const byteLengthA = a instanceof TensorBase ? a.byteLength : lengthA;
  const byteLengthB = b instanceof TensorBase ? b.byteLength : lengthB;

  if (lengthA !== lengthB) {
    throw new Error(`Array length mismatch: ${lengthA} !== ${lengthB}`);
  }

  const isOnHeapA = bufferA === Module.wasmMemory.buffer;
  const isOnHeapB = bufferB === Module.wasmMemory.buffer;
  const aOff = isOnHeapA ? offsetA : allocAndCopyResolved(bufferA, offsetA, byteLengthA);
  const bOff = isOnHeapB ? offsetB : allocAndCopyResolved(bufferB, offsetB, byteLengthB);

  try {
    const fn = Module._nk_jaccard_u1_best as any;

    if (!fn || typeof fn !== 'function') {
      throw missingKernelError('Function _nk_jaccard_u1_best not available in WASM module');
    }

    checkStatus(fn(toWasmWord(aOff), toWasmWord(bOff), toWasmWord(lengthA * dimensionsPerValue(DType.U1)),
                   toWasmWord(resultPtr), cpus, toWasmWord(0)));

    return readResult(resultPtr, 'f32');
  } finally {
    if (!isOnHeapA) Module._free(aOff);
    if (!isOnHeapB) Module._free(bOff);
  }
}

/**
 *  Computes the Kullback-Leibler divergence between two probability distributions.
 *
 *  Both vectors must represent valid probability distributions, non-negative and summing to 1.
 *
 *  @param a - The first probability distribution, as Float32Array, Float64Array, or TensorBase.
 *  @param b - The second probability distribution, matching the type and length of `a`.
 *  @returns The Kullback-Leibler divergence KL(a || b) = Σ a[i] · log(a[i] / b[i]).
 */
export function kullbackleibler(a: TensorBase | Float64Array | Float32Array, b: TensorBase | Float64Array | Float32Array): number {
  if (!Module) {
    throw new Error('WASM module not initialized');
  }

  const resolvedA = resolveInput(a);
  const resolvedB = resolveInput(b);

  if (resolvedA.length !== resolvedB.length) {
    throw new Error(`Array length mismatch: ${resolvedA.length} !== ${resolvedB.length}`);
  }

  const n = resolvedA.length;
  const isOnHeapA = resolvedA.buffer === Module.wasmMemory.buffer;
  const isOnHeapB = resolvedB.buffer === Module.wasmMemory.buffer;
  const aOff = isOnHeapA ? resolvedA.byteOffset : allocAndCopyResolved(resolvedA.buffer, resolvedA.byteOffset, resolvedA.byteLength);
  const bOff = isOnHeapB ? resolvedB.byteOffset : allocAndCopyResolved(resolvedB.buffer, resolvedB.byteOffset, resolvedB.byteLength);

  try {
    const fnName = `_nk_kld_${dtypeToString(resolvedA.typeInfo.dtype)}_best` as keyof EmscriptenModule;
    const fn = Module[fnName] as any;

    if (!fn || typeof fn !== 'function') {
      throw missingKernelError(`Function ${fnName} not available in WASM module`);
    }

    checkStatus(fn(toWasmWord(aOff), toWasmWord(bOff), toWasmWord(n), toWasmWord(resultPtr), cpus, toWasmWord(0)));

    return readResult(resultPtr, resolvedA.typeInfo.resultType);
  } finally {
    if (!isOnHeapA) Module._free(aOff);
    if (!isOnHeapB) Module._free(bOff);
  }
}

/**
 *  Computes the Jensen-Shannon distance between two probability distributions.
 *
 *  Both vectors must represent valid probability distributions, non-negative and summing to 1. JSD
 *  is the square root of the symmetrized KL divergence:
 *  d_JS(a, b) = √(0.5 × (KL(a‖m) + KL(b‖m))), where m = (a + b) / 2.
 *
 *  @param a - The first probability distribution, as Float32Array, Float64Array, or TensorBase.
 *  @param b - The second probability distribution, matching the type and length of `a`.
 *  @returns The Jensen-Shannon distance between `a` and `b`.
 */
export function jensenshannon(a: TensorBase | Float64Array | Float32Array, b: TensorBase | Float64Array | Float32Array): number {
  if (!Module) {
    throw new Error('WASM module not initialized');
  }

  const resolvedA = resolveInput(a);
  const resolvedB = resolveInput(b);

  if (resolvedA.length !== resolvedB.length) {
    throw new Error(`Array length mismatch: ${resolvedA.length} !== ${resolvedB.length}`);
  }

  const n = resolvedA.length;
  const isOnHeapA = resolvedA.buffer === Module.wasmMemory.buffer;
  const isOnHeapB = resolvedB.buffer === Module.wasmMemory.buffer;
  const aOff = isOnHeapA ? resolvedA.byteOffset : allocAndCopyResolved(resolvedA.buffer, resolvedA.byteOffset, resolvedA.byteLength);
  const bOff = isOnHeapB ? resolvedB.byteOffset : allocAndCopyResolved(resolvedB.buffer, resolvedB.byteOffset, resolvedB.byteLength);

  try {
    const fnName = `_nk_jsd_${dtypeToString(resolvedA.typeInfo.dtype)}_best` as keyof EmscriptenModule;
    const fn = Module[fnName] as any;

    if (!fn || typeof fn !== 'function') {
      throw missingKernelError(`Function ${fnName} not available in WASM module`);
    }

    checkStatus(fn(toWasmWord(aOff), toWasmWord(bOff), toWasmWord(n), toWasmWord(resultPtr), cpus, toWasmWord(0)));

    return readResult(resultPtr, resolvedA.typeInfo.resultType);
  } finally {
    if (!isOnHeapA) Module._free(aOff);
    if (!isOnHeapB) Module._free(bOff);
  }
}

function requireModule(): any {
  if (!Module) {
    throw new Error('WASM module not initialized');
  }
  return Module;
}

/** Which runtime a device belongs to, as the `nk_<kind>_*` C functions name it. */
export type DeviceKind = 'cpu' | 'cuda' | 'rocm' | 'metal';

/** `nk_missing_gpu_k`, the status GPU kinds report here. */
const missingGpuStatus = -16;

/** One device NumKong can run kernels on. A WebAssembly module has only the host CPU: every GPU
 *  kind counts none, and the constructor refuses them. */
export class Device {
  /**
   *  @param kind - The runtime the device belongs to.
   *  @param ordinal - The runtime's own index of the device, below {@link Device.count}.
   *  @throws Without a device of `kind`, or past the last one.
   */
  constructor(readonly kind: DeviceKind, readonly ordinal: number = 0) {
    if (!Number.isInteger(ordinal) || ordinal < 0 || ordinal >= Device.count(kind))
      throw new RangeError(`No ${kind} device at ordinal ${ordinal}`);
  }

  /** The host CPU, which every build has. */
  static get cpu(): Device {
    return new Device('cpu', 0);
  }

  /**
   *  How many devices of `kind` the module sees: one CPU.
   *  @throws For every GPU kind.
   */
  static count(kind: DeviceKind): number {
    if (kind !== 'cpu') checkStatus(missingGpuStatus);
    return 1;
  }

  /** The SIMD capabilities the engine validated this module with, as a bitmask: it validates a
   *  module whole, so they equal {@link capabilitiesCompiled}. */
  get capabilitiesDetected(): bigint {
    return queryCapabilities('_nk_capabilities_detected_cpu');
  }

  /** The SIMD capabilities compiled into this module, as a bitmask. */
  get capabilitiesCompiled(): bigint {
    return queryCapabilities('_nk_capabilities_compiled_cpu');
  }

  /** The SIMD capabilities every kernel call runs within: detected and compiled at once, which the
   *  library settles as it loads, as a bitmask. Always includes `Capability.serial`. */
  get capabilitiesEnabled(): bigint {
    return queryCapabilities('_nk_capabilities_enabled_cpu');
  }
}

/** Lowercase capability names, like `v128` or `ampere`, mapped to their bits, and the `cpus`,
 *  `gpus` and `any` groups to theirs, by {@link initWasm}. */
export let Capability: Readonly<Record<string, bigint>>;

/** `FinalizationRegistry` for {@link WasmDotsPackedMatrix} cleanup, from ES2021 and Node 14. */
declare class FinalizationRegistry<T> { constructor(callback: (value: T) => void); register(target: object, value: T, token: object): void; unregister(token: object): void; }
let packedRegistry: FinalizationRegistry<number> | null = null;

/** Packed matrix that `dotsPack` wrote on the WASM heap, read there by the kernels without a copy.
 *  It keeps a heap offset, as growing the module's memory detaches every view of it. */
export class WasmDotsPackedMatrix {
  /** Heap offset of the pack, zero once `dispose()` freed it. */
  private heapPointer: number;

  constructor(heapPointer: number, readonly byteLength: number, readonly dtype: DType) {
    this.heapPointer = heapPointer;
    if (!packedRegistry && typeof FinalizationRegistry !== 'undefined') {
      packedRegistry = new FinalizationRegistry((pointer: number) => {
        if (Module) Module._free(pointer);
      });
    }
    packedRegistry?.register(this, heapPointer, this);
  }

  /** Frees the pack at once; later calls with it throw. */
  dispose(): void {
    if (!this.heapPointer) return;
    packedRegistry?.unregister(this);
    requireModule()._free(this.heapPointer);
    this.heapPointer = 0;
  }

  /** The packed columns and depth, read from the pack. */
  get shape(): DotsPackedShape { return dotsPackedShape(this); }

  toString(): string {
    return `WasmDotsPackedMatrix(${dtypeToString(this.dtype)})`;
  }
}

/** Heap offset of a pack, copying an `ArrayBuffer` pack in, which the caller then frees. */
function packedPointer(packed: WasmDotsPackedMatrix | DotsPackedMatrix): number {
  if (packed instanceof DotsPackedMatrix) return allocAndCopyResolved(packed.buffer, 0, packed.buffer.byteLength);
  const pointer = packed['heapPointer'];
  if (!pointer) throw new Error('Packed matrix is disposed');
  return pointer;
}

/** Allocate WASM heap, copy matrix data, return pointer. Caller must free. */
function allocAndCopyMatrix(matrix: Matrix): number {
  const byteLength = matrix.rows * matrix.rowStride;
  return allocAndCopyResolved(matrix.buffer, matrix.byteOffset, byteLength);
}

/**
 *  Queries the packed buffer's byte count for a matrix with the given __[columns,depth]__ and
 *  dtype, matching what `dotsPack` would allocate.
 *  @param columns - Number of vectors being packed, the matrix rows.
 *  @param depth - Dimensionality per vector, the matrix columns.
 *  @param dtype - Element dtype of the source matrix.
 *  @returns The byte count of the packed buffer.
 */
export function dotsPackedSize(columns: number, depth: number, dtype: DType): number {
  if (!Module) throw new Error('WASM module not initialized');

  const fnName = `_nk_dots_pack_size_${dtypeToString(dtype)}_best`;
  const fn = Module[fnName] as any;
  if (!fn || typeof fn !== 'function') {
    throw missingKernelError(`Function ${fnName} not available in WASM module`);
  }
  // The record holds a host and a device shape of three words each
  const packSizePtr = Module._malloc(6 * wasmWordBytes);
  if (!packSizePtr) throw new RangeError('Unable to allocate the pack size record');
  try {
    checkStatus(fn(toWasmWord(columns), toWasmWord(depth), cpus, toWasmWord(packSizePtr)));
    return readWasmWord(packSizePtr + 3 * wasmWordBytes);
  } finally {
    Module._free(packSizePtr);
  }
}

/** Reads a packed matrix's __[columns,depth]__ back from its self-describing header. */
function dotsPackedShape(packed: WasmDotsPackedMatrix | DotsPackedMatrix): DotsPackedShape {
  if (!Module) throw new Error('WASM module not initialized');

  const fnName = `_nk_dots_packed_shape_${dtypeToString(packed.dtype)}_best`;
  const fn = Module[fnName] as any;
  if (!fn || typeof fn !== 'function') {
    throw missingKernelError(`Function ${fnName} not available in WASM module`);
  }

  const pointer = packedPointer(packed);
  const outPtr = Module._malloc(2 * wasmWordBytes);
  try {
    checkStatus(fn(toWasmWord(pointer), toWasmWord(outPtr), toWasmWord(outPtr + wasmWordBytes), cpus, toWasmWord(0)));
    return { columns: readWasmWord(outPtr), depth: readWasmWord(outPtr + wasmWordBytes) };
  } finally {
    Module._free(outPtr);
    if (packed instanceof DotsPackedMatrix) Module._free(pointer);
  }
}

/** Packs @p matrix through `_nk_<packPrefix>_<dtype>_best` as @p columns vectors of @p depth. */
function wasmPack(packPrefix: string, matrix: Matrix, columns: number, depth: number): WasmDotsPackedMatrix {
  if (!Module) throw new Error('WASM module not initialized');

  const dtypeStr = dtypeToString(matrix.dtype);
  const packFnName = `_nk_${packPrefix}_${dtypeStr}_best`;
  const packFn = Module[packFnName] as any;
  if (!packFn) {
    throw missingKernelError(`Pack functions not available for dtype ${dtypeStr}`);
  }

  const packedByteCount = dotsPackedSize(columns, depth, matrix.dtype);
  const packedPtr = Module._malloc(packedByteCount);
  const matrixPtr = allocAndCopyMatrix(matrix);

  try {
    checkStatus(packFn(
      toWasmWord(matrixPtr),
      toWasmWord(columns), toWasmWord(depth),
      toWasmWord(matrix.rowStride),
      toWasmWord(packedPtr),
      toWasmWord(0), toWasmWord(columns),
      cpus, toWasmWord(0),
    ));
  } catch (error) {
    Module._free(packedPtr);
    throw error;
  } finally {
    Module._free(matrixPtr);
  }

  return new WasmDotsPackedMatrix(packedPtr, packedByteCount, matrix.dtype);
}

/**
 *  Packs a Matrix for use with packed GEMM-like operations, such as `dotsPacked`.
 *  @param matrix - The matrix to pack, __[rows,columns]__ shaped.
 *  @returns The packed matrix, sized via `dotsPackedSize`.
 */
export function dotsPack(matrix: Matrix): WasmDotsPackedMatrix {
  return wasmPack('dots_pack', matrix, matrix.rows, matrix.columns);
}

/**
 *  Packs the transpose of a Matrix into the layout `dotsPack` writes for it, without a copy, like
 *  a weight W of y = x @ W.T for `dotsPackedGradients`.
 *  @param matrix - The matrix whose transpose to pack, __[depth,columns]__ shaped.
 *  @returns The packed matrix of __[columns,depth]__, sized via `dotsPackedSize`.
 */
export function dotsPackTransposed(matrix: Matrix): WasmDotsPackedMatrix {
  return wasmPack('dots_pack_transposed', matrix, matrix.columns, matrix.rows);
}

function wasmPackedOperation(metricPrefix: string, family: KernelFamily, a: Matrix, packed: WasmDotsPackedMatrix | DotsPackedMatrix, out?: Matrix): Matrix {
  if (!Module) throw new Error('WASM module not initialized');

  const outDType = outputDType(family, a.dtype);
  if (!out) {
    out = new Matrix(a.rows, packed.shape.columns, outDType);
  }
  if (packed.dtype !== a.dtype || out.dtype !== outDType || out.rows !== a.rows)
    throw new Error('Incompatible packed matrix dtype or output shape');
  const packedBytes = packed instanceof DotsPackedMatrix ? packed.buffer.byteLength : packed.byteLength;
  if (packedBytes < dotsPackedSize(out.columns, a.columns, packed.dtype))
    throw new RangeError('Packed buffer is too short');

  const dtypeStr = dtypeToString(a.dtype);
  const fnName = `_nk_${metricPrefix}_${dtypeStr}_best`;
  const fn = Module[fnName] as any;
  if (!fn || typeof fn !== 'function') {
    throw missingKernelError(`Function ${fnName} not available in WASM module`);
  }

  const pointer = packedPointer(packed);
  const resultByteLength = out.rows * out.rowStride;
  const aPtr = allocAndCopyMatrix(a);
  const resultPtr = Module._malloc(resultByteLength);

  try {
    checkStatus(fn(
      toWasmWord(aPtr), toWasmWord(pointer), toWasmWord(resultPtr),
      toWasmWord(a.rows), toWasmWord(out.columns), toWasmWord(a.columns),
      toWasmWord(a.rowStride), toWasmWord(out.rowStride),
      toWasmWord(0), toWasmWord(0), // workspace, workspace_bytes: the CPU path takes no scratch
      cpus, toWasmWord(0),
    ));

    // Copy result back
    const outArray = new Uint8Array(out.buffer, out.byteOffset, resultByteLength);
    outArray.set(HEAPU8.subarray(resultPtr, resultPtr + resultByteLength));
  } finally {
    if (packed instanceof DotsPackedMatrix) Module._free(pointer);
    Module._free(aPtr);
    Module._free(resultPtr);
  }

  return out;
}

function wasmSymmetricOperation(metricPrefix: string, family: KernelFamily, vectors: Matrix, out?: Matrix, rowsBegin = 0, rowsEnd?: number): Matrix {
  if (!Module) throw new Error('WASM module not initialized');

  const resolvedRowsEnd = rowsEnd ?? vectors.rows;
  const outDType = outputDType(family, vectors.dtype);
  if (!out) {
    out = new Matrix(vectors.rows, vectors.rows, outDType);
  }

  const dtypeStr = dtypeToString(vectors.dtype);
  const fnName = `_nk_${metricPrefix}_${dtypeStr}_best`;
  const fn = Module[fnName] as any;
  if (!fn || typeof fn !== 'function') {
    throw missingKernelError(`Function ${fnName} not available in WASM module`);
  }

  const resultByteLength = out.rows * out.columns * out.bytesPerElement;
  const vectorsPtr = allocAndCopyMatrix(vectors);
  const resultPtr = Module._malloc(resultByteLength);

  try {
    checkStatus(fn(
      toWasmWord(vectorsPtr),
      toWasmWord(vectors.rows), toWasmWord(vectors.columns),
      toWasmWord(vectors.rowStride),
      toWasmWord(resultPtr), toWasmWord(out.rowStride),
      toWasmWord(rowsBegin), toWasmWord(resolvedRowsEnd),
      toWasmWord(0), toWasmWord(0), // workspace, workspace_bytes: the CPU path takes no scratch
      cpus, toWasmWord(0),
    ));

    // Copy result back
    const outArray = new Uint8Array(out.buffer, out.byteOffset, resultByteLength);
    outArray.set(HEAPU8.subarray(resultPtr, resultPtr + resultByteLength));
  } finally {
    Module._free(vectorsPtr);
    Module._free(resultPtr);
  }

  return out;
}

/**
 *  Computes the dot products between every row of `a` and every packed vector in `packed`.
 *  @param a - The query matrix, __[rows,columns]__ shaped, columns matching packed's depth.
 *  @param packed - The packed matrix produced by `dotsPack`.
 *  @param out - Optional output matrix to write into, __[a.rows,columns]__ shaped.
 *  @returns The distance matrix: `out` when given, otherwise a newly allocated Matrix.
 */
export function dotsPacked(a: Matrix, packed: WasmDotsPackedMatrix | DotsPackedMatrix, out?: Matrix): Matrix {
  return wasmPackedOperation('dots_packed', 'dots', a, packed, out);
}

/**
 *  Computes both gradients of c = a @ b.T in float32: the gradient of `a` narrows `cGradient` into
 *  the dtype of `a` and multiplies it by the transposed pack, and the gradient of `b` sums the
 *  float32 `cGradient` times `a` over the rows.
 *  @param a - The forward's bfloat16 or float16 input, __[rows,depth]__ shaped.
 *  @param bTransposed - `b` packed by `dotsPackTransposed` in the dtype of `a`.
 *  @param cGradient - The float32 gradient of `c`, __[rows,columns]__ shaped.
 *  @param out - Optional float32 outputs, `aGradient` __[rows,depth]__ and `bGradient`
 *      __[columns,depth]__.
 *  @returns The gradients of `a` and `b`: the given ones, otherwise newly allocated Matrices.
 */
export function dotsPackedGradients(a: Matrix, bTransposed: WasmDotsPackedMatrix | DotsPackedMatrix, cGradient: Matrix, out?: { aGradient?: Matrix; bGradient?: Matrix }): { aGradient: Matrix; bGradient: Matrix } {
  if (!Module) throw new Error('WASM module not initialized');
  const { columns: depth, depth: columns } = bTransposed.shape;
  if (a.dtype !== bTransposed.dtype || a.columns !== depth) {
    throw new Error(`a must have the dtype and ${depth} columns of the transposed pack`);
  }
  if (cGradient.dtype !== DType.F32 || cGradient.rows !== a.rows || cGradient.columns !== columns) {
    throw new Error(`cGradient must be a float32 [${a.rows},${columns}] Matrix`);
  }
  const dtypeStr = dtypeToString(a.dtype);
  const dotsFn = Module[`_nk_dots_packed_${dtypeStr}_best`] as any;
  const gradientsFn = Module[`_nk_dots_packed_gradients_${dtypeStr}_best`] as any;
  const workspaceFn = Module[`_nk_dots_packed_gradients_workspace_${dtypeStr}_best`] as any;
  if (!dotsFn || !gradientsFn || !workspaceFn) {
    throw missingKernelError(`dotsPackedGradients not available for dtype ${dtypeStr}`);
  }
  const aGradient = out?.aGradient ?? new Matrix(a.rows, depth, DType.F32);
  const bGradient = out?.bGradient ?? new Matrix(columns, depth, DType.F32);
  const rows = a.rows;
  const narrowedStride = columns * a.bytesPerElement, outputRowBytes = depth * 4;

  const packedPtr = packedPointer(bTransposed);
  const aPtr = allocAndCopyMatrix(a);
  const cGradientPtr = allocAndCopyMatrix(cGradient);
  const narrowedPtr = Module._malloc(rows * narrowedStride);
  const aGradientPtr = Module._malloc(rows * outputRowBytes);
  const bGradientPtr = Module._malloc(columns * outputRowBytes);
  // An `nk_workspace_t` of a host and a device shape, three `nk_size_t` each.
  const workspaceRecordPtr = Module._malloc(6 * wasmWordBytes);
  let workspaceAllocationPtr = 0;
  try {
    for (let row = 0; row < rows; ++row)
      checkStatus(Module._nk_cast_best(
        toWasmWord(cGradientPtr + row * cGradient.rowStride), DType.F32,
        toWasmWord(narrowedPtr + row * narrowedStride), a.dtype,
        toWasmWord(columns), cpus, toWasmWord(0),
      ));
    checkStatus(dotsFn(
      toWasmWord(narrowedPtr), toWasmWord(packedPtr), toWasmWord(aGradientPtr),
      toWasmWord(rows), toWasmWord(depth), toWasmWord(columns),
      toWasmWord(narrowedStride), toWasmWord(outputRowBytes),
      toWasmWord(0), toWasmWord(0), // workspace, workspace_bytes: the CPU path takes no scratch
      cpus, toWasmWord(0),
    ));
    checkStatus(workspaceFn(
      toWasmWord(rows), toWasmWord(columns), toWasmWord(depth), toWasmWord(workspaceRecordPtr), cpus, toWasmWord(0),
    ));
    const workspaceBytes = readWasmWord(workspaceRecordPtr + 3 * wasmWordBytes), workspaceAlignment = 64;
    if (workspaceBytes) workspaceAllocationPtr = Module._malloc(workspaceBytes + workspaceAlignment - 1);
    const workspacePtr = workspaceBytes ? Math.ceil(workspaceAllocationPtr / workspaceAlignment) * workspaceAlignment : 0;
    checkStatus(gradientsFn(
      toWasmWord(cGradientPtr), toWasmWord(aPtr), toWasmWord(bGradientPtr),
      toWasmWord(rows), toWasmWord(columns), toWasmWord(depth),
      toWasmWord(cGradient.rowStride), toWasmWord(a.rowStride), toWasmWord(outputRowBytes),
      toWasmWord(workspacePtr), toWasmWord(workspaceBytes),
      cpus, toWasmWord(0),
    ));
    for (const [target, sourcePtr, count] of [[aGradient, aGradientPtr, rows], [bGradient, bGradientPtr, columns]] as const)
      for (let row = 0; row < count; ++row)
        new Uint8Array(target.buffer, target.byteOffset + row * target.rowStride, outputRowBytes)
          .set(HEAPU8.subarray(sourcePtr + row * outputRowBytes, sourcePtr + (row + 1) * outputRowBytes));
  } finally {
    for (const ptr of [aPtr, cGradientPtr, narrowedPtr, aGradientPtr, bGradientPtr, workspaceRecordPtr])
      Module._free(ptr);
    if (bTransposed instanceof DotsPackedMatrix) Module._free(packedPtr);
    if (workspaceAllocationPtr) Module._free(workspaceAllocationPtr);
  }
  return { aGradient, bGradient };
}

/**
 *  Computes the angular distances between every row of `a` and every packed vector in `packed`.
 *  @param a - The query matrix, __[rows,columns]__ shaped, columns matching packed's depth.
 *  @param packed - The packed matrix produced by `dotsPack`.
 *  @param out - Optional output matrix to write into, __[a.rows,columns]__ shaped.
 *  @returns The distance matrix: `out` when given, otherwise a newly allocated Matrix.
 */
export function angularsPacked(a: Matrix, packed: WasmDotsPackedMatrix | DotsPackedMatrix, out?: Matrix): Matrix {
  return wasmPackedOperation('angulars_packed', 'angulars', a, packed, out);
}

/**
 *  Computes the Euclidean distances between every row of `a` and every packed vector in `packed`.
 *  @param a - The query matrix, __[rows,columns]__ shaped, columns matching packed's depth.
 *  @param packed - The packed matrix produced by `dotsPack`.
 *  @param out - Optional output matrix to write into, __[a.rows,columns]__ shaped.
 *  @returns The distance matrix: `out` when given, otherwise a newly allocated Matrix.
 */
export function euclideansPacked(a: Matrix, packed: WasmDotsPackedMatrix | DotsPackedMatrix, out?: Matrix): Matrix {
  return wasmPackedOperation('euclideans_packed', 'euclideans', a, packed, out);
}

/**
 *  Computes the all-pairs dot products between every row of `vectors` and every other row.
 *  @param vectors - The matrix of vectors, __[rows,columns]__ shaped.
 *  @param out - Optional output matrix to write into, __[vectors.rows,vectors.rows]__ shaped.
 *  @param options - Optional row range: `rowsBegin` and `rowsEnd` restrict which rows of the
 *      symmetric matrix are computed, defaulting to all rows.
 *  @returns The distance matrix: `out` when given, otherwise a newly allocated Matrix.
 */
export function dotsSymmetric(vectors: Matrix, out?: Matrix, options?: { rowsBegin?: number; rowsEnd?: number }): Matrix {
  return wasmSymmetricOperation('dots_symmetric', 'dots', vectors, out, options?.rowsBegin ?? 0, options?.rowsEnd);
}

/**
 *  Computes the all-pairs angular distances between every row of `vectors` and every other row.
 *  @param vectors - The matrix of vectors, __[rows,columns]__ shaped.
 *  @param out - Optional output matrix to write into, __[vectors.rows,vectors.rows]__ shaped.
 *  @param options - Optional row range: `rowsBegin` and `rowsEnd` restrict which rows of the
 *      symmetric matrix are computed, defaulting to all rows.
 *  @returns The distance matrix: `out` when given, otherwise a newly allocated Matrix.
 */
export function angularsSymmetric(vectors: Matrix, out?: Matrix, options?: { rowsBegin?: number; rowsEnd?: number }): Matrix {
  return wasmSymmetricOperation('angulars_symmetric', 'angulars', vectors, out, options?.rowsBegin ?? 0, options?.rowsEnd);
}

/**
 *  Computes the all-pairs Euclidean distances between every row of `vectors` and every other row.
 *  @param vectors - The matrix of vectors, __[rows,columns]__ shaped.
 *  @param out - Optional output matrix to write into, __[vectors.rows,vectors.rows]__ shaped.
 *  @param options - Optional row range: `rowsBegin` and `rowsEnd` restrict which rows of the
 *      symmetric matrix are computed, defaulting to all rows.
 *  @returns The distance matrix: `out` when given, otherwise a newly allocated Matrix.
 */
export function euclideansSymmetric(vectors: Matrix, out?: Matrix, options?: { rowsBegin?: number; rowsEnd?: number }): Matrix {
  return wasmSymmetricOperation('euclideans_symmetric', 'euclideans', vectors, out, options?.rowsBegin ?? 0, options?.rowsEnd);
}
