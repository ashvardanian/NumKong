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

import { F64Array, F32Array, I32Array, I8Array, U32Array, U8Array, TensorBase, Matrix, DotsPackedShape, DType, dtypeName, dimensionsPerValue, kernelOutputDType, requireMatrix, KernelFamily, MissingKernelError, setConversionFunctions } from './types.js';

export { F64Array, F32Array, I32Array, I8Array, U32Array, U16Array, U8Array } from './types.js';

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
  _nk_kullbackleibler_f32_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_kullbackleibler_f64_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_jensenshannon_f32_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_jensenshannon_f64_best(a: any, b: any, n: any, result: any, capabilities: bigint, stream: any): number;
  _nk_capabilities_detected_cpu(capabilities: any): number;
  _nk_capabilities_compiled_cpu(capabilities: any): number;
  _nk_capabilities_enabled_cpu(capabilities: any): number;
  _nk_capabilities_name(capabilities: any, buffer: any, capacity: any): any;
  _nk_status_name(status: number): any;

  [key: string]: any;
}

/** A pointer or an `nk_size_t`, both pointer-width, as raw C functions take them: number in
 *  wasm32, bigint in wasm64. */
type WASMWord = number | bigint;

let Module: EmscriptenModule | null = null;

/** Bytes in a pointer or an `nk_size_t`: 4 in wasm32 and 8 in memory64, set in {@link initWASM}.
 *
 *  In memory64 mode, Emscripten wraps `_malloc`/`_free` to accept and return a plain number, but
 *  raw C function exports take both pointers and sizes as BigInt, an i64. */
let wasmWordBytes = 4;

/** Pre-allocated 8-byte result buffer for f64, f32, i32 and u32, allocated once in
 *  {@link initWASM}. It is always a plain number from the Emscripten-wrapped `_malloc`, converted
 *  to `WASMWord` for C calls. */
let resultPtr: number = 0;

/** Heap views, created from the `wasmMemory` buffer. */
let HEAP32: I32Array;
let HEAPU8: U8Array;
let HEAPU32: U32Array;
let HEAPF32: F32Array;
let HEAPF64: F64Array;

/** Every buffer the heap had, as growing it detaches them while their offsets stay valid. */
const heapBuffers = new WeakSet<ArrayBuffer>();

/** The initialized module, with the heap views current. */
function requireModule(): EmscriptenModule {
  if (!Module) throw new Error('WASM module not initialized. Call initWASM() first.');
  const buffer = Module.wasmMemory.buffer;
  if (HEAPU8?.buffer === buffer) return Module;
  heapBuffers.add(buffer);
  HEAP32 = new I32Array(buffer);
  HEAPU8 = new U8Array(buffer);
  HEAPU32 = new U32Array(buffer);
  HEAPF32 = new F32Array(buffer);
  HEAPF64 = new F64Array(buffer);
  return Module;
}

/** Allocates `byteLength` bytes of WASM heap, or throws. */
function allocate(byteLength: number): number {
  const pointer = requireModule()._malloc(byteLength);
  if (!pointer) throw new RangeError(`Unable to allocate ${byteLength} bytes of WASM heap`);
  requireModule(); // Views the heap anew if it grew
  return pointer;
}

/** Every CPU capability, `nk_cap_cpus_k`, the bits below 48: kernel calls pass it, and the library
 *  clamps it to the ones this host runs. */
const cpus: bigint = (1n << 48n) - 1n;

/** Convert a pointer, e.g. from `_malloc` or `byteOffset`, or a size to the word raw C function
 *  exports take. */
function toWASMWord(n: number): WASMWord {
  return wasmWordBytes === 8 ? BigInt(n) : n;
}

/** Read the `nk_size_t` a C function wrote at heap offset `ptr`. */
function readWASMWord(ptr: number): number {
  const buffer = requireModule().wasmMemory.buffer;
  const view = new DataView(buffer, ptr, wasmWordBytes);
  return wasmWordBytes === 8 ? Number(view.getBigUint64(0, true)) : view.getUint32(0, true);
}

/** `nk_missing_kernel_k`, the status of a call no kernel serves. */
const MISSING_KERNEL = -19;

/** An `Error` with the `'ERR_MISSING_KERNEL'` code, for a call no kernel serves. */
function missingKernelError(message: string): MissingKernelError {
  return Object.assign(new Error(message), { code: 'ERR_MISSING_KERNEL' as const });
}

/** The module's kernel of that name, or throws when it has none. */
function requireKernel(name: string): (...args: any[]) => number {
  const module = requireModule(), kernel = module[name];
  if (!kernel) throw missingKernelError(`Function ${name} not available in WASM module`);
  return kernel;
}

/** Throws the `nk_status_name` text of `status`, an `nk_status_t`, unless it is a success. */
function checkStatus(status: number): void {
  if (status === 0) return;
  // The C string is decoded by hand, as the module exports `wasmMemory` but not `UTF8ToString`.
  const module = requireModule();
  const text = new U8Array(module.wasmMemory.buffer, Number(module._nk_status_name(status)));
  const name = new TextDecoder().decode(text.subarray(0, text.indexOf(0)));
  throw status === MISSING_KERNEL ? missingKernelError(name) : new Error(name);
}

/** Converts one narrow value, read as its bits, to a float, within the result buffer. */
function toF32(bits: number, dtype: DType): number {
  const module = requireModule(), word = resultPtr / 4;
  HEAPU32[word] = bits;
  checkStatus(module._nk_cast_best(
    toWASMWord(resultPtr), dtype, toWASMWord(resultPtr + 4), DType.F32, toWASMWord(1), cpus, toWASMWord(0)));
  return HEAPF32[word + 1];
}

/** Converts one float to the bits of a narrow value, within the result buffer. */
function f32To(value: number, dtype: DType): number {
  const module = requireModule(), word = resultPtr / 4;
  HEAPF32[word] = value;
  HEAPU32[word + 1] = 0;
  checkStatus(module._nk_cast_best(
    toWASMWord(resultPtr), DType.F32, toWASMWord(resultPtr + 4), dtype, toWASMWord(1), cpus, toWASMWord(0)));
  return HEAPU32[word + 1];
}

/** Runs a C query writing one `nk_capability_t` through its pointer argument, and returns it. */
function queryCapabilities(fnName: string): bigint {
  const module = requireModule();
  checkStatus(module[fnName](toWASMWord(resultPtr)));
  return new DataView(module.wasmMemory.buffer).getBigUint64(resultPtr, true);
}

/**
 *  Initializes the WASM backend with an Emscripten module instance.
 *  @param wasmModule - The Emscripten-compiled WASM module to use.
 */
export function initWASM(wasmModule: EmscriptenModule): void {
  Module = wasmModule;

  // Only a memory64 export accepts BigInt for every pointer and size; a wasm32 one throws on them.
  const probe = allocate(8);
  try {
    wasmModule._nk_dot_f32_best(BigInt(probe), BigInt(probe), 0n, BigInt(probe), 1n, 0n);
    wasmWordBytes = 8;
  } catch {
    wasmWordBytes = 4;
  }
  wasmModule._free(probe);

  // Pre-allocate an 8-byte result buffer (never freed during module lifetime)
  resultPtr = allocate(8);

  // 1024 is `NUMKONG_CAPABILITIES_NAME_CAPACITY`; bits past `cpus` are GPUs.
  const any = (1n << 64n) - 1n;
  const names: Record<string, bigint> = {};
  const namePtr = allocate(1024);
  let gpus = 0n;
  for (let bit = 1n; bit <= any; bit <<= 1n) {
    const length = Number(wasmModule._nk_capabilities_name(bit, toWASMWord(namePtr), toWASMWord(1024)));
    if (!length) continue;
    names[String.fromCharCode(...HEAPU8.subarray(namePtr, namePtr + length))] = bit;
    if (bit > cpus) gpus |= bit;
  }
  wasmModule._free(namePtr);
  Capability = Object.freeze({ ...names, cpus, gpus, any });

  setConversionFunctions({
    f16ToF32: (bits) => toF32(bits, DType.F16),
    f32ToF16: (value) => f32To(value, DType.F16),
    bf16ToF32: (bits) => toF32(bits, DType.BF16),
    f32ToBF16: (value) => f32To(value, DType.BF16),
    e4m3ToF32: (bits) => toF32(bits, DType.E4M3),
    f32ToE4M3: (value) => f32To(value, DType.E4M3),
    e5m2ToF32: (bits) => toF32(bits, DType.E5M2),
    f32ToE5M2: (value) => f32To(value, DType.E5M2),
  });
}

/** How the C kernels write a scalar result. */
type ResultType = 'f32' | 'f64' | 'i32' | 'u32';

/** The dtype of a tensor or a TypedArray. */
function detectDType(input: TensorBase | any): DType {
  if (input instanceof TensorBase) return input.dtype;
  if (input instanceof F64Array) return DType.F64;
  if (input instanceof F32Array) return DType.F32;
  if (input instanceof I8Array) return DType.I8;
  // E4M3Array, E5M2Array and U1x8Array extend U8Array, so they are told apart first
  switch (input.constructor.name) {
    case 'F16Array': return DType.F16;
    case 'BF16Array': return DType.BF16;
    case 'E4M3Array': return DType.E4M3;
    case 'E5M2Array': return DType.E5M2;
    case 'U1x8Array': return DType.U1;
  }
  if (input instanceof U8Array) return DType.U8;
  throw new Error(`Unsupported array type: ${input.constructor.name}`);
}

/** The type of a scalar `metric`: dot products widen, and integer squared distances stay U32. */
function resultTypeOf(metric: string, dtype: DType): ResultType {
  switch (dtype) {
    case DType.F64: case DType.F32: return 'f64';
    case DType.I8: case DType.I4: if (metric === 'dot') return 'i32'; break;
    case DType.U8: case DType.U4: case DType.U1: if (metric === 'dot') return 'u32'; break;
    default: return 'f32';
  }
  return metric === 'sqeuclidean' ? 'u32' : 'f32';
}

/** The bytes at an offset of `buffer`, read from the current heap when it was ever the heap's. */
function viewBytes(buffer: ArrayBuffer, byteOffset: number, byteLength: number): U8Array {
  return heapBuffers.has(buffer)
    ? HEAPU8.subarray(byteOffset, byteOffset + byteLength)
    : new U8Array(buffer, byteOffset, byteLength);
}

/** Allocate WASM memory and copy the data into it, returning a number byte-offset from
 *  Emscripten-wrapped `_malloc`. */
function allocAndCopy(buffer: ArrayBuffer, byteOffset: number, byteLength: number): number {
  const ptr = allocate(byteLength);
  const source = viewBytes(buffer, byteOffset, byteLength);
  HEAPU8.set(source, ptr);
  return ptr;
}

/** Read result from WASM heap. ptr is a number byte-offset. */
function readResult(ptr: number, resultType: ResultType): number {
  switch (resultType) {
    case 'f64': return HEAPF64[ptr / 8];
    case 'f32': return HEAPF32[ptr / 4];
    case 'i32': return HEAP32[ptr / 4];
    case 'u32': return HEAPU32[ptr / 4];
  }
}

/** Runs a pairwise kernel, without a copy of the inputs already on the WASM heap. */
function pairwise(metric: string, dtype: DType, resultType: ResultType, a: TensorBase | any, b: TensorBase | any): number {
  const module = requireModule();
  if (a.length !== b.length) throw new Error(`Array length mismatch: ${a.length} !== ${b.length}`);
  const kernel = requireKernel(`_nk_${metric}_${dtypeName(dtype)}_best`);
  const dimensions = a.length * dimensionsPerValue(dtype);
  const isOnHeapA = heapBuffers.has(a.buffer), isOnHeapB = heapBuffers.has(b.buffer);
  // Both offsets are read before a copy can grow the heap, which zeroes those of its TypedArrays
  let aOff: number = isOnHeapA ? a.byteOffset : 0, bOff: number = isOnHeapB ? b.byteOffset : 0;
  try {
    if (!isOnHeapA) aOff = allocAndCopy(a.buffer, a.byteOffset, a.byteLength);
    if (!isOnHeapB) bOff = allocAndCopy(b.buffer, b.byteOffset, b.byteLength);
    checkStatus(kernel(toWASMWord(aOff), toWASMWord(bOff), toWASMWord(dimensions), toWASMWord(resultPtr), cpus, toWASMWord(0)));
    return readResult(resultPtr, resultType);
  } finally {
    // _free is Emscripten-wrapped: always takes number
    if (!isOnHeapA) module._free(aOff);
    if (!isOnHeapB) module._free(bOff);
  }
}

/** Runs a pairwise kernel of the dtype both inputs share. */
function distance(metric: string, a: TensorBase | any, b: TensorBase | any): number {
  const dtype = detectDType(a);
  if (dtype !== detectDType(b)) throw new TypeError('Input arrays must have the same dtype');
  return pairwise(metric, dtype, resultTypeOf(metric, dtype), a, b);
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

/**
 *  Computes the bitwise Hamming distance between two vectors.
 *
 *  Both vectors are treated as bit-packed, u1 dtype, where each byte holds 8 bits.
 *
 *  @param a - The first bit-packed vector, as U8Array, U1x8Array, or TensorBase.
 *  @param b - The second bit-packed vector, matching the length of `a`.
 *  @returns The Hamming distance, the number of differing bits, between `a` and `b`.
 */
export function hamming(a: TensorBase | U8Array | any, b: TensorBase | U8Array | any): number {
  return pairwise('hamming', DType.U1, 'u32', a, b);
}

/**
 *  Computes the bitwise Jaccard distance between two vectors.
 *
 *  Both vectors are treated as bit-packed, u1 dtype, where each byte holds 8 bits.
 *
 *  @param a - The first bit-packed vector, as U8Array, U1x8Array, or TensorBase.
 *  @param b - The second bit-packed vector, matching the length of `a`.
 *  @returns The Jaccard distance, 1 minus the Jaccard similarity, between `a` and `b`.
 */
export function jaccard(a: TensorBase | U8Array | any, b: TensorBase | U8Array | any): number {
  return pairwise('jaccard', DType.U1, 'f32', a, b);
}

/**
 *  Computes the Kullback-Leibler divergence between two probability distributions.
 *
 *  Both vectors must represent valid probability distributions, non-negative and summing to 1.
 *
 *  @param a - The first probability distribution, as F32Array, F64Array, or TensorBase.
 *  @param b - The second probability distribution, matching the type and length of `a`.
 *  @returns The Kullback-Leibler divergence KL(a || b) = Σ a[i] · log(a[i] / b[i]).
 */
export function kullbackleibler(a: TensorBase | F64Array | F32Array, b: TensorBase | F64Array | F32Array): number {
  return distance('kullbackleibler', a, b);
}

/**
 *  Computes the Jensen-Shannon distance between two probability distributions.
 *
 *  Both vectors must represent valid probability distributions, non-negative and summing to 1.
 *  Jensen-Shannon is the square root of the symmetrized KL divergence:
 *  d_JS(a, b) = √(0.5 × (KL(a‖m) + KL(b‖m))), where m = (a + b) / 2.
 *
 *  @param a - The first probability distribution, as F32Array, F64Array, or TensorBase.
 *  @param b - The second probability distribution, matching the type and length of `a`.
 *  @returns The Jensen-Shannon distance between `a` and `b`.
 */
export function jensenshannon(a: TensorBase | F64Array | F32Array, b: TensorBase | F64Array | F32Array): number {
  return distance('jensenshannon', a, b);
}

/** Which runtime a device belongs to, as the `nk_<kind>_*` C functions name it. */
export type DeviceKind = 'cpu' | 'cuda' | 'rocm' | 'metal';

/** One device NumKong can run kernels on. A WebAssembly module has only the host CPU: every GPU
 *  kind counts none, and the constructor refuses them. */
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

  /** How many devices of `kind` the module sees: one CPU, and zero of every GPU kind. */
  static countDevices(kind: DeviceKind): number {
    return kind === 'cpu' ? 1 : 0;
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

/** Where a call runs. A WebAssembly module runs it on the calling thread, whatever the count. */
export class Stream {
  private constructor(readonly threads: number) {}

  /**
   *  A CPU stream over the most threads a call may use.
   *  @param threads - How many, where 0 is every core the module runs on, one.
   */
  static cpu(threads: number = 0): Stream {
    if (threads >>> 0 !== threads) throw new RangeError(`Invalid thread count: ${threads}`);
    return new Stream(threads || 1);
  }
}

/** Lowercase capability names, like `v128` or `ampere`, mapped to their bits, and the `cpus`,
 *  `gpus` and `any` groups to theirs, by {@link initWASM}. */
export let Capability: Readonly<Record<string, bigint>>;

/** `FinalizationRegistry` for {@link DotsPackedMatrix} cleanup, from ES2021 and Node 14. */
declare class FinalizationRegistry<T> { constructor(callback: (value: T) => void); register(target: object, value: T, token: object): void; unregister(token: object): void; }
let packedRegistry: FinalizationRegistry<number> | null = null;

/** Packed matrix on the WASM heap, read there by the kernels without a copy. It keeps a heap
 *  offset, as growing the module's memory detaches every view of it. */
export class DotsPackedMatrix {
  /** Heap offset of the pack, zero once `dispose()` freed it. */
  private heapPointer: number;

  readonly byteLength: number;

  /**
   *  @param pack - The bytes of an earlier pack to copy in, or a byte count to allocate.
   *  @param dtype - Element dtype of the packed matrix.
   */
  constructor(pack: ArrayBuffer | number, readonly dtype: DType) {
    this.byteLength = typeof pack === 'number' ? pack : pack.byteLength;
    if (this.byteLength < 64) throw new RangeError('Packed buffer is shorter than its header');
    this.heapPointer = typeof pack === 'number' ? allocate(pack) : allocAndCopy(pack, 0, pack.byteLength);
    if (!packedRegistry && typeof FinalizationRegistry !== 'undefined') {
      packedRegistry = new FinalizationRegistry((pointer: number) => {
        if (Module) Module._free(pointer);
      });
    }
    packedRegistry?.register(this, this.heapPointer, this);
  }

  /**
   *  Packs a Matrix for use with packed GEMM-like operations, such as `dotsPacked`.
   *  @param matrix - The matrix to pack, __[rows,columns]__ shaped.
   *  @param options - Optional CPU `stream` whose threads share the call.
   *  @returns The packed matrix, sized via `dotsPackSize`.
   */
  static from(matrix: Matrix, options?: { stream?: Stream }): DotsPackedMatrix {
    const packed = new DotsPackedMatrix(dotsPackSize(matrix.rows, matrix.columns, matrix.dtype), matrix.dtype);
    try {
      packed.assign(matrix, options);
    } catch (error) {
      packed.dispose();
      throw error;
    }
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
    const packed = new DotsPackedMatrix(dotsPackSize(matrix.columns, matrix.rows, matrix.dtype), matrix.dtype);
    try {
      packed.assignTransposed(matrix, options);
    } catch (error) {
      packed.dispose();
      throw error;
    }
    return packed;
  }

  /**
   *  Packs another Matrix into this pack's buffer, which stays where it is.
   *  @param matrix - The matrix to pack, __[rows,columns]__ shaped, of this pack's dtype.
   *  @param options - Optional CPU `stream` whose threads share the call.
   *  @throws A `RangeError` when its pack is longer than the buffer.
   */
  assign(matrix: Matrix, options?: { stream?: Stream }): void {
    wasmPack('dots_pack', matrix, matrix.rows, matrix.columns, this);
  }

  /**
   *  Packs the transpose of another Matrix into this pack's buffer, as `fromTransposed` packs.
   *  @param matrix - The matrix whose transpose to pack, __[depth,columns]__ shaped, of this pack's
   *      dtype.
   *  @param options - Optional CPU `stream` whose threads share the call.
   *  @throws A `RangeError` when its pack is longer than the buffer.
   */
  assignTransposed(matrix: Matrix, options?: { stream?: Stream }): void {
    wasmPack('dots_pack_transposed', matrix, matrix.columns, matrix.rows, this);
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
    return `DotsPackedMatrix(${dtypeName(this.dtype)})`;
  }
}

/** Heap offset of a pack, or throws once it is disposed. */
function packedPointer(packed: DotsPackedMatrix): number {
  const pointer = packed['heapPointer'];
  if (!pointer) throw new Error('Packed matrix is disposed');
  return pointer;
}

/** Allocate WASM heap, copy matrix data, return pointer. Caller must free. */
function allocAndCopyMatrix(matrix: Matrix): number {
  const byteLength = matrix.rows * matrix.rowStride;
  return allocAndCopy(matrix.buffer, matrix.byteOffset, byteLength);
}

/**
 *  Queries the packed buffer's byte count for a matrix with the given __[columns,depth]__ and
 *  dtype, matching what `DotsPackedMatrix.from` allocates.
 *  @param columns - Number of vectors being packed, the matrix rows.
 *  @param depth - Dimensionality per vector, the matrix columns.
 *  @param dtype - Element dtype of the source matrix.
 *  @returns The byte count of the packed buffer.
 */
export function dotsPackSize(columns: number, depth: number, dtype: DType): number {
  const module = requireModule();

  const kernel = requireKernel(`_nk_dots_pack_size_${dtypeName(dtype)}_best`);
  // The record holds a host and a device shape of three words each
  const packSizePtr = allocate(6 * wasmWordBytes);
  try {
    checkStatus(kernel(toWASMWord(columns), toWASMWord(depth), toWASMWord(packSizePtr), cpus));
    return readWASMWord(packSizePtr + 3 * wasmWordBytes);
  } finally {
    module._free(packSizePtr);
  }
}

/** Reads a packed matrix's __[columns,depth]__ back from its self-describing header. */
function dotsPackedShape(packed: DotsPackedMatrix): DotsPackedShape {
  const module = requireModule();

  const kernel = requireKernel(`_nk_dots_packed_shape_${dtypeName(packed.dtype)}_best`);

  const pointer = packedPointer(packed);
  const outPtr = allocate(2 * wasmWordBytes);
  try {
    checkStatus(kernel(toWASMWord(pointer), toWASMWord(outPtr), toWASMWord(outPtr + wasmWordBytes), cpus, toWASMWord(0)));
    return { columns: readWASMWord(outPtr), depth: readWASMWord(outPtr + wasmWordBytes) };
  } finally {
    module._free(outPtr);
  }
}

/** Packs `matrix` through `_nk_<packPrefix>_<dtype>_best` as `columns` vectors of `depth`, into
 *  `packed`. */
function wasmPack(packPrefix: string, matrix: Matrix, columns: number, depth: number, packed: DotsPackedMatrix): void {
  const module = requireModule();

  if (matrix.dtype !== packed.dtype) throw new TypeError(`Expected a ${dtypeName(packed.dtype)} Matrix`);
  if (packed.byteLength < dotsPackSize(columns, depth, matrix.dtype))
    throw new RangeError('Packed buffer is too short');
  const kernel = requireKernel(`_nk_${packPrefix}_${dtypeName(matrix.dtype)}_best`);

  const pointer = packedPointer(packed);
  let matrixPtr = 0;

  try {
    matrixPtr = allocAndCopyMatrix(matrix);
    checkStatus(kernel(
      toWASMWord(matrixPtr),
      toWASMWord(columns), toWASMWord(depth),
      toWASMWord(matrix.rowStride),
      toWASMWord(pointer),
      toWASMWord(0), toWASMWord(columns),
      cpus, toWASMWord(0),
    ));
  } finally {
    module._free(matrixPtr);
  }
}

function wasmPackedOperation(metricPrefix: string, family: KernelFamily, a: Matrix, packed: DotsPackedMatrix, out?: Matrix): Matrix {
  const module = requireModule();

  const outDType = kernelOutputDType(family, a.dtype);
  out ??= new Matrix(a.rows, packed.shape.columns, outDType);
  if (packed.dtype !== a.dtype || out.dtype !== outDType || out.rows !== a.rows)
    throw new Error('Incompatible packed matrix dtype or output shape');
  if (packed.byteLength < dotsPackSize(out.columns, a.columns, packed.dtype))
    throw new RangeError('Packed buffer is too short');

  const kernel = requireKernel(`_nk_${metricPrefix}_${dtypeName(a.dtype)}_best`);

  const pointer = packedPointer(packed);
  const resultByteLength = out.rows * out.rowStride;
  let aPtr = 0, resultPtr = 0;

  try {
    aPtr = allocAndCopyMatrix(a);
    // Copied in, as the kernels leave the padding and the rows out of range untouched
    resultPtr = allocAndCopyMatrix(out);
    checkStatus(kernel(
      toWASMWord(aPtr), toWASMWord(pointer), toWASMWord(resultPtr),
      toWASMWord(a.rows), toWASMWord(out.columns), toWASMWord(a.columns),
      toWASMWord(a.rowStride), toWASMWord(out.rowStride),
      toWASMWord(0), toWASMWord(0), // workspace, workspace_bytes: the CPU path takes no scratch
      cpus, toWASMWord(0),
    ));

    // Copy result back
    viewBytes(out.buffer, out.byteOffset, resultByteLength)
      .set(HEAPU8.subarray(resultPtr, resultPtr + resultByteLength));
  } finally {
    module._free(aPtr);
    module._free(resultPtr);
  }

  return out;
}

function wasmSymmetricOperation(metricPrefix: string, family: KernelFamily, vectors: Matrix, out?: Matrix, rowsBegin = 0, rowsEnd?: number): Matrix {
  const module = requireModule();

  const resolvedRowsEnd = rowsEnd ?? vectors.rows;
  const outDType = kernelOutputDType(family, vectors.dtype);
  out ??= new Matrix(vectors.rows, vectors.rows, outDType);
  requireMatrix(out, outDType, vectors.rows, vectors.rows);

  const kernel = requireKernel(`_nk_${metricPrefix}_${dtypeName(vectors.dtype)}_best`);

  const resultByteLength = out.rows * out.rowStride;
  let vectorsPtr = 0, resultPtr = 0;

  try {
    vectorsPtr = allocAndCopyMatrix(vectors);
    // Copied in, as the kernels leave the padding and the rows out of range untouched
    resultPtr = allocAndCopyMatrix(out);
    checkStatus(kernel(
      toWASMWord(vectorsPtr),
      toWASMWord(vectors.rows), toWASMWord(vectors.columns),
      toWASMWord(vectors.rowStride),
      toWASMWord(resultPtr), toWASMWord(out.rowStride),
      toWASMWord(rowsBegin), toWASMWord(resolvedRowsEnd),
      toWASMWord(0), toWASMWord(0), // workspace, workspace_bytes: the CPU path takes no scratch
      cpus, toWASMWord(0),
    ));

    // Copy result back
    viewBytes(out.buffer, out.byteOffset, resultByteLength)
      .set(HEAPU8.subarray(resultPtr, resultPtr + resultByteLength));
  } finally {
    module._free(vectorsPtr);
    module._free(resultPtr);
  }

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
  return wasmPackedOperation('dots_packed', 'dots', a, packed, out);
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
  const module = requireModule();
  const { columns: depth, depth: columns } = bTransposed.shape;
  if (a.dtype !== bTransposed.dtype || a.columns !== depth) {
    throw new Error(`a must have the dtype and ${depth} columns of the transposed pack`);
  }
  requireMatrix(cGradient, DType.F32, a.rows, columns);
  const dtypeStr = dtypeName(a.dtype);
  const dotsFn = requireKernel(`_nk_dots_packed_${dtypeStr}_best`);
  const gradientsFn = requireKernel(`_nk_dots_packed_gradients_${dtypeStr}_best`);
  const workspaceFn = requireKernel(`_nk_dots_packed_gradients_workspace_${dtypeStr}_best`);
  const aGradient = out?.aGradient ?? new Matrix(a.rows, depth, DType.F32);
  const bGradient = out?.bGradient ?? new Matrix(columns, depth, DType.F32);
  requireMatrix(aGradient, DType.F32, a.rows, depth);
  requireMatrix(bGradient, DType.F32, columns, depth);
  const rows = a.rows;
  const narrowedStride = columns * a.bytesPerElement, outputRowBytes = depth * 4;

  const packedPtr = packedPointer(bTransposed);
  const owned: number[] = [];
  const own = (pointer: number): number => { owned.push(pointer); return pointer; };
  try {
    const aPtr = own(allocAndCopyMatrix(a));
    const cGradientPtr = own(allocAndCopyMatrix(cGradient));
    const narrowedPtr = own(allocate(rows * narrowedStride));
    const aGradientPtr = own(allocate(rows * outputRowBytes));
    const bGradientPtr = own(allocate(columns * outputRowBytes));
    // An `nk_workspace_t` of a host and a device shape, three `nk_size_t` each.
    const workspaceRecordPtr = own(allocate(6 * wasmWordBytes));
    for (let row = 0; row < rows; ++row)
      checkStatus(module._nk_cast_best(
        toWASMWord(cGradientPtr + row * cGradient.rowStride), DType.F32,
        toWASMWord(narrowedPtr + row * narrowedStride), a.dtype,
        toWASMWord(columns), cpus, toWASMWord(0),
      ));
    checkStatus(dotsFn(
      toWASMWord(narrowedPtr), toWASMWord(packedPtr), toWASMWord(aGradientPtr),
      toWASMWord(rows), toWASMWord(depth), toWASMWord(columns),
      toWASMWord(narrowedStride), toWASMWord(outputRowBytes),
      toWASMWord(0), toWASMWord(0), // workspace, workspace_bytes: the CPU path takes no scratch
      cpus, toWASMWord(0),
    ));
    checkStatus(workspaceFn(
      toWASMWord(rows), toWASMWord(columns), toWASMWord(depth), toWASMWord(workspaceRecordPtr), cpus, toWASMWord(0),
    ));
    const workspaceBytes = readWASMWord(workspaceRecordPtr + 3 * wasmWordBytes), workspaceAlignment = 64;
    const workspacePtr = workspaceBytes
      ? Math.ceil(own(allocate(workspaceBytes + workspaceAlignment - 1)) / workspaceAlignment) * workspaceAlignment
      : 0;
    checkStatus(gradientsFn(
      toWASMWord(cGradientPtr), toWASMWord(aPtr), toWASMWord(bGradientPtr),
      toWASMWord(rows), toWASMWord(columns), toWASMWord(depth),
      toWASMWord(cGradient.rowStride), toWASMWord(a.rowStride), toWASMWord(outputRowBytes),
      toWASMWord(workspacePtr), toWASMWord(workspaceBytes),
      cpus, toWASMWord(0),
    ));
    for (const [target, sourcePtr, count] of [[aGradient, aGradientPtr, rows], [bGradient, bGradientPtr, columns]] as const)
      for (let row = 0; row < count; ++row)
        viewBytes(target.buffer, target.byteOffset + row * target.rowStride, outputRowBytes)
          .set(HEAPU8.subarray(sourcePtr + row * outputRowBytes, sourcePtr + (row + 1) * outputRowBytes));
  } finally {
    for (const pointer of owned) module._free(pointer);
  }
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
  return wasmPackedOperation('angulars_packed', 'angulars', a, packed, out);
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
  return wasmPackedOperation('euclideans_packed', 'euclideans', a, packed, out);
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
  return wasmSymmetricOperation('dots_symmetric', 'dots', vectors, out, options?.rowsBegin ?? 0, options?.rowsEnd);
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
  return wasmSymmetricOperation('angulars_symmetric', 'angulars', vectors, out, options?.rowsBegin ?? 0, options?.rowsEnd);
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
  return wasmSymmetricOperation('euclideans_symmetric', 'euclideans', vectors, out, options?.rowsBegin ?? 0, options?.rowsEnd);
}
