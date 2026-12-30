/**
 *  @file javascript/numkong-browser-extended.ts
 *  @author Ash Vardanian
 *  @date October 31, 2026
 *  @brief Browser ESM entry point for the extended NumKong WASM module, with Memory64, threads and
 *      Relaxed SIMD.
 *
 *  An opt-in twin of `numkong/wasm`: it loads `wasm64-v128relaxed` on import through a top-level
 *  await, where the engine validates Memory64 and Relaxed SIMD and the page can share memory, and
 *  throws otherwise, so a caller can fall back to `numkong/wasm`.
 *
 *  @example
 *  ```js
 *  const numkong = await import('numkong/wasm-extended').catch(() => import('numkong/wasm'));
 *  ```
 *
 *  @packageDocumentation
 */

export {
    TensorBase, VectorBase, VectorView, Vector,
    MatrixBase, Matrix, DotsPackedShape,
    DType, TypedArray, KernelFamily, MissingKernelError,
    dtypeName, kernelOutputDType,
    F64Array, F32Array, F16Array, BF16Array, E4M3Array, E5M2Array,
    I32Array, I8Array, U32Array, U16Array, U8Array, U1x8Array,
    isF16Array, isBF16Array, isE4M3Array, isE5M2Array, isU1x8Array,
} from './types.js';

import { initWASM } from './numkong-wasm.js';
export {
    dot, euclidean, sqeuclidean, angular,
    hamming, jaccard, kullbackleibler, jensenshannon,
    Device, Capability, Stream,
    DotsPackedMatrix, dotsPackSize,
    dotsPacked, dotsPackedGradients, angularsPacked, euclideansPacked,
    dotsSymmetric, angularsSymmetric, euclideansSymmetric,
} from './numkong-wasm.js';
export type { DeviceKind } from './numkong-wasm.js';
import { detectWASMExtended } from './wasm-probes.js';

if (!detectWASMExtended())
    throw new Error('The extended NumKong module needs Memory64, Relaxed SIMD and a cross-origin isolated page');

const { default: NumKongModule } = await import('numkong/wasm64-v128relaxed');
initWASM(await NumKongModule());
