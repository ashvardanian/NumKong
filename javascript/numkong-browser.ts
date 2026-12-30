/**
 *  @file javascript/numkong-browser.ts
 *  @author Ash Vardanian
 *  @date March 20, 2026
 *  @brief Self-contained browser ESM entry point for NumKong WASM.
 *
 *  Auto-initializes the Emscripten module on import through a top-level await, probing the engine
 *  first. Each wasm32 module, `serial`, `v128` or `v128relaxed`, is its own package subpath, so a
 *  bundler splits them and fetches only the one the engine validates.
 *
 *  @example
 *  ```js
 *  import { dot, F32Array } from 'numkong/wasm';
 *  console.log(dot(new F32Array([1, 2, 3]), new F32Array([4, 5, 6])));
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
import { detectWASMCapability, type WASMCapability } from './wasm-probes.js';

/** Literal subpaths, which bundlers and Node resolve through the package `exports`. */
const modules: Record<WASMCapability, () => Promise<{ default: () => Promise<any> }>> = {
    v128relaxed: () => import('numkong/wasm32-v128relaxed'),
    v128: () => import('numkong/wasm32-v128'),
    serial: () => import('numkong/wasm32-serial'),
};

const { default: NumKongModule } = await modules[detectWASMCapability()]();
initWASM(await NumKongModule());
