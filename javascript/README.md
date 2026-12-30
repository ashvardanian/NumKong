# NumKong for JavaScript

NumKong's JavaScript package provides vector kernels for Node and Bun-style runtimes, targeting the space between handwritten loops over `TypedArray`s and larger tensor frameworks.
It keeps the JS surface intentionally compact: dense distances, dot products, binary metrics, probability divergences, packed GEMM-like matrix multiplication, symmetric Gram matrices, dtype-tagged low-precision storage, typed views, and runtime capability inspection.

## Quickstart

Pass two typed arrays to a kernel and get a plain number back:

```ts
import { dot, F32Array } from "numkong";

const a = new F32Array([1, 2, 3]);
const b = new F32Array([4, 5, 6]);
console.log(dot(a, b)); // 32
```

## Highlights

This SDK is deliberately smaller than Python or Rust.
Its job is to make the hot vector kernels easy to use from modern JavaScript runtimes.

__TypedArray-first API.__
Standard typed arrays work directly, under the scalar names the library exports for them: `F32Array` is `Float32Array`, `F64Array` is `Float64Array`, `I8Array` is `Int8Array`, and `U8Array` is `Uint8Array`.
__DType tags for exotic storage.__
`f16`, `bf16`, fp8, and packed bits stay explicit.
__Owned and borrowed views.__
`Vector`, `VectorView`, and base tensor wrappers preserve dtype metadata.
__Portable runtime story.__
The same package can target native addons and WASM runtimes.
__No fake tensor-framework scope.__
This binding stays centered on the vector families it actually exports.

## Ecosystem Comparison

| Feature                      | NumKong                               | [mathjs][mathjs]                 | [tensorflow.js][tensorflow-js]  |
| :--------------------------- | :------------------------------------ | :------------------------------- | :------------------------------ |
| Operation families           | dots, distances and more ¹            | arithmetic, matrices, statistics | matmul, elementwise, reductions |
| Precision                    | sub-byte to Float64 ²                 | Float64 only                     | Float32 mostly ³                |
| Runtime SIMD dispatch        | per thread ⁴                          | none, pure JS                    | fixed at build time ⁵           |
| Packed matrix, GEMM-like     | `DotsPackedMatrix` and `dotsPacked` ⁶ | `math.multiply`, no packing      | `tf.matMul`, no packing         |
| Symmetric kernels, SYRK-like | `dotsSymmetric` ⁷                     | no duplicate-pair skipping       | no duplicate-pair skipping      |
| WASM fallback                | runs in browsers ⁸                    | pure JS, no native code          | also WebGL and WebGPU           |
| Bundle size                  | small                                 | moderate                         | large                           |

> ¹ Dots, distances, binary, probability, casts, and packed and symmetric kernels.
> ² BFloat16 through sub-byte types widen automatically, and sums are Kahan-compensated.
> ³ No sub-byte types, at standard accuracy.
> ⁴ The best ISA, selected automatically across x86, Arm and RISC-V.
> ⁵ WASM SIMD or WebGL.
> ⁶ Persistent packing, amortized across calls.
> ⁷ The upper triangle only, partitioned by row ranges.
> ⁸ Portable, without the native addon.

[mathjs]: https://github.com/josdejong/mathjs
[tensorflow-js]: https://github.com/tensorflow/tfjs

## Installation

The package targets Node `>= 22`.

```sh
npm install numkong
yarn add numkong
pnpm add numkong
bun add numkong
```

Installing picks the `@numkong/<platform>-<arch>` package with the prebuilt addon.
Where none matches or loads, the install compiles the addon through `cmake-js`, which needs CMake and a C compiler, and `node-gyp-build` loads it.
To build it by hand in a checkout, run `npm install --omit=optional`, so the published addon does not shadow yours, then `npm run prebuild` and `npm run build-js`.
Other native addons that link NumKong use CMake too: `add_subdirectory` or `FetchContent`, then `numkong::static`, as the [C README](../c/README.md) shows.

## Browser and WASM

The npm package includes pre-built WASM modules under `wasm/`, one per SIMD capability and address width: `numkong-wasm32-serial`, `numkong-wasm32-v128`, `numkong-wasm32-v128relaxed`, and `numkong-wasm64-v128relaxed`.
The `numkong/wasm` entry validates two tiny probe modules on import and picks the best wasm32 capability the engine accepts, so Chrome, Firefox, and Node get Relaxed SIMD, Safari and iOS WebKit get strict SIMD128, and an engine without SIMD gets `serial`.
Each module is its own package subpath, like `numkong/wasm32-v128`, so a bundler splits them and the page fetches only the one it runs.
A page without a bundler maps those subpaths itself:

```html
<script type="importmap">
  {
    "imports": {
      "numkong/wasm32-serial": "https://cdn.jsdelivr.net/npm/numkong@8/wasm/numkong-wasm32-serial.js",
      "numkong/wasm32-v128": "https://cdn.jsdelivr.net/npm/numkong@8/wasm/numkong-wasm32-v128.js",
      "numkong/wasm32-v128relaxed": "https://cdn.jsdelivr.net/npm/numkong@8/wasm/numkong-wasm32-v128relaxed.js"
    }
  }
</script>
<script type="module">
  import { dot, euclidean, F32Array } from 'https://cdn.jsdelivr.net/npm/numkong@8/wasm/numkong.js';

  const query = new F32Array([1.0, 2.0, 3.0]);
  const doc = new F32Array([4.0, 5.0, 6.0]);
  console.log(dot(query, doc));          // 32 — SIMD-accelerated, client-side
  console.log(euclidean(query, doc));    // 5.196...
</script>
```

For self-hosted WASM, download the entries and the modules from a [GitHub Release](https://github.com/ashvardanian/NumKong/releases), serve them from one directory, and point the same import map at it.
Each module finds its `.wasm` binary relative to its own URL.

The opt-in `numkong/wasm-extended` entry loads `numkong-wasm64-v128relaxed`, with Memory64, threads and Relaxed SIMD, where the engine validates them and the page is cross-origin isolated, and throws otherwise.
Node runs it from version 24, whose Memory64 takes 64-bit sizes, while the package and the minimal entry keep Node 22 as the floor:

```js
const numkong = await import("numkong/wasm-extended").catch(() => import("numkong/wasm"));
```

Or import the subpath from a bundler or Node.js (without the native addon):

```js
import { dot } from "numkong/wasm";
```

To build the modules in a checkout, the `wasm32_emscripten` preset makes one per `NUMKONG_MARCH`, both into `build_wasm32_emscripten/`, where `npm run build-browser` bundles the loader beside them:

```sh
source ~/emsdk/emsdk_env.sh
cmake --preset wasm32_emscripten && cmake --build --preset wasm32_emscripten
cmake --preset wasm32_emscripten -D NUMKONG_MARCH=v128relaxed && cmake --build --preset wasm32_emscripten
npm run build-js && npm run build-browser
npm run test:wasm:emscripten
```

## Dot Products

Dot products are separate from distances because dtype tagging and low-precision storage matter more here.

```ts
import { dot, F32Array } from "numkong";

const a = new F32Array([1, 2, 3]);
const b = new F32Array([4, 5, 6]);

console.log(dot(a, b));
```

For non-native numeric layouts, pass an explicit `DType` or wrap the storage in a typed NumKong view.

For training, `DotsPackedMatrix.fromTransposed` packs a weight `w` of `y = x @ w.T` straight from `w`, and `dotsPackedGradients` returns both Float32 gradients of that product.

```ts
import { Matrix, DType, DotsPackedMatrix, dotsPackedGradients } from "numkong";

const x = new Matrix(4, 3, DType.BF16);
const w = new Matrix(5, 3, DType.BF16);
const yGradient = new Matrix(4, 5, DType.F32);
const { aGradient, bGradient } = dotsPackedGradients(x, DotsPackedMatrix.fromTransposed(w), yGradient);
```

## Dense Distances

Dense distance entrypoints work directly on the standard numeric `TypedArray` types.

```ts
import { sqeuclidean, euclidean, angular, F32Array } from "numkong";

const a = new F32Array([1, 2, 3]);
const b = new F32Array([4, 5, 6]);

console.log(sqeuclidean(a, b)); // equivalent shape to a manual sum((a[i] - b[i]) ** 2)
console.log(euclidean(a, b));
console.log(angular(a, b));
```

When the storage type is one of the standard JS typed arrays, dtype inference is automatic.
Other formats, like `DType.E4M3` or the packed `DType.I4`, `DType.U4`, `DType.E2M1` and `DType.U1`, take a `U8Array` and the dtype as the third argument natively, and a `VectorView` of that dtype in WASM.

## Set Similarity

Binary metrics operate on packed storage rather than on generic boolean arrays.

```ts
import { toBinary, hamming, jaccard, F32Array } from "numkong";

const a = toBinary(new F32Array([1, -2, 3, -4, 5, -6, 7, -8]));
const b = toBinary(new F32Array([1, 2, -3, -4, 5, 6, -7, -8]));

console.log(hamming(a, b));
console.log(jaccard(a, b));
```

This is a natural model for sign-quantized embeddings and semantic hashes.

## Probability Metrics

Both divergences take two probability distributions of the same length, each summing to one:

```ts
import { kullbackleibler, jensenshannon, F32Array } from "numkong";

const p = new F32Array([0.2, 0.3, 0.5]);
const q = new F32Array([0.1, 0.3, 0.6]);

console.log(kullbackleibler(p, q));
console.log(jensenshannon(p, q));
```

These call the underlying SIMD divergence kernels directly.

## Scalar Types

JavaScript has no built-in `f16`, `bf16`, fp8, or packed-bit numeric model.
NumKong handles that with explicit dtype tags and wrapper arrays.

The supported low-precision types and their bit layouts are:

- `F16Array`: 1 sign + 5 exponent + 10 mantissa bits, 2 bytes per element, range ±65504, supports Inf and NaN
- `BF16Array`: 1 sign + 8 exponent + 7 mantissa bits, 2 bytes per element, full `f32` dynamic range, supports Inf and NaN
- `E4M3Array`: 1 sign + 4 exponent + 3 mantissa bits, 1 byte per element, range ±448, no Inf, NaN is 0x7F only
- `E5M2Array`: 1 sign + 5 exponent + 2 mantissa bits, 1 byte per element, range ±57344, supports Inf and NaN
- `U1x8Array`: packed bits in bytes, 8 elements per byte

Use `.byteLength` for the exact payload size.

```ts
import { F16Array, E4M3Array, DType, dot, angular } from "numkong";

const a16 = new F16Array([1, 2, 3]);
const b16 = new F16Array([4, 5, 6]);
console.log(dot(a16, b16, DType.F16));
console.log(a16.byteLength);

const a8 = new E4M3Array([1, 2, 3]);
const b8 = new E4M3Array([4, 5, 6]);
console.log(angular(a8, b8, DType.E4M3));
console.log(a8.byteLength);
```

If the underlying storage is a raw `U16Array` or `U8Array`, JS itself cannot know whether those bytes mean integers, `f16`, `bf16`, mini-floats, or packed bits.
That is exactly when the `DType` tag becomes mandatory.
`cast` converts many values between all supported types, naming both sides by their dtype string:

```ts
numkong.cast(f32Source, DType.F32, bf16Dest, DType.BF16);
numkong.cast(f32Source, DType.F32, e4m3Dest, DType.E4M3);
```

## Tensors and Views

The wrapper hierarchy exists to keep dtype and ownership explicit across addon and WASM boundaries.

- `TensorBase` carries `buffer`, `byteOffset`, and `dtype`
- `VectorBase` adds rank-1 semantics
- `VectorView` is a zero-copy borrowed wrapper over existing memory
- `Vector` owns its `ArrayBuffer`
- `DotsPackedMatrix` holds the `ArrayBuffer` that `DotsPackedMatrix.from` wrote, and its `shape` reads `columns` and `depth` from the header

```ts
import { VectorView, Vector, DType, dot, F32Array, U16Array } from "numkong";

const raw = new U16Array([0x3c00, 0x4000, 0x4200]); // f16 payload, not uint16 values
const view = VectorView.from(raw, DType.F16);

const owned = new Vector(3, DType.F32);
owned.toTypedArray().set(new F32Array([4, 5, 6]));

console.log(dot(view, view));
console.log(dot(owned, owned));
console.log(owned.byteLength);
```

Use `VectorView` when the bytes already live somewhere else.
Use `Vector` when NumKong should own the storage.

Owned `Vector` and `Matrix` are fixed-capacity resizable.
`capacity` reports the allocated element ceiling.
`resize(...)` reshapes within capacity without moving the `ArrayBuffer`, so a `toTypedArray()` result stays valid.
`reserve(elements)` may allocate a new `ArrayBuffer` to grow, which __invalidates__ any `TypedArray` or `row()` handed out earlier.
`clear()` empties the length while keeping capacity.

In WebAssembly a `DotsPackedMatrix` lives on the module's heap instead, and the kernels read it there without a copy.
`dispose()` frees it at once, and later calls with it throw.
`new DotsPackedMatrix(buffer, dtype)` takes the bytes of an earlier pack in both runtimes, copied onto the heap once in WebAssembly.
A WebAssembly call that cannot allocate its heap throws a `RangeError`.

## Runtime Dispatch

Capability detection is explicit, one `Device` at a time:

```ts
import { Capability, Device } from "numkong";

const cpu = Device.cpu;
console.log(cpu.capabilitiesEnabled); // what dispatch runs within
console.log((cpu.capabilitiesEnabled & Capability.haswell) !== 0n);

const metal = new Device("metal", 0); // throws without that GPU
console.log(metal.capabilitiesEnabled & Capability.gpus);
```

`Device.cpu` is the host CPU, and `new Device(kind, ordinal)` any device `Device.countDevices(kind)` counts, with `kind` one of `"cpu"`, `"cuda"`, `"rocm"` or `"metal"`.
`capabilitiesEnabled` is the one you usually want, and derives from two independent axes:

- `capabilitiesDetected`: what the device, like this CPU or WASM host, can execute.
- `capabilitiesCompiled`: what this build contains, from the ISA probes at build time, and on a GPU only the code that device runs.
- `capabilitiesEnabled`: what dispatch runs within, both axes at once, which the library settles as it loads.

`capabilitiesDetected` describes the machine and says nothing about whether a kernel was compiled in, so a prebuild whose ISA probes failed still reports your CPU's full feature set while containing no SIMD kernels at all.
The enabled set always keeps the `serial` fallback, and the binding keeps no mask of its own: every kernel call passes `Capability.cpus`, which the library clamps to the enabled set.
`Capability` maps each lowercase capability name, like `haswell`, `neon`, `v128relaxed` or `ampere`, to its bit, and is built at load from the C library's own names; `cpus`, `gpus` and `any` group them.
`Device.countDevices` answers zero for a GPU kind this machine or build lacks, as a WASM module does for all of them.

The exact bitmask depends on whether you are running the native addon or a WASM runtime.

There is no `configure_thread` call in the JS binding.
Every call runs on the calling thread, unless `DotsPackedMatrix.from`, `assign`, their transposed twins or a packed or symmetric function gets a CPU `stream` in its options.
`Stream.cpu(threads)` shares such a call between that many threads of the native addon, `0` being every core the process may use, while a WebAssembly module runs on one, whatever the count.

```js
import { Stream, DotsPackedMatrix, dotsPacked } from "numkong";

const stream = Stream.cpu(8);
const products = dotsPacked(queries, DotsPackedMatrix.from(documents, { stream }), undefined, { stream });
```

## Native Addon and WASM Runtimes

The top-level package is native-first.
It loads the compiled addon through `node-gyp-build`.

The repository also ships WASM wrappers.
Those are useful for portable or sandboxed environments.
They are not feature-complete replacements for the native SDKs.

Practical guidance:

- Use the native addon for lower host-call latency.
- Use the WASM path when portability matters more than absolute latency.
- Keep your expectations scoped to the vector and matrix-oriented API that this binding actually exports.
