//! Elementwise operations — slice traits and tensor-shaped wrappers.
//!
//! This module provides:
//!
//! - Slice-level traits:
//!   - [`EachScale`]: Linear scaling (alpha * x + beta)
//!   - [`EachSum`]: Elementwise addition of two vectors
//!   - [`EachBlend`]: Weighted blend of two vectors
//!   - [`EachFma`]: Fused multiply-add (a * alpha + b * beta)
//!   - [`EachSwiGlu`], [`EachRmsNorm`] and [`EachRmsCast`]: Fused activations and normalizations
//!   - Every verb's `_on` twin, queued on the stream of a [`crate::Scope`]
//! - Tensor-shaped extension traits, auto-implemented on every [`crate::tensor::TensorRef`]:
//!   - [`ScaleOps`], [`SumOps`], [`BlendOps`], [`FmaOps`]: Tensor wrappers around the slice traits
//!   - [`AllCloseOps`]: Tolerance-based equality for any [`crate::tensor::TensorRef`]
//!
//! # In-Place vs Allocating Semantics
//!
//! Every operation in this module is __allocation-free__: the caller provides both the input slices
//! and a pre-sized output buffer. The kernels never grow a `Vec` internally, never return a new
//! allocation, and never call into the allocator, ideal for warm inner loops and `no_std` contexts.
//!
//! Because the output buffer is always a separate `&mut [Self]`, a caller wanting an in-place
//! update must alias the output to one of the inputs explicitly, for example by passing the same
//! slot for both, as below:
//!
//! ```ignore
//! // Functionally equivalent to `x *= 2.0`.
//! f32::each_scale(&x.clone(), 2.0, 0.0, &mut x).unwrap();
//! ```
//!
//! # Stride Support
//!
//! Inputs are read contiguously in memory. For strided access, `slice::chunks_by`, `step_by`, or a
//! caller-side reshape is the right tool — this module keeps the fast-path API simple and lets the
//! SIMD kernels assume packed layout. See the strided variants in [`reduce`](crate::reduce) when
//! non-unit stride is needed.
//!
//! # Example
//!
//! ```
//! use numkong::EachScale;
//! let input = [1.0_f32, 2.0, 3.0, 4.0];
//! let mut output = [0.0_f32; 4];
//! // Compute output[i] = 2.0 * input[i] + 0.5
//! f32::each_scale(&input, 2.0, 0.5, &mut output).unwrap();
//! let expected = [2.5_f32, 4.5, 6.5, 8.5];
//! assert!(output.iter().zip(expected).all(|(found, wanted)| (found - wanted).abs() < 1e-5));
//! ```
//!
//! File: rust/each.rs
//! Author: Ash Vardanian
//! Date: March 8, 2026

use core::{
    ffi::c_void,
    ops::{Add, Mul},
    ptr::null_mut,
};

use crate::{
    capabilities::{
        Capabilities, CpuStream, Scope, Status, StatusCode, Stream, Vendor, nk_capability_t, nk_size_t, nk_status_t,
    },
    tensor::{Allocator, Error, Tensor, TensorMut, TensorRef, check_len},
    types::{StorageElement, bf16, bf16c, e2m3, e3m2, e4m3, e5m2, f16, f16c, f32c, f64c},
};

#[link(name = "numkong")]
unsafe extern "C" {
    // Elementwise operations
    fn nk_each_scale_f64_best(
        a: *const f64,
        n: nk_size_t,
        alpha: *const f64,
        beta: *const f64,
        result: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_f32_best(
        a: *const f32,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_f16_best(
        a: *const f16,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut f16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_bf16_best(
        a: *const bf16,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut bf16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_i8_best(
        a: *const i8,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut i8,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_u8_best(
        a: *const u8,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut u8,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_i16_best(
        a: *const i16,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut i16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_u16_best(
        a: *const u16,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut u16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_i32_best(
        a: *const i32,
        n: nk_size_t,
        alpha: *const f64,
        beta: *const f64,
        result: *mut i32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_u32_best(
        a: *const u32,
        n: nk_size_t,
        alpha: *const f64,
        beta: *const f64,
        result: *mut u32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_i64_best(
        a: *const i64,
        n: nk_size_t,
        alpha: *const f64,
        beta: *const f64,
        result: *mut i64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_u64_best(
        a: *const u64,
        n: nk_size_t,
        alpha: *const f64,
        beta: *const f64,
        result: *mut u64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_e4m3_best(
        a: *const e4m3,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut e4m3,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_e5m2_best(
        a: *const e5m2,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut e5m2,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_e2m3_best(
        a: *const e2m3,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut e2m3,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_e3m2_best(
        a: *const e3m2,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut e3m2,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_each_sum_f64_best(
        a: *const f64,
        b: *const f64,
        n: nk_size_t,
        result: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_sum_f32_best(
        a: *const f32,
        b: *const f32,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_sum_f16_best(
        a: *const f16,
        b: *const f16,
        n: nk_size_t,
        result: *mut f16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_sum_bf16_best(
        a: *const bf16,
        b: *const bf16,
        n: nk_size_t,
        result: *mut bf16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_sum_i8_best(
        a: *const i8,
        b: *const i8,
        n: nk_size_t,
        result: *mut i8,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_sum_u8_best(
        a: *const u8,
        b: *const u8,
        n: nk_size_t,
        result: *mut u8,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_sum_i16_best(
        a: *const i16,
        b: *const i16,
        n: nk_size_t,
        result: *mut i16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_sum_u16_best(
        a: *const u16,
        b: *const u16,
        n: nk_size_t,
        result: *mut u16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_sum_i32_best(
        a: *const i32,
        b: *const i32,
        n: nk_size_t,
        result: *mut i32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_sum_u32_best(
        a: *const u32,
        b: *const u32,
        n: nk_size_t,
        result: *mut u32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_sum_i64_best(
        a: *const i64,
        b: *const i64,
        n: nk_size_t,
        result: *mut i64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_sum_u64_best(
        a: *const u64,
        b: *const u64,
        n: nk_size_t,
        result: *mut u64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_sum_e4m3_best(
        a: *const e4m3,
        b: *const e4m3,
        n: nk_size_t,
        result: *mut e4m3,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_sum_e5m2_best(
        a: *const e5m2,
        b: *const e5m2,
        n: nk_size_t,
        result: *mut e5m2,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_sum_e2m3_best(
        a: *const e2m3,
        b: *const e2m3,
        n: nk_size_t,
        result: *mut e2m3,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_sum_e3m2_best(
        a: *const e3m2,
        b: *const e3m2,
        n: nk_size_t,
        result: *mut e3m2,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_each_blend_f64_best(
        a: *const f64,
        b: *const f64,
        n: nk_size_t,
        alpha: *const f64,
        beta: *const f64,
        result: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_f32_best(
        a: *const f32,
        b: *const f32,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_f16_best(
        a: *const f16,
        b: *const f16,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut f16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_bf16_best(
        a: *const bf16,
        b: *const bf16,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut bf16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_i8_best(
        a: *const i8,
        b: *const i8,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut i8,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_u8_best(
        a: *const u8,
        b: *const u8,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut u8,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_i16_best(
        a: *const i16,
        b: *const i16,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut i16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_u16_best(
        a: *const u16,
        b: *const u16,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut u16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_i32_best(
        a: *const i32,
        b: *const i32,
        n: nk_size_t,
        alpha: *const f64,
        beta: *const f64,
        result: *mut i32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_u32_best(
        a: *const u32,
        b: *const u32,
        n: nk_size_t,
        alpha: *const f64,
        beta: *const f64,
        result: *mut u32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_i64_best(
        a: *const i64,
        b: *const i64,
        n: nk_size_t,
        alpha: *const f64,
        beta: *const f64,
        result: *mut i64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_u64_best(
        a: *const u64,
        b: *const u64,
        n: nk_size_t,
        alpha: *const f64,
        beta: *const f64,
        result: *mut u64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_e4m3_best(
        a: *const e4m3,
        b: *const e4m3,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut e4m3,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_e5m2_best(
        a: *const e5m2,
        b: *const e5m2,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut e5m2,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_e2m3_best(
        a: *const e2m3,
        b: *const e2m3,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut e2m3,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_e3m2_best(
        a: *const e3m2,
        b: *const e3m2,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut e3m2,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_each_fma_f64_best(
        a: *const f64,
        b: *const f64,
        c: *const f64,
        n: nk_size_t,
        alpha: *const f64,
        beta: *const f64,
        result: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_f32_best(
        a: *const f32,
        b: *const f32,
        c: *const f32,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_f16_best(
        a: *const f16,
        b: *const f16,
        c: *const f16,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut f16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_bf16_best(
        a: *const bf16,
        b: *const bf16,
        c: *const bf16,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut bf16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_i8_best(
        a: *const i8,
        b: *const i8,
        c: *const i8,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut i8,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_u8_best(
        a: *const u8,
        b: *const u8,
        c: *const u8,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut u8,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_e4m3_best(
        a: *const e4m3,
        b: *const e4m3,
        c: *const e4m3,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut e4m3,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_e5m2_best(
        a: *const e5m2,
        b: *const e5m2,
        c: *const e5m2,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut e5m2,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_e2m3_best(
        a: *const e2m3,
        b: *const e2m3,
        c: *const e2m3,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut e2m3,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_e3m2_best(
        a: *const e3m2,
        b: *const e3m2,
        c: *const e3m2,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        result: *mut e3m2,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_i16_best(
        a: *const i16,
        b: *const i16,
        c: *const i16,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        r: *mut i16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_u16_best(
        a: *const u16,
        b: *const u16,
        c: *const u16,
        n: nk_size_t,
        alpha: *const f32,
        beta: *const f32,
        r: *mut u16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_i32_best(
        a: *const i32,
        b: *const i32,
        c: *const i32,
        n: nk_size_t,
        alpha: *const f64,
        beta: *const f64,
        r: *mut i32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_u32_best(
        a: *const u32,
        b: *const u32,
        c: *const u32,
        n: nk_size_t,
        alpha: *const f64,
        beta: *const f64,
        r: *mut u32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_i64_best(
        a: *const i64,
        b: *const i64,
        c: *const i64,
        n: nk_size_t,
        alpha: *const f64,
        beta: *const f64,
        r: *mut i64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_u64_best(
        a: *const u64,
        b: *const u64,
        c: *const u64,
        n: nk_size_t,
        alpha: *const f64,
        beta: *const f64,
        r: *mut u64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    // Complex elementwise operations — interleaved real/imag layout, n = number of complex pairs
    fn nk_each_sum_f32c_best(
        a: *const f32c,
        b: *const f32c,
        n: nk_size_t,
        result: *mut f32c,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_sum_f64c_best(
        a: *const f64c,
        b: *const f64c,
        n: nk_size_t,
        result: *mut f64c,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_f32c_best(
        a: *const f32c,
        n: nk_size_t,
        alpha: *const f32c,
        beta: *const f32c,
        result: *mut f32c,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_scale_f64c_best(
        a: *const f64c,
        n: nk_size_t,
        alpha: *const f64c,
        beta: *const f64c,
        result: *mut f64c,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_f32c_best(
        a: *const f32c,
        b: *const f32c,
        n: nk_size_t,
        alpha: *const f32c,
        beta: *const f32c,
        result: *mut f32c,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_blend_f64c_best(
        a: *const f64c,
        b: *const f64c,
        n: nk_size_t,
        alpha: *const f64c,
        beta: *const f64c,
        result: *mut f64c,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_f32c_best(
        a: *const f32c,
        b: *const f32c,
        c: *const f32c,
        n: nk_size_t,
        alpha: *const f32c,
        beta: *const f32c,
        result: *mut f32c,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_fma_f64c_best(
        a: *const f64c,
        b: *const f64c,
        c: *const f64c,
        n: nk_size_t,
        alpha: *const f64c,
        beta: *const f64c,
        result: *mut f64c,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_swiglu_f32_best(
        gate: *const f32,
        up: *const f32,
        y: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        gate_stride: nk_size_t,
        up_stride: nk_size_t,
        y_stride: nk_size_t,
        gate_scale: f32,
        output_scale: f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_swiglu_bf16_best(
        gate: *const bf16,
        up: *const bf16,
        y: *mut bf16,
        rows: nk_size_t,
        columns: nk_size_t,
        gate_stride: nk_size_t,
        up_stride: nk_size_t,
        y_stride: nk_size_t,
        gate_scale: f32,
        output_scale: f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_swiglu_e4m3_best(
        gate: *const e4m3,
        up: *const e4m3,
        y: *mut e4m3,
        rows: nk_size_t,
        columns: nk_size_t,
        gate_stride: nk_size_t,
        up_stride: nk_size_t,
        y_stride: nk_size_t,
        gate_scale: f32,
        output_scale: f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_rmsnorm_f32_best(
        x: *const f32,
        gamma: *const f32,
        y: *mut f32,
        rows: nk_size_t,
        groups: nk_size_t,
        columns: nk_size_t,
        x_stride: nk_size_t,
        y_stride: nk_size_t,
        epsilon: f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_rmsnorm_bf16_best(
        x: *const bf16,
        gamma: *const f32,
        y: *mut bf16,
        rows: nk_size_t,
        groups: nk_size_t,
        columns: nk_size_t,
        x_stride: nk_size_t,
        y_stride: nk_size_t,
        epsilon: f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_rmsnorm_e4m3_best(
        x: *const e4m3,
        gamma: *const f32,
        y: *mut e4m3,
        rows: nk_size_t,
        groups: nk_size_t,
        columns: nk_size_t,
        x_stride: nk_size_t,
        y_stride: nk_size_t,
        epsilon: f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_rmscast_bf16_best(
        x: *const f32,
        gamma: *const f32,
        y: *mut bf16,
        rows: nk_size_t,
        groups: nk_size_t,
        columns: nk_size_t,
        x_stride: nk_size_t,
        y_stride: nk_size_t,
        epsilon: f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_rmscast_f16_best(
        x: *const f32,
        gamma: *const f32,
        y: *mut f16,
        rows: nk_size_t,
        groups: nk_size_t,
        columns: nk_size_t,
        x_stride: nk_size_t,
        y_stride: nk_size_t,
        epsilon: f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_rmscast_e4m3_best(
        x: *const f32,
        gamma: *const f32,
        y: *mut e4m3,
        rows: nk_size_t,
        groups: nk_size_t,
        columns: nk_size_t,
        x_stride: nk_size_t,
        y_stride: nk_size_t,
        epsilon: f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_rmscast_e5m2_best(
        x: *const f32,
        gamma: *const f32,
        y: *mut e5m2,
        rows: nk_size_t,
        groups: nk_size_t,
        columns: nk_size_t,
        x_stride: nk_size_t,
        y_stride: nk_size_t,
        epsilon: f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_rmscast_e2m3_best(
        x: *const f32,
        gamma: *const f32,
        y: *mut e2m3,
        rows: nk_size_t,
        groups: nk_size_t,
        columns: nk_size_t,
        x_stride: nk_size_t,
        y_stride: nk_size_t,
        epsilon: f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_rmscast_e3m2_best(
        x: *const f32,
        gamma: *const f32,
        y: *mut e3m2,
        rows: nk_size_t,
        groups: nk_size_t,
        columns: nk_size_t,
        x_stride: nk_size_t,
        y_stride: nk_size_t,
        epsilon: f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_rmscast_f32_best(
        x: *const f64,
        gamma: *const f32,
        y: *mut f32,
        rows: nk_size_t,
        groups: nk_size_t,
        columns: nk_size_t,
        x_stride: nk_size_t,
        y_stride: nk_size_t,
        epsilon: f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_rmscast_i8_best(
        x: *const i32,
        gamma: *const f32,
        y: *mut i8,
        rows: nk_size_t,
        groups: nk_size_t,
        columns: nk_size_t,
        x_stride: nk_size_t,
        y_stride: nk_size_t,
        epsilon: f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_each_rmscast_u8_best(
        x: *const u32,
        gamma: *const f32,
        y: *mut u8,
        rows: nk_size_t,
        groups: nk_size_t,
        columns: nk_size_t,
        x_stride: nk_size_t,
        y_stride: nk_size_t,
        epsilon: f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
}

/// The C signature of every `nk_each_scale_*_best`, over the values and their coefficients.
type ScaleKernel<Scalar, Coefficient> = unsafe extern "C" fn(
    *const Scalar,
    nk_size_t,
    *const Coefficient,
    *const Coefficient,
    *mut Scalar,
    nk_capability_t,
    *mut c_void,
) -> nk_status_t;

/// The C signature of every `nk_each_sum_*_best`.
type SumKernel<Scalar> = unsafe extern "C" fn(
    *const Scalar,
    *const Scalar,
    nk_size_t,
    *mut Scalar,
    nk_capability_t,
    *mut c_void,
) -> nk_status_t;

/// The C signature of every `nk_each_blend_*_best`, over the values and their coefficients.
type BlendKernel<Scalar, Coefficient> = unsafe extern "C" fn(
    *const Scalar,
    *const Scalar,
    nk_size_t,
    *const Coefficient,
    *const Coefficient,
    *mut Scalar,
    nk_capability_t,
    *mut c_void,
) -> nk_status_t;

/// The C signature of every `nk_each_fma_*_best`, over the values and their coefficients.
type FmaKernel<Scalar, Coefficient> = unsafe extern "C" fn(
    *const Scalar,
    *const Scalar,
    *const Scalar,
    nk_size_t,
    *const Coefficient,
    *const Coefficient,
    *mut Scalar,
    nk_capability_t,
    *mut c_void,
) -> nk_status_t;

/// The C signature of every `nk_each_swiglu_*_best`.
type SwiGluKernel<Scalar> = unsafe extern "C" fn(
    *const Scalar,
    *const Scalar,
    *mut Scalar,
    nk_size_t,
    nk_size_t,
    nk_size_t,
    nk_size_t,
    nk_size_t,
    f32,
    f32,
    nk_capability_t,
    *mut c_void,
) -> nk_status_t;

/// The C signature of every `nk_each_rmsnorm_*_best` and `nk_each_rmscast_*_best`.
type RmsNormKernel<Input, Output> = unsafe extern "C" fn(
    *const Input,
    *const f32,
    *mut Output,
    nk_size_t,
    nk_size_t,
    nk_size_t,
    nk_size_t,
    nk_size_t,
    f32,
    nk_capability_t,
    *mut c_void,
) -> nk_status_t;

mod private {
    use super::{BlendKernel, FmaKernel, RmsNormKernel, ScaleKernel, SumKernel, SwiGluKernel};

    /// The scale kernel of one input type, over coefficients of `Coefficient`.
    pub trait Scale<Coefficient>: Sized {
        const SCALE: ScaleKernel<Self, Coefficient>;
    }

    /// The sum kernel of one input type.
    pub trait Sum: Sized {
        const SUM: SumKernel<Self>;
    }

    /// The blend kernel of one input type, over coefficients of `Coefficient`.
    pub trait Blend<Coefficient>: Sized {
        const BLEND: BlendKernel<Self, Coefficient>;
    }

    /// The fused multiply-add kernel of one input type, over coefficients of `Coefficient`.
    pub trait Fma<Coefficient>: Sized {
        const FMA: FmaKernel<Self, Coefficient>;
    }

    /// The SwiGLU kernel of one type.
    pub trait SwiGlu: Sized {
        const SWIGLU: SwiGluKernel<Self>;
    }

    /// The RMSNorm kernel of one type.
    pub trait RmsNorm: Sized {
        const RMSNORM: RmsNormKernel<Self, Self>;
    }

    /// The RMSNorm kernel into one type from the `Input` its dot products write.
    pub trait RmsCast<Input>: Sized {
        const RMSCAST: RmsNormKernel<Input, Self>;
    }
}

// Rust kernels of `f16c` and `bf16c`, which C lacks, so they run on CPU capabilities only.

unsafe extern "C" fn complex_scale<Scalar: Copy + Add<Output = Scalar> + Mul<Output = Scalar>>(
    a: *const Scalar,
    n: nk_size_t,
    alpha: *const Scalar,
    beta: *const Scalar,
    result: *mut Scalar,
    capabilities: nk_capability_t,
    _: *mut c_void,
) -> nk_status_t {
    if capabilities & Capabilities::GPUS.bits() != 0 {
        return Status::MissingKernel as nk_status_t;
    }
    for i in 0..n {
        unsafe { *result.add(i) = *alpha * *a.add(i) + *beta };
    }
    Status::Success as nk_status_t
}

unsafe extern "C" fn complex_sum<Scalar: Copy + Add<Output = Scalar>>(
    a: *const Scalar,
    b: *const Scalar,
    n: nk_size_t,
    result: *mut Scalar,
    capabilities: nk_capability_t,
    _: *mut c_void,
) -> nk_status_t {
    if capabilities & Capabilities::GPUS.bits() != 0 {
        return Status::MissingKernel as nk_status_t;
    }
    for i in 0..n {
        unsafe { *result.add(i) = *a.add(i) + *b.add(i) };
    }
    Status::Success as nk_status_t
}

unsafe extern "C" fn complex_blend<Scalar: Copy + Add<Output = Scalar> + Mul<Output = Scalar>>(
    a: *const Scalar,
    b: *const Scalar,
    n: nk_size_t,
    alpha: *const Scalar,
    beta: *const Scalar,
    result: *mut Scalar,
    capabilities: nk_capability_t,
    _: *mut c_void,
) -> nk_status_t {
    if capabilities & Capabilities::GPUS.bits() != 0 {
        return Status::MissingKernel as nk_status_t;
    }
    for i in 0..n {
        unsafe { *result.add(i) = *alpha * *a.add(i) + *beta * *b.add(i) };
    }
    Status::Success as nk_status_t
}

unsafe extern "C" fn complex_fma<Scalar: Copy + Add<Output = Scalar> + Mul<Output = Scalar>>(
    a: *const Scalar,
    b: *const Scalar,
    c: *const Scalar,
    n: nk_size_t,
    alpha: *const Scalar,
    beta: *const Scalar,
    result: *mut Scalar,
    capabilities: nk_capability_t,
    _: *mut c_void,
) -> nk_status_t {
    if capabilities & Capabilities::GPUS.bits() != 0 {
        return Status::MissingKernel as nk_status_t;
    }
    for i in 0..n {
        unsafe { *result.add(i) = *alpha * *a.add(i) * *b.add(i) + *beta * *c.add(i) };
    }
    Status::Success as nk_status_t
}

// region: Scale

/// Applies an __element-wise affine transform__ — scale and shift.
///
/// rᵢ = α × aᵢ + β
///
/// Fails with [`Error::ShapeMismatch`] if `a` and `result` lengths differ, or
/// [`Error::KernelFailed`] carrying the kernel's status.
///
/// Implemented for: `f64`, `f32`, `f16`, `bf16`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`,
/// `u64`, `e4m3`, `e5m2`, `e2m3`, and `e3m2`.
pub trait EachScale: Sized + StorageElement + private::Scale<<Self as EachScale>::Scalar> {
    /// Type of the scale and shift coefficients.
    type Scalar;

    /// Writes resultᵢ = α × aᵢ + β into the pre-sized output slice.
    ///
    /// Both slices, `a` and `result`, must have identical length — the kernel does not allocate.
    ///
    /// # Examples
    ///
    /// ```
    /// use numkong::EachScale;
    /// let input = [1.0_f32, 2.0, 3.0];
    /// let mut output = [0.0_f32; 3];
    /// // Rescale to [-1, 1]: alpha = 2/(max-min) = 1.0, beta = -1 - 1*min = -2.0
    /// f32::each_scale(&input, 1.0, -2.0, &mut output).unwrap();
    /// let expected = [-1.0_f32, 0.0, 1.0];
    /// assert!(output.iter().zip(expected).all(|(found, wanted)| (found - wanted).abs() < 1e-5));
    /// ```
    fn each_scale(a: &[Self], alpha: Self::Scalar, beta: Self::Scalar, result: &mut [Self]) -> Result<(), Error> {
        check_len(a.len(), result.len())?;
        let (n, result, capabilities) = (a.len(), result.as_mut_ptr(), Capabilities::CPUS.bits());
        unsafe { Self::SCALE(a.as_ptr(), n, &alpha, &beta, result, capabilities, null_mut()) }.check()
    }

    /// In-place affine: dataᵢ = α × dataᵢ + β.
    ///
    /// Both source and destination pointers are derived from the single `&mut`, so no aliased
    /// `&[Self]` + `&mut [Self]` over the same storage is formed.
    fn each_scale_inplace(data: &mut [Self], alpha: Self::Scalar, beta: Self::Scalar) -> Result<(), Error> {
        let (n, data, capabilities) = (data.len(), data.as_mut_ptr(), Capabilities::CPUS.bits());
        unsafe { Self::SCALE(data, n, &alpha, &beta, data, capabilities, null_mut()) }.check()
    }

    /// [`each_scale`](Self::each_scale) queued on the stream of `scope`, with its capabilities.
    ///
    /// On a GPU the kernel reads `alpha` and `beta` there too, so every operand must lie in memory
    /// the device reaches, like blocks of a [`CudaUnifiedAllocator`](crate::CudaUnifiedAllocator).
    fn each_scale_on<'scope>(
        a: &'scope [Self],
        alpha: &'scope Self::Scalar,
        beta: &'scope Self::Scalar,
        result: &'scope mut [Self],
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<(), Error> {
        check_len(a.len(), result.len())?;
        let (n, result, stream) = (a.len(), result.as_mut_ptr(), scope.stream());
        unsafe { Self::SCALE(a.as_ptr(), n, alpha, beta, result, stream.capabilities().bits(), stream.as_raw()) }
            .check()
    }
}

impl EachScale for f64 {
    type Scalar = f64;
}

impl private::Scale<f64> for f64 {
    const SCALE: ScaleKernel<Self, f64> = nk_each_scale_f64_best;
}

impl EachScale for f32 {
    type Scalar = f32;
}

impl private::Scale<f32> for f32 {
    const SCALE: ScaleKernel<Self, f32> = nk_each_scale_f32_best;
}

impl EachScale for f16 {
    type Scalar = f32;
}

impl private::Scale<f32> for f16 {
    const SCALE: ScaleKernel<Self, f32> = nk_each_scale_f16_best;
}

impl EachScale for bf16 {
    type Scalar = f32;
}

impl private::Scale<f32> for bf16 {
    const SCALE: ScaleKernel<Self, f32> = nk_each_scale_bf16_best;
}

impl EachScale for i8 {
    type Scalar = f32;
}

impl private::Scale<f32> for i8 {
    const SCALE: ScaleKernel<Self, f32> = nk_each_scale_i8_best;
}

impl EachScale for u8 {
    type Scalar = f32;
}

impl private::Scale<f32> for u8 {
    const SCALE: ScaleKernel<Self, f32> = nk_each_scale_u8_best;
}

impl EachScale for i16 {
    type Scalar = f32;
}

impl private::Scale<f32> for i16 {
    const SCALE: ScaleKernel<Self, f32> = nk_each_scale_i16_best;
}

impl EachScale for u16 {
    type Scalar = f32;
}

impl private::Scale<f32> for u16 {
    const SCALE: ScaleKernel<Self, f32> = nk_each_scale_u16_best;
}

impl EachScale for i32 {
    type Scalar = f64;
}

impl private::Scale<f64> for i32 {
    const SCALE: ScaleKernel<Self, f64> = nk_each_scale_i32_best;
}

impl EachScale for u32 {
    type Scalar = f64;
}

impl private::Scale<f64> for u32 {
    const SCALE: ScaleKernel<Self, f64> = nk_each_scale_u32_best;
}

impl EachScale for i64 {
    type Scalar = f64;
}

impl private::Scale<f64> for i64 {
    const SCALE: ScaleKernel<Self, f64> = nk_each_scale_i64_best;
}

impl EachScale for u64 {
    type Scalar = f64;
}

impl private::Scale<f64> for u64 {
    const SCALE: ScaleKernel<Self, f64> = nk_each_scale_u64_best;
}

impl EachScale for e4m3 {
    type Scalar = f32;
}

impl private::Scale<f32> for e4m3 {
    const SCALE: ScaleKernel<Self, f32> = nk_each_scale_e4m3_best;
}

impl EachScale for e5m2 {
    type Scalar = f32;
}

impl private::Scale<f32> for e5m2 {
    const SCALE: ScaleKernel<Self, f32> = nk_each_scale_e5m2_best;
}

impl EachScale for e2m3 {
    type Scalar = f32;
}

impl private::Scale<f32> for e2m3 {
    const SCALE: ScaleKernel<Self, f32> = nk_each_scale_e2m3_best;
}

impl EachScale for e3m2 {
    type Scalar = f32;
}

impl private::Scale<f32> for e3m2 {
    const SCALE: ScaleKernel<Self, f32> = nk_each_scale_e3m2_best;
}

impl EachScale for f64c {
    type Scalar = f64c;
}

impl private::Scale<f64c> for f64c {
    const SCALE: ScaleKernel<Self, f64c> = nk_each_scale_f64c_best;
}

impl EachScale for f32c {
    type Scalar = f32c;
}

impl private::Scale<f32c> for f32c {
    const SCALE: ScaleKernel<Self, f32c> = nk_each_scale_f32c_best;
}

impl EachScale for f16c {
    type Scalar = f16c;
}

impl private::Scale<f16c> for f16c {
    const SCALE: ScaleKernel<Self, f16c> = complex_scale;
}

impl EachScale for bf16c {
    type Scalar = bf16c;
}

impl private::Scale<bf16c> for bf16c {
    const SCALE: ScaleKernel<Self, bf16c> = complex_scale;
}

// endregion: Scale

// region: Sum

/// Applies __element-wise addition__ of two vectors.
///
/// rᵢ = aᵢ + bᵢ
///
/// Fails with [`Error::ShapeMismatch`] if lengths differ, or [`Error::KernelFailed`]
/// carrying the kernel's status.
///
/// Implemented for: `f64`, `f32`, `f16`, `bf16`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`,
/// `u64`, `e4m3`, `e5m2`, `e2m3`, and `e3m2`.
pub trait EachSum: Sized + StorageElement + private::Sum {
    /// Writes resultᵢ = aᵢ + bᵢ into the pre-sized output slice.
    fn each_sum(a: &[Self], b: &[Self], result: &mut [Self]) -> Result<(), Error> {
        check_len(a.len(), b.len())?;
        check_len(a.len(), result.len())?;
        let (n, result, capabilities) = (a.len(), result.as_mut_ptr(), Capabilities::CPUS.bits());
        unsafe { Self::SUM(a.as_ptr(), b.as_ptr(), n, result, capabilities, null_mut()) }.check()
    }

    /// In-place sum: dataᵢ = dataᵢ + otherᵢ.
    ///
    /// `data` is both the `a` operand and the result; its source and destination pointers come from
    /// the single `&mut`, while `other` is disjoint storage — no aliased `&[Self]` + `&mut [Self]`
    /// over the same buffer is formed.
    fn each_sum_inplace(data: &mut [Self], other: &[Self]) -> Result<(), Error> {
        check_len(data.len(), other.len())?;
        let (n, data, capabilities) = (data.len(), data.as_mut_ptr(), Capabilities::CPUS.bits());
        unsafe { Self::SUM(data, other.as_ptr(), n, data, capabilities, null_mut()) }.check()
    }

    /// [`each_sum`](Self::each_sum) queued on the stream of `scope`, with its capabilities.
    ///
    /// On a GPU every operand must lie in memory the device reaches, like blocks of a
    /// [`CudaUnifiedAllocator`](crate::CudaUnifiedAllocator).
    fn each_sum_on<'scope>(
        a: &'scope [Self],
        b: &'scope [Self],
        result: &'scope mut [Self],
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<(), Error> {
        check_len(a.len(), b.len())?;
        check_len(a.len(), result.len())?;
        let (n, result, stream) = (a.len(), result.as_mut_ptr(), scope.stream());
        unsafe { Self::SUM(a.as_ptr(), b.as_ptr(), n, result, stream.capabilities().bits(), stream.as_raw()) }.check()
    }
}

impl EachSum for f64 {}

impl private::Sum for f64 {
    const SUM: SumKernel<Self> = nk_each_sum_f64_best;
}

impl EachSum for f32 {}

impl private::Sum for f32 {
    const SUM: SumKernel<Self> = nk_each_sum_f32_best;
}

impl EachSum for f16 {}

impl private::Sum for f16 {
    const SUM: SumKernel<Self> = nk_each_sum_f16_best;
}

impl EachSum for bf16 {}

impl private::Sum for bf16 {
    const SUM: SumKernel<Self> = nk_each_sum_bf16_best;
}

impl EachSum for i8 {}

impl private::Sum for i8 {
    const SUM: SumKernel<Self> = nk_each_sum_i8_best;
}

impl EachSum for u8 {}

impl private::Sum for u8 {
    const SUM: SumKernel<Self> = nk_each_sum_u8_best;
}

impl EachSum for i16 {}

impl private::Sum for i16 {
    const SUM: SumKernel<Self> = nk_each_sum_i16_best;
}

impl EachSum for u16 {}

impl private::Sum for u16 {
    const SUM: SumKernel<Self> = nk_each_sum_u16_best;
}

impl EachSum for i32 {}

impl private::Sum for i32 {
    const SUM: SumKernel<Self> = nk_each_sum_i32_best;
}

impl EachSum for u32 {}

impl private::Sum for u32 {
    const SUM: SumKernel<Self> = nk_each_sum_u32_best;
}

impl EachSum for i64 {}

impl private::Sum for i64 {
    const SUM: SumKernel<Self> = nk_each_sum_i64_best;
}

impl EachSum for u64 {}

impl private::Sum for u64 {
    const SUM: SumKernel<Self> = nk_each_sum_u64_best;
}

impl EachSum for e4m3 {}

impl private::Sum for e4m3 {
    const SUM: SumKernel<Self> = nk_each_sum_e4m3_best;
}

impl EachSum for e5m2 {}

impl private::Sum for e5m2 {
    const SUM: SumKernel<Self> = nk_each_sum_e5m2_best;
}

impl EachSum for e2m3 {}

impl private::Sum for e2m3 {
    const SUM: SumKernel<Self> = nk_each_sum_e2m3_best;
}

impl EachSum for e3m2 {}

impl private::Sum for e3m2 {
    const SUM: SumKernel<Self> = nk_each_sum_e3m2_best;
}

impl EachSum for f64c {}

impl private::Sum for f64c {
    const SUM: SumKernel<Self> = nk_each_sum_f64c_best;
}

impl EachSum for f32c {}

impl private::Sum for f32c {
    const SUM: SumKernel<Self> = nk_each_sum_f32c_best;
}

impl EachSum for f16c {}

impl private::Sum for f16c {
    const SUM: SumKernel<Self> = complex_sum;
}

impl EachSum for bf16c {}

impl private::Sum for bf16c {
    const SUM: SumKernel<Self> = complex_sum;
}

// endregion: Sum

// region: Blend

/// Blends two vectors with an __element-wise weighted sum__.
///
/// rᵢ = α × aᵢ + β × bᵢ
///
/// Fails with [`Error::ShapeMismatch`] if lengths differ, or [`Error::KernelFailed`]
/// carrying the kernel's status.
///
/// Implemented for: `f64`, `f32`, `f16`, `bf16`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`,
/// `u64`, `e4m3`, `e5m2`, `e2m3`, and `e3m2`.
pub trait EachBlend: Sized + StorageElement + private::Blend<<Self as EachBlend>::Scalar> {
    /// Type of the blend coefficients.
    type Scalar;

    /// Writes resultᵢ = α × aᵢ + β × bᵢ into the pre-sized output slice.
    fn each_blend(
        a: &[Self],
        b: &[Self],
        alpha: Self::Scalar,
        beta: Self::Scalar,
        result: &mut [Self],
    ) -> Result<(), Error> {
        check_len(a.len(), b.len())?;
        check_len(a.len(), result.len())?;
        let (n, result, capabilities) = (a.len(), result.as_mut_ptr(), Capabilities::CPUS.bits());
        unsafe { Self::BLEND(a.as_ptr(), b.as_ptr(), n, &alpha, &beta, result, capabilities, null_mut()) }.check()
    }

    /// In-place blend: dataᵢ = α × dataᵢ + β × otherᵢ.
    ///
    /// `data` is both the `a` operand and the result; its source and destination pointers come from
    /// the single `&mut`, while `other` is disjoint storage — no aliased `&[Self]` + `&mut [Self]`
    /// over the same buffer is formed.
    fn each_blend_inplace(
        data: &mut [Self],
        other: &[Self],
        alpha: Self::Scalar,
        beta: Self::Scalar,
    ) -> Result<(), Error> {
        check_len(data.len(), other.len())?;
        let (n, data, capabilities) = (data.len(), data.as_mut_ptr(), Capabilities::CPUS.bits());
        unsafe { Self::BLEND(data, other.as_ptr(), n, &alpha, &beta, data, capabilities, null_mut()) }.check()
    }

    /// [`each_blend`](Self::each_blend) queued on the stream of `scope`, with its capabilities.
    ///
    /// On a GPU the kernel reads `alpha` and `beta` there too, so every operand must lie in memory
    /// the device reaches, like blocks of a [`CudaUnifiedAllocator`](crate::CudaUnifiedAllocator).
    fn each_blend_on<'scope>(
        a: &'scope [Self],
        b: &'scope [Self],
        alpha: &'scope Self::Scalar,
        beta: &'scope Self::Scalar,
        result: &'scope mut [Self],
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<(), Error> {
        check_len(a.len(), b.len())?;
        check_len(a.len(), result.len())?;
        let (n, result, stream) = (a.len(), result.as_mut_ptr(), scope.stream());
        let (capabilities, stream) = (stream.capabilities().bits(), stream.as_raw());
        unsafe { Self::BLEND(a.as_ptr(), b.as_ptr(), n, alpha, beta, result, capabilities, stream) }.check()
    }
}

impl EachBlend for f64 {
    type Scalar = f64;
}

impl private::Blend<f64> for f64 {
    const BLEND: BlendKernel<Self, f64> = nk_each_blend_f64_best;
}

impl EachBlend for f32 {
    type Scalar = f32;
}

impl private::Blend<f32> for f32 {
    const BLEND: BlendKernel<Self, f32> = nk_each_blend_f32_best;
}

impl EachBlend for f16 {
    type Scalar = f32;
}

impl private::Blend<f32> for f16 {
    const BLEND: BlendKernel<Self, f32> = nk_each_blend_f16_best;
}

impl EachBlend for bf16 {
    type Scalar = f32;
}

impl private::Blend<f32> for bf16 {
    const BLEND: BlendKernel<Self, f32> = nk_each_blend_bf16_best;
}

impl EachBlend for i8 {
    type Scalar = f32;
}

impl private::Blend<f32> for i8 {
    const BLEND: BlendKernel<Self, f32> = nk_each_blend_i8_best;
}

impl EachBlend for u8 {
    type Scalar = f32;
}

impl private::Blend<f32> for u8 {
    const BLEND: BlendKernel<Self, f32> = nk_each_blend_u8_best;
}

impl EachBlend for i16 {
    type Scalar = f32;
}

impl private::Blend<f32> for i16 {
    const BLEND: BlendKernel<Self, f32> = nk_each_blend_i16_best;
}

impl EachBlend for u16 {
    type Scalar = f32;
}

impl private::Blend<f32> for u16 {
    const BLEND: BlendKernel<Self, f32> = nk_each_blend_u16_best;
}

impl EachBlend for i32 {
    type Scalar = f64;
}

impl private::Blend<f64> for i32 {
    const BLEND: BlendKernel<Self, f64> = nk_each_blend_i32_best;
}

impl EachBlend for u32 {
    type Scalar = f64;
}

impl private::Blend<f64> for u32 {
    const BLEND: BlendKernel<Self, f64> = nk_each_blend_u32_best;
}

impl EachBlend for i64 {
    type Scalar = f64;
}

impl private::Blend<f64> for i64 {
    const BLEND: BlendKernel<Self, f64> = nk_each_blend_i64_best;
}

impl EachBlend for u64 {
    type Scalar = f64;
}

impl private::Blend<f64> for u64 {
    const BLEND: BlendKernel<Self, f64> = nk_each_blend_u64_best;
}

impl EachBlend for e4m3 {
    type Scalar = f32;
}

impl private::Blend<f32> for e4m3 {
    const BLEND: BlendKernel<Self, f32> = nk_each_blend_e4m3_best;
}

impl EachBlend for e5m2 {
    type Scalar = f32;
}

impl private::Blend<f32> for e5m2 {
    const BLEND: BlendKernel<Self, f32> = nk_each_blend_e5m2_best;
}

impl EachBlend for e2m3 {
    type Scalar = f32;
}

impl private::Blend<f32> for e2m3 {
    const BLEND: BlendKernel<Self, f32> = nk_each_blend_e2m3_best;
}

impl EachBlend for e3m2 {
    type Scalar = f32;
}

impl private::Blend<f32> for e3m2 {
    const BLEND: BlendKernel<Self, f32> = nk_each_blend_e3m2_best;
}

impl EachBlend for f64c {
    type Scalar = f64c;
}

impl private::Blend<f64c> for f64c {
    const BLEND: BlendKernel<Self, f64c> = nk_each_blend_f64c_best;
}

impl EachBlend for f32c {
    type Scalar = f32c;
}

impl private::Blend<f32c> for f32c {
    const BLEND: BlendKernel<Self, f32c> = nk_each_blend_f32c_best;
}

impl EachBlend for f16c {
    type Scalar = f16c;
}

impl private::Blend<f16c> for f16c {
    const BLEND: BlendKernel<Self, f16c> = complex_blend;
}

impl EachBlend for bf16c {
    type Scalar = bf16c;
}

impl private::Blend<bf16c> for bf16c {
    const BLEND: BlendKernel<Self, bf16c> = complex_blend;
}

// endregion: Blend

// region: FMA

/// Applies __fused multiply-add__ element-wise across three vectors.
///
/// rᵢ = α × aᵢ × bᵢ + β × cᵢ
///
/// Fails with [`Error::ShapeMismatch`] if lengths differ, or [`Error::KernelFailed`]
/// carrying the kernel's status.
///
/// Implemented for: `f64`, `f32`, `f16`, `bf16`, `i8`, `u8`, `i16`, `u16`, `i32`, `u32`, `i64`,
/// `u64`, `e4m3`, `e5m2`, `e2m3`, and `e3m2`.
pub trait EachFma: Sized + StorageElement + private::Fma<<Self as EachFma>::Scalar> {
    /// Type of the fused multiply-add coefficients.
    type Scalar;

    /// Writes resultᵢ = α × aᵢ × bᵢ + β × cᵢ into the pre-sized output slice.
    fn each_fma(
        a: &[Self],
        b: &[Self],
        c: &[Self],
        alpha: Self::Scalar,
        beta: Self::Scalar,
        result: &mut [Self],
    ) -> Result<(), Error> {
        check_len(a.len(), b.len())?;
        check_len(a.len(), c.len())?;
        check_len(a.len(), result.len())?;
        let (n, result, capabilities) = (a.len(), result.as_mut_ptr(), Capabilities::CPUS.bits());
        unsafe { Self::FMA(a.as_ptr(), b.as_ptr(), c.as_ptr(), n, &alpha, &beta, result, capabilities, null_mut()) }
            .check()
    }

    /// In-place fused multiply-add with the `c` operand bound to `a`:
    /// dataᵢ = α × dataᵢ × bᵢ + β × dataᵢ.
    ///
    /// `data` is the `a` operand, the `c` operand, and the result — all derived from the single
    /// `&mut`, while `b` is disjoint storage. This matches out-of-place `mul_tensor`, which wires
    /// `c = self` and is the only in-place FMA caller. No aliased `&[Self]` + `&mut [Self]` over
    /// the same buffer is formed.
    fn each_fma_inplace(data: &mut [Self], b: &[Self], alpha: Self::Scalar, beta: Self::Scalar) -> Result<(), Error> {
        check_len(data.len(), b.len())?;
        let (n, data, capabilities) = (data.len(), data.as_mut_ptr(), Capabilities::CPUS.bits());
        unsafe { Self::FMA(data, b.as_ptr(), data, n, &alpha, &beta, data, capabilities, null_mut()) }.check()
    }

    /// [`each_fma`](Self::each_fma) queued on the stream of `scope`, with its capabilities.
    ///
    /// On a GPU the kernel reads `alpha` and `beta` there too, so every operand must lie in memory
    /// the device reaches, like blocks of a [`CudaUnifiedAllocator`](crate::CudaUnifiedAllocator).
    fn each_fma_on<'scope>(
        a: &'scope [Self],
        b: &'scope [Self],
        c: &'scope [Self],
        alpha: &'scope Self::Scalar,
        beta: &'scope Self::Scalar,
        result: &'scope mut [Self],
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<(), Error> {
        check_len(a.len(), b.len())?;
        check_len(a.len(), c.len())?;
        check_len(a.len(), result.len())?;
        let (n, result, stream) = (a.len(), result.as_mut_ptr(), scope.stream());
        let (capabilities, stream) = (stream.capabilities().bits(), stream.as_raw());
        unsafe { Self::FMA(a.as_ptr(), b.as_ptr(), c.as_ptr(), n, alpha, beta, result, capabilities, stream) }.check()
    }
}

impl EachFma for f64 {
    type Scalar = f64;
}

impl private::Fma<f64> for f64 {
    const FMA: FmaKernel<Self, f64> = nk_each_fma_f64_best;
}

impl EachFma for f32 {
    type Scalar = f32;
}

impl private::Fma<f32> for f32 {
    const FMA: FmaKernel<Self, f32> = nk_each_fma_f32_best;
}

impl EachFma for f16 {
    type Scalar = f32;
}

impl private::Fma<f32> for f16 {
    const FMA: FmaKernel<Self, f32> = nk_each_fma_f16_best;
}

impl EachFma for bf16 {
    type Scalar = f32;
}

impl private::Fma<f32> for bf16 {
    const FMA: FmaKernel<Self, f32> = nk_each_fma_bf16_best;
}

impl EachFma for i8 {
    type Scalar = f32;
}

impl private::Fma<f32> for i8 {
    const FMA: FmaKernel<Self, f32> = nk_each_fma_i8_best;
}

impl EachFma for u8 {
    type Scalar = f32;
}

impl private::Fma<f32> for u8 {
    const FMA: FmaKernel<Self, f32> = nk_each_fma_u8_best;
}

impl EachFma for i16 {
    type Scalar = f32;
}

impl private::Fma<f32> for i16 {
    const FMA: FmaKernel<Self, f32> = nk_each_fma_i16_best;
}

impl EachFma for u16 {
    type Scalar = f32;
}

impl private::Fma<f32> for u16 {
    const FMA: FmaKernel<Self, f32> = nk_each_fma_u16_best;
}

impl EachFma for i32 {
    type Scalar = f64;
}

impl private::Fma<f64> for i32 {
    const FMA: FmaKernel<Self, f64> = nk_each_fma_i32_best;
}

impl EachFma for u32 {
    type Scalar = f64;
}

impl private::Fma<f64> for u32 {
    const FMA: FmaKernel<Self, f64> = nk_each_fma_u32_best;
}

impl EachFma for i64 {
    type Scalar = f64;
}

impl private::Fma<f64> for i64 {
    const FMA: FmaKernel<Self, f64> = nk_each_fma_i64_best;
}

impl EachFma for u64 {
    type Scalar = f64;
}

impl private::Fma<f64> for u64 {
    const FMA: FmaKernel<Self, f64> = nk_each_fma_u64_best;
}

impl EachFma for e4m3 {
    type Scalar = f32;
}

impl private::Fma<f32> for e4m3 {
    const FMA: FmaKernel<Self, f32> = nk_each_fma_e4m3_best;
}

impl EachFma for e5m2 {
    type Scalar = f32;
}

impl private::Fma<f32> for e5m2 {
    const FMA: FmaKernel<Self, f32> = nk_each_fma_e5m2_best;
}

impl EachFma for e2m3 {
    type Scalar = f32;
}

impl private::Fma<f32> for e2m3 {
    const FMA: FmaKernel<Self, f32> = nk_each_fma_e2m3_best;
}

impl EachFma for e3m2 {
    type Scalar = f32;
}

impl private::Fma<f32> for e3m2 {
    const FMA: FmaKernel<Self, f32> = nk_each_fma_e3m2_best;
}

impl EachFma for f64c {
    type Scalar = f64c;
}

impl private::Fma<f64c> for f64c {
    const FMA: FmaKernel<Self, f64c> = nk_each_fma_f64c_best;
}

impl EachFma for f32c {
    type Scalar = f32c;
}

impl private::Fma<f32c> for f32c {
    const FMA: FmaKernel<Self, f32c> = nk_each_fma_f32c_best;
}

impl EachFma for f16c {
    type Scalar = f16c;
}

impl private::Fma<f16c> for f16c {
    const FMA: FmaKernel<Self, f16c> = complex_fma;
}

impl EachFma for bf16c {
    type Scalar = bf16c;
}

impl private::Fma<bf16c> for bf16c {
    const FMA: FmaKernel<Self, bf16c> = complex_fma;
}

// endregion: FMA

// region: Tensor-shaped tolerance equality

use crate::types::{FloatConvertible, NumberLike, is_close};

/// Extension trait: tolerance-based equality for any [`TensorRef`] implementor.
///
/// Uses the formula |a − b| ≤ atol + rtol × |b| per element. Returns `false` if shapes differ.
pub trait AllCloseOps<Scalar: FloatConvertible, const MAX_RANK: usize>: TensorRef<Scalar, MAX_RANK>
where
    Scalar::DimScalar: NumberLike,
{
    /// Returns `true` iff both tensors share a shape and every element pair is within tolerance.
    fn allclose(&self, other: &(impl TensorRef<Scalar, MAX_RANK> + ?Sized), atol: f64, rtol: f64) -> bool {
        let a = self.view();
        let b = other.view();
        a.ndim() == b.ndim()
            && a.shape() == b.shape()
            && a.iter().dims().zip(b.iter().dims()).all(|(x, y)| is_close((*x).to_f64(), (*y).to_f64(), atol, rtol))
    }
}

impl<C, Scalar: FloatConvertible, const R: usize> AllCloseOps<Scalar, R> for C
where
    C: TensorRef<Scalar, R>,
    Scalar::DimScalar: NumberLike,
{
}

// endregion: Tensor-shaped tolerance equality

// region: Tensor-shaped scale / sum / blend / fma

/// Extension trait: scalar arithmetic for any [`TensorRef`] implementor.
pub trait ScaleOps<Scalar: Clone + EachScale, const MAX_RANK: usize>: TensorRef<Scalar, MAX_RANK>
where
    Scalar::Scalar: From<f32> + core::ops::Mul<Output = Scalar::Scalar> + Copy,
{
    /// Element-wise add scalar into a new tensor.
    fn add_scalar(&self, scalar: Scalar::Scalar) -> Result<Tensor<Scalar, Self::Alloc, MAX_RANK>, Error>
    where
        Self::Alloc: Clone,
    {
        self.view().add_scalar(scalar)
    }

    /// Element-wise subtract scalar into a new tensor.
    fn sub_scalar(&self, scalar: Scalar::Scalar) -> Result<Tensor<Scalar, Self::Alloc, MAX_RANK>, Error>
    where
        Self::Alloc: Clone,
    {
        self.view().sub_scalar(scalar)
    }

    /// Element-wise multiply scalar into a new tensor.
    fn mul_scalar(&self, scalar: Scalar::Scalar) -> Result<Tensor<Scalar, Self::Alloc, MAX_RANK>, Error>
    where
        Self::Alloc: Clone,
    {
        self.view().mul_scalar(scalar)
    }

    /// Writes α × aᵢ + β into the output tensor.
    fn scale_tensor_into<OutputTensor: TensorMut<Scalar, MAX_RANK> + ?Sized>(
        &self,
        alpha: Scalar::Scalar,
        beta: Scalar::Scalar,
        out: &mut OutputTensor,
    ) -> Result<(), Error> {
        self.view().scale_tensor_into(alpha, beta, out)
    }

    /// Element-wise add scalar into the output tensor.
    fn add_scalar_into<OutputTensor: TensorMut<Scalar, MAX_RANK> + ?Sized>(
        &self,
        scalar: Scalar::Scalar,
        out: &mut OutputTensor,
    ) -> Result<(), Error> {
        self.view().add_scalar_into(scalar, out)
    }

    /// Element-wise subtract scalar into the output tensor.
    fn sub_scalar_into<OutputTensor: TensorMut<Scalar, MAX_RANK> + ?Sized>(
        &self,
        scalar: Scalar::Scalar,
        out: &mut OutputTensor,
    ) -> Result<(), Error> {
        self.view().sub_scalar_into(scalar, out)
    }

    /// Element-wise multiply scalar into the output tensor.
    fn mul_scalar_into<OutputTensor: TensorMut<Scalar, MAX_RANK> + ?Sized>(
        &self,
        scalar: Scalar::Scalar,
        out: &mut OutputTensor,
    ) -> Result<(), Error> {
        self.view().mul_scalar_into(scalar, out)
    }
}

impl<Scalar: Clone + EachScale, const R: usize, C: TensorRef<Scalar, R> + ?Sized> ScaleOps<Scalar, R> for C where
    Scalar::Scalar: From<f32> + core::ops::Mul<Output = Scalar::Scalar> + Copy
{
}

impl<Scalar: Clone + EachScale, Alloc: Allocator, const MAX_RANK: usize> Tensor<Scalar, Alloc, MAX_RANK>
where
    Scalar::Scalar: From<f32> + core::ops::Mul<Output = Scalar::Scalar> + Copy,
{
    /// Element-wise add scalar in-place.
    pub fn add_scalar_inplace(&mut self, scalar: Scalar::Scalar) -> Result<(), Error> {
        self.span().add_scalar_inplace(scalar)
    }

    /// Element-wise subtract scalar in-place.
    pub fn sub_scalar_inplace(&mut self, scalar: Scalar::Scalar) -> Result<(), Error> {
        self.span().sub_scalar_inplace(scalar)
    }

    /// Element-wise multiply scalar in-place.
    pub fn mul_scalar_inplace(&mut self, scalar: Scalar::Scalar) -> Result<(), Error> {
        self.span().mul_scalar_inplace(scalar)
    }
}

/// Extension trait: element-wise addition for any [`TensorRef`] implementor.
pub trait SumOps<Scalar: Clone + EachSum, const MAX_RANK: usize>: TensorRef<Scalar, MAX_RANK> {
    /// Element-wise sum of two tensors into a new tensor.
    fn add_tensor(
        &self,
        other: &(impl TensorRef<Scalar, MAX_RANK> + ?Sized),
    ) -> Result<Tensor<Scalar, Self::Alloc, MAX_RANK>, Error>
    where
        Self::Alloc: Clone,
    {
        self.view().add_tensor(&other.view())
    }

    /// Element-wise sum of two tensors into the output tensor.
    fn add_tensor_into<OtherTensor, OutputTensor>(
        &self,
        other: &OtherTensor,
        out: &mut OutputTensor,
    ) -> Result<(), Error>
    where
        OtherTensor: TensorRef<Scalar, MAX_RANK> + ?Sized,
        OutputTensor: TensorMut<Scalar, MAX_RANK> + ?Sized,
    {
        self.view().add_tensor_into(&other.view(), out)
    }
}

impl<Scalar: Clone + EachSum, const R: usize, C: TensorRef<Scalar, R> + ?Sized> SumOps<Scalar, R> for C {}

impl<Scalar: Clone + EachSum, Alloc: Allocator, const MAX_RANK: usize> Tensor<Scalar, Alloc, MAX_RANK> {
    /// Element-wise sum with another tensor, stored in `self`.
    pub fn add_tensor_inplace<OtherAlloc: Allocator>(
        &mut self,
        other: &Tensor<Scalar, OtherAlloc, MAX_RANK>,
    ) -> Result<(), Error> {
        let other_view = other.view();
        self.span().add_inplace(&other_view)
    }
}

/// Extension trait: element-wise subtraction for any [`TensorRef`] implementor.
pub trait BlendOps<Scalar: Clone + EachBlend, const MAX_RANK: usize>: TensorRef<Scalar, MAX_RANK>
where
    Scalar::Scalar: From<f32> + Copy,
{
    /// Element-wise difference of two tensors into a new tensor.
    fn sub_tensor(
        &self,
        other: &(impl TensorRef<Scalar, MAX_RANK> + ?Sized),
    ) -> Result<Tensor<Scalar, Self::Alloc, MAX_RANK>, Error>
    where
        Self::Alloc: Clone,
    {
        self.view().sub_tensor(&other.view())
    }

    /// Writes α × aᵢ + β × otherᵢ into the output tensor.
    fn blend_tensor_into<OtherTensor, OutputTensor>(
        &self,
        other: &OtherTensor,
        alpha: Scalar::Scalar,
        beta: Scalar::Scalar,
        out: &mut OutputTensor,
    ) -> Result<(), Error>
    where
        OtherTensor: TensorRef<Scalar, MAX_RANK> + ?Sized,
        OutputTensor: TensorMut<Scalar, MAX_RANK> + ?Sized,
    {
        self.view().blend_tensor_into(&other.view(), alpha, beta, out)
    }

    /// Element-wise difference of two tensors into the output tensor.
    fn sub_tensor_into<OtherTensor, OutputTensor>(
        &self,
        other: &OtherTensor,
        out: &mut OutputTensor,
    ) -> Result<(), Error>
    where
        OtherTensor: TensorRef<Scalar, MAX_RANK> + ?Sized,
        OutputTensor: TensorMut<Scalar, MAX_RANK> + ?Sized,
    {
        self.view().sub_tensor_into(&other.view(), out)
    }
}

impl<Scalar: Clone + EachBlend, const R: usize, C: TensorRef<Scalar, R> + ?Sized> BlendOps<Scalar, R> for C where
    Scalar::Scalar: From<f32> + Copy
{
}

impl<Scalar: Clone + EachBlend, Alloc: Allocator, const MAX_RANK: usize> Tensor<Scalar, Alloc, MAX_RANK>
where
    Scalar::Scalar: From<f32> + Copy,
{
    /// Element-wise difference with another tensor, stored in `self`.
    pub fn sub_tensor_inplace<OtherAlloc: Allocator>(
        &mut self,
        other: &Tensor<Scalar, OtherAlloc, MAX_RANK>,
    ) -> Result<(), Error> {
        let other_view = other.view();
        self.span().sub_inplace(&other_view)
    }
}

/// Extension trait: element-wise multiplication for any [`TensorRef`] implementor.
pub trait FmaOps<Scalar: Clone + EachFma, const MAX_RANK: usize>: TensorRef<Scalar, MAX_RANK>
where
    Scalar::Scalar: From<f32> + Copy,
{
    /// Element-wise product of two tensors into a new tensor.
    fn mul_tensor(
        &self,
        other: &(impl TensorRef<Scalar, MAX_RANK> + ?Sized),
    ) -> Result<Tensor<Scalar, Self::Alloc, MAX_RANK>, Error>
    where
        Self::Alloc: Clone,
    {
        self.view().mul_tensor(&other.view())
    }

    /// Writes α × aᵢ × bᵢ + β × cᵢ into the output tensor.
    fn fma_tensors_into<BTensor, CTensor, OutputTensor>(
        &self,
        b: &BTensor,
        c: &CTensor,
        alpha: Scalar::Scalar,
        beta: Scalar::Scalar,
        out: &mut OutputTensor,
    ) -> Result<(), Error>
    where
        BTensor: TensorRef<Scalar, MAX_RANK> + ?Sized,
        CTensor: TensorRef<Scalar, MAX_RANK> + ?Sized,
        OutputTensor: TensorMut<Scalar, MAX_RANK> + ?Sized,
    {
        self.view().fma_tensors_into(&b.view(), &c.view(), alpha, beta, out)
    }

    /// Element-wise product of two tensors into the output tensor.
    fn mul_tensor_into<OtherTensor, OutputTensor>(
        &self,
        other: &OtherTensor,
        out: &mut OutputTensor,
    ) -> Result<(), Error>
    where
        OtherTensor: TensorRef<Scalar, MAX_RANK> + ?Sized,
        OutputTensor: TensorMut<Scalar, MAX_RANK> + ?Sized,
    {
        self.view().mul_tensor_into(&other.view(), out)
    }
}

impl<Scalar: Clone + EachFma, const R: usize, C: TensorRef<Scalar, R> + ?Sized> FmaOps<Scalar, R> for C where
    Scalar::Scalar: From<f32> + Copy
{
}

impl<Scalar: Clone + EachFma, Alloc: Allocator, const MAX_RANK: usize> Tensor<Scalar, Alloc, MAX_RANK>
where
    Scalar::Scalar: From<f32> + Copy,
{
    /// Element-wise product with another tensor, stored in `self`.
    pub fn mul_tensor_inplace<OtherAlloc: Allocator>(
        &mut self,
        other: &Tensor<Scalar, OtherAlloc, MAX_RANK>,
    ) -> Result<(), Error> {
        let other_view = other.view();
        self.span().mul_inplace(&other_view)
    }
}

// endregion: Tensor-shaped scale / sum / blend / fma

// region: Fused SwiGLU

/// Fused SwiGLU of a row-major __\[rows,columns\]__ slice, where `up = None` reduces it to plain
/// SiLU over `gate.len() / rows` columns: y = silu(gate_scale × gate) × up × output_scale.
pub trait EachSwiGlu: Sized + StorageElement + private::SwiGlu {
    /// Fused SwiGLU of 2D tensors: y = silu(gate_scale × gate) × up × output_scale.
    ///
    /// Strides are read from the tensors, so `gate`, `up`, and `y` may be independent strided
    /// sub-spans, for example the two column halves of a __[rows,2×columns]__ gate|up buffer, while
    /// `up = None` reduces to plain SiLU. Returns `Err` on a shape mismatch.
    fn swiglu_into<GIn, UIn, YOut, const RG: usize, const RU: usize, const RY: usize>(
        gate: &GIn,
        up: Option<&UIn>,
        y: &mut YOut,
        gate_scale: f32,
        output_scale: f32,
    ) -> Result<(), Error>
    where
        GIn: TensorRef<Self, RG> + ?Sized,
        UIn: TensorRef<Self, RU> + ?Sized,
        YOut: TensorMut<Self, RY> + ?Sized,
    {
        swiglu_with(gate, up, y, gate_scale, output_scale, &CpuStream::default())
    }

    /// [`swiglu_into`](Self::swiglu_into) queued on the stream of `scope`, with its capabilities.
    ///
    /// On a GPU every operand must lie in memory the device reaches, like blocks of a
    /// [`CudaUnifiedAllocator`](crate::CudaUnifiedAllocator).
    fn swiglu_into_on<'scope, GIn, UIn, YOut, const RG: usize, const RU: usize, const RY: usize>(
        gate: &'scope GIn,
        up: Option<&'scope UIn>,
        y: &'scope mut YOut,
        gate_scale: f32,
        output_scale: f32,
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<(), Error>
    where
        GIn: TensorRef<Self, RG> + ?Sized,
        UIn: TensorRef<Self, RU> + ?Sized,
        YOut: TensorMut<Self, RY> + ?Sized,
    {
        swiglu_with(gate, up, y, gate_scale, output_scale, scope.stream())
    }
}

/// [`EachSwiGlu::swiglu_into`] queued on `stream`, checking `up` against the gate's shape only
/// when present, so the fused two-input and the gate-only forms share one path.
fn swiglu_with<Scalar, GIn, UIn, YOut, const RG: usize, const RU: usize, const RY: usize>(
    gate: &GIn,
    up: Option<&UIn>,
    y: &mut YOut,
    gate_scale: f32,
    output_scale: f32,
    stream: &Stream<impl Vendor>,
) -> Result<(), Error>
where
    Scalar: EachSwiGlu,
    GIn: TensorRef<Scalar, RG> + ?Sized,
    UIn: TensorRef<Scalar, RU> + ?Sized,
    YOut: TensorMut<Scalar, RY> + ?Sized,
{
    if gate.ndim() != 2 {
        return Err(Error::DimensionMismatch { expected: 2, got: gate.ndim() });
    }
    if y.ndim() != 2 {
        return Err(Error::DimensionMismatch { expected: 2, got: y.ndim() });
    }
    let (&[rows, columns], &[y_rows, y_columns]) = (gate.shape(), y.shape()) else {
        return Err(Error::DimensionMismatch { expected: 2, got: gate.ndim() });
    };
    if (rows, columns) != (y_rows, y_columns) {
        let (axis, expected, got) = if rows != y_rows { (0, rows, y_rows) } else { (1, columns, y_columns) };
        return Err(Error::ShapeMismatch { axis, expected, got });
    }
    if rows == 0 || columns == 0 {
        return Ok(());
    }
    if gate.stride_bytes(0) < 0 || y.stride_bytes(0) < 0 || up.is_some_and(|u| u.stride_bytes(0) < 0) {
        return Err(Error::InvalidShape { axis: 0, size: rows, reason: "non-negative row strides" });
    }
    let gate_stride = gate.stride_bytes(0) as usize;
    let y_stride = y.stride_bytes(0) as usize;
    let (up_ptr, up_stride) = match up {
        Some(u) => {
            if u.ndim() != 2 {
                return Err(Error::DimensionMismatch { expected: 2, got: u.ndim() });
            }
            let &[up_rows, up_columns] = u.shape() else {
                return Err(Error::DimensionMismatch { expected: 2, got: u.ndim() });
            };
            if (up_rows, up_columns) != (rows, columns) {
                let (axis, expected, got) = if up_rows != rows { (0, rows, up_rows) } else { (1, columns, up_columns) };
                return Err(Error::ShapeMismatch { axis, expected, got });
            }
            (u.as_ptr(), u.stride_bytes(0) as usize)
        }
        None => (core::ptr::null(), 0usize),
    };
    let (capabilities, stream) = (stream.capabilities().bits(), stream.as_raw());
    unsafe {
        Scalar::SWIGLU(
            gate.as_ptr(),
            up_ptr,
            y.as_mut_ptr(),
            rows,
            columns,
            gate_stride,
            up_stride,
            y_stride,
            gate_scale,
            output_scale,
            capabilities,
            stream,
        )
    }
    .check()
}

impl EachSwiGlu for f32 {}

impl private::SwiGlu for f32 {
    const SWIGLU: SwiGluKernel<Self> = nk_each_swiglu_f32_best;
}

impl EachSwiGlu for bf16 {}

impl private::SwiGlu for bf16 {
    const SWIGLU: SwiGluKernel<Self> = nk_each_swiglu_bf16_best;
}

impl EachSwiGlu for e4m3 {}

impl private::SwiGlu for e4m3 {
    const SWIGLU: SwiGluKernel<Self> = nk_each_swiglu_e4m3_best;
}

// endregion: Fused SwiGLU

// region: Grouped RMSNorm

/// Grouped RMSNorm over a row-major __[rows,groups×columns]__ slice, y = x / √(mean(x²) + ε) × γ,
/// where each row holds `groups` independent `columns`-vectors, normalized separately, with
/// `columns` equal to `x.len() / rows / groups`. `gamma` is an optional per-column gain of length
/// `columns`, which defaults to unit scale when `None`.
pub trait EachRmsNorm: Sized + StorageElement + private::RmsNorm {
    /// Grouped RMSNorm of a 2D __[rows,groups×columns]__ tensor into `y` of the same shape.
    ///
    /// Row strides are read from the tensors, so `x` and `y` may be non-contiguous sub-spans, for
    /// example a strided section of a fused activation buffer. `gamma` is an optional per-column
    /// gain of length `columns` (`None` = unit scale). Returns `Err` on a shape mismatch.
    fn rmsnorm_into<XIn, YOut, const RX: usize, const RY: usize>(
        x: &XIn,
        gamma: Option<&[f32]>,
        y: &mut YOut,
        groups: usize,
        epsilon: f32,
    ) -> Result<(), Error>
    where
        XIn: TensorRef<Self, RX> + ?Sized,
        YOut: TensorMut<Self, RY> + ?Sized,
    {
        rmsnorm_with(Self::RMSNORM, x, gamma, y, groups, epsilon, &CpuStream::default())
    }

    /// [`rmsnorm_into`](Self::rmsnorm_into) queued on the stream of `scope`, with its capabilities.
    ///
    /// On a GPU every operand must lie in memory the device reaches, like blocks of a
    /// [`CudaUnifiedAllocator`](crate::CudaUnifiedAllocator).
    fn rmsnorm_into_on<'scope, XIn, YOut, const RX: usize, const RY: usize>(
        x: &'scope XIn,
        gamma: Option<&'scope [f32]>,
        y: &'scope mut YOut,
        groups: usize,
        epsilon: f32,
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<(), Error>
    where
        XIn: TensorRef<Self, RX> + ?Sized,
        YOut: TensorMut<Self, RY> + ?Sized,
    {
        rmsnorm_with(Self::RMSNORM, x, gamma, y, groups, epsilon, scope.stream())
    }
}

/// [`EachRmsNorm::rmsnorm_into`] or [`EachRmsCast::rmscast_into`] through `kernel`, queued on
/// `stream`. A zero-row tensor returns before the gamma-length check, so it never validates gamma.
fn rmsnorm_with<Input, Output, XIn, YOut, const RX: usize, const RY: usize>(
    kernel: RmsNormKernel<Input, Output>,
    x: &XIn,
    gamma: Option<&[f32]>,
    y: &mut YOut,
    groups: usize,
    epsilon: f32,
    stream: &Stream<impl Vendor>,
) -> Result<(), Error>
where
    Input: StorageElement,
    Output: StorageElement,
    XIn: TensorRef<Input, RX> + ?Sized,
    YOut: TensorMut<Output, RY> + ?Sized,
{
    if x.ndim() != 2 {
        return Err(Error::DimensionMismatch { expected: 2, got: x.ndim() });
    }
    if y.ndim() != 2 {
        return Err(Error::DimensionMismatch { expected: 2, got: y.ndim() });
    }
    let (&[rows, width], &[y_rows, y_width]) = (x.shape(), y.shape()) else {
        return Err(Error::DimensionMismatch { expected: 2, got: x.ndim() });
    };
    if (rows, width) != (y_rows, y_width) {
        let (axis, expected, got) = if rows != y_rows { (0, rows, y_rows) } else { (1, width, y_width) };
        return Err(Error::ShapeMismatch { axis, expected, got });
    }
    if groups == 0 || width % groups != 0 {
        return Err(Error::InvalidShape {
            axis: 1,
            size: width,
            reason: "width must be a positive multiple of groups",
        });
    }
    if rows == 0 {
        return Ok(());
    }
    let columns = width / groups;
    if let Some(g) = gamma
        && g.len() != columns
    {
        return Err(Error::ShapeMismatch { axis: 1, expected: columns, got: g.len() });
    }
    if x.stride_bytes(0) < 0 || y.stride_bytes(0) < 0 {
        return Err(Error::InvalidShape { axis: 0, size: rows, reason: "non-negative row strides" });
    }
    let (x_stride, y_stride) = (x.stride_bytes(0) as usize, y.stride_bytes(0) as usize);
    let gamma = gamma.map_or(core::ptr::null(), <[f32]>::as_ptr);
    let (capabilities, stream) = (stream.capabilities().bits(), stream.as_raw());
    unsafe {
        kernel(
            x.as_ptr(),
            gamma,
            y.as_mut_ptr(),
            rows,
            groups,
            columns,
            x_stride,
            y_stride,
            epsilon,
            capabilities,
            stream,
        )
    }
    .check()
}

impl EachRmsNorm for f32 {}

impl private::RmsNorm for f32 {
    const RMSNORM: RmsNormKernel<Self, Self> = nk_each_rmsnorm_f32_best;
}

impl EachRmsNorm for bf16 {}

impl private::RmsNorm for bf16 {
    const RMSNORM: RmsNormKernel<Self, Self> = nk_each_rmsnorm_bf16_best;
}

impl EachRmsNorm for e4m3 {}

impl private::RmsNorm for e4m3 {
    const RMSNORM: RmsNormKernel<Self, Self> = nk_each_rmsnorm_e4m3_best;
}

/// Grouped RMSNorm of the values a dot product of `Self` writes back into `Self`, rounding like the
/// cast into `Self`, so a GEMM output becomes the next GEMM's input in one pass. Integer outputs
/// round to nearest even and saturate, with `gamma` carrying the quantization scale, and `u8` suits
/// only non-negative activations.
pub trait EachRmsCast: Sized + StorageElement + private::RmsCast<<Self as EachRmsCast>::Input> {
    /// What dot products of `Self` write: `f32` for the narrow floats, `f64` for `f32`, and `i32`
    /// or `u32` for `i8` or `u8`.
    type Input: StorageElement;

    /// Grouped RMSNorm of a 2D __[rows,groups×columns]__ tensor of `Self::Input` into `y`, a tensor
    /// of `Self` of the same shape, with ε added to the mean square of the raw input. Returns `Err`
    /// on a shape mismatch.
    fn rmscast_into<XIn, YOut, const RX: usize, const RY: usize>(
        x: &XIn,
        gamma: Option<&[f32]>,
        y: &mut YOut,
        groups: usize,
        epsilon: f32,
    ) -> Result<(), Error>
    where
        XIn: TensorRef<Self::Input, RX> + ?Sized,
        YOut: TensorMut<Self, RY> + ?Sized,
    {
        rmsnorm_with(Self::RMSCAST, x, gamma, y, groups, epsilon, &CpuStream::default())
    }

    /// [`rmscast_into`](Self::rmscast_into) queued on the stream of `scope`, with its capabilities.
    ///
    /// On a GPU every operand must lie in memory the device reaches, like blocks of a
    /// [`CudaUnifiedAllocator`](crate::CudaUnifiedAllocator).
    fn rmscast_into_on<'scope, XIn, YOut, const RX: usize, const RY: usize>(
        x: &'scope XIn,
        gamma: Option<&'scope [f32]>,
        y: &'scope mut YOut,
        groups: usize,
        epsilon: f32,
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<(), Error>
    where
        XIn: TensorRef<Self::Input, RX> + ?Sized,
        YOut: TensorMut<Self, RY> + ?Sized,
    {
        rmsnorm_with(Self::RMSCAST, x, gamma, y, groups, epsilon, scope.stream())
    }
}

impl EachRmsCast for bf16 {
    type Input = f32;
}

impl private::RmsCast<f32> for bf16 {
    const RMSCAST: RmsNormKernel<f32, Self> = nk_each_rmscast_bf16_best;
}

impl EachRmsCast for f16 {
    type Input = f32;
}

impl private::RmsCast<f32> for f16 {
    const RMSCAST: RmsNormKernel<f32, Self> = nk_each_rmscast_f16_best;
}

impl EachRmsCast for e4m3 {
    type Input = f32;
}

impl private::RmsCast<f32> for e4m3 {
    const RMSCAST: RmsNormKernel<f32, Self> = nk_each_rmscast_e4m3_best;
}

impl EachRmsCast for e5m2 {
    type Input = f32;
}

impl private::RmsCast<f32> for e5m2 {
    const RMSCAST: RmsNormKernel<f32, Self> = nk_each_rmscast_e5m2_best;
}

impl EachRmsCast for e2m3 {
    type Input = f32;
}

impl private::RmsCast<f32> for e2m3 {
    const RMSCAST: RmsNormKernel<f32, Self> = nk_each_rmscast_e2m3_best;
}

impl EachRmsCast for e3m2 {
    type Input = f32;
}

impl private::RmsCast<f32> for e3m2 {
    const RMSCAST: RmsNormKernel<f32, Self> = nk_each_rmscast_e3m2_best;
}

impl EachRmsCast for f32 {
    type Input = f64;
}

impl private::RmsCast<f64> for f32 {
    const RMSCAST: RmsNormKernel<f64, Self> = nk_each_rmscast_f32_best;
}

impl EachRmsCast for i8 {
    type Input = i32;
}

impl private::RmsCast<i32> for i8 {
    const RMSCAST: RmsNormKernel<i32, Self> = nk_each_rmscast_i8_best;
}

impl EachRmsCast for u8 {
    type Input = u32;
}

impl private::RmsCast<u32> for u8 {
    const RMSCAST: RmsNormKernel<u32, Self> = nk_each_rmscast_u8_best;
}

// endregion: Grouped RMSNorm

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{TestableType, assert_close, assert_slices_close};
    use crate::types::{FloatLike, NumberLike, bf16, e2m3, e3m2, e4m3, e5m2, f16};

    /// Test a binary elementwise op: convert inputs, apply `op`, compare element-wise.
    fn check_each_binary<Scalar, F>(
        a_vals: &[f32],
        b_vals: &[f32],
        op: F,
        expected_fn: fn(f64, f64) -> f64,
        label: &str,
    ) where
        Scalar: FloatLike + TestableType,
        F: FnOnce(&[Scalar], &[Scalar], &mut [Scalar]) -> Result<(), Error>,
    {
        let a: Vec<Scalar> = a_vals.iter().map(|&v| Scalar::from_f32(v)).collect();
        let b: Vec<Scalar> = b_vals.iter().map(|&v| Scalar::from_f32(v)).collect();
        let mut result = vec![Scalar::zero(); a.len()];
        op(&a, &b, &mut result).unwrap();
        for (i, &r) in result.iter().enumerate() {
            let expected = expected_fn(a_vals[i] as f64, b_vals[i] as f64);
            assert_close(
                r.to_f64(),
                expected,
                Scalar::atol(),
                Scalar::rtol(),
                &format!("{}<{}>[{i}]", label, core::any::type_name::<Scalar>()),
            );
        }
    }

    /// Test a unary elementwise op over generated values.

    // region: Elementwise Operations

    fn check_each_scale<Scalar>(values: &[f32], alpha: f32, beta: f32)
    where
        Scalar: FloatLike + TestableType + EachScale,
        <Scalar as EachScale>::Scalar: FloatLike,
    {
        let a: Vec<Scalar> = values.iter().map(|&v| Scalar::from_f32(v)).collect();
        let mut result = vec![Scalar::zero(); a.len()];
        let alpha_s = <<Scalar as EachScale>::Scalar>::from_f32(alpha);
        let beta_s = <<Scalar as EachScale>::Scalar>::from_f32(beta);
        Scalar::each_scale(&a, alpha_s, beta_s, &mut result).unwrap();
        for (i, r) in result.iter().enumerate() {
            let expected = alpha as f64 * values[i] as f64 + beta as f64;
            assert_close(
                r.to_f64(),
                expected,
                Scalar::atol(),
                Scalar::rtol(),
                &format!("each_scale<{}>[{i}]", core::any::type_name::<Scalar>()),
            );
        }
    }

    fn check_each_sum<Scalar>(values_a: &[f32], values_b: &[f32])
    where
        Scalar: FloatLike + TestableType + EachSum,
    {
        check_each_binary::<Scalar, _>(values_a, values_b, Scalar::each_sum, |a, b| a + b, "each_sum");
    }

    fn check_each_blend<Scalar>(values_a: &[f32], values_b: &[f32], alpha: f32, beta: f32)
    where
        Scalar: FloatLike + TestableType + EachBlend,
        <Scalar as EachBlend>::Scalar: FloatLike,
    {
        let a: Vec<Scalar> = values_a.iter().map(|&v| Scalar::from_f32(v)).collect();
        let b: Vec<Scalar> = values_b.iter().map(|&v| Scalar::from_f32(v)).collect();
        let mut result = vec![Scalar::zero(); a.len()];
        let alpha_s = <<Scalar as EachBlend>::Scalar>::from_f32(alpha);
        let beta_s = <<Scalar as EachBlend>::Scalar>::from_f32(beta);
        Scalar::each_blend(&a, &b, alpha_s, beta_s, &mut result).unwrap();
        for (i, r) in result.iter().enumerate() {
            let expected = alpha as f64 * values_a[i] as f64 + beta as f64 * values_b[i] as f64;
            assert_close(
                r.to_f64(),
                expected,
                Scalar::atol(),
                Scalar::rtol(),
                &format!("each_blend<{}>[{i}]", core::any::type_name::<Scalar>()),
            );
        }
    }

    fn check_each_fma<Scalar>(values_a: &[f32], values_b: &[f32], values_c: &[f32], alpha: f32, beta: f32)
    where
        Scalar: FloatLike + TestableType + EachFma,
        <Scalar as EachFma>::Scalar: FloatLike,
    {
        let a: Vec<Scalar> = values_a.iter().map(|&v| Scalar::from_f32(v)).collect();
        let b: Vec<Scalar> = values_b.iter().map(|&v| Scalar::from_f32(v)).collect();
        let c: Vec<Scalar> = values_c.iter().map(|&v| Scalar::from_f32(v)).collect();
        let mut result = vec![Scalar::zero(); a.len()];
        let alpha_s = <<Scalar as EachFma>::Scalar>::from_f32(alpha);
        let beta_s = <<Scalar as EachFma>::Scalar>::from_f32(beta);
        Scalar::each_fma(&a, &b, &c, alpha_s, beta_s, &mut result).unwrap();
        for (i, r) in result.iter().enumerate() {
            let expected = alpha as f64 * values_a[i] as f64 * values_b[i] as f64 + beta as f64 * values_c[i] as f64;
            assert_close(
                r.to_f64(),
                expected,
                Scalar::atol(),
                Scalar::rtol(),
                &format!("each_fma<{}>[{i}]", core::any::type_name::<Scalar>()),
            );
        }
    }

    #[test]
    fn scale_matches_alpha_x_plus_beta_across_types() {
        check_each_scale::<f32>(&[1.0, 2.0, 3.0, 4.0, 5.0], 2.0, 1.0);
        check_each_scale::<f64>(&[1.0, 2.0, 3.0, 4.0, 5.0], 2.0, 1.0);
        check_each_scale::<f16>(&[1.0, 2.0, 3.0, 4.0, 5.0], 2.0, 1.0);
        check_each_scale::<bf16>(&[1.0, 2.0, 3.0, 4.0, 5.0], 2.0, 1.0);
        check_each_scale::<e2m3>(&[1.0, 2.0, 3.0], 2.0, 0.0);
        check_each_scale::<e4m3>(&[1.0, 2.0, 3.0], 2.0, 0.0);
        check_each_scale::<e5m2>(&[1.0, 2.0], 2.0, 0.0);
        check_each_scale::<e3m2>(&[1.0, 2.0, 3.0], 2.0, 0.0);
        check_each_scale::<i8>(&[1.0, 2.0, 3.0], 2.0, 0.0);
        check_each_scale::<u8>(&[1.0, 2.0, 3.0], 2.0, 0.0);
        check_each_scale::<i32>(&[1.0, 2.0, 3.0, 4.0, 5.0], 2.0, 1.0);
        check_each_scale::<u32>(&[1.0, 2.0, 3.0, 4.0, 5.0], 2.0, 1.0);
        check_each_scale::<i16>(&[1.0, 2.0, 3.0], 2.0, 0.0);
        check_each_scale::<u16>(&[1.0, 2.0, 3.0], 2.0, 0.0);
        check_each_scale::<i64>(&[1.0, 2.0, 3.0, 4.0, 5.0], 2.0, 1.0);
        check_each_scale::<u64>(&[1.0, 2.0, 3.0, 4.0, 5.0], 2.0, 1.0);
    }

    #[test]
    fn sum_adds_elementwise_across_types() {
        check_each_sum::<f32>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
        check_each_sum::<f64>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
        check_each_sum::<f16>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
        check_each_sum::<bf16>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
        check_each_sum::<e2m3>(&[1.0, 2.0, 3.0], &[1.0, 1.0, 1.0]);
        check_each_sum::<e4m3>(&[1.0, 2.0, 3.0], &[1.0, 1.0, 1.0]);
        check_each_sum::<e5m2>(&[1.0, 2.0], &[1.0, 1.0]);
        check_each_sum::<e3m2>(&[1.0, 2.0, 3.0], &[1.0, 1.0, 1.0]);
        check_each_sum::<i8>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
        check_each_sum::<u8>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
        check_each_sum::<i32>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
        check_each_sum::<u32>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
        check_each_sum::<i16>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
        check_each_sum::<u16>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
        check_each_sum::<i64>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
        check_each_sum::<u64>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]);
    }

    #[test]
    fn sum_rejects_mismatched_lengths() {
        let a: Vec<f32> = vec![1.0, 2.0, 3.0];
        let b: Vec<f32> = vec![4.0, 5.0];
        let mut result = vec![0.0f32; a.len()];
        assert_eq!(f32::each_sum(&a, &b, &mut result), Err(Error::ShapeMismatch { axis: 0, expected: 3, got: 2 }));
    }

    #[test]
    fn blend_mixes_elementwise_across_types() {
        check_each_blend::<f32>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 0.5, 0.5);
        check_each_blend::<f64>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 0.5, 0.5);
        check_each_blend::<f16>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 0.5, 0.5);
        check_each_blend::<bf16>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 0.5, 0.5);
        check_each_blend::<e2m3>(&[1.0, 2.0, 3.0], &[1.0, 1.0, 1.0], 0.5, 0.5);
        check_each_blend::<e4m3>(&[1.0, 2.0, 3.0], &[1.0, 1.0, 1.0], 0.5, 0.5);
        check_each_blend::<e5m2>(&[1.0, 2.0], &[1.0, 1.0], 0.5, 0.5);
        check_each_blend::<e3m2>(&[1.0, 2.0, 3.0], &[1.0, 1.0, 1.0], 0.5, 0.5);
        check_each_blend::<i8>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 0.5, 0.5);
        check_each_blend::<u8>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 0.5, 0.5);
    }

    #[test]
    fn fma_multiplies_and_adds_elementwise_across_types() {
        let a = &[1.0, 2.0, 3.0];
        let b = &[2.0, 3.0, 4.0];
        let c = &[1.0, 1.0, 1.0];
        check_each_fma::<f32>(a, b, c, 1.0, 1.0);
        check_each_fma::<f64>(a, b, c, 1.0, 1.0);
        check_each_fma::<f16>(a, b, c, 1.0, 1.0);
        check_each_fma::<bf16>(a, b, c, 1.0, 1.0);
        // e2m3 max is 7.5, so use small inputs that stay in range: 1*1+1=2
        check_each_fma::<e2m3>(&[1.0, 1.0, 1.0], &[1.0, 1.0, 1.0], c, 1.0, 1.0);
        check_each_fma::<e4m3>(a, b, c, 1.0, 1.0);
        let a2 = &[1.0, 2.0];
        let b2 = &[2.0, 3.0];
        let c2 = &[1.0, 1.0];
        check_each_fma::<e5m2>(a2, b2, c2, 1.0, 1.0);
        check_each_fma::<e3m2>(a, b, c, 1.0, 1.0);
        check_each_fma::<i8>(a, b, c, 1.0, 1.0);
        check_each_fma::<u8>(a, b, c, 1.0, 1.0);
        check_each_fma::<i32>(a, b, c, 1.0, 1.0);
        check_each_fma::<u32>(a, b, c, 1.0, 1.0);
        check_each_fma::<i16>(a, b, c, 1.0, 1.0);
        check_each_fma::<u16>(a, b, c, 1.0, 1.0);
        check_each_fma::<i64>(a, b, c, 1.0, 1.0);
        check_each_fma::<u64>(a, b, c, 1.0, 1.0);
    }

    #[test]
    fn scale_and_sum_hold_on_long_inputs() {
        let values: Vec<f32> = (0..1536).map(|i| i as f32).collect();
        check_each_scale::<f32>(&values, 2.0, 0.5);

        let b: Vec<f32> = (0..1536).map(|i| (i as f32) * 2.0).collect();
        check_each_sum::<f32>(&values, &b);
    }

    // endregion: Elementwise Operations

    // region: tensor-shaped wrappers (ScaleOps / SumOps)

    #[test]
    fn sum_ops_add_strided_tensor_views() {
        use crate::tensor::{SliceRange, Tensor};

        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let left = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        let right = Tensor::<f32>::full(&[3, 4], 2.0).unwrap();

        let left_even = left.slice(&[SliceRange::full(), SliceRange::range_step(0, 4, 2)]).unwrap();
        let right_even = right.slice(&[SliceRange::full(), SliceRange::range_step(0, 4, 2)]).unwrap();

        let added = left_even.add_tensor(&right_even).unwrap();
        assert_eq!(added.shape(), &[3, 2]);
        assert_slices_close(added.as_slice(), &[2.0, 4.0, 6.0, 8.0, 10.0, 12.0], "add_tensor");
    }

    #[test]
    fn sum_ops_add_into_an_owning_destination() {
        use crate::{SumOps, tensor::Tensor};

        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let left = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        let right = Tensor::<f32>::full(&[3, 4], 2.0).unwrap();

        let mut out = Tensor::<f32>::full(&[3, 4], 0.0).unwrap();
        left.add_tensor_into(&right, &mut out).unwrap();
        assert_close((*out.flat(0_usize).unwrap()).into(), 2.0, f32::atol(), f32::rtol(), "add_tensor_into[0]");
        assert_close((*out.flat(11_usize).unwrap()).into(), 13.0, f32::atol(), f32::rtol(), "add_tensor_into[11]");
    }

    #[test]
    fn scale_ops_multiply_a_strided_view_by_a_scalar() {
        use crate::tensor::{SliceRange, Tensor};

        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let source = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        let even = source.slice(&[SliceRange::full(), SliceRange::range_step(0, 4, 2)]).unwrap();
        let scaled = even.mul_scalar(0.5).unwrap();
        assert_slices_close(scaled.as_slice(), &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], "mul_scalar");
    }

    #[test]
    fn scale_ops_add_a_scalar_in_place() {
        use crate::tensor::Tensor;

        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let mut tensor = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        tensor.add_scalar_inplace(1.0).unwrap();
        assert_close((*tensor.flat(0_usize).unwrap()).into(), 1.0, f32::atol(), f32::rtol(), "add_scalar_inplace[0]");
        assert_close(
            (*tensor.flat(11_usize).unwrap()).into(),
            12.0,
            f32::atol(),
            f32::rtol(),
            "add_scalar_inplace[11]",
        );
    }

    #[test]
    fn trig_sin_ops_write_a_strided_view_into_a_span() {
        use crate::tensor::{SliceRange, Tensor};

        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let source = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        let even = source.slice(&[SliceRange::full(), SliceRange::range_step(0, 4, 2)]).unwrap();
        let mut sin_out = Tensor::<f32>::full(&[3, 2], 0.0).unwrap();
        {
            let mut span = sin_out.span();
            even.sin_into(&mut span).unwrap();
        }
        assert_eq!(sin_out.shape(), &[3, 2]);
        assert_close((*sin_out.flat(0_usize).unwrap()).into(), 0.0, f32::atol(), f32::rtol(), "sin(0)");
    }

    // endregion

    // region: in-place == out-of-place — TensorSpan ownership of in-place

    #[test]
    fn inplace_scale_matches_out_of_place() {
        use crate::tensor::Tensor;

        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let mut inplace = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        let source = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        inplace.scale_inplace(2.0, 1.0).unwrap();
        let expected = source.view().scale_tensor(2.0, 1.0).unwrap();
        assert_slices_close(inplace.as_slice(), expected.as_slice(), "in-place");
    }

    #[test]
    fn inplace_scale_matches_out_of_place_f64() {
        use crate::tensor::Tensor;

        let data: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let mut inplace = Tensor::<f64>::from_slice(&data, &[3, 4]).unwrap();
        let source = Tensor::<f64>::from_slice(&data, &[3, 4]).unwrap();
        inplace.scale_inplace(-0.5, 3.0).unwrap();
        let expected = source.view().scale_tensor(-0.5, 3.0).unwrap();
        assert_slices_close(inplace.as_slice(), expected.as_slice(), "in-place");
    }

    #[test]
    fn inplace_add_scalar_matches_out_of_place() {
        use crate::tensor::Tensor;

        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let mut inplace = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        let source = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        inplace.add_scalar_inplace(2.5).unwrap();
        let expected = source.view().add_scalar(2.5).unwrap();
        assert_slices_close(inplace.as_slice(), expected.as_slice(), "in-place");
    }

    #[test]
    fn inplace_sin_matches_out_of_place() {
        use crate::tensor::Tensor;

        let data: Vec<f32> = (0..12).map(|i| i as f32 * 0.25).collect();
        let mut inplace = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        let source = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        inplace.sin_inplace().unwrap();
        let expected = source.view().sin().unwrap();
        assert_slices_close(inplace.as_slice(), expected.as_slice(), "in-place");
    }

    #[test]
    fn inplace_add_tensor_matches_out_of_place() {
        use crate::tensor::Tensor;

        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let other = Tensor::<f32>::full(&[3, 4], 2.0).unwrap();
        let mut inplace = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        let source = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        inplace.add_tensor_inplace(&other).unwrap();
        let expected = source.view().add_tensor(&other.view()).unwrap();
        assert_slices_close(inplace.as_slice(), expected.as_slice(), "in-place");
    }

    #[test]
    fn inplace_sub_tensor_matches_out_of_place() {
        use crate::tensor::Tensor;

        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let other = Tensor::<f32>::full(&[3, 4], 3.0).unwrap();
        let mut inplace = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        let source = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        inplace.sub_tensor_inplace(&other).unwrap();
        let expected = source.view().sub_tensor(&other.view()).unwrap();
        assert_slices_close(inplace.as_slice(), expected.as_slice(), "in-place");
    }

    #[test]
    fn inplace_mul_tensor_matches_out_of_place() {
        use crate::tensor::Tensor;

        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let other_data: Vec<f32> = (0..12).map(|i| (i as f32) * 0.5 + 1.0).collect();
        let other = Tensor::<f32>::from_slice(&other_data, &[3, 4]).unwrap();
        let mut inplace = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        let source = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        inplace.mul_tensor_inplace(&other).unwrap();
        let expected = source.view().mul_tensor(&other.view()).unwrap();
        assert_slices_close(inplace.as_slice(), expected.as_slice(), "in-place");
    }

    // endregion

    fn silu(x: f64) -> f64 {
        x / (1.0 + (-x).exp())
    }

    fn check_swiglu<Scalar>(values: &[f32], with_up: bool)
    where
        Scalar: FloatLike + TestableType + EachSwiGlu,
    {
        let rows = 2;
        let gate: Vec<Scalar> = values.iter().map(|&v| Scalar::from_f32(v)).collect();
        let up: Vec<Scalar> = values.iter().map(|&v| Scalar::from_f32(0.5 - v)).collect();
        let columns = gate.len() / rows;
        let gate_t = crate::tensor::Tensor::<Scalar>::from_slice(&gate, &[rows, columns]).unwrap();
        let up_t = crate::tensor::Tensor::<Scalar>::from_slice(&up, &[rows, columns]).unwrap();
        let mut y_t = crate::tensor::Tensor::<Scalar>::full(&[rows, columns], Scalar::zero()).unwrap();
        let up_ref = if with_up { Some(&up_t) } else { None };
        Scalar::swiglu_into(&gate_t, up_ref, &mut y_t, 1.0, 1.0).unwrap();
        let y = y_t.as_slice().to_vec();
        for i in 0..gate.len() {
            let g = Scalar::from_f32(values[i]).to_f64();
            let mut expected = silu(g);
            if with_up {
                expected *= Scalar::from_f32(0.5 - values[i]).to_f64();
            }
            let expected = Scalar::from_f32(expected as f32).to_f64();
            assert_close(
                y[i].to_f64(),
                expected,
                Scalar::atol() * 4.0,
                Scalar::rtol() * 4.0,
                &format!("swiglu<{}>[{i}]", core::any::type_name::<Scalar>()),
            );
        }
    }

    #[test]
    fn swiglu_and_silu_match_their_reference() {
        let values: Vec<f32> = (0..64).map(|i| ((i % 13) as f32 - 6.0) * 0.4).collect();
        check_swiglu::<f32>(&values, true);
        check_swiglu::<f32>(&values, false);
        check_swiglu::<bf16>(&values, true);
        check_swiglu::<e4m3>(&values, true);
    }

    #[test]
    fn swiglu_reads_gate_and_up_from_strided_halves() {
        use crate::tensor::{SliceRange, Tensor};

        // gate|up are the two strided column halves of one __[rows,2×columns]__ buffer, whose row
        // stride is 2×columns.
        let rows = 3;
        let columns = 8;
        let buf: Vec<f32> = (0..rows * 2 * columns).map(|i| ((i % 11) as f32 - 5.0) * 0.3).collect();
        let wide = Tensor::<f32>::from_slice(&buf, &[rows, 2 * columns]).unwrap();
        let gate = wide.view().slice(&[SliceRange::Full, SliceRange::range(0, columns)][..]).unwrap();
        let up = wide.view().slice(&[SliceRange::Full, SliceRange::range(columns, 2 * columns)][..]).unwrap();
        let mut y = Tensor::<f32>::full(&[rows, columns], 0.0f32).unwrap();
        f32::swiglu_into(&gate, Some(&up), &mut y, 1.0, 1.0).unwrap();

        // Contiguous reference over dense copies of the same two halves.
        let mut gate_c = vec![0.0f32; rows * columns];
        let mut up_c = vec![0.0f32; rows * columns];
        for r in 0..rows {
            for c in 0..columns {
                gate_c[r * columns + c] = buf[r * 2 * columns + c];
                up_c[r * columns + c] = buf[r * 2 * columns + columns + c];
            }
        }
        let gate_ct = Tensor::<f32>::from_slice(&gate_c, &[rows, columns]).unwrap();
        let up_ct = Tensor::<f32>::from_slice(&up_c, &[rows, columns]).unwrap();
        let mut y_ref = Tensor::<f32>::full(&[rows, columns], 0.0f32).unwrap();
        f32::swiglu_into(&gate_ct, Some(&up_ct), &mut y_ref, 1.0, 1.0).unwrap();

        let (y_values, y_expected) = (y.as_slice(), y_ref.as_slice());
        for i in 0..rows * columns {
            assert!((y_values[i] - y_expected[i]).abs() < 1e-5, "strided gate|up SwiGLU mismatch at {i}");
        }
    }

    fn check_rmsnorm<Scalar>(values: &[f32], rows: usize, groups: usize)
    where
        Scalar: FloatLike + TestableType + EachRmsNorm,
    {
        let x: Vec<Scalar> = values.iter().map(|&v| Scalar::from_f32(v)).collect();
        let columns = x.len() / rows / groups;
        let width = x.len() / rows;
        let gamma: Vec<f32> = (0..columns).map(|i| 1.0 + 0.01 * i as f32).collect();
        let x_t = Tensor::<Scalar>::from_slice(&x, &[rows, width]).unwrap();
        let mut y_t = Tensor::<Scalar>::full(&[rows, width], Scalar::zero()).unwrap();
        Scalar::rmsnorm_into(&x_t, Some(&gamma), &mut y_t, groups, 1e-6).unwrap();
        let y = y_t.as_slice().to_vec();
        for r in 0..rows {
            for g in 0..groups {
                let base = (r * groups + g) * columns;
                let mean_square: f64 = (0..columns)
                    .map(|c| {
                        let v = Scalar::from_f32(values[base + c]).to_f64();
                        v * v
                    })
                    .sum::<f64>()
                    / columns as f64;
                let inverse_rms = 1.0 / (mean_square + 1e-6).sqrt();
                for c in 0..columns {
                    let v = Scalar::from_f32(values[base + c]).to_f64();
                    // round the reference through the dtype, matching what the kernel stores
                    let expected = Scalar::from_f32((v * inverse_rms * gamma[c] as f64) as f32).to_f64();
                    assert_close(
                        y[base + c].to_f64(),
                        expected,
                        Scalar::atol() * 4.0,
                        Scalar::rtol() * 4.0,
                        &format!("rmsnorm<{}>[{base}+{c}]", core::any::type_name::<Scalar>()),
                    );
                }
            }
        }
    }

    #[test]
    fn rmsnorm_normalizes_each_group() {
        let values: Vec<f32> = (0..96).map(|i| ((i % 17) as f32 - 8.0) * 0.3).collect();
        check_rmsnorm::<f32>(&values, 3, 1);
        check_rmsnorm::<f32>(&values, 3, 2);
        check_rmsnorm::<bf16>(&values, 3, 1);
        check_rmsnorm::<e4m3>(&values, 3, 2);
    }

    #[test]
    fn rmscast_i8_rounds_and_saturates() {
        // Values of ±8 give an inverse RMS within an ULP of 1/8, so the gains stay off the ties
        let x: Vec<i32> = (0..8).map(|i| if i % 2 == 0 { 8 } else { -8 }).collect();
        let gamma = [0.25f32, 1.75, 2.75, -2.25, 126.25, 127.75, 300.0, 300.0];
        let x_t = Tensor::<i32>::from_slice(&x, &[1, 8]).unwrap();
        let mut y_t = Tensor::<i8>::full(&[1, 8], 0).unwrap();
        i8::rmscast_into(&x_t, Some(&gamma), &mut y_t, 1, 1e-6).unwrap();
        assert_eq!(y_t.as_slice(), &[0, -2, 3, 2, 126, -128, 127, -128]);
    }

    /// Every `_on` verb, its operands and coefficients in unified memory, writes what its CPU verb
    /// does, on the CPU's stream and the first GPU's.
    #[test]
    fn each_verbs_on_a_stream_match() {
        use crate::{
            Allocator, Global, PackAllocator,
            capabilities::{Capability, on_first_gpu},
        };

        fn check<Alloc: PackAllocator + Allocator + Copy>(unified: Alloc) {
            let stream = unified.stream();
            let values: Vec<f32> = (0..36).map(|i| ((i % 11) as f32 - 5.0) * 0.375).collect();
            let (mut a, mut b, mut found) = (Vec::new_in(unified), Vec::new_in(unified), Vec::new_in(unified));
            a.extend(values.iter().copied());
            b.extend(values.iter().rev().copied());
            found.resize(values.len(), f32::NAN);
            let mut coefficients = Vec::new_in(unified);
            coefficients.extend([1.5_f32, -0.25]);
            let (alpha, beta) = (&coefficients[0], &coefficients[1]);
            let mut expected = vec![0.0_f32; values.len()];
            // Metal has no scale, blend or FMA kernels, which C reports rather than falling back.
            let metal = stream.capabilities().contains(Capability::Metal);
            let expect = |queued: Result<(), Error>, found: &[f32], expected: &[f32], tag: &str| match metal {
                true => assert_eq!(queued, Err(Error::KernelFailed { status: Status::MissingKernel }), "{tag}"),
                false => {
                    queued.unwrap();
                    assert_slices_close(found, expected, tag);
                }
            };

            f32::each_sum(&a, &b, &mut expected).unwrap();
            stream.scope(|scope| f32::each_sum_on(&a, &b, &mut found, scope)).unwrap();
            assert_slices_close(&found, &expected, "each_sum_on");
            // C has no `f16c` kernels, so a CPU stream runs the Rust ones that the CPU verbs run.
            let complex = [f16c::from_real_imag(f16::from_f32(1.5), f16::from_f32(-2.0)); 3];
            let (mut complex_found, mut complex_expected) = ([f16c::default(); 3], [f16c::default(); 3]);
            f16c::each_fma(&complex, &complex, &complex, complex[0], complex[1], &mut complex_expected).unwrap();
            let cpu = CpuStream::default();
            let (alpha_c, beta_c) = (&complex[0], &complex[1]);
            let queued = cpu.scope(|scope| {
                f16c::each_fma_on(&complex, &complex, &complex, alpha_c, beta_c, &mut complex_found, scope)
            });
            queued.unwrap();
            assert_eq!(complex_found, complex_expected);
            f32::each_scale(&a, *alpha, *beta, &mut expected).unwrap();
            let queued = stream.scope(|scope| f32::each_scale_on(&a, alpha, beta, &mut found, scope));
            expect(queued, &found, &expected, "each_scale_on");
            f32::each_blend(&a, &b, *alpha, *beta, &mut expected).unwrap();
            let queued = stream.scope(|scope| f32::each_blend_on(&a, &b, alpha, beta, &mut found, scope));
            expect(queued, &found, &expected, "each_blend_on");
            f32::each_fma(&a, &b, &a, *alpha, *beta, &mut expected).unwrap();
            let queued = stream.scope(|scope| f32::each_fma_on(&a, &b, &a, alpha, beta, &mut found, scope));
            expect(queued, &found, &expected, "each_fma_on");

            let (rows, width, groups) = (3, 12, 2);
            let gate: Tensor<_, _> = Tensor::from_slice_in(&a, &[rows, width], unified).unwrap();
            let up: Tensor<_, _> = Tensor::from_slice_in(&b, &[rows, width], unified).unwrap();
            let mut y: Tensor<_, _> = Tensor::full_in(&[rows, width], f32::NAN, unified).unwrap();
            let mut y_expected = Tensor::<f32>::full(&[rows, width], 0.0).unwrap();
            f32::swiglu_into(&gate, Some(&up), &mut y_expected, 1.0, 0.5).unwrap();
            stream.scope(|scope| f32::swiglu_into_on(&gate, Some(&up), &mut y, 1.0, 0.5, scope)).unwrap();
            assert_slices_close(y.as_slice(), y_expected.as_slice(), "swiglu_into_on");

            let mut gamma = Vec::new_in(unified);
            gamma.extend((0..width / groups).map(|i| 1.0 + 0.125 * i as f32));
            let narrow: Vec<bf16> = values.iter().map(|&value| bf16::from_f32(value)).collect();
            let x: Tensor<_, _> = Tensor::from_slice_in(&narrow, &[rows, width], unified).unwrap();
            let mut y: Tensor<_, _> = Tensor::full_in(&[rows, width], bf16::from_f32(f32::NAN), unified).unwrap();
            let mut y_expected = Tensor::<bf16>::full(&[rows, width], bf16::ZERO).unwrap();
            bf16::rmsnorm_into(&x, Some(&gamma[..]), &mut y_expected, groups, 1e-6).unwrap();
            stream.scope(|scope| bf16::rmsnorm_into_on(&x, Some(&gamma[..]), &mut y, groups, 1e-6, scope)).unwrap();
            assert_slices_close(y.as_slice(), y_expected.as_slice(), "rmsnorm_into_on");
            let mut y: Tensor<_, _> = Tensor::full_in(&[rows, width], bf16::from_f32(f32::NAN), unified).unwrap();
            bf16::rmscast_into(&gate, Some(&gamma[..]), &mut y_expected, groups, 1e-6).unwrap();
            stream.scope(|scope| bf16::rmscast_into_on(&gate, Some(&gamma[..]), &mut y, groups, 1e-6, scope)).unwrap();
            assert_slices_close(y.as_slice(), y_expected.as_slice(), "rmscast_into_on");
        }
        check(Global);
        on_first_gpu(|unified| check(unified), |unified| check(unified), |unified| check(unified));
    }
}
