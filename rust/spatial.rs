//! Spatial similarity: angular, also called cosine, and Euclidean distances.
//!
//! This module provides:
//!
//! - [`Angular`]: Cosine distance (1 - cosine similarity)
//! - [`SqEuclidean`]: Squared L2 distance
//! - [`Euclidean`]: L2 distance
//! - [`SpatialSimilarity`]: Blanket trait combining [`Dot`] + `Angular` + `Euclidean`
//!
//! # Accumulator Widening — The Core Value Proposition
//!
//! Every spatial kernel promotes its accumulator to a wider type than the inputs, which is not
//! cosmetic — on long vectors of low-precision data, naive same-width accumulation overflows
//! silently for integers or loses huge amounts of precision for half-floats. NumKong widens
//! systematically so every kernel in this module returns a result that matches a textbook-accurate
//! reference in the wide type:
//!
//! - __`f32` → `f64`__: single-precision inputs accumulate in double precision.
//! - __`f16` → `f32`__ and __`bf16` → `f32`__: half-precision norms and distances
//!   accumulate in `f32` rather than clamping at `f16::MAX = 65 504`.
//! - __`i8` → `i32`__ (unsigned `u8` → `u32`): byte-level quantised inputs widen
//!   into 32-bit integer accumulators.
//! - __FP8 variants__ — `e4m3` / `e5m2` / `e2m3` / `e3m2` — all accumulate in `f32`.
//! - __4-bit packed__ `i4x2` / `u4x2` behave like `i8` / `u8` but compute over
//!   double the element count because each byte holds two logical values.
//!
//! # Example — Euclidean Distance
//!
//! ```
//! use numkong::Euclidean;
//!
//! let a = vec![1.0_f32, 2.0, 3.0];
//! let b = vec![4.0_f32, 5.0, 6.0];
//! let dist = f32::euclidean(&a, &b).unwrap();
//! assert!((dist - 27.0_f64.sqrt()).abs() < 1e-6);
//! ```
//!
//! File: rust/spatial.rs
//! Author: Ash Vardanian
//! Date: March 8, 2026

// Supplies the `Dot` supertrait bound for the `SpatialSimilarity` bundle below.
use core::{ffi::c_void, ptr::null_mut};

use crate::{
    capabilities::{Capabilities, StatusCode, nk_capability_t, nk_size_t, nk_status_t},
    cast::{Mxfp4, Mxfp6E2m3, Mxfp6E3m2, Mxfp8E4m3, Mxfp8E5m2, Nvfp4},
    dot::Dot,
    tensor::{Allocator, BlockScaledTensorView, Error, check_len},
    types::{PlainDType, bf16, e2m1x2, e2m3, e3m2, e4m3, e5m2, f16, i4x2, u1x8, u4x2},
};

#[link(name = "numkong")]
unsafe extern "C" {

    // Spatial similarity/distance functions
    fn nk_angular_i8_best(
        a: *const i8,
        b: *const i8,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angular_u8_best(
        a: *const u8,
        b: *const u8,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angular_f16_best(
        a: *const u16,
        b: *const u16,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angular_bf16_best(
        a: *const u16,
        b: *const u16,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angular_e4m3_best(
        a: *const u8,
        b: *const u8,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angular_e5m2_best(
        a: *const u8,
        b: *const u8,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angular_e2m3_best(
        a: *const u8,
        b: *const u8,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angular_e3m2_best(
        a: *const u8,
        b: *const u8,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angular_f32_best(
        a: *const f32,
        b: *const f32,
        c: nk_size_t,
        d: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angular_f64_best(
        a: *const f64,
        b: *const f64,
        c: nk_size_t,
        d: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_sqeuclidean_i8_best(
        a: *const i8,
        b: *const i8,
        c: nk_size_t,
        d: *mut u32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_u8_best(
        a: *const u8,
        b: *const u8,
        c: nk_size_t,
        d: *mut u32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_f16_best(
        a: *const u16,
        b: *const u16,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_bf16_best(
        a: *const u16,
        b: *const u16,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_e4m3_best(
        a: *const u8,
        b: *const u8,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_e5m2_best(
        a: *const u8,
        b: *const u8,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_e2m3_best(
        a: *const u8,
        b: *const u8,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_e3m2_best(
        a: *const u8,
        b: *const u8,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_f32_best(
        a: *const f32,
        b: *const f32,
        c: nk_size_t,
        d: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_f64_best(
        a: *const f64,
        b: *const f64,
        c: nk_size_t,
        d: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_euclidean_i8_best(
        a: *const i8,
        b: *const i8,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_u8_best(
        a: *const u8,
        b: *const u8,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_f16_best(
        a: *const u16,
        b: *const u16,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_bf16_best(
        a: *const u16,
        b: *const u16,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_e4m3_best(
        a: *const u8,
        b: *const u8,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_e5m2_best(
        a: *const u8,
        b: *const u8,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_e2m3_best(
        a: *const u8,
        b: *const u8,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_e3m2_best(
        a: *const u8,
        b: *const u8,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_f32_best(
        a: *const f32,
        b: *const f32,
        c: nk_size_t,
        d: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_f64_best(
        a: *const f64,
        b: *const f64,
        c: nk_size_t,
        d: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    // 4-bit integer kernels
    fn nk_sqeuclidean_i4_best(
        a: *const u8,
        b: *const u8,
        n: nk_size_t,
        result: *mut u32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_u4_best(
        a: *const u8,
        b: *const u8,
        n: nk_size_t,
        result: *mut u32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_e2m1_best(
        a: *const u8,
        b: *const u8,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_u1_best(
        a: *const u8,
        b: *const u8,
        n: nk_size_t,
        result: *mut u32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_i4_best(
        a: *const u8,
        b: *const u8,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_u4_best(
        a: *const u8,
        b: *const u8,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angular_i4_best(
        a: *const u8,
        b: *const u8,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angular_u4_best(
        a: *const u8,
        b: *const u8,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    // Untyped, as each block-scaled kernel reads its vectors through its own `nk_<format>_cref_t`
    fn nk_angular_nvfp4_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angular_mxfp4_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angular_mxfp6e2m3_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angular_mxfp6e3m2_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angular_mxfp8e4m3_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angular_mxfp8e5m2_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_nvfp4_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_mxfp4_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_mxfp6e2m3_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_mxfp6e3m2_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_mxfp8e4m3_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclidean_mxfp8e5m2_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_nvfp4_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_mxfp4_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_mxfp6e2m3_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_mxfp6e3m2_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_mxfp8e4m3_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclidean_mxfp8e5m2_best(
        a: *const c_void,
        b: *const c_void,
        n: nk_size_t,
        result: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
}

// region: Angular

/// Computes the __angular distance__, also called cosine distance, between two vectors.
///
/// d = 1 − (a · b) / (‖a‖ × ‖b‖)
///
/// Range: \[0, 2\]. Fails with [`Error::ShapeMismatch`] if lengths differ, or
/// [`Error::KernelFailed`] carrying the kernel's status.
///
/// Implemented for: `f64`, `f32`, `f16`, `bf16`, `i8`, `u8`, `e4m3`, `e5m2`, `e2m3`, `e3m2`,
/// `i4x2`, `u4x2`, and the block-scaled formats over a [`BlockScaledTensorView`] of each vector.
pub trait Angular<First: ?Sized = [Self], Second: ?Sized = First>: Sized {
    /// Result type of the angular distance.
    type Output;
    /// Computes the angular distance between two equally long vectors.
    fn angular(a: &First, b: &Second) -> Result<Self::Output, Error>;
}

impl Angular for f64 {
    type Output = f64;
    fn angular(a: &[Self], b: &[Self]) -> Result<Self::Output, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_angular_f64_best(a.as_ptr(), b.as_ptr(), a.len(), &mut result, Capabilities::CPUS.bits(), null_mut())
        }
        .check()?;
        Ok(result)
    }
}

impl Angular for f32 {
    type Output = f64;
    fn angular(a: &[Self], b: &[Self]) -> Result<Self::Output, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_angular_f32_best(a.as_ptr(), b.as_ptr(), a.len(), &mut result, Capabilities::CPUS.bits(), null_mut())
        }
        .check()?;
        Ok(result)
    }
}

impl Angular for f16 {
    type Output = f32;
    fn angular(a: &[Self], b: &[Self]) -> Result<Self::Output, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_angular_f16_best(
                a.as_ptr() as *const u16,
                b.as_ptr() as *const u16,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl Angular for bf16 {
    type Output = f32;
    fn angular(a: &[Self], b: &[Self]) -> Result<Self::Output, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_angular_bf16_best(
                a.as_ptr() as *const u16,
                b.as_ptr() as *const u16,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl Angular for i8 {
    type Output = f32;
    fn angular(a: &[Self], b: &[Self]) -> Result<Self::Output, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_angular_i8_best(a.as_ptr(), b.as_ptr(), a.len(), &mut result, Capabilities::CPUS.bits(), null_mut())
        }
        .check()?;
        Ok(result)
    }
}

impl Angular for u8 {
    type Output = f32;
    fn angular(a: &[Self], b: &[Self]) -> Result<Self::Output, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_angular_u8_best(a.as_ptr(), b.as_ptr(), a.len(), &mut result, Capabilities::CPUS.bits(), null_mut())
        }
        .check()?;
        Ok(result)
    }
}

impl Angular for e4m3 {
    type Output = f32;
    fn angular(a: &[Self], b: &[Self]) -> Result<Self::Output, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_angular_e4m3_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl Angular for e5m2 {
    type Output = f32;
    fn angular(a: &[Self], b: &[Self]) -> Result<Self::Output, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_angular_e5m2_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl Angular for e2m3 {
    type Output = f32;
    fn angular(a: &[Self], b: &[Self]) -> Result<Self::Output, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_angular_e2m3_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl Angular for e3m2 {
    type Output = f32;
    fn angular(a: &[Self], b: &[Self]) -> Result<Self::Output, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_angular_e3m2_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl Angular for i4x2 {
    type Output = f32;
    fn angular(a: &[Self], b: &[Self]) -> Result<Self::Output, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        let element_count = a.len() * Self::dimensions_per_value();
        unsafe {
            nk_angular_i4_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                element_count,
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl Angular for u4x2 {
    type Output = f32;
    fn angular(a: &[Self], b: &[Self]) -> Result<Self::Output, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        let element_count = a.len() * Self::dimensions_per_value();
        unsafe {
            nk_angular_u4_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                element_count,
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

// endregion: Angular

// region: Euclidean

/// Computes the __squared Euclidean distance__, the squared L2 norm of the difference, between two
/// vectors.
///
/// d = ∑ᵢ (aᵢ − bᵢ)²
///
/// Range: \[0, ∞). Fails with [`Error::ShapeMismatch`] if lengths differ, or
/// [`Error::KernelFailed`] carrying the kernel's status.
///
/// Implemented for every [`Euclidean`] type, and for `e2m1x2` and `u1x8`, which have no Euclidean
/// kernel. On `u1x8` it counts the differing bits.
pub trait SqEuclidean<First: ?Sized = [Self], Second: ?Sized = First>: Sized {
    /// Result type of the squared Euclidean distance.
    type SqEuclideanOutput;

    /// Squared Euclidean distance, i.e. L2². Faster than `euclidean` for comparisons.
    fn sqeuclidean(a: &First, b: &Second) -> Result<Self::SqEuclideanOutput, Error>;
}

/// Computes the __Euclidean distance__, the L2 norm of the difference, between two vectors.
///
/// d = √(∑ᵢ (aᵢ − bᵢ)²)
///
/// Range: \[0, ∞). Fails with [`Error::ShapeMismatch`] if lengths differ, or
/// [`Error::KernelFailed`] carrying the kernel's status.
///
/// Implemented for: `f64`, `f32`, `f16`, `bf16`, `i8`, `u8`, `e4m3`, `e5m2`, `e2m3`, `e3m2`,
/// `i4x2`, `u4x2`, and the block-scaled formats over a [`BlockScaledTensorView`] of each vector.
pub trait Euclidean<First: ?Sized = [Self], Second: ?Sized = First>: SqEuclidean<First, Second> {
    /// Result type of the Euclidean distance.
    type EuclideanOutput;

    /// Euclidean distance, i.e. L2. True metric distance.
    fn euclidean(a: &First, b: &Second) -> Result<Self::EuclideanOutput, Error>;
}

impl SqEuclidean for f64 {
    type SqEuclideanOutput = f64;

    fn sqeuclidean(a: &[Self], b: &[Self]) -> Result<Self::SqEuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::SqEuclideanOutput = 0.0;
        unsafe {
            nk_sqeuclidean_f64_best(a.as_ptr(), b.as_ptr(), a.len(), &mut result, Capabilities::CPUS.bits(), null_mut())
        }
        .check()?;
        Ok(result)
    }
}

impl Euclidean for f64 {
    type EuclideanOutput = f64;

    fn euclidean(a: &[Self], b: &[Self]) -> Result<Self::EuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::EuclideanOutput = 0.0;
        unsafe {
            nk_euclidean_f64_best(a.as_ptr(), b.as_ptr(), a.len(), &mut result, Capabilities::CPUS.bits(), null_mut())
        }
        .check()?;
        Ok(result)
    }
}

impl SqEuclidean for f32 {
    type SqEuclideanOutput = f64;

    fn sqeuclidean(a: &[Self], b: &[Self]) -> Result<Self::SqEuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::SqEuclideanOutput = 0.0;
        unsafe {
            nk_sqeuclidean_f32_best(a.as_ptr(), b.as_ptr(), a.len(), &mut result, Capabilities::CPUS.bits(), null_mut())
        }
        .check()?;
        Ok(result)
    }
}

impl Euclidean for f32 {
    type EuclideanOutput = f64;

    fn euclidean(a: &[Self], b: &[Self]) -> Result<Self::EuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::EuclideanOutput = 0.0;
        unsafe {
            nk_euclidean_f32_best(a.as_ptr(), b.as_ptr(), a.len(), &mut result, Capabilities::CPUS.bits(), null_mut())
        }
        .check()?;
        Ok(result)
    }
}

impl SqEuclidean for f16 {
    type SqEuclideanOutput = f32;

    fn sqeuclidean(a: &[Self], b: &[Self]) -> Result<Self::SqEuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::SqEuclideanOutput = 0.0;
        unsafe {
            nk_sqeuclidean_f16_best(
                a.as_ptr() as *const u16,
                b.as_ptr() as *const u16,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl Euclidean for f16 {
    type EuclideanOutput = f32;

    fn euclidean(a: &[Self], b: &[Self]) -> Result<Self::EuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::EuclideanOutput = 0.0;
        unsafe {
            nk_euclidean_f16_best(
                a.as_ptr() as *const u16,
                b.as_ptr() as *const u16,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl SqEuclidean for bf16 {
    type SqEuclideanOutput = f32;

    fn sqeuclidean(a: &[Self], b: &[Self]) -> Result<Self::SqEuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::SqEuclideanOutput = 0.0;
        unsafe {
            nk_sqeuclidean_bf16_best(
                a.as_ptr() as *const u16,
                b.as_ptr() as *const u16,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl Euclidean for bf16 {
    type EuclideanOutput = f32;

    fn euclidean(a: &[Self], b: &[Self]) -> Result<Self::EuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::EuclideanOutput = 0.0;
        unsafe {
            nk_euclidean_bf16_best(
                a.as_ptr() as *const u16,
                b.as_ptr() as *const u16,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl SqEuclidean for i8 {
    type SqEuclideanOutput = u32;

    fn sqeuclidean(a: &[Self], b: &[Self]) -> Result<Self::SqEuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::SqEuclideanOutput = 0;
        unsafe {
            nk_sqeuclidean_i8_best(a.as_ptr(), b.as_ptr(), a.len(), &mut result, Capabilities::CPUS.bits(), null_mut())
        }
        .check()?;
        Ok(result)
    }
}

impl Euclidean for i8 {
    type EuclideanOutput = f32;

    fn euclidean(a: &[Self], b: &[Self]) -> Result<Self::EuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::EuclideanOutput = 0.0;
        unsafe {
            nk_euclidean_i8_best(a.as_ptr(), b.as_ptr(), a.len(), &mut result, Capabilities::CPUS.bits(), null_mut())
        }
        .check()?;
        Ok(result)
    }
}

impl SqEuclidean for u8 {
    type SqEuclideanOutput = u32;

    fn sqeuclidean(a: &[Self], b: &[Self]) -> Result<Self::SqEuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::SqEuclideanOutput = 0;
        unsafe {
            nk_sqeuclidean_u8_best(a.as_ptr(), b.as_ptr(), a.len(), &mut result, Capabilities::CPUS.bits(), null_mut())
        }
        .check()?;
        Ok(result)
    }
}

impl Euclidean for u8 {
    type EuclideanOutput = f32;

    fn euclidean(a: &[Self], b: &[Self]) -> Result<Self::EuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::EuclideanOutput = 0.0;
        unsafe {
            nk_euclidean_u8_best(a.as_ptr(), b.as_ptr(), a.len(), &mut result, Capabilities::CPUS.bits(), null_mut())
        }
        .check()?;
        Ok(result)
    }
}

impl SqEuclidean for e4m3 {
    type SqEuclideanOutput = f32;

    fn sqeuclidean(a: &[Self], b: &[Self]) -> Result<Self::SqEuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::SqEuclideanOutput = 0.0;
        unsafe {
            nk_sqeuclidean_e4m3_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl Euclidean for e4m3 {
    type EuclideanOutput = f32;

    fn euclidean(a: &[Self], b: &[Self]) -> Result<Self::EuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::EuclideanOutput = 0.0;
        unsafe {
            nk_euclidean_e4m3_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl SqEuclidean for e5m2 {
    type SqEuclideanOutput = f32;

    fn sqeuclidean(a: &[Self], b: &[Self]) -> Result<Self::SqEuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::SqEuclideanOutput = 0.0;
        unsafe {
            nk_sqeuclidean_e5m2_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl Euclidean for e5m2 {
    type EuclideanOutput = f32;

    fn euclidean(a: &[Self], b: &[Self]) -> Result<Self::EuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::EuclideanOutput = 0.0;
        unsafe {
            nk_euclidean_e5m2_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl SqEuclidean for e2m3 {
    type SqEuclideanOutput = f32;

    fn sqeuclidean(a: &[Self], b: &[Self]) -> Result<Self::SqEuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::SqEuclideanOutput = 0.0;
        unsafe {
            nk_sqeuclidean_e2m3_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl Euclidean for e2m3 {
    type EuclideanOutput = f32;

    fn euclidean(a: &[Self], b: &[Self]) -> Result<Self::EuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::EuclideanOutput = 0.0;
        unsafe {
            nk_euclidean_e2m3_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl SqEuclidean for e3m2 {
    type SqEuclideanOutput = f32;

    fn sqeuclidean(a: &[Self], b: &[Self]) -> Result<Self::SqEuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::SqEuclideanOutput = 0.0;
        unsafe {
            nk_sqeuclidean_e3m2_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl Euclidean for e3m2 {
    type EuclideanOutput = f32;

    fn euclidean(a: &[Self], b: &[Self]) -> Result<Self::EuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::EuclideanOutput = 0.0;
        unsafe {
            nk_euclidean_e3m2_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                a.len(),
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl SqEuclidean for i4x2 {
    type SqEuclideanOutput = u32;

    fn sqeuclidean(a: &[Self], b: &[Self]) -> Result<Self::SqEuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::SqEuclideanOutput = 0;
        let element_count = a.len() * Self::dimensions_per_value();
        unsafe {
            nk_sqeuclidean_i4_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                element_count,
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl Euclidean for i4x2 {
    type EuclideanOutput = f32;

    fn euclidean(a: &[Self], b: &[Self]) -> Result<Self::EuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::EuclideanOutput = 0.0;
        let element_count = a.len() * Self::dimensions_per_value();
        unsafe {
            nk_euclidean_i4_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                element_count,
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl SqEuclidean for u4x2 {
    type SqEuclideanOutput = u32;

    fn sqeuclidean(a: &[Self], b: &[Self]) -> Result<Self::SqEuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::SqEuclideanOutput = 0;
        let element_count = a.len() * Self::dimensions_per_value();
        unsafe {
            nk_sqeuclidean_u4_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                element_count,
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl Euclidean for u4x2 {
    type EuclideanOutput = f32;

    fn euclidean(a: &[Self], b: &[Self]) -> Result<Self::EuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::EuclideanOutput = 0.0;
        let element_count = a.len() * Self::dimensions_per_value();
        unsafe {
            nk_euclidean_u4_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                element_count,
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl SqEuclidean for e2m1x2 {
    type SqEuclideanOutput = f32;

    fn sqeuclidean(a: &[Self], b: &[Self]) -> Result<Self::SqEuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::SqEuclideanOutput = 0.0;
        let element_count = a.len() * Self::dimensions_per_value();
        unsafe {
            nk_sqeuclidean_e2m1_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                element_count,
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

impl SqEuclidean for u1x8 {
    type SqEuclideanOutput = u32;

    fn sqeuclidean(a: &[Self], b: &[Self]) -> Result<Self::SqEuclideanOutput, Error> {
        check_len(a.len(), b.len())?;
        let mut result: Self::SqEuclideanOutput = 0;
        let element_count = a.len() * Self::dimensions_per_value();
        unsafe {
            nk_sqeuclidean_u1_best(
                a.as_ptr() as *const u8,
                b.as_ptr() as *const u8,
                element_count,
                &mut result,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(result)
    }
}

// endregion: Euclidean

// region: Block-Scaled

impl<A: Allocator, B: Allocator> Angular<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Nvfp4
{
    type Output = f32;
    fn angular(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::Output, Error> {
        a.pairwise(b, nk_angular_nvfp4_best)
    }
}

impl<A: Allocator, B: Allocator> SqEuclidean<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Nvfp4
{
    type SqEuclideanOutput = f32;
    fn sqeuclidean(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::SqEuclideanOutput, Error> {
        a.pairwise(b, nk_sqeuclidean_nvfp4_best)
    }
}

impl<A: Allocator, B: Allocator> Euclidean<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Nvfp4
{
    type EuclideanOutput = f32;
    fn euclidean(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::EuclideanOutput, Error> {
        a.pairwise(b, nk_euclidean_nvfp4_best)
    }
}

impl<A: Allocator, B: Allocator> Angular<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Mxfp4
{
    type Output = f32;
    fn angular(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::Output, Error> {
        a.pairwise(b, nk_angular_mxfp4_best)
    }
}

impl<A: Allocator, B: Allocator> SqEuclidean<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Mxfp4
{
    type SqEuclideanOutput = f32;
    fn sqeuclidean(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::SqEuclideanOutput, Error> {
        a.pairwise(b, nk_sqeuclidean_mxfp4_best)
    }
}

impl<A: Allocator, B: Allocator> Euclidean<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Mxfp4
{
    type EuclideanOutput = f32;
    fn euclidean(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::EuclideanOutput, Error> {
        a.pairwise(b, nk_euclidean_mxfp4_best)
    }
}

impl<A: Allocator, B: Allocator> Angular<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Mxfp6E2m3
{
    type Output = f32;
    fn angular(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::Output, Error> {
        a.pairwise(b, nk_angular_mxfp6e2m3_best)
    }
}

impl<A: Allocator, B: Allocator> SqEuclidean<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Mxfp6E2m3
{
    type SqEuclideanOutput = f32;
    fn sqeuclidean(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::SqEuclideanOutput, Error> {
        a.pairwise(b, nk_sqeuclidean_mxfp6e2m3_best)
    }
}

impl<A: Allocator, B: Allocator> Euclidean<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Mxfp6E2m3
{
    type EuclideanOutput = f32;
    fn euclidean(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::EuclideanOutput, Error> {
        a.pairwise(b, nk_euclidean_mxfp6e2m3_best)
    }
}

impl<A: Allocator, B: Allocator> Angular<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Mxfp6E3m2
{
    type Output = f32;
    fn angular(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::Output, Error> {
        a.pairwise(b, nk_angular_mxfp6e3m2_best)
    }
}

impl<A: Allocator, B: Allocator> SqEuclidean<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Mxfp6E3m2
{
    type SqEuclideanOutput = f32;
    fn sqeuclidean(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::SqEuclideanOutput, Error> {
        a.pairwise(b, nk_sqeuclidean_mxfp6e3m2_best)
    }
}

impl<A: Allocator, B: Allocator> Euclidean<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Mxfp6E3m2
{
    type EuclideanOutput = f32;
    fn euclidean(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::EuclideanOutput, Error> {
        a.pairwise(b, nk_euclidean_mxfp6e3m2_best)
    }
}

impl<A: Allocator, B: Allocator> Angular<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Mxfp8E4m3
{
    type Output = f32;
    fn angular(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::Output, Error> {
        a.pairwise(b, nk_angular_mxfp8e4m3_best)
    }
}

impl<A: Allocator, B: Allocator> SqEuclidean<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Mxfp8E4m3
{
    type SqEuclideanOutput = f32;
    fn sqeuclidean(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::SqEuclideanOutput, Error> {
        a.pairwise(b, nk_sqeuclidean_mxfp8e4m3_best)
    }
}

impl<A: Allocator, B: Allocator> Euclidean<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Mxfp8E4m3
{
    type EuclideanOutput = f32;
    fn euclidean(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::EuclideanOutput, Error> {
        a.pairwise(b, nk_euclidean_mxfp8e4m3_best)
    }
}

impl<A: Allocator, B: Allocator> Angular<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Mxfp8E5m2
{
    type Output = f32;
    fn angular(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::Output, Error> {
        a.pairwise(b, nk_angular_mxfp8e5m2_best)
    }
}

impl<A: Allocator, B: Allocator> SqEuclidean<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Mxfp8E5m2
{
    type SqEuclideanOutput = f32;
    fn sqeuclidean(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::SqEuclideanOutput, Error> {
        a.pairwise(b, nk_sqeuclidean_mxfp8e5m2_best)
    }
}

impl<A: Allocator, B: Allocator> Euclidean<BlockScaledTensorView<'_, Self, A>, BlockScaledTensorView<'_, Self, B>>
    for Mxfp8E5m2
{
    type EuclideanOutput = f32;
    fn euclidean(
        a: &BlockScaledTensorView<'_, Self, A>,
        b: &BlockScaledTensorView<'_, Self, B>,
    ) -> Result<Self::EuclideanOutput, Error> {
        a.pairwise(b, nk_euclidean_mxfp8e5m2_best)
    }
}

/// `SpatialSimilarity` bundles spatial distance metrics: Dot, Angular, and Euclidean.
pub trait SpatialSimilarity<First: ?Sized = [Self], Second: ?Sized = First>:
    Dot<First, Second> + Angular<First, Second> + Euclidean<First, Second>
{
}
impl<First: ?Sized, Second: ?Sized, Type> SpatialSimilarity<First, Second> for Type where
    Type: Dot<First, Second> + Angular<First, Second> + Euclidean<First, Second>
{
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cast::{BlockScaledDType, PlainToBlockScaledOps};
    use crate::tensor::Tensor;
    use crate::testing::{TestableType, assert_close, check_binary};
    use crate::types::{FloatLike, bf16, e2m3, e3m2, e4m3, e5m2, f16, i4x2, u4x2};

    // region: Angular Distances

    fn check_angular<Scalar>(a_vals: &[f32], b_vals: &[f32], expected: f64)
    where
        Scalar: FloatLike + TestableType + Angular,
        Scalar::Output: FloatLike,
    {
        check_binary::<Scalar, Scalar::Output, _>(a_vals, b_vals, Scalar::angular, expected, "angular");
    }

    #[test]
    fn angular_matches_its_closed_form_across_types() {
        // angular([1,2,3],[4,5,6]) = 1 - 32/sqrt(14*77) ≈ 0.025368
        let expected = 1.0 - 32.0 / (14.0_f64.sqrt() * 77.0_f64.sqrt());
        check_angular::<f32>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_angular::<f64>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_angular::<f16>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_angular::<bf16>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_angular::<i8>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_angular::<u8>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_angular::<e4m3>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_angular::<e5m2>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        // e2m3 max is 7.5, use values in range
        let expected_e2m3 = 1.0 - 6.0 / (14.0_f64.sqrt() * 3.0_f64.sqrt());
        check_angular::<e2m3>(&[1.0, 2.0, 3.0], &[1.0, 1.0, 1.0], expected_e2m3);
        check_angular::<e3m2>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_angular::<i4x2>(&[1.0, 2.0, 3.0], &[1.0, 1.0, 1.0], expected_e2m3);
        check_angular::<u4x2>(&[1.0, 2.0, 3.0], &[1.0, 1.0, 1.0], expected_e2m3);
    }

    // endregion

    // region: Euclidean Distances

    fn check_sqeuclidean<Scalar>(a_vals: &[f32], b_vals: &[f32], expected: f64)
    where
        Scalar: FloatLike + TestableType + Euclidean,
        Scalar::SqEuclideanOutput: FloatLike,
    {
        check_binary::<Scalar, Scalar::SqEuclideanOutput, _>(
            a_vals,
            b_vals,
            Scalar::sqeuclidean,
            expected,
            "sqeuclidean",
        );
    }

    fn check_euclidean<Scalar>(a_vals: &[f32], b_vals: &[f32], expected: f64)
    where
        Scalar: FloatLike + TestableType + Euclidean,
        Scalar::EuclideanOutput: FloatLike,
    {
        check_binary::<Scalar, Scalar::EuclideanOutput, _>(a_vals, b_vals, Scalar::euclidean, expected, "euclidean");
    }

    #[test]
    fn sqeuclidean_matches_its_closed_form_across_types() {
        check_sqeuclidean::<f32>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 27.0);
        check_sqeuclidean::<f64>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 27.0);
        check_sqeuclidean::<f16>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 27.0);
        check_sqeuclidean::<bf16>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 27.0);
        check_sqeuclidean::<i8>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 27.0);
        check_sqeuclidean::<u8>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 27.0);
        check_sqeuclidean::<e4m3>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 27.0);
        check_sqeuclidean::<e5m2>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 27.0);
        check_sqeuclidean::<e2m3>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 27.0);
        check_sqeuclidean::<e3m2>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], 27.0);
    }

    #[test]
    fn euclidean_matches_its_closed_form_across_types() {
        let expected = 27.0_f64.sqrt();
        check_euclidean::<f32>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_euclidean::<f64>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_euclidean::<f16>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_euclidean::<bf16>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_euclidean::<i8>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_euclidean::<u8>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_euclidean::<e4m3>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_euclidean::<e5m2>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_euclidean::<e2m3>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        check_euclidean::<e3m2>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected);
        let expected_packed = 54.0_f64.sqrt(); // i4x2 duplicates each value into both nibbles
        check_euclidean::<i4x2>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected_packed);
        check_euclidean::<u4x2>(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0], expected_packed);
    }

    #[test]
    fn sqeuclidean_sums_packed_dimensions() {
        // E2M1 codes 0x7 and 0xF are 6 and -6, so both nibbles differ by 12.
        assert_eq!(e2m1x2::sqeuclidean(&[e2m1x2(0xFF)], &[e2m1x2(0x77)]).unwrap(), 2.0 * 12.0 * 12.0);
        assert_eq!(u1x8::sqeuclidean(&[u1x8(0x00)], &[u1x8(0xFF)]).unwrap(), 8);
        assert_eq!(u1x8::sqeuclidean(&[u1x8(0x00)], &[]), Err(Error::ShapeMismatch { axis: 0, expected: 1, got: 0 }));
    }

    /// Ones and twos can share all their codes and differ only in scale.
    fn check_scaled_distances<F>()
    where
        F: BlockScaledDType,
        F: for<'a> Dot<BlockScaledTensorView<'a, F>, Output = f32>,
        F: for<'a> Angular<BlockScaledTensorView<'a, F>, Output = f32>,
        F: for<'a> Euclidean<BlockScaledTensorView<'a, F>, SqEuclideanOutput = f32, EuclideanOutput = f32>,
    {
        let ones = Tensor::<f32>::full(&[64], 1.0).unwrap().cast_to_block_scaled::<F>().unwrap();
        let twos = Tensor::<f32>::full(&[64], 2.0).unwrap().cast_to_block_scaled::<F>().unwrap();
        let half = Tensor::<f32>::full(&[32], 2.0).unwrap().cast_to_block_scaled::<F>().unwrap();
        let (ones, twos, half) = (ones.view(), twos.view(), half.view());
        assert_eq!(ones.dot(&twos).unwrap(), 128.0);
        assert_eq!(F::sqeuclidean(&ones, &twos).unwrap(), 64.0);
        assert_close(F::euclidean(&ones, &twos).unwrap() as f64, 8.0, 1e-6, 1e-6, "scaled euclidean");
        assert_close(F::angular(&ones, &twos).unwrap() as f64, 0.0, 1e-6, 0.0, "scaled angular");
        assert_eq!(F::sqeuclidean(&ones, &half), Err(Error::ShapeMismatch { axis: 0, expected: 64, got: 32 }));
        // Two rows of 32 hold as many codes as one vector of 64, yet are a matrix
        let rows = Tensor::<f32>::full(&[2, 32], 1.0).unwrap().cast_to_block_scaled::<F>().unwrap();
        assert!(matches!(F::sqeuclidean(&ones, &rows.view()), Err(Error::InvalidShape { size: 2, .. })));
        assert_eq!(F::sqeuclidean(&rows.view().row(1).unwrap(), &half).unwrap(), 32.0);
    }

    #[test]
    fn scaled_distances_read_codes_and_scales() {
        check_scaled_distances::<Nvfp4>();
        check_scaled_distances::<Mxfp4>();
        check_scaled_distances::<Mxfp6E2m3>();
        check_scaled_distances::<Mxfp6E3m2>();
        check_scaled_distances::<Mxfp8E4m3>();
        check_scaled_distances::<Mxfp8E5m2>();
    }

    // endregion

    // region: Subnormal inputs
    //
    // Verify that distance kernels produce correct results when fed IEEE-754 subnormal values,
    // also called denormals. This guards against FTZ/DAZ silently flushing tiny values to zero.

    #[test]
    fn sqeuclidean_keeps_f32_denormals() {
        // Two vectors of denormals: differences are also denormal.
        let a_val = f32::from_bits(0x007F_FFFF); // largest f32 denormal
        let b_val = f32::from_bits(0x003F_FFFF); // half-way f32 denormal
        let diff = (a_val as f64) - (b_val as f64);
        let expected = 3.0 * diff * diff;
        let a = [a_val; 3];
        let b = [b_val; 3];
        let result = f32::sqeuclidean(&a, &b).unwrap();
        assert!(result.is_finite(), "sqeuclidean<f32> denormal produced non-finite: {result}");
        assert_close(result as f64, expected, 1e-50, 1e-6, "sqeuclidean<f32> denormal");
    }

    #[test]
    fn sqeuclidean_keeps_f64_denormals() {
        let a_val = f64::from_bits(0x000F_FFFF_FFFF_FFFF);
        let b_val = f64::from_bits(0x0007_FFFF_FFFF_FFFF);
        let diff = a_val - b_val;
        let expected = 3.0 * diff * diff;
        let a = [a_val; 3];
        let b = [b_val; 3];
        let result = f64::sqeuclidean(&a, &b).unwrap();
        assert!(result.is_finite(), "sqeuclidean<f64> denormal produced non-finite: {result}");
        assert_close(result, expected, 1e-300, 1e-6, "sqeuclidean<f64> denormal");
    }

    #[test]
    fn angular_of_equal_f32_denormals_is_zero() {
        // Two identical denormal vectors: angular distance should be 0 (cosine = 1).
        let d = f32::from_bits(0x007F_FFFF);
        let a = [d, d, d];
        let result = f32::angular(&a, &a).unwrap();
        assert!(result.is_finite(), "angular<f32> denormal produced non-finite: {result}");
        assert_close(result as f64, 0.0, 1e-4, 0.0, "angular<f32> identical denormals");
    }

    #[test]
    fn angular_of_equal_f64_denormals_is_zero() {
        let d = f64::from_bits(0x000F_FFFF_FFFF_FFFF);
        let a = [d, d, d];
        let result = f64::angular(&a, &a).unwrap();
        assert!(result.is_finite(), "angular<f64> denormal produced non-finite: {result}");
        assert_close(result, 0.0, 1e-9, 0.0, "angular<f64> identical denormals");
    }

    // endregion
}
