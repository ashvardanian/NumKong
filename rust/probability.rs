//! Probability measures: Kullback-Leibler divergence and Jensen-Shannon distance.
//!
//! This module provides:
//!
//! - [`KullbackLeibler`]: KL divergence between two distributions
//! - [`JensenShannon`]: Jensen-Shannon distance — a symmetric metric
//! - [`ProbabilitySimilarity`]: Blanket trait combining `KullbackLeibler + JensenShannon`
//!
//! File: rust/probability.rs
//! Author: Ash Vardanian
//! Date: March 8, 2026

use core::{ffi::c_void, ptr::null_mut};

use crate::{
    capabilities::{Capabilities, Result, StatusCode, nk_capability_t, nk_size_t, nk_status_t},
    tensor::check_len,
    types::{bf16, f16},
};

#[link(name = "numkong")]
unsafe extern "C" {
    fn nk_jensenshannon_f16_best(
        a: *const u16,
        b: *const u16,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_jensenshannon_bf16_best(
        a: *const u16,
        b: *const u16,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_jensenshannon_f32_best(
        a: *const f32,
        b: *const f32,
        c: nk_size_t,
        d: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_jensenshannon_f64_best(
        a: *const f64,
        b: *const f64,
        c: nk_size_t,
        d: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_kullbackleibler_f16_best(
        a: *const u16,
        b: *const u16,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_kullbackleibler_bf16_best(
        a: *const u16,
        b: *const u16,
        c: nk_size_t,
        d: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_kullbackleibler_f32_best(
        a: *const f32,
        b: *const f32,
        c: nk_size_t,
        d: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_kullbackleibler_f64_best(
        a: *const f64,
        b: *const f64,
        c: nk_size_t,
        d: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
}

// region: KullbackLeibler

/// Computes the __Kullback-Leibler divergence__ between two probability distributions.
///
/// D_KL(P‖Q) = ∑ᵢ pᵢ × ln(pᵢ / qᵢ)
///
/// Range: \[0, ∞). Not symmetric. Fails with [`crate::Status::UnexpectedDimensions`] if lengths
/// differ, or with the kernel's status.
///
/// Implemented for: `f64`, `f32`, `f16`, `bf16`.
pub trait KullbackLeibler: Sized {
    /// Result type of the divergence.
    type Output;
    /// Computes the Kullback-Leibler divergence of `a` from `b`.
    fn kullbackleibler(a: &[Self], b: &[Self]) -> Result<Self::Output>;
}

impl KullbackLeibler for f64 {
    type Output = f64;
    fn kullbackleibler(a: &[Self], b: &[Self]) -> Result<Self::Output> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_kullbackleibler_f64_best(
                a.as_ptr(),
                b.as_ptr(),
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

impl KullbackLeibler for f32 {
    type Output = f64;
    fn kullbackleibler(a: &[Self], b: &[Self]) -> Result<Self::Output> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_kullbackleibler_f32_best(
                a.as_ptr(),
                b.as_ptr(),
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

impl KullbackLeibler for f16 {
    type Output = f32;
    fn kullbackleibler(a: &[Self], b: &[Self]) -> Result<Self::Output> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_kullbackleibler_f16_best(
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

impl KullbackLeibler for bf16 {
    type Output = f32;
    fn kullbackleibler(a: &[Self], b: &[Self]) -> Result<Self::Output> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_kullbackleibler_bf16_best(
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

// endregion: KullbackLeibler

// region: JensenShannon

/// Computes the __Jensen-Shannon distance__ between two probability distributions.
///
/// d_JS(P, Q) = √(½(D_KL(P‖M) + D_KL(Q‖M))), where M = (P + Q) / 2
///
/// Range: \[0, √ln2\]. Symmetric. Fails with [`crate::Status::UnexpectedDimensions`] if lengths
/// differ, or with the kernel's status.
///
/// Implemented for: `f64`, `f32`, `f16`, `bf16`.
pub trait JensenShannon: Sized {
    /// Result type of the divergence.
    type Output;
    /// Computes the Jensen-Shannon divergence between `a` and `b`.
    fn jensenshannon(a: &[Self], b: &[Self]) -> Result<Self::Output>;
}

impl JensenShannon for f64 {
    type Output = f64;
    fn jensenshannon(a: &[Self], b: &[Self]) -> Result<Self::Output> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_jensenshannon_f64_best(
                a.as_ptr(),
                b.as_ptr(),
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

impl JensenShannon for f32 {
    type Output = f64;
    fn jensenshannon(a: &[Self], b: &[Self]) -> Result<Self::Output> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_jensenshannon_f32_best(
                a.as_ptr(),
                b.as_ptr(),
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

impl JensenShannon for f16 {
    type Output = f32;
    fn jensenshannon(a: &[Self], b: &[Self]) -> Result<Self::Output> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_jensenshannon_f16_best(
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

impl JensenShannon for bf16 {
    type Output = f32;
    fn jensenshannon(a: &[Self], b: &[Self]) -> Result<Self::Output> {
        check_len(a.len(), b.len())?;
        let mut result: Self::Output = 0.0;
        unsafe {
            nk_jensenshannon_bf16_best(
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

// endregion: JensenShannon

/// `ProbabilitySimilarity` bundles the divergence metrics: KullbackLeibler and JensenShannon.
pub trait ProbabilitySimilarity: KullbackLeibler + JensenShannon {}
impl<Scalar: KullbackLeibler + JensenShannon> ProbabilitySimilarity for Scalar {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{TestableType, assert_close};
    use crate::types::{NumberLike, bf16, f16};

    fn check_kullbackleibler<Scalar>(distribution_a: &[f32], distribution_b: &[f32], expected: f64)
    where
        Scalar: NumberLike + TestableType + KullbackLeibler,
        Scalar::Output: NumberLike,
    {
        let a_samples: Vec<Scalar> = distribution_a.iter().map(|&v| Scalar::from_f32(v)).collect();
        let b_samples: Vec<Scalar> = distribution_b.iter().map(|&v| Scalar::from_f32(v)).collect();
        let result = Scalar::kullbackleibler(&a_samples, &b_samples).unwrap().to_f64();
        // Divergences involve ln() so need wider tolerance than simple dot products
        assert_close(
            result,
            expected,
            Scalar::atol().max(1e-6),
            Scalar::rtol().max(1e-6),
            &format!("kullbackleibler<{}>", core::any::type_name::<Scalar>()),
        );
    }

    fn check_jensenshannon<Scalar>(distribution_a: &[f32], distribution_b: &[f32], expected: f64)
    where
        Scalar: NumberLike + TestableType + JensenShannon,
        Scalar::Output: NumberLike,
    {
        let a_samples: Vec<Scalar> = distribution_a.iter().map(|&v| Scalar::from_f32(v)).collect();
        let b_samples: Vec<Scalar> = distribution_b.iter().map(|&v| Scalar::from_f32(v)).collect();
        let result = Scalar::jensenshannon(&a_samples, &b_samples).unwrap().to_f64();
        // Divergences involve ln() so need wider tolerance than simple dot products
        assert_close(
            result,
            expected,
            Scalar::atol().max(1e-6),
            Scalar::rtol().max(1e-6),
            &format!("jensenshannon<{}>", core::any::type_name::<Scalar>()),
        );
    }

    #[test]
    fn divergences_match_their_closed_forms() {
        let distribution_a = &[0.1_f32, 0.9, 0.0];
        let distribution_b = &[0.2_f32, 0.8, 0.0];

        // KL(a||b) = 0.1*ln(0.1/0.2) + 0.9*ln(0.9/0.8)
        let kullbackleibler_expected = 0.1_f64 * (0.1_f64 / 0.2).ln() + 0.9_f64 * (0.9_f64 / 0.8).ln();
        check_kullbackleibler::<f64>(distribution_a, distribution_b, kullbackleibler_expected);
        check_kullbackleibler::<f32>(distribution_a, distribution_b, kullbackleibler_expected);
        check_kullbackleibler::<f16>(distribution_a, distribution_b, kullbackleibler_expected);
        check_kullbackleibler::<bf16>(distribution_a, distribution_b, kullbackleibler_expected);

        // JS distance = sqrt(0.5 * (KL(a||m) + KL(b||m))) where m = (a+b)/2
        let kl_am = 0.1_f64 * (0.1_f64 / 0.15).ln() + 0.9 * (0.9_f64 / 0.85).ln();
        let kl_bm = 0.2_f64 * (0.2_f64 / 0.15).ln() + 0.8 * (0.8_f64 / 0.85).ln();
        let jensenshannon_expected = (0.5 * (kl_am + kl_bm)).sqrt();
        check_jensenshannon::<f64>(distribution_a, distribution_b, jensenshannon_expected);
        check_jensenshannon::<f32>(distribution_a, distribution_b, jensenshannon_expected);
        check_jensenshannon::<f16>(distribution_a, distribution_b, jensenshannon_expected);
        check_jensenshannon::<bf16>(distribution_a, distribution_b, jensenshannon_expected);
    }
}
