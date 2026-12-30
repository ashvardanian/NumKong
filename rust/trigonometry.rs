//! Trigonometry — element-wise sine, cosine and arctangent.
//!
//! File: rust/trigonometry.rs
//! Author: Ash Vardanian
//! Date: July 7, 2026

use core::{ffi::c_void, ptr::null_mut};

use crate::{
    capabilities::{Capabilities, Result, StatusCode, nk_capability_t, nk_size_t, nk_status_t},
    tensor::{Allocator, ReadableTensor, Tensor, WritableTensor, check_len},
    types::{PlainDType, f16},
};

#[link(name = "numkong")]
unsafe extern "C" {
    fn nk_trig_sin_f32_best(
        inputs: *const f32,
        n: nk_size_t,
        outputs: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_trig_sin_f64_best(
        inputs: *const f64,
        n: nk_size_t,
        outputs: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_trig_sin_f16_best(
        inputs: *const u16,
        n: nk_size_t,
        outputs: *mut u16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_trig_cos_f32_best(
        inputs: *const f32,
        n: nk_size_t,
        outputs: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_trig_cos_f64_best(
        inputs: *const f64,
        n: nk_size_t,
        outputs: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_trig_cos_f16_best(
        inputs: *const u16,
        n: nk_size_t,
        outputs: *mut u16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_trig_atan_f32_best(
        inputs: *const f32,
        n: nk_size_t,
        outputs: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_trig_atan_f64_best(
        inputs: *const f64,
        n: nk_size_t,
        outputs: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_trig_atan_f16_best(
        inputs: *const u16,
        n: nk_size_t,
        outputs: *mut u16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
}

// region: Sin

/// Computes __element-wise sine__ of a vector.
///
/// Fails with [`crate::Status::UnexpectedDimensions`] if lengths differ, or with the kernel's
/// status.
pub trait Sin: Sized + PlainDType {
    /// Writes the sine of every input element, in radians, into the output slice.
    fn sin(a: &[Self], result: &mut [Self]) -> Result<()>;

    /// In-place sine: `data[i] = sin(data[i])`.
    ///
    /// Both source and destination pointers are derived from the single `&mut`, so no aliased
    /// `&[Self]` + `&mut [Self]` over the same storage is formed.
    fn sin_inplace(data: &mut [Self]) -> Result<()>;
}

impl Sin for f64 {
    fn sin(a: &[Self], result: &mut [Self]) -> Result<()> {
        check_len(a.len(), result.len())?;
        unsafe { nk_trig_sin_f64_best(a.as_ptr(), a.len(), result.as_mut_ptr(), Capabilities::CPUS.bits(), null_mut()) }
            .check()
    }

    fn sin_inplace(data: &mut [Self]) -> Result<()> {
        let len = data.len();
        let p = data.as_mut_ptr();
        unsafe { nk_trig_sin_f64_best(p as *const f64, len, p, Capabilities::CPUS.bits(), null_mut()) }.check()
    }
}

impl Sin for f32 {
    fn sin(a: &[Self], result: &mut [Self]) -> Result<()> {
        check_len(a.len(), result.len())?;
        unsafe { nk_trig_sin_f32_best(a.as_ptr(), a.len(), result.as_mut_ptr(), Capabilities::CPUS.bits(), null_mut()) }
            .check()
    }

    fn sin_inplace(data: &mut [Self]) -> Result<()> {
        let len = data.len();
        let p = data.as_mut_ptr();
        unsafe { nk_trig_sin_f32_best(p as *const f32, len, p, Capabilities::CPUS.bits(), null_mut()) }.check()
    }
}

impl Sin for f16 {
    fn sin(a: &[Self], result: &mut [Self]) -> Result<()> {
        check_len(a.len(), result.len())?;
        unsafe {
            nk_trig_sin_f16_best(
                a.as_ptr() as *const u16,
                a.len(),
                result.as_mut_ptr() as *mut u16,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()
    }

    fn sin_inplace(data: &mut [Self]) -> Result<()> {
        let len = data.len();
        let p = data.as_mut_ptr();
        unsafe { nk_trig_sin_f16_best(p as *const u16, len, p as *mut u16, Capabilities::CPUS.bits(), null_mut()) }
            .check()
    }
}

// endregion: Sin

// region: Cos

/// Computes __element-wise cosine__ of a vector.
///
/// Fails with [`crate::Status::UnexpectedDimensions`] if lengths differ, or with the kernel's
/// status.
pub trait Cos: Sized + PlainDType {
    /// Writes the cosine of every input element, in radians, into the output slice.
    fn cos(a: &[Self], result: &mut [Self]) -> Result<()>;

    /// In-place cosine: `data[i] = cos(data[i])`.
    ///
    /// Both source and destination pointers are derived from the single `&mut`, so no aliased
    /// `&[Self]` + `&mut [Self]` over the same storage is formed.
    fn cos_inplace(data: &mut [Self]) -> Result<()>;
}

impl Cos for f64 {
    fn cos(a: &[Self], result: &mut [Self]) -> Result<()> {
        check_len(a.len(), result.len())?;
        unsafe { nk_trig_cos_f64_best(a.as_ptr(), a.len(), result.as_mut_ptr(), Capabilities::CPUS.bits(), null_mut()) }
            .check()
    }

    fn cos_inplace(data: &mut [Self]) -> Result<()> {
        let len = data.len();
        let p = data.as_mut_ptr();
        unsafe { nk_trig_cos_f64_best(p as *const f64, len, p, Capabilities::CPUS.bits(), null_mut()) }.check()
    }
}

impl Cos for f32 {
    fn cos(a: &[Self], result: &mut [Self]) -> Result<()> {
        check_len(a.len(), result.len())?;
        unsafe { nk_trig_cos_f32_best(a.as_ptr(), a.len(), result.as_mut_ptr(), Capabilities::CPUS.bits(), null_mut()) }
            .check()
    }

    fn cos_inplace(data: &mut [Self]) -> Result<()> {
        let len = data.len();
        let p = data.as_mut_ptr();
        unsafe { nk_trig_cos_f32_best(p as *const f32, len, p, Capabilities::CPUS.bits(), null_mut()) }.check()
    }
}

impl Cos for f16 {
    fn cos(a: &[Self], result: &mut [Self]) -> Result<()> {
        check_len(a.len(), result.len())?;
        unsafe {
            nk_trig_cos_f16_best(
                a.as_ptr() as *const u16,
                a.len(),
                result.as_mut_ptr() as *mut u16,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()
    }

    fn cos_inplace(data: &mut [Self]) -> Result<()> {
        let len = data.len();
        let p = data.as_mut_ptr();
        unsafe { nk_trig_cos_f16_best(p as *const u16, len, p as *mut u16, Capabilities::CPUS.bits(), null_mut()) }
            .check()
    }
}

// endregion: Cos

// region: Atan

/// Computes __element-wise arctangent__ of a vector.
///
/// Fails with [`crate::Status::UnexpectedDimensions`] if lengths differ, or with the kernel's
/// status.
pub trait Atan: Sized + PlainDType {
    /// Writes the arctangent of every input element, in radians, into the output slice.
    fn atan(a: &[Self], result: &mut [Self]) -> Result<()>;

    /// In-place arctangent: `data[i] = atan(data[i])`.
    ///
    /// Both source and destination pointers are derived from the single `&mut`, so no aliased
    /// `&[Self]` + `&mut [Self]` over the same storage is formed.
    fn atan_inplace(data: &mut [Self]) -> Result<()>;
}

impl Atan for f64 {
    fn atan(a: &[Self], result: &mut [Self]) -> Result<()> {
        check_len(a.len(), result.len())?;
        unsafe {
            nk_trig_atan_f64_best(a.as_ptr(), a.len(), result.as_mut_ptr(), Capabilities::CPUS.bits(), null_mut())
        }
        .check()
    }

    fn atan_inplace(data: &mut [Self]) -> Result<()> {
        let len = data.len();
        let p = data.as_mut_ptr();
        unsafe { nk_trig_atan_f64_best(p as *const f64, len, p, Capabilities::CPUS.bits(), null_mut()) }.check()
    }
}

impl Atan for f32 {
    fn atan(a: &[Self], result: &mut [Self]) -> Result<()> {
        check_len(a.len(), result.len())?;
        unsafe {
            nk_trig_atan_f32_best(a.as_ptr(), a.len(), result.as_mut_ptr(), Capabilities::CPUS.bits(), null_mut())
        }
        .check()
    }

    fn atan_inplace(data: &mut [Self]) -> Result<()> {
        let len = data.len();
        let p = data.as_mut_ptr();
        unsafe { nk_trig_atan_f32_best(p as *const f32, len, p, Capabilities::CPUS.bits(), null_mut()) }.check()
    }
}

impl Atan for f16 {
    fn atan(a: &[Self], result: &mut [Self]) -> Result<()> {
        check_len(a.len(), result.len())?;
        unsafe {
            nk_trig_atan_f16_best(
                a.as_ptr() as *const u16,
                a.len(),
                result.as_mut_ptr() as *mut u16,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()
    }

    fn atan_inplace(data: &mut [Self]) -> Result<()> {
        let len = data.len();
        let p = data.as_mut_ptr();
        unsafe { nk_trig_atan_f16_best(p as *const u16, len, p as *mut u16, Capabilities::CPUS.bits(), null_mut()) }
            .check()
    }
}

// endregion: Atan

/// `Trigonometry` bundles trigonometric functions: Sin, Cos, and Atan.
pub trait Trigonometry: Sin + Cos + Atan {}
impl<Scalar: Sin + Cos + Atan> Trigonometry for Scalar {}

// region: Tensor-shaped trigonometry

/// Extension trait: element-wise sine for any [`ReadableTensor`] implementor.
pub trait SinOps<Scalar: Clone + Sin, const MAX_RANK: usize>: ReadableTensor<Scalar, MAX_RANK> {
    /// Element-wise sine into a new tensor.
    fn sin(&self) -> Result<Tensor<Scalar, Self::Alloc, MAX_RANK>>
    where
        Self::Alloc: Clone,
    {
        self.view().sin()
    }

    /// Element-wise sine into the output tensor.
    fn sin_into<OutputTensor: WritableTensor<Scalar, MAX_RANK> + ?Sized>(
        &self,
        result: &mut OutputTensor,
    ) -> Result<()> {
        self.view().sin_into(result)
    }
}

impl<Scalar: Clone + Sin, const R: usize, C: ReadableTensor<Scalar, R> + ?Sized> SinOps<Scalar, R> for C {}

/// Extension trait: element-wise cosine for any [`ReadableTensor`] implementor.
pub trait CosOps<Scalar: Clone + Cos, const MAX_RANK: usize>: ReadableTensor<Scalar, MAX_RANK> {
    /// Element-wise cosine into a new tensor.
    fn cos(&self) -> Result<Tensor<Scalar, Self::Alloc, MAX_RANK>>
    where
        Self::Alloc: Clone,
    {
        self.view().cos()
    }

    /// Element-wise cosine into the output tensor.
    fn cos_into<OutputTensor: WritableTensor<Scalar, MAX_RANK> + ?Sized>(
        &self,
        result: &mut OutputTensor,
    ) -> Result<()> {
        self.view().cos_into(result)
    }
}

impl<Scalar: Clone + Cos, const R: usize, C: ReadableTensor<Scalar, R> + ?Sized> CosOps<Scalar, R> for C {}

/// Extension trait: element-wise arctangent for any [`ReadableTensor`] implementor.
pub trait AtanOps<Scalar: Clone + Atan, const MAX_RANK: usize>: ReadableTensor<Scalar, MAX_RANK> {
    /// Element-wise arctangent into a new tensor.
    fn atan(&self) -> Result<Tensor<Scalar, Self::Alloc, MAX_RANK>>
    where
        Self::Alloc: Clone,
    {
        self.view().atan()
    }

    /// Element-wise arctangent into the output tensor.
    fn atan_into<OutputTensor: WritableTensor<Scalar, MAX_RANK> + ?Sized>(
        &self,
        result: &mut OutputTensor,
    ) -> Result<()> {
        self.view().atan_into(result)
    }
}

impl<Scalar: Clone + Atan, const R: usize, C: ReadableTensor<Scalar, R> + ?Sized> AtanOps<Scalar, R> for C {}

impl<Scalar: Clone + Sin, Alloc: Allocator, const MAX_RANK: usize> Tensor<Scalar, Alloc, MAX_RANK> {
    /// Element-wise sine in-place.
    pub fn sin_inplace(&mut self) -> Result<()> {
        self.span().sin_inplace()
    }
}

impl<Scalar: Clone + Cos, Alloc: Allocator, const MAX_RANK: usize> Tensor<Scalar, Alloc, MAX_RANK> {
    /// Element-wise cosine in-place.
    pub fn cos_inplace(&mut self) -> Result<()> {
        self.span().cos_inplace()
    }
}

impl<Scalar: Clone + Atan, Alloc: Allocator, const MAX_RANK: usize> Tensor<Scalar, Alloc, MAX_RANK> {
    /// Element-wise arctangent in-place.
    pub fn atan_inplace(&mut self) -> Result<()> {
        self.span().atan_inplace()
    }
}

// endregion: Tensor-shaped trigonometry

#[cfg(test)]
mod tests {
    use super::{Atan, Cos, Sin};
    use crate::{
        capabilities::Result,
        testing::{TestableType, assert_close},
        types::{NumberLike, f16},
    };

    fn check_trig_unary<Scalar, F>(
        count: usize,
        gen_fn: fn(usize, usize) -> f64,
        op: F,
        ref_fn: fn(f64) -> f64,
        label: &str,
    ) where
        Scalar: NumberLike + TestableType,
        F: FnOnce(&[Scalar], &mut [Scalar]) -> Result<()>,
    {
        let values: Vec<f64> = (0..count).map(|i| gen_fn(i, count)).collect();
        let a: Vec<Scalar> = values.iter().map(|&v| Scalar::from_f32(v as f32)).collect();
        let mut result = vec![Scalar::zero(); count];
        op(&a, &mut result).unwrap();
        for (i, r) in result.iter().enumerate() {
            let expected = ref_fn(values[i]);
            assert_close(
                r.to_f64(),
                expected,
                Scalar::atol() * 10000.0,
                Scalar::rtol() * 10000.0,
                &format!("{}<{}>[{}]", label, core::any::type_name::<Scalar>(), i),
            );
        }
    }

    fn check_trig_sin<Scalar>(count: usize)
    where
        Scalar: NumberLike + TestableType + Sin,
    {
        use core::f64::consts::PI;

        check_trig_unary::<Scalar, _>(count, |i, n| (i as f64) * 2.0 * PI / (n as f64), Scalar::sin, f64::sin, "sin");
    }

    fn check_trig_cos<Scalar>(count: usize)
    where
        Scalar: NumberLike + TestableType + Cos,
    {
        use core::f64::consts::PI;

        check_trig_unary::<Scalar, _>(count, |i, n| (i as f64) * 2.0 * PI / (n as f64), Scalar::cos, f64::cos, "cos");
    }

    fn check_trig_atan<Scalar>(count: usize)
    where
        Scalar: NumberLike + TestableType + Atan,
    {
        check_trig_unary::<Scalar, _>(
            count,
            |i, n| -5.0 + 10.0 * (i as f64) / (n as f64),
            Scalar::atan,
            f64::atan,
            "atan",
        );
    }

    #[test]
    fn sin_matches_f64_over_a_full_turn() {
        check_trig_sin::<f32>(97);
        check_trig_sin::<f64>(97);
        check_trig_sin::<f16>(97);
    }

    #[test]
    fn cos_matches_f64_over_a_full_turn() {
        check_trig_cos::<f32>(97);
        check_trig_cos::<f64>(97);
        check_trig_cos::<f16>(97);
    }

    #[test]
    fn atan_matches_f64_from_minus_five_to_five() {
        check_trig_atan::<f32>(100);
        check_trig_atan::<f64>(100);
        check_trig_atan::<f16>(100);
    }
}
