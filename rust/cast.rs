//! Type casting between scalar formats — slice traits and tensor-shaped wrappers.
//!
//! This module provides:
//!
//! - [`CastDType`]: Trait marking types eligible for bulk casting
//! - [`cast`]: Bulk-converts a slice from one scalar format to another
//! - [`cast_on`]: [`cast`] queued on the stream of a [`crate::Scope`]
//! - [`CastOps`]: Tensor-shaped extension trait — auto-implemented on every
//!   [`crate::tensor::ReadableTensor`] so any container can do `tensor.cast::<Destination>()`
//!
//! File: rust/cast.rs
//! Author: Ash Vardanian
//! Date: March 8, 2026

use core::{ffi::c_void, ptr::null_mut};

use crate::{
    capabilities::{
        CPUStream, Capabilities, Result, Scope, Status, StatusCode, Stream, Vendor, fail, nk_capability_t, nk_dtype_t,
        nk_size_t, nk_status_t,
    },
    types::{DType, PlainDType, bf16, bf16c, e2m3, e3m2, e4m3, e5m2, f16, f16c, f32c, f64c},
};

#[link(name = "numkong")]
unsafe extern "C" {
    fn nk_cast_best(
        from: *const c_void,
        from_type: nk_dtype_t,
        to: *mut c_void,
        to_type: nk_dtype_t,
        count: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
}

/// Internal dtype codes matching `nk_dtype_t` from C.
/// Not exposed to users.
pub(crate) mod dtype {
    use crate::capabilities::nk_dtype_t;

    pub(crate) const F64: nk_dtype_t = 1 << 10;
    pub(crate) const F32: nk_dtype_t = 1 << 11;
    pub(crate) const BF16: nk_dtype_t = 1 << 13;
    pub(crate) const F16: nk_dtype_t = 1 << 12;
    pub(crate) const E5M2: nk_dtype_t = 1 << 15;
    pub(crate) const E4M3: nk_dtype_t = 1 << 14;
    pub(crate) const E3M2: nk_dtype_t = 1 << 19;
    pub(crate) const E2M3: nk_dtype_t = 1 << 18;

    pub(crate) const F64C: nk_dtype_t = 1 << 20;
    pub(crate) const F32C: nk_dtype_t = 1 << 21;
    pub(crate) const BF16C: nk_dtype_t = 1 << 23;
    pub(crate) const F16C: nk_dtype_t = 1 << 22;

    pub(crate) const I64: nk_dtype_t = 1 << 5;
    pub(crate) const I32: nk_dtype_t = 1 << 4;
    pub(crate) const I16: nk_dtype_t = 1 << 3;
    pub(crate) const I8: nk_dtype_t = 1 << 2;

    pub(crate) const U64: nk_dtype_t = 1 << 9;
    pub(crate) const U32: nk_dtype_t = 1 << 8;
    pub(crate) const U16: nk_dtype_t = 1 << 7;
    pub(crate) const U8: nk_dtype_t = 1 << 6;

    // Block-scaled element and scale codes, which the format descriptors below pair up.
    pub(crate) const E2M1: nk_dtype_t = 1 << 24;
    pub(crate) const UE8M0: nk_dtype_t = 1 << 25;
    pub(crate) const UE4M3: nk_dtype_t = 1 << 26;

    /// Sentinel for "no dtype" — plain buffers, absent scale / tensor-scale.
    pub(crate) const UNKNOWN: nk_dtype_t = 0;
}

// Sealed trait pattern to prevent external implementations
mod private {
    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for f32 {}
    impl Sealed for super::f16 {}
    impl Sealed for super::bf16 {}
    impl Sealed for super::e4m3 {}
    impl Sealed for super::e5m2 {}
    impl Sealed for super::e2m3 {}
    impl Sealed for super::e3m2 {}
    impl Sealed for super::f64c {}
    impl Sealed for super::f32c {}
    impl Sealed for super::f16c {}
    impl Sealed for super::bf16c {}
    impl Sealed for i8 {}
    impl Sealed for i16 {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
    impl Sealed for u8 {}
    impl Sealed for u16 {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
}

/// Trait for types that can participate in cast operations.
///
/// This trait is sealed - users cannot implement it for their own types.
pub trait CastDType: private::Sealed + PlainDType {
    #[doc(hidden)]
    fn dtype_code() -> u32;
}

impl CastDType for f64 {
    fn dtype_code() -> u32 {
        dtype::F64
    }
}
impl CastDType for f32 {
    fn dtype_code() -> u32 {
        dtype::F32
    }
}
impl CastDType for f16 {
    fn dtype_code() -> u32 {
        dtype::F16
    }
}
impl CastDType for bf16 {
    fn dtype_code() -> u32 {
        dtype::BF16
    }
}
impl CastDType for e4m3 {
    fn dtype_code() -> u32 {
        dtype::E4M3
    }
}
impl CastDType for e5m2 {
    fn dtype_code() -> u32 {
        dtype::E5M2
    }
}
impl CastDType for e2m3 {
    fn dtype_code() -> u32 {
        dtype::E2M3
    }
}
impl CastDType for e3m2 {
    fn dtype_code() -> u32 {
        dtype::E3M2
    }
}
impl CastDType for f64c {
    fn dtype_code() -> u32 {
        dtype::F64C
    }
}
impl CastDType for f32c {
    fn dtype_code() -> u32 {
        dtype::F32C
    }
}
impl CastDType for f16c {
    fn dtype_code() -> u32 {
        dtype::F16C
    }
}
impl CastDType for bf16c {
    fn dtype_code() -> u32 {
        dtype::BF16C
    }
}
impl CastDType for i8 {
    fn dtype_code() -> u32 {
        dtype::I8
    }
}
impl CastDType for i16 {
    fn dtype_code() -> u32 {
        dtype::I16
    }
}
impl CastDType for i32 {
    fn dtype_code() -> u32 {
        dtype::I32
    }
}
impl CastDType for i64 {
    fn dtype_code() -> u32 {
        dtype::I64
    }
}
impl CastDType for u8 {
    fn dtype_code() -> u32 {
        dtype::U8
    }
}
impl CastDType for u16 {
    fn dtype_code() -> u32 {
        dtype::U16
    }
}
impl CastDType for u32 {
    fn dtype_code() -> u32 {
        dtype::U32
    }
}
impl CastDType for u64 {
    fn dtype_code() -> u32 {
        dtype::U64
    }
}

/// Cast source slice elements to destination slice.
///
/// Converts elements from source type `S` to destination type `D` using hardware-accelerated SIMD
/// operations when available.
///
/// # Arguments
/// - `source` - Source slice of elements to cast
/// - `dest` - Destination slice to receive cast elements; must be same length as source
///
/// # Errors
/// - [`Status::UnexpectedDimensions`] if slices have different lengths
/// - The kernel's status when it refuses the pair
///
/// # Example
/// ```ignore
/// use numkong::{f16, cast};
///
/// let f16_data: Vec<f16> = vec![f16::from_f32(1.0), f16::from_f32(2.0)];
/// let mut f32_data: Vec<f32> = vec![0.0; f16_data.len()];
/// cast(&f16_data, &mut f32_data);
/// ```
pub fn cast<S: CastDType, D: CastDType>(source: &[S], dest: &mut [D]) -> Result<()> {
    cast_with(source, dest, &CPUStream::default())
}

/// [`cast`] queued on the stream of `scope`, with its capabilities.
///
/// On a GPU, `source` and `dest` must lie in memory the device reaches, like blocks of a
/// [`CUDAUnifiedAllocator`](crate::CUDAUnifiedAllocator).
pub fn cast_on<'scope, S: CastDType, D: CastDType>(
    source: &'scope [S],
    dest: &'scope mut [D],
    scope: &'scope Scope<'scope, '_, impl Vendor>,
) -> Result<()> {
    cast_with(source, dest, scope.stream())
}

/// [`cast`] queued on `stream`.
fn cast_with<S: CastDType, D: CastDType>(source: &[S], dest: &mut [D], stream: &Stream<impl Vendor>) -> Result<()> {
    check_len(source.len(), dest.len())?;
    unsafe {
        nk_cast_best(
            source.as_ptr() as *const c_void,
            S::dtype_code(),
            dest.as_mut_ptr() as *mut c_void,
            D::dtype_code(),
            source.len(),
            stream.capabilities().bits(),
            stream.as_raw(),
        )
    }
    .check()
}

// region: Tensor-shaped cast

use crate::tensor::{Allocator, DEFAULT_MAX_RANK, ReadableTensor, Tensor, WritableTensor, check_len};

/// Extension trait: type casting for any [`ReadableTensor`] implementor.
pub trait CastOps<Source: Clone + CastDType, const MAX_RANK: usize>: ReadableTensor<Source, MAX_RANK> {
    /// Casts every element to `Destination`, returning a new tensor of the same shape.
    fn cast<Destination: Clone + CastDType>(&self) -> Result<Tensor<Destination, Self::Alloc, MAX_RANK>>
    where
        Self::Alloc: Clone,
    {
        self.view().cast()
    }

    /// Cast into a pre-allocated sink. The destination may be a `&mut Tensor<...>` or a `&mut
    /// TensorSpan<...>`, any [`WritableTensor`]; a strided sub-span works too.
    fn cast_into<Destination, OutputTensor>(&self, out: &mut OutputTensor) -> Result<()>
    where
        Destination: Clone + CastDType,
        OutputTensor: WritableTensor<Destination, MAX_RANK> + ?Sized,
    {
        self.view().cast_into(out)
    }
}

impl<Source: Clone + CastDType, const R: usize, C: ReadableTensor<Source, R>> CastOps<Source, R> for C {}

// endregion: Tensor-shaped cast

// region: Block-Scaled Formats (OCP MX family + NVIDIA NVFP4)

use crate::{
    tensor::{BlockScaledTensor, BlockScaledTensorView},
    types::{Ue4m3, Ue8m0, e2m1x2},
};

/// The leading fields of `nk_block_scaled_format_t`, without its `block_bytes`, as this crate
/// passes `nk_cast_best` the composite dtype and the operand references instead of the struct.
///
/// The `tensor_scale_dtype` field is `nk_f32_k` for NVFP4 and `nk_dtype_unknown_k` (0) for the MX
/// family; `block_size` is `0` for plain buffers.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockScaledDescriptor {
    /// Type of the packed elements.
    pub element_dtype: u32,
    /// Type of the per-block scales.
    pub scale_dtype: u32,
    /// Type of the per-tensor scale, `nk_dtype_unknown_k` when there is none.
    pub tensor_scale_dtype: u32,
    /// Elements per scaled block, `0` for plain buffers.
    pub block_size: usize,
}

impl BlockScaledDescriptor {
    /// `nk_plain(dtype)` — a non-block-scaled buffer of `element_dtype`.
    #[inline]
    pub fn plain(element_dtype: u32) -> Self {
        BlockScaledDescriptor {
            element_dtype,
            scale_dtype: dtype::UNKNOWN,
            tensor_scale_dtype: dtype::UNKNOWN,
            block_size: 0,
        }
    }

    /// Element storage bytes for `count` logical elements — mirrors
    /// `nk_block_scaled_elements_size`: `count * element_bits / 8`.
    /// `count` counts dimensions, a multiple of the values per byte.
    #[inline]
    pub fn elements_size(&self, count: usize) -> usize {
        count * dtype_bits(self.element_dtype) / 8
    }

    /// Scale storage bytes for `count` logical elements — mirrors `nk_block_scaled_scales_size`:
    /// `0` when plain, else `round_up(count, block_size)`.
    #[inline]
    pub fn scales_size(&self, count: usize) -> usize {
        if self.scale_dtype == dtype::UNKNOWN || self.block_size == 0 {
            return 0;
        }
        count.div_ceil(self.block_size)
    }
}

/// Bits-per-element for the element dtypes used by block-scaled formats.
/// Mirrors the relevant arms of `nk_dtype_bits`.
#[inline]
fn dtype_bits(code: u32) -> usize {
    match code {
        dtype::E2M1 => 4,
        dtype::E2M3 | dtype::E3M2 | dtype::E4M3 | dtype::E5M2 | dtype::I8 => 8,
        dtype::F16 | dtype::BF16 => 16,
        dtype::F32 => 32,
        dtype::F64 => 64,
        _ => 0,
    }
}

/// Crate-private `#[repr(C)]` mirrors of the C block-scaled operand structs, which a cast kernel
/// reads as selected by the dtype codes it is given.
#[allow(non_camel_case_types)]
pub(crate) mod ffi {
    use core::ffi::c_void;

    use super::{BlockScaledDescriptor, dtype};
    use crate::types::{Ue4m3, Ue8m0, e2m1x2, e2m3, e3m2, e4m3, e5m2};

    #[repr(C)]
    pub struct nk_nvfp4_cref_t {
        pub(crate) elements: *const e2m1x2,
        pub(crate) scales: *const Ue4m3,
        pub(crate) tensor_scale: *const f32,
    }

    #[repr(C)]
    pub(crate) struct nk_nvfp4_ref_t {
        pub(crate) elements: *mut e2m1x2,
        pub(crate) scales: *mut Ue4m3,
        pub(crate) tensor_scale: *mut f32,
    }

    #[repr(C)]
    pub struct nk_mxfp4_cref_t {
        pub(crate) elements: *const e2m1x2,
        pub(crate) scales: *const Ue8m0,
    }

    #[repr(C)]
    pub(crate) struct nk_mxfp4_ref_t {
        pub(crate) elements: *mut e2m1x2,
        pub(crate) scales: *mut Ue8m0,
    }

    #[repr(C)]
    pub struct nk_mxfp6e2m3_cref_t {
        pub(crate) elements: *const e2m3,
        pub(crate) scales: *const Ue8m0,
    }

    #[repr(C)]
    pub(crate) struct nk_mxfp6e2m3_ref_t {
        pub(crate) elements: *mut e2m3,
        pub(crate) scales: *mut Ue8m0,
    }

    #[repr(C)]
    pub struct nk_mxfp6e3m2_cref_t {
        pub(crate) elements: *const e3m2,
        pub(crate) scales: *const Ue8m0,
    }

    #[repr(C)]
    pub(crate) struct nk_mxfp6e3m2_ref_t {
        pub(crate) elements: *mut e3m2,
        pub(crate) scales: *mut Ue8m0,
    }

    #[repr(C)]
    pub struct nk_mxfp8e4m3_cref_t {
        pub(crate) elements: *const e4m3,
        pub(crate) scales: *const Ue8m0,
    }

    #[repr(C)]
    pub(crate) struct nk_mxfp8e4m3_ref_t {
        pub(crate) elements: *mut e4m3,
        pub(crate) scales: *mut Ue8m0,
    }

    #[repr(C)]
    pub struct nk_mxfp8e5m2_cref_t {
        pub(crate) elements: *const e5m2,
        pub(crate) scales: *const Ue8m0,
    }

    #[repr(C)]
    pub(crate) struct nk_mxfp8e5m2_ref_t {
        pub(crate) elements: *mut e5m2,
        pub(crate) scales: *mut Ue8m0,
    }

    #[repr(C)]
    pub struct nk_mxint8_cref_t {
        pub(crate) elements: *const i8,
        pub(crate) scales: *const Ue8m0,
    }

    #[repr(C)]
    pub(crate) struct nk_mxint8_ref_t {
        pub(crate) elements: *mut i8,
        pub(crate) scales: *mut Ue8m0,
    }

    /// The source operand of a cast, whichever layout its format takes.
    pub(crate) enum Cref {
        Plain(*const c_void),
        NVFP4(nk_nvfp4_cref_t),
        MXFP4(nk_mxfp4_cref_t),
        MXFP6E2M3(nk_mxfp6e2m3_cref_t),
        MXFP6E3M2(nk_mxfp6e3m2_cref_t),
        MXFP8E4M3(nk_mxfp8e4m3_cref_t),
        MXFP8E5M2(nk_mxfp8e5m2_cref_t),
        MXINT8(nk_mxint8_cref_t),
    }

    impl Cref {
        /// A null `tensor_scale` reads as one.
        pub(crate) fn new(
            format: &BlockScaledDescriptor,
            elements: *const c_void,
            scales: *const c_void,
            tensor_scale: *const f32,
        ) -> Self {
            let scales = scales as *const Ue8m0;
            if format.scale_dtype == dtype::UNKNOWN {
                return Self::Plain(elements);
            }
            if format.tensor_scale_dtype != dtype::UNKNOWN {
                return Self::NVFP4(nk_nvfp4_cref_t {
                    elements: elements as *const e2m1x2,
                    scales: scales as *const Ue4m3,
                    tensor_scale,
                });
            }
            match format.element_dtype {
                dtype::E2M3 => Self::MXFP6E2M3(nk_mxfp6e2m3_cref_t { elements: elements as *const e2m3, scales }),
                dtype::E3M2 => Self::MXFP6E3M2(nk_mxfp6e3m2_cref_t { elements: elements as *const e3m2, scales }),
                dtype::E4M3 => Self::MXFP8E4M3(nk_mxfp8e4m3_cref_t { elements: elements as *const e4m3, scales }),
                dtype::E5M2 => Self::MXFP8E5M2(nk_mxfp8e5m2_cref_t { elements: elements as *const e5m2, scales }),
                dtype::I8 => Self::MXINT8(nk_mxint8_cref_t { elements: elements as *const i8, scales }),
                _ => Self::MXFP4(nk_mxfp4_cref_t { elements: elements as *const e2m1x2, scales }),
            }
        }

        pub(crate) fn as_ptr(&self) -> *const c_void {
            match self {
                Self::Plain(elements) => *elements,
                Self::NVFP4(operand) => operand as *const _ as *const c_void,
                Self::MXFP4(operand) => operand as *const _ as *const c_void,
                Self::MXFP6E2M3(operand) => operand as *const _ as *const c_void,
                Self::MXFP6E3M2(operand) => operand as *const _ as *const c_void,
                Self::MXFP8E4M3(operand) => operand as *const _ as *const c_void,
                Self::MXFP8E5M2(operand) => operand as *const _ as *const c_void,
                Self::MXINT8(operand) => operand as *const _ as *const c_void,
            }
        }
    }

    /// The destination operand of a cast, whichever layout its format takes.
    pub(crate) enum Ref {
        Plain(*mut c_void),
        NVFP4(nk_nvfp4_ref_t),
        MXFP4(nk_mxfp4_ref_t),
        MXFP6E2M3(nk_mxfp6e2m3_ref_t),
        MXFP6E3M2(nk_mxfp6e3m2_ref_t),
        MXFP8E4M3(nk_mxfp8e4m3_ref_t),
        MXFP8E5M2(nk_mxfp8e5m2_ref_t),
        MXINT8(nk_mxint8_ref_t),
    }

    impl Ref {
        /// A `tensor_scale` holding zero receives the derived scale, any other is applied as is.
        pub(crate) fn new(
            format: &BlockScaledDescriptor,
            elements: *mut c_void,
            scales: *mut c_void,
            tensor_scale: *mut f32,
        ) -> Self {
            let scales = scales as *mut Ue8m0;
            if format.scale_dtype == dtype::UNKNOWN {
                return Self::Plain(elements);
            }
            if format.tensor_scale_dtype != dtype::UNKNOWN {
                return Self::NVFP4(nk_nvfp4_ref_t {
                    elements: elements as *mut e2m1x2,
                    scales: scales as *mut Ue4m3,
                    tensor_scale,
                });
            }
            match format.element_dtype {
                dtype::E2M3 => Self::MXFP6E2M3(nk_mxfp6e2m3_ref_t { elements: elements as *mut e2m3, scales }),
                dtype::E3M2 => Self::MXFP6E3M2(nk_mxfp6e3m2_ref_t { elements: elements as *mut e3m2, scales }),
                dtype::E4M3 => Self::MXFP8E4M3(nk_mxfp8e4m3_ref_t { elements: elements as *mut e4m3, scales }),
                dtype::E5M2 => Self::MXFP8E5M2(nk_mxfp8e5m2_ref_t { elements: elements as *mut e5m2, scales }),
                dtype::I8 => Self::MXINT8(nk_mxint8_ref_t { elements: elements as *mut i8, scales }),
                _ => Self::MXFP4(nk_mxfp4_ref_t { elements: elements as *mut e2m1x2, scales }),
            }
        }

        pub(crate) fn as_mut_ptr(&mut self) -> *mut c_void {
            match self {
                Self::Plain(elements) => *elements,
                Self::NVFP4(operand) => operand as *mut _ as *mut c_void,
                Self::MXFP4(operand) => operand as *mut _ as *mut c_void,
                Self::MXFP6E2M3(operand) => operand as *mut _ as *mut c_void,
                Self::MXFP6E3M2(operand) => operand as *mut _ as *mut c_void,
                Self::MXFP8E4M3(operand) => operand as *mut _ as *mut c_void,
                Self::MXFP8E5M2(operand) => operand as *mut _ as *mut c_void,
                Self::MXINT8(operand) => operand as *mut _ as *mut c_void,
            }
        }
    }
}

/// Compile-time description of a block-scaled tensor layout.
///
/// Each implementor is a zero-sized tag (`NVFP4`, `MXFP4`, …). The associated types name the
/// storage scalars of the two composed tensors: `Element` for the packed values and `Scale` for the
/// per-block scale bytes.
pub trait BlockScaledDType: for<'a> DType<View<'a> = BlockScaledTensorView<'a, Self>> {
    /// Storage scalar of the `elements` tensor, e.g. [`e2m1x2`], `e4m3`, `i8`.
    type Element: PlainDType + Clone;
    /// Storage scalar of the `block_scales` tensor ([`Ue4m3`] or [`Ue8m0`]).
    type Scale: PlainDType + Clone;
    /// Logical elements per block; quantization is on the last axis.
    const BLOCK_SIZE: usize;
    /// Whether this format carries a per-tensor f32 multiplier (`tensor_scale`).
    const HAS_TENSOR_SCALE: bool;
    /// The C descriptor literal for this format.
    fn descriptor() -> BlockScaledDescriptor;
    /// The operand struct kernels take a pointer to.
    #[doc(hidden)]
    fn raw(elements: *const Self::Element, scales: *const Self::Scale, tensor_scale: *const f32) -> Self::Raw;
}

/// NVIDIA NVFP4: E2M1 elements, UE4M3 block scale (block=16), per-tensor f32 scale.
#[derive(Clone, Copy, Debug, Default)]
pub struct NVFP4;
impl DType for NVFP4 {
    type View<'a> = BlockScaledTensorView<'a, Self>;
    type Raw = ffi::nk_nvfp4_cref_t;
}
impl BlockScaledDType for NVFP4 {
    type Element = e2m1x2;
    type Scale = Ue4m3;
    const BLOCK_SIZE: usize = 16;
    const HAS_TENSOR_SCALE: bool = true;
    fn descriptor() -> BlockScaledDescriptor {
        BlockScaledDescriptor {
            element_dtype: dtype::E2M1,
            scale_dtype: dtype::UE4M3,
            tensor_scale_dtype: dtype::F32,
            block_size: 16,
        }
    }
    fn raw(elements: *const Self::Element, scales: *const Self::Scale, tensor_scale: *const f32) -> Self::Raw {
        ffi::nk_nvfp4_cref_t { elements, scales, tensor_scale }
    }
}

/// OCP MXFP4: E2M1 elements, UE8M0 block scale (block=32), no tensor scale.
#[derive(Clone, Copy, Debug, Default)]
pub struct MXFP4;
impl DType for MXFP4 {
    type View<'a> = BlockScaledTensorView<'a, Self>;
    type Raw = ffi::nk_mxfp4_cref_t;
}
impl BlockScaledDType for MXFP4 {
    type Element = e2m1x2;
    type Scale = Ue8m0;
    const BLOCK_SIZE: usize = 32;
    const HAS_TENSOR_SCALE: bool = false;
    fn descriptor() -> BlockScaledDescriptor {
        BlockScaledDescriptor {
            element_dtype: dtype::E2M1,
            scale_dtype: dtype::UE8M0,
            tensor_scale_dtype: dtype::UNKNOWN,
            block_size: 32,
        }
    }
    fn raw(elements: *const Self::Element, scales: *const Self::Scale, _: *const f32) -> Self::Raw {
        ffi::nk_mxfp4_cref_t { elements, scales }
    }
}

/// OCP MXFP6 (E2M3 variant): E2M3 elements, UE8M0 block scale (block=32).
#[derive(Clone, Copy, Debug, Default)]
pub struct MXFP6E2M3;
impl DType for MXFP6E2M3 {
    type View<'a> = BlockScaledTensorView<'a, Self>;
    type Raw = ffi::nk_mxfp6e2m3_cref_t;
}
impl BlockScaledDType for MXFP6E2M3 {
    type Element = e2m3;
    type Scale = Ue8m0;
    const BLOCK_SIZE: usize = 32;
    const HAS_TENSOR_SCALE: bool = false;
    fn descriptor() -> BlockScaledDescriptor {
        BlockScaledDescriptor {
            element_dtype: dtype::E2M3,
            scale_dtype: dtype::UE8M0,
            tensor_scale_dtype: dtype::UNKNOWN,
            block_size: 32,
        }
    }
    fn raw(elements: *const Self::Element, scales: *const Self::Scale, _: *const f32) -> Self::Raw {
        ffi::nk_mxfp6e2m3_cref_t { elements, scales }
    }
}

/// OCP MXFP6 (E3M2 variant): E3M2 elements, UE8M0 block scale (block=32).
#[derive(Clone, Copy, Debug, Default)]
pub struct MXFP6E3M2;
impl DType for MXFP6E3M2 {
    type View<'a> = BlockScaledTensorView<'a, Self>;
    type Raw = ffi::nk_mxfp6e3m2_cref_t;
}
impl BlockScaledDType for MXFP6E3M2 {
    type Element = e3m2;
    type Scale = Ue8m0;
    const BLOCK_SIZE: usize = 32;
    const HAS_TENSOR_SCALE: bool = false;
    fn descriptor() -> BlockScaledDescriptor {
        BlockScaledDescriptor {
            element_dtype: dtype::E3M2,
            scale_dtype: dtype::UE8M0,
            tensor_scale_dtype: dtype::UNKNOWN,
            block_size: 32,
        }
    }
    fn raw(elements: *const Self::Element, scales: *const Self::Scale, _: *const f32) -> Self::Raw {
        ffi::nk_mxfp6e3m2_cref_t { elements, scales }
    }
}

/// OCP MXFP8 (E4M3 variant): E4M3 elements, UE8M0 block scale (block=32).
#[derive(Clone, Copy, Debug, Default)]
pub struct MXFP8E4M3;
impl DType for MXFP8E4M3 {
    type View<'a> = BlockScaledTensorView<'a, Self>;
    type Raw = ffi::nk_mxfp8e4m3_cref_t;
}
impl BlockScaledDType for MXFP8E4M3 {
    type Element = e4m3;
    type Scale = Ue8m0;
    const BLOCK_SIZE: usize = 32;
    const HAS_TENSOR_SCALE: bool = false;
    fn descriptor() -> BlockScaledDescriptor {
        BlockScaledDescriptor {
            element_dtype: dtype::E4M3,
            scale_dtype: dtype::UE8M0,
            tensor_scale_dtype: dtype::UNKNOWN,
            block_size: 32,
        }
    }
    fn raw(elements: *const Self::Element, scales: *const Self::Scale, _: *const f32) -> Self::Raw {
        ffi::nk_mxfp8e4m3_cref_t { elements, scales }
    }
}

/// OCP MXFP8 (E5M2 variant): E5M2 elements, UE8M0 block scale (block=32).
#[derive(Clone, Copy, Debug, Default)]
pub struct MXFP8E5M2;
impl DType for MXFP8E5M2 {
    type View<'a> = BlockScaledTensorView<'a, Self>;
    type Raw = ffi::nk_mxfp8e5m2_cref_t;
}
impl BlockScaledDType for MXFP8E5M2 {
    type Element = e5m2;
    type Scale = Ue8m0;
    const BLOCK_SIZE: usize = 32;
    const HAS_TENSOR_SCALE: bool = false;
    fn descriptor() -> BlockScaledDescriptor {
        BlockScaledDescriptor {
            element_dtype: dtype::E5M2,
            scale_dtype: dtype::UE8M0,
            tensor_scale_dtype: dtype::UNKNOWN,
            block_size: 32,
        }
    }
    fn raw(elements: *const Self::Element, scales: *const Self::Scale, _: *const f32) -> Self::Raw {
        ffi::nk_mxfp8e5m2_cref_t { elements, scales }
    }
}

/// OCP MXINT8: i8 elements, UE8M0 block scale (block=32).
#[derive(Clone, Copy, Debug, Default)]
pub struct MXINT8;
impl DType for MXINT8 {
    type View<'a> = BlockScaledTensorView<'a, Self>;
    type Raw = ffi::nk_mxint8_cref_t;
}
impl BlockScaledDType for MXINT8 {
    type Element = i8;
    type Scale = Ue8m0;
    const BLOCK_SIZE: usize = 32;
    const HAS_TENSOR_SCALE: bool = false;
    fn descriptor() -> BlockScaledDescriptor {
        BlockScaledDescriptor {
            element_dtype: dtype::I8,
            scale_dtype: dtype::UE8M0,
            tensor_scale_dtype: dtype::UNKNOWN,
            block_size: 32,
        }
    }
    fn raw(elements: *const Self::Element, scales: *const Self::Scale, _: *const f32) -> Self::Raw {
        ffi::nk_mxint8_cref_t { elements, scales }
    }
}

// endregion: Block-Scaled Formats

// region: Block-Scaled Casts

/// Validate a block-scaled shape and return the per-block scales shape: the input shape with its
/// last extent divided by `block_size`. Quantization runs along the last axis, which must split
/// evenly into blocks; any rank with at least one axis is accepted.
fn blocked_scales_shape_into(shape: &[usize], block_size: usize, out: &mut [usize]) -> Result<usize> {
    let Some(&last_extent) = shape.last() else {
        return Err(fail(Status::UnexpectedDimensions, "a block-scaled shape needs an axis"));
    };
    if last_extent % block_size != 0 {
        return Err(fail(Status::UnexpectedDimensions, "the last axis must fill whole blocks"));
    }
    if shape.len() > out.len() {
        return Err(fail(Status::UnexpectedDimensions, "the shape has too many axes"));
    }
    out[..shape.len()].copy_from_slice(shape);
    out[shape.len() - 1] = last_extent / block_size;
    Ok(shape.len())
}

/// The one place the block-scaled C kernel is called. Marshals the per-tensor scale — seeded from
/// the source, or derived into a fresh buffer for the destination — and returns the derived
/// destination scale when `to_derives_scale` is set, given `count`, the logical element total.
#[allow(clippy::too_many_arguments)]
fn block_scaled_cast_(
    from_elements: *const c_void,
    from_scales: *const c_void,
    from_tensor_scale: Option<f32>,
    from_format: &BlockScaledDescriptor,
    to_elements: *mut c_void,
    to_scales: *mut c_void,
    to_derives_scale: bool,
    to_format: &BlockScaledDescriptor,
    count: usize,
) -> Result<Option<f32>> {
    let from_scale = from_tensor_scale.as_ref().map_or(core::ptr::null(), |scale| scale as *const f32);
    let from_operand = ffi::Cref::new(from_format, from_elements, from_scales, from_scale);
    let mut to_scale = 0.0f32;
    let mut to_operand = ffi::Ref::new(to_format, to_elements, to_scales, &mut to_scale);

    // SAFETY: the caller sizes the source slices and the freshly-allocated destination tensors from
    // the same shape, so both buffers cover `count` logical elements; the operand structs and the
    // tensor scales live across the call; the kernel reads the source and writes only the
    // destination.
    unsafe {
        nk_cast_best(
            from_operand.as_ptr(),
            from_format.element_dtype | from_format.scale_dtype,
            to_operand.as_mut_ptr(),
            to_format.element_dtype | to_format.scale_dtype,
            count,
            Capabilities::CPUS.bits(),
            null_mut(),
        )
    }
    .check()?;
    Ok(to_derives_scale.then_some(to_scale))
}

/// Encode a dense `f32` matrix into a [`BlockScaledTensor`].
///
/// The source must be a contiguous 2D __\[rows,columns\]__ view with `columns` divisible by
/// `F::BLOCK_SIZE`. For formats with a per-tensor scale, such as NVFP4, the multiplier is derived
/// from the tensor amax by the kernel — we seed the buffer with `0.0` and read it back. Extension
/// trait: encode any dense `f32` tensor into a block-scaled [`BlockScaledTensor`].
///
/// Blanket-implemented for every [`ReadableTensor<f32, MAX_RANK>`], so `Tensor<f32>`,
/// `TensorView<f32>` and `TensorSpan<f32>` all expose `.cast_to_block_scaled::<F>()` with no
/// `.view()` in between.
pub trait CastToBlockScaledOps<const MAX_RANK: usize>: ReadableTensor<f32, MAX_RANK> {
    /// Encodes the tensor into the block-scaled format `F`.
    fn cast_to_block_scaled<F: BlockScaledDType>(&self) -> Result<BlockScaledTensor<F, Self::Alloc>>
    where
        Self::Alloc: Clone,
    {
        let shape = self.shape();
        let mut scales_buf = [0usize; DEFAULT_MAX_RANK];
        let scales_ndim = blocked_scales_shape_into(shape, F::BLOCK_SIZE, &mut scales_buf)?;
        let scales_shape = &scales_buf[..scales_ndim];
        let count: usize = shape.iter().product();
        let view = self.view();
        let source = view.as_packed_slice().ok_or(fail(Status::UnexpectedDimensions, "the rows must be contiguous"))?;

        let mut elements = Tensor::zeros_in(shape, self.allocator().clone())?;
        let mut block_scales = Tensor::zeros_in(scales_shape, self.allocator().clone())?;
        let tensor_scale = block_scaled_cast_(
            source.as_ptr() as *const c_void,
            core::ptr::null(),
            None,
            &BlockScaledDescriptor::plain(dtype::F32),
            elements.as_mut_ptr() as *mut c_void,
            block_scales.as_mut_ptr() as *mut c_void,
            F::HAS_TENSOR_SCALE,
            &F::descriptor(),
            count,
        )?;
        BlockScaledTensor::from_parts(elements, block_scales, tensor_scale)
    }
}

impl<const R: usize, C: ReadableTensor<f32, R> + ?Sized> CastToBlockScaledOps<R> for C {}

/// Decode / materialize: a [`BlockScaledTensorView`] → a dense `Tensor<T>`, e.g. `f32`.
/// Transcode: a [`BlockScaledTensorView`] → another [`BlockScaledTensor`].
impl<'a, F: BlockScaledDType, A: Allocator + Clone> BlockScaledTensorView<'a, F, A> {
    /// Materialize this block-scaled view into a dense `Tensor<T>` of the same shape.
    pub fn cast<T: Clone + CastDType>(&self) -> Result<Tensor<T, A>> {
        let shape = self.shape();
        let count: usize = shape.iter().product();
        let elements_view = self.elements();
        let scales_view = self.block_scales();
        let elements =
            elements_view.as_packed_slice().ok_or(fail(Status::UnexpectedDimensions, "the rows must be contiguous"))?;
        let scales =
            scales_view.as_packed_slice().ok_or(fail(Status::UnexpectedDimensions, "the rows must be contiguous"))?;

        let mut out = Tensor::zeros_in(shape, elements_view.allocator().clone())?;
        block_scaled_cast_(
            elements.as_ptr() as *const c_void,
            scales.as_ptr() as *const c_void,
            self.tensor_scale(),
            &F::descriptor(),
            out.as_mut_ptr() as *mut c_void,
            core::ptr::null_mut(),
            false,
            &BlockScaledDescriptor::plain(T::dtype_code()),
            count,
        )?;
        Ok(out)
    }

    /// Transcode this block-scaled view into a different block-scaled format.
    pub fn cast_to_block_scaled<G: BlockScaledDType>(&self) -> Result<BlockScaledTensor<G, A>> {
        let shape = self.shape();
        let mut scales_buf = [0usize; DEFAULT_MAX_RANK];
        let scales_ndim = blocked_scales_shape_into(shape, G::BLOCK_SIZE, &mut scales_buf)?;
        let scales_shape = &scales_buf[..scales_ndim];
        let count: usize = shape.iter().product();

        let src_elements_view = self.elements();
        let src_scales_view = self.block_scales();
        let src_elements = src_elements_view
            .as_packed_slice()
            .ok_or(fail(Status::UnexpectedDimensions, "the rows must be contiguous"))?;
        let src_scales = src_scales_view
            .as_packed_slice()
            .ok_or(fail(Status::UnexpectedDimensions, "the rows must be contiguous"))?;

        let mut elements = Tensor::zeros_in(shape, src_elements_view.allocator().clone())?;
        let mut block_scales = Tensor::zeros_in(scales_shape, src_elements_view.allocator().clone())?;
        let tensor_scale = block_scaled_cast_(
            src_elements.as_ptr() as *const c_void,
            src_scales.as_ptr() as *const c_void,
            self.tensor_scale(),
            &F::descriptor(),
            elements.as_mut_ptr() as *mut c_void,
            block_scales.as_mut_ptr() as *mut c_void,
            G::HAS_TENSOR_SCALE,
            &G::descriptor(),
            count,
        )?;
        BlockScaledTensor::from_parts(elements, block_scales, tensor_scale)
    }
}

// endregion: Block-Scaled Casts

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{TestableType, assert_close, status_of};
    use crate::types::{NumberLike, PlainDType, bf16, bf16c, e2m3, e3m2, e4m3, e5m2, f16, f16c, f32c, f64c};

    fn check_cast_round_trip<T: NumberLike + TestableType + CastDType>(values: &[f32]) {
        let src: Vec<T> = values.iter().map(|&v| T::from_f32(v)).collect();
        let mut dst = vec![0.0f32; src.len()];
        cast(&src, &mut dst).unwrap();
        for (i, (&expected, &actual)) in values.iter().zip(dst.iter()).enumerate() {
            assert_close(
                actual as f64,
                expected as f64,
                T::atol(),
                T::rtol(),
                &format!("cast round trip<{}>[{i}]", core::any::type_name::<T>()),
            );
        }
    }

    #[test]
    fn casts_round_trip_through_every_narrow_float() {
        check_cast_round_trip::<f16>(&[1.0, 0.5, -1.0]);
        check_cast_round_trip::<bf16>(&[1.0, 0.5, -1.0]);
        check_cast_round_trip::<e4m3>(&[1.0, 0.5, -1.0]);
        check_cast_round_trip::<e5m2>(&[1.0, 0.5, -1.0]);
        check_cast_round_trip::<e2m3>(&[1.0, 0.5, -1.0]);
        check_cast_round_trip::<e3m2>(&[1.0, 0.5, -1.0]);
    }

    fn check_special_round_trip<T: NumberLike + CastDType>() {
        // NaN, +Inf, -Inf, then a few finite values.
        let specials = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, 1.5, -2.0];
        let src: Vec<T> = specials.iter().map(|&v| T::from_f32(v)).collect();
        let mut back = vec![0.0f32; src.len()];
        cast(&src, &mut back).unwrap();
        let ty = core::any::type_name::<T>();
        assert!(back[0].is_nan(), "{ty}: NaN not preserved");
        assert_eq!(back[1], f32::INFINITY, "{ty}: +Inf not preserved");
        assert_eq!(back[2], f32::NEG_INFINITY, "{ty}: -Inf not preserved");
        for (&expected, &actual) in specials[3..].iter().zip(&back[3..]) {
            assert!((expected - actual).abs() <= 0.05, "{ty}: finite {expected} -> {actual}");
        }
    }

    #[test]
    fn cast_preserves_nan_inf() {
        // f16/bf16 carry IEEE specials end-to-end; the narrower fp8/fp6 formats saturate instead.
        check_special_round_trip::<f16>();
        check_special_round_trip::<bf16>();
    }

    #[test]
    fn cast_writes_f32_ones_as_f16_bit_patterns() {
        let src = [1.0f32, -1.0];
        let mut dst = [f16(0); 2];
        cast(&src, &mut dst).unwrap();
        assert_eq!([dst[0].0, dst[1].0], [0x3C00, 0xBC00]);
    }

    #[test]
    fn cast_rejects_mismatched_lengths() {
        let src = [f16(0x3C00)];
        let mut dst = [0.0f32; 2];
        assert_eq!(status_of(cast(&src, &mut dst)), Some(Status::UnexpectedDimensions));
    }

    #[test]
    fn cast_widens_reals_into_complex_with_zero_imaginary_parts() {
        let src = [1.25f32, -2.5];
        let mut dst = [f32c::zero(); 2];
        cast(&src, &mut dst).unwrap();
        assert_eq!(dst[0], f32c::from_real_imag(1.25, 0.0));
        assert_eq!(dst[1], f32c::from_real_imag(-2.5, 0.0));

        let src = [f16::from_f32(3.0), f16::from_f32(-4.0)];
        let mut dst = [f16c::zero(); 2];
        cast(&src, &mut dst).unwrap();
        assert_eq!(
            dst,
            [f16c::from_real_imag(f16::from_f32(3.0), f16::ZERO), f16c::from_real_imag(f16::from_f32(-4.0), f16::ZERO),]
        );
    }

    #[test]
    fn cast_drops_the_imaginary_parts_into_reals() {
        let src = [f64c::from_real_imag(1.25, 9.0), f64c::from_real_imag(-2.5, -7.0)];
        let mut dst = [0.0f64; 2];
        cast(&src, &mut dst).unwrap();
        assert_eq!(dst, [1.25, -2.5]);
    }

    #[test]
    fn cast_widens_and_narrows_complex_pairs() {
        let src = [f32c::from_real_imag(1.25, -2.5), f32c::from_real_imag(-3.5, 4.25)];
        let mut widened = [f64c::zero(); 2];
        cast(&src, &mut widened).unwrap();
        assert_eq!(widened[0], f64c::from_real_imag(1.25, -2.5));
        assert_eq!(widened[1], f64c::from_real_imag(-3.5, 4.25));

        let mut narrowed = [bf16c::zero(); 2];
        cast(&widened, &mut narrowed).unwrap();
        assert_eq!(narrowed[0].re.to_f32(), bf16::from_f32(1.25).to_f32());
        assert_eq!(narrowed[0].im.to_f32(), bf16::from_f32(-2.5).to_f32());
        assert_eq!(narrowed[1].re.to_f32(), bf16::from_f32(-3.5).to_f32());
        assert_eq!(narrowed[1].im.to_f32(), bf16::from_f32(4.25).to_f32());
    }

    #[test]
    fn cast_round_trips_through_a_strided_tensor_view() {
        // Exercises `CastOps::cast` on a strided `TensorView`, mirroring how callers reach the
        // trait through the tensor-shaped wrapper.
        use crate::tensor::{SliceRange, Tensor};

        let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let source = Tensor::<f32>::from_slice(&data, &[3, 4]).unwrap();
        let even_columns = source.slice(&[SliceRange::full(), SliceRange::range_step(0, 4, 2)]).unwrap();

        let widened = even_columns.cast::<f64>().unwrap();
        assert_eq!(widened.shape(), &[3, 2]);
        assert_eq!(widened.as_slice(), &[0.0, 2.0, 4.0, 6.0, 8.0, 10.0]);

        let complexified = even_columns.cast::<f32c>().unwrap();
        assert_eq!(complexified.shape(), &[3, 2]);
        assert_eq!(*complexified.flat(0_usize).unwrap(), f32c::from_real_imag(0.0, 0.0));
        assert_eq!(*complexified.flat(5_usize).unwrap(), f32c::from_real_imag(10.0, 0.0));
    }

    /// `cast_on`, its slices in unified memory, writes what `cast` does, on the CPU's stream
    /// and the first GPU's.
    #[test]
    fn cast_on_a_stream_matches_cast() {
        use crate::{Allocator, Global, StreamAllocator, capabilities::on_first_gpu};

        fn check<Alloc: StreamAllocator + Allocator + Copy>(unified: Alloc) {
            let stream = unified.stream();
            let values = [1.0_f32, -0.5, 3.140625, 65504.0, 1e-3, -7.0e10];
            let (mut source, mut found) = (Vec::new_in(unified), Vec::new_in(unified));
            source.extend_from_slice(&values);
            found.resize(values.len(), bf16(0));
            stream.scope(|scope| cast_on(&source, &mut found, scope)).unwrap();
            let mut expected = [bf16(0); 6];
            cast(&values, &mut expected).unwrap();
            assert_eq!(found.iter().map(|value| value.0).collect::<Vec<_>>(), expected.map(|value| value.0));
        }
        check(Global);
        on_first_gpu(|unified| check(unified), |unified| check(unified), |unified| check(unified));
    }

    // region: Block-scaled tests

    use crate::tensor::Tensor;

    /// Sample matrix: 2 rows × 32 columns — two NVFP4 blocks of 16 per row, one MX block of 32.
    fn sample_matrix() -> (Vec<f32>, [usize; 2]) {
        let columns = 32usize;
        let rows = 2usize;
        let mut data = Vec::with_capacity(rows * columns);
        for r in 0..rows {
            for c in 0..columns {
                // A smooth, signed ramp that exercises both NVFP4 blocks per row.
                let v = (c as f32 - 16.0) * 0.25 + (r as f32) * 2.0;
                data.push(v);
            }
        }
        (data, [rows, columns])
    }

    /// Encode then decode `sample_matrix` through format `F`; assert the dense round trip error
    /// stays within `rel_bound` × amax — the per-format element resolution.
    fn check_round_trip<F: BlockScaledDType>(rel_bound: f32) {
        let (data, shape) = sample_matrix();
        let dense = Tensor::<f32>::from_slice(&data, &shape).unwrap();
        let scaled = dense.view().cast_to_block_scaled::<F>().unwrap();
        assert_eq!(scaled.shape(), &shape[..]);
        assert_eq!(scaled.block_scales().shape(), &[shape[0], shape[1] / F::BLOCK_SIZE]);

        let decoded = scaled.view().cast::<f32>().unwrap();
        let max_abs = data.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        for (i, (&expected, &actual)) in data.iter().zip(decoded.as_slice()).enumerate() {
            assert!(
                (expected - actual).abs() <= rel_bound * max_abs + 1e-3,
                "{} round trip[{i}]: expected {expected}, got {actual}",
                core::any::type_name::<F>()
            );
        }
    }

    #[test]
    fn block_scaled_formats_round_trip_within_their_bounds() {
        check_round_trip::<NVFP4>(0.30);
        check_round_trip::<MXFP4>(0.30);
        check_round_trip::<MXFP6E2M3>(0.15);
        check_round_trip::<MXFP6E3M2>(0.25);
        check_round_trip::<MXFP8E4M3>(0.15);
        check_round_trip::<MXFP8E5M2>(0.25);
        check_round_trip::<MXINT8>(0.05);
    }

    #[test]
    fn degenerate_blocks_decode_without_poisoning_their_neighbours() {
        let block = MXFP8E4M3::BLOCK_SIZE;
        // An all-zero block has zero amax → zero scale → all-zero decode — no division by zero /
        // NaN.
        let zeros = Tensor::<f32>::zeros(&[1, block]).unwrap();
        let scaled = zeros.view().cast_to_block_scaled::<MXFP8E4M3>().unwrap();
        let decoded = scaled.view().cast::<f32>().unwrap();
        assert!(decoded.as_slice().iter().all(|&x| x == 0.0), "all-zero block did not decode to zero");

        // A NaN in row 0 poisons only that block; row 1 stays clean.
        let mut data = vec![1.5f32; 2 * block];
        data[3] = f32::NAN;
        let dense = Tensor::<f32>::from_slice(&data, &[2, block]).unwrap();
        let scaled = dense.view().cast_to_block_scaled::<MXFP8E4M3>().unwrap();
        let decoded = scaled.view().cast::<f32>().unwrap();
        let mut clean_row = decoded.as_slice().iter().skip(block);
        assert!(clean_row.all(|&x| (x - 1.5).abs() <= 0.2), "clean block corrupted by a NaN in another block");
    }

    #[test]
    fn only_nvfp4_carries_a_tensor_scale() {
        let (data, shape) = sample_matrix();
        let dense = Tensor::<f32>::from_slice(&data, &shape).unwrap();

        let nvfp4 = dense.view().cast_to_block_scaled::<NVFP4>().unwrap();
        let ts = nvfp4.tensor_scale();
        assert!(ts.is_some(), "NVFP4 must carry a per-tensor scale");
        assert!(ts.unwrap() > 0.0, "derived tensor_scale must be positive");

        let mxfp8e4m3 = dense.view().cast_to_block_scaled::<MXFP8E4M3>().unwrap();
        assert!(mxfp8e4m3.tensor_scale().is_none(), "MX formats must not carry a per-tensor scale");
    }

    #[test]
    fn a_sliced_row_materializes_its_own_blocks() {
        let (data, shape) = sample_matrix();
        let dense = Tensor::<f32>::from_slice(&data, &shape).unwrap();
        let scaled = dense.view().cast_to_block_scaled::<NVFP4>().unwrap();

        let view = scaled.view();
        let row1 = view.row(1).unwrap();
        assert_eq!(row1.shape(), &[1, 32]);
        assert_eq!(row1.block_scales().shape(), &[1, 2]);

        let dense_row = row1.cast::<f32>().unwrap();
        assert_eq!(dense_row.shape(), &[1, 32]);

        // Row 1 of the source should round trip within FP4 tolerance.
        let max_abs = data[32..].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        for (c, &actual) in dense_row.as_slice().iter().enumerate() {
            let expected = data[32 + c];
            assert!(
                (expected - actual).abs() <= 0.30 * max_abs + 1e-3,
                "sliced row[{c}]: expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn mxfp8e4m3_transcodes_to_nvfp4() {
        let (data, shape) = sample_matrix();
        let dense = Tensor::<f32>::from_slice(&data, &shape).unwrap();

        let mxfp8e4m3 = dense.view().cast_to_block_scaled::<MXFP8E4M3>().unwrap();
        assert!(mxfp8e4m3.tensor_scale().is_none());

        let nvfp4 = mxfp8e4m3.view().cast_to_block_scaled::<NVFP4>().unwrap();
        assert_eq!(nvfp4.shape(), &[2, 32]);
        assert!(nvfp4.tensor_scale().is_some());

        // Transcode then decode: still bounded by the coarsest format (NVFP4).
        let decoded = nvfp4.view().cast::<f32>().unwrap();
        let max_abs = data.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        for (i, (&expected, &actual)) in data.iter().zip(decoded.as_slice()).enumerate() {
            assert!(
                (expected - actual).abs() <= 0.35 * max_abs + 1e-3,
                "transcode round trip[{i}]: expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn transcode_equals_decode_then_encode() {
        // Transcoding a block-scaled tensor must equal decoding it to dense and re-encoding — the
        // kernel does exactly that. Destination is MX, with no per-tensor scale, so it's
        // byte-exact.
        let (data, shape) = sample_matrix();
        let dense = Tensor::<f32>::from_slice(&data, &shape).unwrap();
        let nvfp4 = dense.view().cast_to_block_scaled::<NVFP4>().unwrap();

        let direct = nvfp4.view().cast_to_block_scaled::<MXFP8E4M3>().unwrap();
        let decoded = nvfp4.view().cast::<f32>().unwrap();
        let two_step = decoded.view().cast_to_block_scaled::<MXFP8E4M3>().unwrap();

        let direct_elements = direct.elements();
        let two_step_elements = two_step.elements();
        assert_eq!(
            direct_elements.as_packed_slice().unwrap(),
            two_step_elements.as_packed_slice().unwrap(),
            "transcode elements differ from decode-then-encode"
        );
        let direct_scales = direct.block_scales();
        let two_step_scales = two_step.block_scales();
        assert_eq!(
            direct_scales.as_packed_slice().unwrap(),
            two_step_scales.as_packed_slice().unwrap(),
            "transcode scales differ from decode-then-encode"
        );
    }

    #[test]
    fn rank1_vector_round_trips() {
        // A bare 1-D vector, no leading axis: the verbs block the last axis only.
        let columns = 32usize;
        let data: Vec<f32> = (0..columns).map(|c| (c as f32 - 16.0) * 0.25).collect();
        let dense = Tensor::<f32>::from_slice(&data, &[columns]).unwrap();

        let scaled = dense.view().cast_to_block_scaled::<NVFP4>().unwrap();
        assert_eq!(scaled.shape(), &[columns]);
        assert_eq!(scaled.block_scales().shape(), &[columns / 16]);

        let decoded = scaled.view().cast::<f32>().unwrap();
        assert_eq!(decoded.shape(), &[columns]);
        let max_abs = data.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        for (i, (&expected, &actual)) in data.iter().zip(decoded.as_slice()).enumerate() {
            assert!(
                (expected - actual).abs() <= 0.30 * max_abs + 1e-3,
                "rank-1 round trip[{i}]: expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn rank3_batch_round_trips() {
        // (batch, rows, columns): the rank-general path blocks only the last axis. The old
        // rank-2-only verbs indexed `shape[1]` and errored/panicked on this shape.
        let (batch, rows, columns) = (2usize, 2usize, 32usize);
        let data: Vec<f32> = (0..batch * rows * columns).map(|i| (i % 31) as f32 - 15.0).collect();
        let dense = Tensor::<f32>::from_slice(&data, &[batch, rows, columns]).unwrap();

        let scaled = dense.view().cast_to_block_scaled::<MXFP8E4M3>().unwrap();
        assert_eq!(scaled.shape(), &[batch, rows, columns]);
        assert_eq!(scaled.block_scales().shape(), &[batch, rows, columns / 32]);

        let decoded = scaled.view().cast::<f32>().unwrap();
        assert_eq!(decoded.shape(), &[batch, rows, columns]);
        let max_abs = data.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        for (i, (&expected, &actual)) in data.iter().zip(decoded.as_slice()).enumerate() {
            assert!(
                (expected - actual).abs() <= 0.20 * max_abs + 1e-3,
                "rank-3 round trip[{i}]: expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn block_scales_index_by_block_coordinates() {
        let (data, shape) = sample_matrix();
        let dense = Tensor::<f32>::from_slice(&data, &shape).unwrap();
        let scaled = dense.view().cast_to_block_scaled::<NVFP4>().unwrap();

        let scales = scaled.block_scales();
        // (2, 2) UE4M3 scale bytes; each must decode to a positive multiplier for a nonzero block.
        let first: Ue4m3 = *scales.coords((0usize, 0usize)).unwrap();
        assert!(first.to_f32() >= 0.0);
        // The block straddling the largest magnitudes should have a non-zero scale.
        let last: Ue4m3 = *scales.coords((1usize, 1usize)).unwrap();
        assert!(last.to_f32() > 0.0, "non-empty block must have a positive scale");
    }

    #[test]
    fn descriptor_size_arithmetic_matches_c_contract() {
        // Mirror nk_block_scaled_elements_size / nk_block_scaled_scales_size for 64 elements.
        let nvfp4 = NVFP4::descriptor();
        assert_eq!(nvfp4.elements_size(64), 32); // 64 * 4 bits / 8
        assert_eq!(nvfp4.scales_size(64), 4); // 64 / 16

        let mxfp8e4m3 = MXFP8E4M3::descriptor();
        assert_eq!(mxfp8e4m3.elements_size(64), 64); // 64 * 8 bits / 8
        assert_eq!(mxfp8e4m3.scales_size(64), 2); // 64 / 32

        let plain = BlockScaledDescriptor::plain(dtype::F32);
        assert_eq!(plain.scales_size(64), 0);
        assert_eq!(plain.elements_size(64), 256); // 64 * 32 bits / 8
    }

    /// Reinterpret a slice of single-byte storage elements as raw bytes — block-scaled elements and
    /// scales are all one byte wide — so the comparison works regardless of the element newtype.
    fn raw_bytes<T>(slice: &[T]) -> &[u8] {
        assert_eq!(core::mem::size_of::<T>(), 1, "block-scaled storage element must be one byte");
        unsafe { core::slice::from_raw_parts(slice.as_ptr() as *const u8, slice.len()) }
    }

    fn check_byte_match_c<F: BlockScaledDType>() {
        // Byte-match the C kernel: encode the same f32 buffer through the FFI directly with this
        // format's descriptor and compare element + scale bytes against the Rust verb's output.
        let ty = core::any::type_name::<F>();
        let (data, shape) = sample_matrix();
        let count = shape[0] * shape[1];
        let dense = Tensor::<f32>::from_slice(&data, &shape).unwrap();
        let scaled = dense.view().cast_to_block_scaled::<F>().unwrap();
        let has_tensor_scale = scaled.tensor_scale().is_some();

        let to_format = F::descriptor();
        let mut ref_elements = vec![0u8; to_format.elements_size(count)];
        let mut ref_scales = vec![0u8; to_format.scales_size(count)];
        let mut ref_scale = 0.0f32;
        let mut to_operand = ffi::Ref::new(
            &to_format,
            ref_elements.as_mut_ptr() as *mut c_void,
            ref_scales.as_mut_ptr() as *mut c_void,
            &mut ref_scale,
        );
        unsafe {
            nk_cast_best(
                data.as_ptr() as *const c_void,
                dtype::F32,
                to_operand.as_mut_ptr(),
                to_format.element_dtype | to_format.scale_dtype,
                count,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()
        .unwrap();

        let elements_view = scaled.elements();
        let scales_view = scaled.block_scales();
        assert_eq!(raw_bytes(elements_view.as_packed_slice().unwrap()), &ref_elements[..], "{ty} element bytes");
        assert_eq!(raw_bytes(scales_view.as_packed_slice().unwrap()), &ref_scales[..], "{ty} scale bytes");
        if has_tensor_scale {
            assert_eq!(scaled.tensor_scale().unwrap(), ref_scale, "{ty} tensor scale");
        }
    }

    #[test]
    fn block_scaled_bytes_match_the_c_kernel() {
        check_byte_match_c::<NVFP4>();
        check_byte_match_c::<MXFP4>();
        check_byte_match_c::<MXFP6E2M3>();
        check_byte_match_c::<MXFP6E3M2>();
        check_byte_match_c::<MXFP8E4M3>();
        check_byte_match_c::<MXFP8E5M2>();
        check_byte_match_c::<MXINT8>();
    }

    fn check_encode_idempotent<F: BlockScaledDType>() {
        // Re-encoding decoded values reproduces them exactly: the quantizer is a projection, so a
        // second encode/decode pass over already-representable values must not drift.
        let (data, shape) = sample_matrix();
        let dense = Tensor::<f32>::from_slice(&data, &shape).unwrap();
        let decoded_once = dense.view().cast_to_block_scaled::<F>().unwrap().view().cast::<f32>().unwrap();
        let decoded_twice = decoded_once.view().cast_to_block_scaled::<F>().unwrap().view().cast::<f32>().unwrap();
        assert_eq!(
            decoded_twice.as_slice(),
            decoded_once.as_slice(),
            "{} encode is not idempotent",
            core::any::type_name::<F>()
        );
    }

    #[test]
    fn encoding_is_idempotent_in_every_format() {
        check_encode_idempotent::<NVFP4>();
        check_encode_idempotent::<MXFP4>();
        check_encode_idempotent::<MXFP6E2M3>();
        check_encode_idempotent::<MXFP6E3M2>();
        check_encode_idempotent::<MXFP8E4M3>();
        check_encode_idempotent::<MXFP8E5M2>();
        check_encode_idempotent::<MXINT8>();
    }

    // endregion: Block-scaled tests
}
