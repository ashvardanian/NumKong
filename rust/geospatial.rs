//! Many-to-many geospatial distances: squared Euclidean in 3D, Haversine and Vincenty.
//!
//! This module provides:
//!
//! - [`SqEuclideans3D`]: Squared Euclidean distances between `[x, y, z]` points, exact for `i32`
//! - [`HaversinesPackedMatrix`]: Great-circle distances on the mean sphere
//! - [`VincentysPackedMatrix`]: Geodesic distances on the WGS-84 ellipsoid
//!
//! Each kernel scores every point of one set, the rows, against every point of another, the
//! columns, into a caller's row-major __\[rows,columns\]__ output: a slice for the 3D squares, a
//! matrix for the geodesics. The geodesics also have `_on` twins, queued on the stream of a
//! [`crate::Scope`].
//!
//! # Units
//!
//! Both geodesics use a fixed input / output unit convention. Callers holding degree values must
//! convert with `.to_radians()` first:
//!
//! - __Input latitudes and longitudes__: radians, not degrees
//! - __Output distance__: meters
//! - __Earth radius__ for Haversine: `6 371 008.8 m`, the IUGG mean radius
//! - __Ellipsoid__ for Vincenty: WGS-84 (`a = 6 378 137 m`, `f = 1/298.257223563`)
//!
//! A packed matrix converts its points once: a Haversine pack holds unit vectors, a Vincenty pack
//! the longitudes and the sines and cosines of the reduced latitudes, so the kernels evaluate no
//! trigonometry before their per-pair work.
//!
//! # Example
//!
//! ```rust
//! use numkong::{HaversinesPackedMatrix, SqEuclideans3D, TensorSpan};
//!
//! // London and Sydney as rows, New York as the only column
//! let rows = HaversinesPackedMatrix::new(&[0.8990, -0.5911], &[-0.0022, 2.6391]).unwrap();
//! let columns = HaversinesPackedMatrix::new(&[0.7106], &[-1.2917]).unwrap();
//! let mut meters = [0.0_f64; 2];
//! rows.haversines_into(&columns, &mut TensorSpan::<f64>::from_slice(&mut meters, &[2, 1]).unwrap()).unwrap();
//! assert!((meters[0] - 5_570_000.0).abs() < 10_000.0);
//!
//! let points = [[0_i32, 0, 0], [3, 4, 12]];
//! let mut squares = [0_u64; 4];
//! i32::sqeuclideans3d(&points, &points, &mut squares).unwrap();
//! assert_eq!(squares, [0, 169, 169, 0]);
//! ```
//!
//! File: rust/geospatial.rs
//! Author: Ash Vardanian
//! Date: March 8, 2026

use core::{ffi::c_void, ptr::null_mut};

#[cfg(feature = "parallel")]
use forkunion as fu;

use crate::{
    capabilities::{
        Capabilities, CpuStream, Scope, StatusCode, Stream, Vendor, Workspace, nk_capability_t, nk_size_t, nk_status_t,
    },
    dots::validate_matrix_output,
    tensor::{Allocator, Error, Global, PackedBuffer, TensorMut, check_len},
};

#[cfg(feature = "parallel")]
use crate::capabilities::WorkerStatus;

// region: FFI

#[link(name = "numkong")]
unsafe extern "C" {
    fn nk_sqeuclideans3d_i32_best(
        a: *const i32,
        rows: nk_size_t,
        b: *const i32,
        columns: nk_size_t,
        results: *mut u64,
        results_stride: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_sqeuclideans3d_f64_best(
        a: *const f64,
        rows: nk_size_t,
        b: *const f64,
        columns: nk_size_t,
        results: *mut f64,
        results_stride: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_haversines_pack_size_f64_best(
        points: nk_size_t,
        capabilities: nk_capability_t,
        workspace: *mut Workspace,
    ) -> nk_status_t;
    fn nk_vincentys_pack_size_f64_best(
        points: nk_size_t,
        capabilities: nk_capability_t,
        workspace: *mut Workspace,
    ) -> nk_status_t;
    fn nk_haversines_pack_f64_best(
        latitudes: *const f64,
        longitudes: *const f64,
        count: nk_size_t,
        packed: *mut u8,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_vincentys_pack_f64_best(
        latitudes: *const f64,
        longitudes: *const f64,
        count: nk_size_t,
        packed: *mut u8,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_haversines_packed_shape_f64_best(
        packed: *const u8,
        points: *mut nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_haversines_packed_f64_best(
        a_packed: *const u8,
        rows: nk_size_t,
        b_packed: *const u8,
        columns: nk_size_t,
        results: *mut f64,
        results_stride: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_vincentys_packed_shape_f64_best(
        packed: *const u8,
        points: *mut nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_vincentys_packed_f64_best(
        a_packed: *const u8,
        rows: nk_size_t,
        b_packed: *const u8,
        columns: nk_size_t,
        results: *mut f64,
        results_stride: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
}

// endregion: FFI

// region: SqEuclideans3D

/// Computes __squared Euclidean distances__ between every row point and every column point in 3D.
///
/// `i32` coordinates yield exact `u64` squares whenever every axis difference fits 32 bits, which
/// Earth-fixed centimeters below 4,359 km of altitude always satisfy. `f64` coordinates sum their
/// three squares in Dot2.
pub trait SqEuclideans3D: Sized {
    /// Squared distance type: `u64` for `i32` points, `f64` for `f64` ones.
    type Distance: Copy + Default;

    /// Fills `results` with the __\[rows,columns\]__ squared distances from every point of `a` to
    /// every point of `b`.
    ///
    /// Returns `Err` if `results` does not hold __rows × columns__ entries.
    fn sqeuclideans3d(a: &[[Self; 3]], b: &[[Self; 3]], results: &mut [Self::Distance]) -> Result<(), Error>;

    /// [`sqeuclideans3d`](Self::sqeuclideans3d) with the rows of `a` split across `pool`.
    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    fn sqeuclideans3d_parallel(
        a: &[[Self; 3]],
        b: &[[Self; 3]],
        results: &mut [Self::Distance],
        pool: &mut fu::ThreadPool,
    ) -> Result<(), Error>
    where
        Self: Sync,
    {
        check_results(a.len(), b.len(), results)?;
        let results = fu::SyncMutPtr::new(results.as_mut_ptr());
        let failure = WorkerStatus::default();
        let failure = &failure;
        failure.record_dispatch(fu::for_slices(pool, a.len(), move |tasks, _thread| {
            if let Err(error) = crate::capabilities::configure_cpu_thread() {
                failure.record(Err(error));
                return;
            }
            let rows =
                unsafe { core::slice::from_raw_parts_mut(results.get(tasks.first * b.len()), tasks.count * b.len()) };
            failure.record(Self::sqeuclideans3d(&a[tasks.range()], b, rows));
        }));
        failure.check()
    }
}

impl SqEuclideans3D for i32 {
    type Distance = u64;

    fn sqeuclideans3d(a: &[[i32; 3]], b: &[[i32; 3]], results: &mut [u64]) -> Result<(), Error> {
        let results_stride = check_results(a.len(), b.len(), results)?;
        unsafe {
            nk_sqeuclideans3d_i32_best(
                a.as_ptr().cast(),
                a.len(),
                b.as_ptr().cast(),
                b.len(),
                results.as_mut_ptr(),
                results_stride,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()
    }
}

impl SqEuclideans3D for f64 {
    type Distance = f64;

    fn sqeuclideans3d(a: &[[f64; 3]], b: &[[f64; 3]], results: &mut [f64]) -> Result<(), Error> {
        let results_stride = check_results(a.len(), b.len(), results)?;
        unsafe {
            nk_sqeuclideans3d_f64_best(
                a.as_ptr().cast(),
                a.len(),
                b.as_ptr().cast(),
                b.len(),
                results.as_mut_ptr(),
                results_stride,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()
    }
}

// endregion: SqEuclideans3D

// region: HaversinesPackedMatrix

/// Logical dimensions of a Haversine or Vincenty pack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeospatialPackedShape {
    /// Packed points.
    pub points: usize,
}

/// Points packed once as unit vectors on the mean sphere, scored with __great-circle distances__ as
/// rows against the columns of another pack.
///
/// The distance is `2R × atan2(‖a − b‖, ‖a + b‖)` over unit vectors `a` and `b`, which stays
/// conditioned at every separation, from a millimeter to the antipode, with `R` the mean radius.
#[derive(Debug)]
pub struct HaversinesPackedMatrix<Alloc: Allocator = Global> {
    buffer: PackedBuffer<Alloc>,
}

// Safety: the pack is plain bytes this value owns
unsafe impl<Alloc: Allocator + Send> Send for HaversinesPackedMatrix<Alloc> {}
unsafe impl<Alloc: Allocator + Sync> Sync for HaversinesPackedMatrix<Alloc> {}

impl<Alloc: Allocator> HaversinesPackedMatrix<Alloc> {
    /// An empty pack owning no allocation; fill it with [`pack_into`](Self::pack_into).
    pub fn empty_in(alloc: Alloc) -> Self {
        Self { buffer: PackedBuffer::empty_in(alloc) }
    }

    /// Packs the points at `latitudes` and `longitudes`, in radians, using a custom allocator.
    ///
    /// Returns `Err` if the two slices differ in length or allocation fails.
    pub fn new_in(latitudes: &[f64], longitudes: &[f64], alloc: Alloc) -> Result<Self, Error> {
        let mut packed = Self::empty_in(alloc);
        packed.pack_into(latitudes, longitudes)?;
        Ok(packed)
    }

    /// Packs like [`new_in`](Self::new_in), queued on `stream` with its capabilities, and waits.
    ///
    /// On a GPU, `latitudes` and `longitudes` must be device-accessible and `alloc` must provide
    /// memory readable by both host and device, like
    /// [`CudaUnifiedAllocator`](crate::CudaUnifiedAllocator).
    pub fn new_on(
        latitudes: &[f64],
        longitudes: &[f64],
        stream: &Stream<impl Vendor>,
        alloc: Alloc,
    ) -> Result<Self, Error> {
        let mut packed = Self::empty_in(alloc);
        packed.pack_into_on(latitudes, longitudes, stream)?;
        Ok(packed)
    }

    /// Repacks the points into this pack's buffer, reallocating through the stored allocator only
    /// when it must grow.
    pub fn pack_into(&mut self, latitudes: &[f64], longitudes: &[f64]) -> Result<(), Error> {
        self.pack_into_on(latitudes, longitudes, &CpuStream::default())
    }

    /// [`pack_into`](Self::pack_into) queued on `stream` with its capabilities, and waited for,
    /// with the operands of [`new_on`](Self::new_on).
    pub fn pack_into_on(
        &mut self,
        latitudes: &[f64],
        longitudes: &[f64],
        stream: &Stream<impl Vendor>,
    ) -> Result<(), Error> {
        let bytes = Self::pack_size(latitudes.len(), stream.capabilities())?;
        pack_into_buffer(&mut self.buffer, latitudes, longitudes, bytes, nk_haversines_pack_f64_best, stream)
    }

    /// Pre-grows the buffer to hold `points` points in the layout of `capabilities`, so a later
    /// `pack_into` that fits allocates nothing.
    pub fn reserve(&mut self, points: usize, capabilities: Capabilities) -> Result<(), Error> {
        self.buffer.reserve(Self::pack_size(points, capabilities)?)
    }

    /// Bytes currently allocated, at least the live packed size.
    pub fn capacity(&self) -> usize {
        self.buffer.capacity()
    }

    /// Resets to logically empty, keeping the allocation for the next `pack_into`.
    pub fn clear(&mut self) {
        self.buffer.clear();
    }

    /// Returns a reference to the allocator.
    pub fn allocator(&self) -> &Alloc {
        self.buffer.allocator()
    }

    /// Reads the number of points of a CPU pack.
    pub fn shape(&self) -> Result<GeospatialPackedShape, Error> {
        self.shape_on(&CpuStream::default())
    }

    /// Reads the number of points with the stream's capabilities, waiting for device writes.
    pub fn shape_on(&self, stream: &Stream<impl Vendor>) -> Result<GeospatialPackedShape, Error> {
        let mut points = 0;
        unsafe {
            nk_haversines_packed_shape_f64_best(
                self.buffer.packed()?,
                &mut points,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(GeospatialPackedShape { points })
    }

    /// Bytes one pack of `points` points takes in the layout of `capabilities`, to size a buffer
    /// without packing.
    pub fn pack_size(points: usize, capabilities: Capabilities) -> Result<usize, Error> {
        let mut workspace = Workspace::default();
        unsafe { nk_haversines_pack_size_f64_best(points, capabilities.bits(), &mut workspace) }.check()?;
        Ok(workspace.device.fastest_bytes)
    }

    /// Great-circle distances in meters from every point of `self` to every point of `columns`,
    /// filling `results`, one row per point of `self` and one column per point of `columns`.
    ///
    /// Returns `Err` if `results` is not such a matrix with contiguous rows.
    pub fn haversines_into<OtherAlloc: Allocator, Results, const RESULTS_MAX_RANK: usize>(
        &self,
        columns: &HaversinesPackedMatrix<OtherAlloc>,
        results: &mut Results,
    ) -> Result<(), Error>
    where
        Results: TensorMut<f64, RESULTS_MAX_RANK> + ?Sized,
    {
        self.haversines_with(columns, results, &CpuStream::default())
    }

    /// [`haversines_into`](Self::haversines_into) queued on the stream of `scope`, with its
    /// capabilities.
    ///
    /// Every capability reads the packs [`new_in`](Self::new_in) writes, so on a GPU both packs and
    /// `results` must lie in memory the device reaches, like blocks of a
    /// [`CudaUnifiedAllocator`](crate::CudaUnifiedAllocator). The host never reads the packs: the
    /// shape of `results` names both point counts, which the CPU checks against the packs, but a
    /// GPU launch never checks and relies on the caller to match them.
    pub fn haversines_into_on<'scope, OtherAlloc: Allocator, Results, const RESULTS_MAX_RANK: usize>(
        &'scope self,
        columns: &'scope HaversinesPackedMatrix<OtherAlloc>,
        results: &'scope mut Results,
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<(), Error>
    where
        Results: TensorMut<f64, RESULTS_MAX_RANK> + ?Sized,
    {
        self.haversines_with(columns, results, scope.stream())
    }

    /// [`haversines_into`](Self::haversines_into) queued on `stream`.
    fn haversines_with<OtherAlloc: Allocator, Results, const RESULTS_MAX_RANK: usize>(
        &self,
        columns: &HaversinesPackedMatrix<OtherAlloc>,
        results: &mut Results,
        stream: &Stream<impl Vendor>,
    ) -> Result<(), Error>
    where
        Results: TensorMut<f64, RESULTS_MAX_RANK> + ?Sized,
    {
        let &[rows, width] = results.shape() else {
            return Err(Error::DimensionMismatch { expected: 2, got: results.ndim() });
        };
        validate_matrix_output::<f64, _, RESULTS_MAX_RANK>(results, rows, width)?;
        unsafe {
            nk_haversines_packed_f64_best(
                self.buffer.packed()?,
                rows,
                columns.buffer.packed()?,
                width,
                results.as_mut_ptr(),
                results.stride_bytes(0) as usize,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()
    }
}

impl HaversinesPackedMatrix<Global> {
    /// Packs the points at `latitudes` and `longitudes`, in radians, using the global allocator.
    pub fn new(latitudes: &[f64], longitudes: &[f64]) -> Result<Self, Error> {
        Self::new_in(latitudes, longitudes, Global)
    }
}

// endregion: HaversinesPackedMatrix

// region: VincentysPackedMatrix

/// Points packed once as longitudes and the sines and cosines of their reduced latitudes, scored
/// with __Vincenty geodesic distances__ on the WGS-84 ellipsoid as rows against the columns of
/// another pack.
///
/// Uses Vincenty's iterative formula for oblate spheroid geodesics:
///
/// 1. Reduced latitudes: `tan(U) = (1−f) × tan(φ)`
/// 2. Iterate until convergence: `λ → L + (1−C) × f × sin(α) × [σ + C × sin(σ) × ...]`
/// 3. Compute: `u² = cos²(α) × (a² − b²)/b²`
/// 4. Series coefficients A, B from u²
/// 5. Distance: `s = b × A × (σ − Δσ)`
///
/// Where a = equatorial radius, b = polar radius, f = flattening. ~20× more accurate than Haversine
/// for long distances. Inputs are in radians, outputs in meters. A pair still unsettled after the
/// iteration limit, which happens only near the antipode, reports its last iterate.
#[derive(Debug)]
pub struct VincentysPackedMatrix<Alloc: Allocator = Global> {
    buffer: PackedBuffer<Alloc>,
}

// Safety: the pack is plain bytes this value owns
unsafe impl<Alloc: Allocator + Send> Send for VincentysPackedMatrix<Alloc> {}
unsafe impl<Alloc: Allocator + Sync> Sync for VincentysPackedMatrix<Alloc> {}

impl<Alloc: Allocator> VincentysPackedMatrix<Alloc> {
    /// An empty pack owning no allocation; fill it with [`pack_into`](Self::pack_into).
    pub fn empty_in(alloc: Alloc) -> Self {
        Self { buffer: PackedBuffer::empty_in(alloc) }
    }

    /// Packs the points at `latitudes` and `longitudes`, in radians, using a custom allocator.
    ///
    /// Returns `Err` if the two slices differ in length or allocation fails.
    pub fn new_in(latitudes: &[f64], longitudes: &[f64], alloc: Alloc) -> Result<Self, Error> {
        let mut packed = Self::empty_in(alloc);
        packed.pack_into(latitudes, longitudes)?;
        Ok(packed)
    }

    /// Packs like [`new_in`](Self::new_in), queued on `stream` with its capabilities, and waits.
    ///
    /// On a GPU, `latitudes` and `longitudes` must be device-accessible and `alloc` must provide
    /// memory readable by both host and device, like
    /// [`CudaUnifiedAllocator`](crate::CudaUnifiedAllocator).
    pub fn new_on(
        latitudes: &[f64],
        longitudes: &[f64],
        stream: &Stream<impl Vendor>,
        alloc: Alloc,
    ) -> Result<Self, Error> {
        let mut packed = Self::empty_in(alloc);
        packed.pack_into_on(latitudes, longitudes, stream)?;
        Ok(packed)
    }

    /// Repacks the points into this pack's buffer, reallocating through the stored allocator only
    /// when it must grow.
    pub fn pack_into(&mut self, latitudes: &[f64], longitudes: &[f64]) -> Result<(), Error> {
        self.pack_into_on(latitudes, longitudes, &CpuStream::default())
    }

    /// [`pack_into`](Self::pack_into) queued on `stream` with its capabilities, and waited for,
    /// with the operands of [`new_on`](Self::new_on).
    pub fn pack_into_on(
        &mut self,
        latitudes: &[f64],
        longitudes: &[f64],
        stream: &Stream<impl Vendor>,
    ) -> Result<(), Error> {
        let bytes = Self::pack_size(latitudes.len(), stream.capabilities())?;
        pack_into_buffer(&mut self.buffer, latitudes, longitudes, bytes, nk_vincentys_pack_f64_best, stream)
    }

    /// Pre-grows the buffer to hold `points` points in the layout of `capabilities`, so a later
    /// `pack_into` that fits allocates nothing.
    pub fn reserve(&mut self, points: usize, capabilities: Capabilities) -> Result<(), Error> {
        self.buffer.reserve(Self::pack_size(points, capabilities)?)
    }

    /// Bytes currently allocated, at least the live packed size.
    pub fn capacity(&self) -> usize {
        self.buffer.capacity()
    }

    /// Resets to logically empty, keeping the allocation for the next `pack_into`.
    pub fn clear(&mut self) {
        self.buffer.clear();
    }

    /// Returns a reference to the allocator.
    pub fn allocator(&self) -> &Alloc {
        self.buffer.allocator()
    }

    /// Reads the number of points of a CPU pack.
    pub fn shape(&self) -> Result<GeospatialPackedShape, Error> {
        self.shape_on(&CpuStream::default())
    }

    /// Reads the number of points with the stream's capabilities, waiting for device writes.
    pub fn shape_on(&self, stream: &Stream<impl Vendor>) -> Result<GeospatialPackedShape, Error> {
        let mut points = 0;
        unsafe {
            nk_vincentys_packed_shape_f64_best(
                self.buffer.packed()?,
                &mut points,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(GeospatialPackedShape { points })
    }

    /// Bytes one pack of `points` points takes in the layout of `capabilities`, to size a buffer
    /// without packing.
    pub fn pack_size(points: usize, capabilities: Capabilities) -> Result<usize, Error> {
        let mut workspace = Workspace::default();
        unsafe { nk_vincentys_pack_size_f64_best(points, capabilities.bits(), &mut workspace) }.check()?;
        Ok(workspace.device.fastest_bytes)
    }

    /// Geodesic distances in meters from every point of `self` to every point of `columns`,
    /// filling `results`, one row per point of `self` and one column per point of `columns`.
    ///
    /// Returns `Err` if `results` is not such a matrix with contiguous rows.
    pub fn vincentys_into<OtherAlloc: Allocator, Results, const RESULTS_MAX_RANK: usize>(
        &self,
        columns: &VincentysPackedMatrix<OtherAlloc>,
        results: &mut Results,
    ) -> Result<(), Error>
    where
        Results: TensorMut<f64, RESULTS_MAX_RANK> + ?Sized,
    {
        self.vincentys_with(columns, results, &CpuStream::default())
    }

    /// [`vincentys_into`](Self::vincentys_into) queued on the stream of `scope`, with its
    /// capabilities.
    ///
    /// Every capability reads the packs [`new_in`](Self::new_in) writes, so on a GPU both packs and
    /// `results` must lie in memory the device reaches, like blocks of a
    /// [`CudaUnifiedAllocator`](crate::CudaUnifiedAllocator). The host never reads the packs: the
    /// shape of `results` names both point counts, which the CPU checks against the packs, but a
    /// GPU launch never checks and relies on the caller to match them.
    pub fn vincentys_into_on<'scope, OtherAlloc: Allocator, Results, const RESULTS_MAX_RANK: usize>(
        &'scope self,
        columns: &'scope VincentysPackedMatrix<OtherAlloc>,
        results: &'scope mut Results,
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<(), Error>
    where
        Results: TensorMut<f64, RESULTS_MAX_RANK> + ?Sized,
    {
        self.vincentys_with(columns, results, scope.stream())
    }

    /// [`vincentys_into`](Self::vincentys_into) queued on `stream`.
    fn vincentys_with<OtherAlloc: Allocator, Results, const RESULTS_MAX_RANK: usize>(
        &self,
        columns: &VincentysPackedMatrix<OtherAlloc>,
        results: &mut Results,
        stream: &Stream<impl Vendor>,
    ) -> Result<(), Error>
    where
        Results: TensorMut<f64, RESULTS_MAX_RANK> + ?Sized,
    {
        let &[rows, width] = results.shape() else {
            return Err(Error::DimensionMismatch { expected: 2, got: results.ndim() });
        };
        validate_matrix_output::<f64, _, RESULTS_MAX_RANK>(results, rows, width)?;
        unsafe {
            nk_vincentys_packed_f64_best(
                self.buffer.packed()?,
                rows,
                columns.buffer.packed()?,
                width,
                results.as_mut_ptr(),
                results.stride_bytes(0) as usize,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()
    }
}

impl VincentysPackedMatrix<Global> {
    /// Packs the points at `latitudes` and `longitudes`, in radians, using the global allocator.
    pub fn new(latitudes: &[f64], longitudes: &[f64]) -> Result<Self, Error> {
        Self::new_in(latitudes, longitudes, Global)
    }
}

// endregion: VincentysPackedMatrix

/// Packs `latitudes` and `longitudes` with `pack`, a Haversine or Vincenty packer queued on
/// `stream`, into `buffer`, grown to hold a `bytes`-long pack on a [`crate::DEFAULT_ALIGNMENT`]
/// boundary.
fn pack_into_buffer<Alloc: Allocator>(
    buffer: &mut PackedBuffer<Alloc>,
    latitudes: &[f64],
    longitudes: &[f64],
    bytes: usize,
    pack: unsafe extern "C" fn(*const f64, *const f64, nk_size_t, *mut u8, nk_capability_t, *mut c_void) -> nk_status_t,
    stream: &Stream<impl Vendor>,
) -> Result<(), Error> {
    check_len(latitudes.len(), longitudes.len())?;
    let packed = buffer.reset_for_pack(bytes)?;
    let (count, capabilities) = (latitudes.len(), stream.capabilities().bits());
    stream
        .scope(|_| {
            unsafe { pack(latitudes.as_ptr(), longitudes.as_ptr(), count, packed, capabilities, stream.as_raw()) }
                .check()
        })
        .inspect_err(|_| buffer.clear())
}

/// Checks that `results` holds `rows × columns` entries, returning the bytes between its rows.
fn check_results<Distance>(rows: usize, columns: usize, results: &[Distance]) -> Result<usize, Error> {
    check_len(rows.checked_mul(columns).ok_or(Error::AllocationFailed)?, results.len())?;
    columns.checked_mul(core::mem::size_of::<Distance>()).ok_or(Error::AllocationFailed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        tensor::{Tensor, TensorSpan},
        testing::{assert_close, assert_slices_close},
    };

    /// Rows in degrees: London, Sydney and the North Pole.
    const ROW_LATITUDES: [f64; 3] = [51.5074, -33.8688, 90.0];
    const ROW_LONGITUDES: [f64; 3] = [-0.1278, 151.2093, 0.0];

    /// Columns in degrees: New York, Sydney's antipode, London's near-antipode across the
    /// antimeridian, a point a millimeter north of London, and one beside the South Pole.
    const COLUMN_LATITUDES: [f64; 5] = [40.7128, 33.8688, -51.5074, 51.50740001, -89.9];
    const COLUMN_LONGITUDES: [f64; 5] = [-74.0060, -28.7907, 179.8722, -0.1278, 180.0];

    fn radians(degrees: &[f64]) -> Vec<f64> {
        degrees.iter().map(|value| value.to_radians()).collect()
    }

    /// Great-circle meters between two points in radians, from their unit vectors on the sphere.
    fn haversine_reference(first: [f64; 2], second: [f64; 2]) -> f64 {
        let unit = |[latitude, longitude]: [f64; 2]| {
            [latitude.cos() * longitude.cos(), latitude.cos() * longitude.sin(), latitude.sin()]
        };
        let (first, second) = (unit(first), unit(second));
        let norm = |sign: f64| (0..3).map(|axis| (first[axis] + sign * second[axis]).powi(2)).sum::<f64>().sqrt();
        2.0 * 6_371_008.8 * norm(-1.0).atan2(norm(1.0))
    }

    #[test]
    fn geospatial_haversines_match_unit_vectors() {
        let (row_latitudes, row_longitudes) = (radians(&ROW_LATITUDES), radians(&ROW_LONGITUDES));
        let (column_latitudes, column_longitudes) = (radians(&COLUMN_LATITUDES), radians(&COLUMN_LONGITUDES));
        let rows = HaversinesPackedMatrix::new(&row_latitudes, &row_longitudes).unwrap();
        let columns = HaversinesPackedMatrix::new(&column_latitudes, &column_longitudes).unwrap();
        assert_eq!((rows.shape().unwrap().points, columns.shape().unwrap().points), (3, 5));
        let mut results = [0.0_f64; 15];
        rows.haversines_into(&columns, &mut TensorSpan::<f64>::from_slice(&mut results, &[3, 5]).unwrap()).unwrap();
        for row in 0..3 {
            for column in 0..5 {
                let expected = haversine_reference(
                    [row_latitudes[row], row_longitudes[row]],
                    [column_latitudes[column], column_longitudes[column]],
                );
                assert_close(results[row * 5 + column], expected, 1e-6, 0.0, "haversines_into");
            }
        }
    }

    #[test]
    fn vincentys_matches_the_flinders_peak_to_buninyong_survey() {
        let radians =
            |degrees: f64, minutes: f64, seconds: f64| (degrees + minutes / 60.0 + seconds / 3600.0).to_radians();
        let flinders_peak = [-radians(37.0, 57.0, 3.72030), radians(144.0, 25.0, 29.52440)];
        let buninyong = [-radians(37.0, 39.0, 10.15610), radians(143.0, 55.0, 35.38390)];
        let rows = VincentysPackedMatrix::new(&[flinders_peak[0]], &[flinders_peak[1]]).unwrap();
        let columns =
            VincentysPackedMatrix::new(&[buninyong[0], flinders_peak[0]], &[buninyong[1], flinders_peak[1]]).unwrap();
        let mut results = [f64::NAN; 2];
        rows.vincentys_into(&columns, &mut TensorSpan::<f64>::from_slice(&mut results, &[1, 2]).unwrap()).unwrap();
        assert_close(results[0], 54_972.271_1, 1e-3, 0.0, "Flinders Peak to Buninyong");
        assert_close(results[1], 0.0, 1e-9, 0.0, "a point to itself");
    }

    #[test]
    fn sqeuclideans3d_stay_exact_past_two_to_the_53() {
        // Earth-fixed centimeters, whose squares sum past 2⁵³
        let a: [[i32; 3]; 2] = [[637_813_700, -637_813_700, 0], [-1, 2, -3]];
        let b: [[i32; 3]; 3] = [[-637_813_700, 637_813_700, 1], [0, 0, 0], [5, -7, 11]];
        let mut results = [0_u64; 6];
        i32::sqeuclideans3d(&a, &b, &mut results).unwrap();
        for row in 0..2 {
            for column in 0..3 {
                let expected = (0..3)
                    .map(|axis| (a[row][axis] as i64 - b[column][axis] as i64).unsigned_abs().pow(2))
                    .sum::<u64>();
                assert_eq!(results[row * 3 + column], expected);
            }
        }

        let mut results = [f64::NAN; 2];
        f64::sqeuclideans3d(&[[1.0, 2.0, 3.0]], &[[4.0, 6.0, 3.0], [1.0, 2.0, 3.0]], &mut results).unwrap();
        assert_slices_close(&results, &[25.0, 0.0], "f64 squares");
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn geospatial_parallel_matches_serial() {
        let topology = fu::Topology::new().unwrap();
        let mut pool = fu::ThreadPool::spawn(&topology, 4).unwrap();
        let integers: Vec<[i32; 3]> =
            (0..37).map(|index: i32| [index * 7_919 - 150_000, index * index - 600, 1_000 - index * 31]).collect();
        let (mut expected, mut found) = (vec![0_u64; 37 * 5], vec![u64::MAX; 37 * 5]);
        i32::sqeuclideans3d(&integers, &integers[..5], &mut expected).unwrap();
        i32::sqeuclideans3d_parallel(&integers, &integers[..5], &mut found, &mut pool).unwrap();
        assert_eq!(expected, found);

        let floats: Vec<[f64; 3]> = integers.iter().map(|point| point.map(|value| value as f64 * 0.37)).collect();
        let (mut expected, mut found) = (vec![0.0_f64; 37 * 5], vec![f64::NAN; 37 * 5]);
        f64::sqeuclideans3d(&floats, &floats[..5], &mut expected).unwrap();
        f64::sqeuclideans3d_parallel(&floats, &floats[..5], &mut found, &mut pool).unwrap();
        assert_slices_close(&found, &expected, "parallel f64 squares");
    }

    #[test]
    fn geospatial_rejects_mismatched_slices() {
        let mismatch = |expected, got| Err(Error::ShapeMismatch { axis: 0, expected, got });
        let unequal = HaversinesPackedMatrix::new(&[0.0, 1.0], &[0.0]);
        assert_eq!(unequal.map(|_| ()), mismatch(2, 1));
        let packed = VincentysPackedMatrix::new(&[0.0, 1.0], &[0.0, 1.0]).unwrap();
        let mut results = [0.0; 3];
        let refused =
            packed.vincentys_into(&packed, &mut TensorSpan::<f64>::from_slice(&mut results, &[1, 3]).unwrap());
        assert_eq!(refused, Err(Error::KernelFailed { status: crate::Status::UnexpectedDimensions }));
        let short = i32::sqeuclideans3d(&[[0; 3]], &[[0; 3]; 2], &mut [0; 1]);
        assert_eq!(short, mismatch(2, 1));
    }

    /// The `_on` verbs, their packs and results in unified memory, score what the CPU verbs do, on
    /// the CPU's stream and the first CUDA or ROCm one, as Metal has no geodesics.
    #[test]
    fn geospatial_on_a_stream_matches() {
        use crate::{PackAllocator, capabilities::on_first_gpu};

        fn check<Alloc: PackAllocator + Allocator + Copy>(unified: Alloc) {
            let stream = unified.stream();
            let unified_radians = |degrees: &[f64]| {
                let mut vector = Vec::new_in(unified);
                vector.extend_from_slice(&radians(degrees));
                vector
            };
            let (latitudes, longitudes) = (unified_radians(&ROW_LATITUDES), unified_radians(&ROW_LONGITUDES));
            let mut found = Tensor::<f64, _>::full_in(&[3, 3], f64::NAN, unified).unwrap();
            let mut expected = Tensor::<f64>::full(&[3, 3], 0.0).unwrap();

            let packs = HaversinesPackedMatrix::new_on(&latitudes, &longitudes, stream, unified).unwrap();
            assert_eq!(packs.shape_on(stream).unwrap(), GeospatialPackedShape { points: 3 });
            stream.scope(|scope| packs.haversines_into_on(&packs, &mut found, scope)).unwrap();
            HaversinesPackedMatrix::new(&latitudes, &longitudes)
                .unwrap()
                .haversines_into(&packs, &mut expected)
                .unwrap();
            assert_slices_close(found.as_slice(), expected.as_slice(), "haversines_into_on");
            let packs = VincentysPackedMatrix::new_on(&latitudes, &longitudes, stream, unified).unwrap();
            stream.scope(|scope| packs.vincentys_into_on(&packs, &mut found, scope)).unwrap();
            VincentysPackedMatrix::new(&latitudes, &longitudes).unwrap().vincentys_into(&packs, &mut expected).unwrap();
            assert_slices_close(found.as_slice(), expected.as_slice(), "vincentys_into_on");
        }
        check(Global);
        on_first_gpu(|unified| check(unified), |unified| check(unified), |_| {});
    }
}
