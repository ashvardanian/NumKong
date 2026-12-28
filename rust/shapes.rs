//! Many-to-many shape distances between 3D point clouds of any size.
//!
//! [`ShapesPackedMatrix`] packs every cloud on its own: centered on its centroid and rotated onto
//! its principal axes, so a pack is the same on every machine. Its methods then score every packed
//! cloud of one set, the rows, against every packed cloud of another, the columns:
//!
//! - [`ShapesPackedMatrix::rmsds_into`]: the root mean square deviation of matched frames after the
//!   best rotation
//! - [`ShapesPackedMatrix::hausdorffs_into`]: the worst nearest-partner distance either way
//! - [`ShapesPackedMatrix::chamfers_into`]: the mean nearest-partner distance both ways, halved
//! - [`ShapesPackedMatrix::wassersteinprocrustes_into`]: the exact transport RMSD after the best
//!   rotation or reflection, on equal sizes at most the Kabsch RMSD of a known correspondence, and
//!   equal to it when that correspondence is an optimal plan
//! - [`ShapesPackedMatrix::gromovwassersteins_into`]: the transport distance between the clouds'
//!   own distance matrices
//! - [`ShapesPackedMatrix::warpingprocrustes_into`]: the residual along the best warping path of
//!   two ordered chains after the best proper rigid fit
//!
//! RMSD matches frames one to one. Hausdorff, Chamfer and the two transport kinds need no
//! correspondence between points, and the two sides may differ in size; Warping-Procrustes finds
//! the correspondence of two ordered chains itself, so they may differ in size too. Every kind is
//! invariant to rotation and translation, the four unordered kinds to reflection as well, and
//! between packs made by [`ShapesPackedMatrix::new_normalized`], which divide each cloud by its RMS
//! distance from the centroid, to scale as well. Distances are `f32` for `f16` clouds and `f64` for
//! the others, and the optional rotations are row-major `[f32; 9]` matrices taking each column
//! cloud onto each row cloud through the centroids and scales:
//! `aᵢ ≈ (scale_a / scale_b) × R × (bⱼ − b̄) + ā`.
//!
//! The pack layout is private: the accessors report each cloud's pose and bounds, and
//! [`ShapesPackedMatrix::unpack`] writes a cloud back in its original pose and scale.
//!
//! Each kind has an `_into_on` method, like [`ShapesPackedMatrix::chamfers_into_on`], which runs
//! the capabilities of a [`Stream::scope`](crate::Stream::scope), reading packs built with
//! [`new_on`](ShapesPackedMatrix::new_on) and a
//! [`CudaUnifiedAllocator`](crate::CudaUnifiedAllocator).
//!
//! # Example
//!
//! ```rust,no_run
//! use numkong::ShapesPackedMatrix;
//!
//! let tetrahedron = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
//! let triangle = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
//!
//! let rows = ShapesPackedMatrix::new(&tetrahedron, &[0, 4]).unwrap();
//! let both = [&tetrahedron[..], &triangle[..]].concat(); // clouds end to end, cut by offsets
//! let columns = ShapesPackedMatrix::new(&both, &[0, 4, 7]).unwrap();
//! let mut distances = [0.0_f64; 2];
//! rows.wassersteinprocrustes_into(&columns, &mut distances, None).unwrap();
//! assert!(distances[0] < 1e-6);
//! ```
//!
//! File: rust/shapes.rs
//! Author: Ash Vardanian
//! Date: March 8, 2026

use core::{alloc::Layout, ffi::c_void, marker::PhantomData, ops::Range, ptr::null_mut};

#[cfg(feature = "parallel")]
use forkunion as fu;

use crate::{
    capabilities::{
        Capabilities, CpuStream, Scope, StatusCode, Stream, Vendor, Workspace, nk_capability_t, nk_size_t, nk_status_t,
    },
    tensor::{Allocator, DEFAULT_ALIGNMENT, Error, Global, PackedBuffer, check_len},
    types::{StorageElement, f16},
};

#[cfg(feature = "parallel")]
use crate::capabilities::WorkerStatus;

// region: FFI

#[link(name = "numkong")]
unsafe extern "C" {
    fn nk_shapes_packed_shape(
        packed_host: *const u8,
        clouds: *mut nk_size_t,
        largest_points: *mut nk_size_t,
        points: *mut nk_size_t,
    );
    fn nk_shapes_pack_size_f16_best(
        offsets: *const u32,
        clouds: nk_size_t,
        capabilities: nk_capability_t,
        workspace: *mut Workspace,
    ) -> nk_status_t;
    fn nk_shapes_pack_size_f32_best(
        offsets: *const u32,
        clouds: nk_size_t,
        capabilities: nk_capability_t,
        workspace: *mut Workspace,
    ) -> nk_status_t;
    fn nk_shapes_pack_f16_best(
        points: *const f16,
        offsets: *const u32,
        clouds: nk_size_t,
        packed_host: *mut u8,
        packed_device: *mut u8,
        clouds_begin: nk_size_t,
        clouds_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_pack_f32_best(
        points: *const f32,
        offsets: *const u32,
        clouds: nk_size_t,
        packed_host: *mut u8,
        packed_device: *mut u8,
        clouds_begin: nk_size_t,
        clouds_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_pack_normalized_f16_best(
        points: *const f16,
        offsets: *const u32,
        clouds: nk_size_t,
        packed_host: *mut u8,
        packed_device: *mut u8,
        clouds_begin: nk_size_t,
        clouds_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_pack_normalized_f32_best(
        points: *const f32,
        offsets: *const u32,
        clouds: nk_size_t,
        packed_host: *mut u8,
        packed_device: *mut u8,
        clouds_begin: nk_size_t,
        clouds_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_packed_poses_f16_best(
        packed_host: *const u8,
        points: *mut nk_size_t,
        centroids: *mut f32,
        frames: *mut f32,
        scales: *mut f32,
        spreads: *mut f32,
        max_radii: *mut f32,
        clouds_begin: nk_size_t,
        clouds_end: nk_size_t,
    ) -> nk_status_t;
    fn nk_shapes_packed_poses_f32_best(
        packed_host: *const u8,
        points: *mut nk_size_t,
        centroids: *mut f64,
        frames: *mut f64,
        scales: *mut f64,
        spreads: *mut f64,
        max_radii: *mut f64,
        clouds_begin: nk_size_t,
        clouds_end: nk_size_t,
    ) -> nk_status_t;
    fn nk_shapes_unpack_f16_best(
        packed_host: *const u8,
        packed_device: *const u8,
        index: nk_size_t,
        points: *mut f16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_unpack_f32_best(
        packed_host: *const u8,
        packed_device: *const u8,
        index: nk_size_t,
        points: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_rmsds_packed_f16_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f32,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_rmsds_packed_f32_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_hausdorffs_packed_f16_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f32,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        rotations: *mut f32,
        limit: *const f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_hausdorffs_packed_f32_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        rotations: *mut f32,
        limit: *const f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_chamfers_packed_f16_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f32,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        rotations: *mut f32,
        limit: *const f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_chamfers_packed_f32_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        rotations: *mut f32,
        limit: *const f64,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_chamfers_packed_workspace_f16_best(
        row_points: nk_size_t,
        column_points: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_chamfers_packed_workspace_f32_best(
        row_points: nk_size_t,
        column_points: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_wassersteinprocrustes_packed_workspace_f16_best(
        row_points: nk_size_t,
        column_points: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_wassersteinprocrustes_packed_workspace_f32_best(
        row_points: nk_size_t,
        column_points: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_gromovwassersteins_packed_workspace_f16_best(
        row_points: nk_size_t,
        column_points: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_gromovwassersteins_packed_workspace_f32_best(
        row_points: nk_size_t,
        column_points: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_warpingprocrustes_packed_workspace_f16_best(
        row_points: nk_size_t,
        column_points: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_warpingprocrustes_packed_workspace_f32_best(
        row_points: nk_size_t,
        column_points: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_wassersteinprocrustes_packed_f16_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f32,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_wassersteinprocrustes_packed_f32_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_gromovwassersteins_packed_f16_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f32,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_gromovwassersteins_packed_f32_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_warpingprocrustes_packed_f16_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f32,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_warpingprocrustes_packed_f32_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_shapes_pack_size_f64_best(
        offsets: *const u32,
        clouds: nk_size_t,
        capabilities: nk_capability_t,
        workspace: *mut Workspace,
    ) -> nk_status_t;
    fn nk_shapes_pack_f64_best(
        points: *const f64,
        offsets: *const u32,
        clouds: nk_size_t,
        packed_host: *mut u8,
        packed_device: *mut u8,
        clouds_begin: nk_size_t,
        clouds_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_pack_normalized_f64_best(
        points: *const f64,
        offsets: *const u32,
        clouds: nk_size_t,
        packed_host: *mut u8,
        packed_device: *mut u8,
        clouds_begin: nk_size_t,
        clouds_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_packed_poses_f64_best(
        packed_host: *const u8,
        points: *mut nk_size_t,
        centroids: *mut f64,
        frames: *mut f64,
        scales: *mut f64,
        spreads: *mut f64,
        max_radii: *mut f64,
        clouds_begin: nk_size_t,
        clouds_end: nk_size_t,
    ) -> nk_status_t;
    fn nk_shapes_unpack_f64_best(
        packed_host: *const u8,
        packed_device: *const u8,
        index: nk_size_t,
        points: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_rmsds_packed_f64_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_hausdorffs_packed_f64_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        rotations: *mut f32,
        limit: *const f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_chamfers_packed_f64_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        rotations: *mut f32,
        limit: *const f64,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_chamfers_packed_workspace_f64_best(
        row_points: nk_size_t,
        column_points: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_wassersteinprocrustes_packed_workspace_f64_best(
        row_points: nk_size_t,
        column_points: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_wassersteinprocrustes_packed_f64_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_gromovwassersteins_packed_workspace_f64_best(
        row_points: nk_size_t,
        column_points: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_gromovwassersteins_packed_f64_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_warpingprocrustes_packed_workspace_f64_best(
        row_points: nk_size_t,
        column_points: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_warpingprocrustes_packed_f64_best(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
}

// endregion: FFI

// region: Shapes trait

mod private {
    pub trait Sealed {}
    impl Sealed for f64 {}
    impl Sealed for f32 {}
    impl Sealed for super::f16 {}
}

/// Cloud packing and the many-to-many shape kernels, for `f16`, `f32` and `f64` clouds.
///
/// # Errors
///
/// [`Error::KernelFailed`] when the kernel refuses to run, like on a misaligned workspace.
pub trait Shapes: private::Sealed + StorageElement {
    /// Distance type and pose type: `f32` for `f16` clouds, `f64` for the others.
    type Distance: Copy + Default + Send + Sync;

    /// Returns the bytes of the host and device blocks of a pack of the clouds `offsets` bounds, in
    /// the layout of `capabilities`.
    ///
    /// # Safety
    /// `offsets` must not be empty.
    unsafe fn shapes_pack_size(offsets: &[u32], capabilities: Capabilities) -> Result<(usize, usize), Error>;

    /// Packs the `clouds` range of the clouds `offsets` cuts `points` into: centers each and
    /// rotates it onto its principal axes.
    ///
    /// # Safety
    /// - `offsets` must end at `points.len()`
    /// - `packed_host` and `packed_device` must have the writable bytes that
    ///   [`Shapes::shapes_pack_size`] reports on an `nk_default_alignment_k` boundary, the host
    ///   block in host memory
    /// - `stream` must be null or a live stream of the group `capabilities` name, null on the CPU,
    ///   and on a GPU everything above must stay alive and untouched until that stream joins
    unsafe fn shapes_pack(
        points: &[[Self; 3]],
        offsets: &[u32],
        packed_host: *mut u8,
        packed_device: *mut u8,
        clouds: Range<usize>,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error>;

    /// Packs clouds like [`Shapes::shapes_pack`], also dividing each by its RMS distance from the
    /// centroid, which the pack keeps as its scale, or by 1 when the cloud has no spread.
    ///
    /// # Safety
    /// The contract of [`Shapes::shapes_pack`].
    unsafe fn shapes_pack_normalized(
        points: &[[Self; 3]],
        offsets: &[u32],
        packed_host: *mut u8,
        packed_device: *mut u8,
        clouds: Range<usize>,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error>;

    /// Reads the poses and bounds of `clouds` from the host block alone into every non-null output,
    /// one row per cloud: its point count, its mean input point, the unit quaternion (x, y, z, w)
    /// rotating the centered cloud onto its principal axes, what the rotated cloud was divided by,
    /// the descending eigenvalues of the second moments of its packed points, and its largest
    /// packed point norm.
    ///
    /// # Safety
    /// `packed_host` must be the host block of a pack of `Self`, whose stream is done after a GPU
    /// pack, and the non-null outputs must hold 1, 3, 4, 1, 3 and 1 writable values per cloud in
    /// that order.
    #[allow(clippy::too_many_arguments)]
    unsafe fn shapes_packed_poses(
        packed_host: *const u8,
        points: *mut usize,
        centroids: *mut Self::Distance,
        frames: *mut Self::Distance,
        scales: *mut Self::Distance,
        spreads: *mut Self::Distance,
        max_radii: *mut Self::Distance,
        clouds: Range<usize>,
    ) -> Result<(), Error>;

    /// Writes cloud `index` of a pack back interleaved, in its original pose and scale, within one
    /// rounding to `Self`.
    ///
    /// # Safety
    /// `packed_host` and `packed_device` must be the blocks of a pack of `Self`, `points` must hold
    /// as many writable points as that cloud, and `stream` must be null on the CPU or a live stream
    /// of the group `capabilities` name, with everything alive until that stream joins.
    unsafe fn shapes_unpack(
        packed_host: *const u8,
        packed_device: *const u8,
        index: usize,
        points: *mut [Self; 3],
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error>;

    /// The limit that scores every pair exactly.
    const UNBOUNDED: Self::Distance;

    /// Superposed RMSDs between the `rows` of the row clouds and every column cloud of equally many
    /// points, written where those rows sit in the full `results`.
    ///
    /// # Safety
    /// - `a_host`, `a_device`, `b_host` and `b_device` must be the blocks of two packs of `Self`
    /// - `results` must hold a row of distances per row cloud and a column per column cloud,
    ///   `results_stride` bytes apart
    /// - `stream` must be null or a live stream of the group `capabilities` name, null on the CPU,
    ///   and on a GPU everything above must stay alive and untouched until that stream joins
    unsafe fn rmsds_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut Self::Distance,
        results_stride: usize,
        rows: Range<usize>,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error>;

    /// Hausdorff distances between every row cloud and every column cloud.
    ///
    /// # Safety
    /// The contract of [`Shapes::rmsds_packed`], plus `rotations` must be null or hold 9 writable
    /// values per pair of row and column clouds.
    unsafe fn hausdorffs_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut Self::Distance,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        limit: Self::Distance,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error>;

    /// Chamfer distances between every row cloud and every column cloud.
    ///
    /// # Safety
    /// The contract of [`Shapes::hausdorffs_packed`], plus `workspace` must have `workspace_bytes`
    /// writable bytes, on the default alignment, a size the [`Workspace`] of
    /// [`Shapes::chamfers_packed_workspace`] accepts for the largest clouds.
    unsafe fn chamfers_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut Self::Distance,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        limit: Self::Distance,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error>;

    /// Reports the scratch Chamfer accepts between clouds of up to `row_points` and `column_points`
    /// points on the device of `stream`, all zero when it never takes any.
    fn chamfers_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error>;

    /// Reports the scratch Wasserstein-Procrustes accepts between clouds of up to `row_points` and
    /// `column_points` points on the device of `stream`.
    fn wassersteinprocrustes_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error>;

    /// Wasserstein-Procrustes distances between every row cloud and every column cloud.
    ///
    /// # Safety
    /// The contract of [`Shapes::chamfers_packed`], plus `workspace` must have `workspace_bytes`
    /// writable bytes on an `nk_default_alignment_k` boundary.
    unsafe fn wassersteinprocrustes_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut Self::Distance,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error>;

    /// Reports the scratch Gromov-Wasserstein accepts between clouds of up to `row_points` and
    /// `column_points` points on the device of `stream`.
    fn gromovwassersteins_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error>;

    /// Gromov-Wasserstein distances between every row cloud and every column cloud.
    ///
    /// # Safety
    /// The contract of [`Shapes::wassersteinprocrustes_packed`].
    unsafe fn gromovwassersteins_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut Self::Distance,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error>;

    /// Reports the scratch Warping-Procrustes accepts between chains of up to `row_points` and
    /// `column_points` points on the device of `stream`.
    fn warpingprocrustes_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error>;

    /// Warping-Procrustes distances between every row chain and every column chain.
    ///
    /// # Safety
    /// The contract of [`Shapes::wassersteinprocrustes_packed`].
    unsafe fn warpingprocrustes_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut Self::Distance,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error>;
}

/// [`Shapes::shapes_pack`] or [`Shapes::shapes_pack_normalized`] of one dtype.
type PackClouds<Scalar> =
    unsafe fn(&[[Scalar; 3]], &[u32], *mut u8, *mut u8, Range<usize>, Capabilities, *mut c_void) -> Result<(), Error>;

// endregion: Shapes trait

// region: Shapes impls

impl Shapes for f16 {
    type Distance = f32;

    unsafe fn shapes_pack_size(offsets: &[u32], capabilities: Capabilities) -> Result<(usize, usize), Error> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_shapes_pack_size_f16_best(offsets.as_ptr(), offsets.len() - 1, capabilities.bits(), &mut workspace)
        }
        .check()?;
        Ok((workspace.host.fastest_bytes, workspace.device.fastest_bytes))
    }

    unsafe fn shapes_pack(
        points: &[[Self; 3]],
        offsets: &[u32],
        packed_host: *mut u8,
        packed_device: *mut u8,
        clouds: Range<usize>,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_shapes_pack_f16_best(
                points.as_ptr().cast(),
                offsets.as_ptr(),
                offsets.len() - 1,
                packed_host,
                packed_device,
                clouds.start,
                clouds.end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn shapes_pack_normalized(
        points: &[[Self; 3]],
        offsets: &[u32],
        packed_host: *mut u8,
        packed_device: *mut u8,
        clouds: Range<usize>,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_shapes_pack_normalized_f16_best(
                points.as_ptr().cast(),
                offsets.as_ptr(),
                offsets.len() - 1,
                packed_host,
                packed_device,
                clouds.start,
                clouds.end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn shapes_packed_poses(
        packed_host: *const u8,
        points: *mut usize,
        centroids: *mut f32,
        frames: *mut f32,
        scales: *mut f32,
        spreads: *mut f32,
        max_radii: *mut f32,
        clouds: Range<usize>,
    ) -> Result<(), Error> {
        unsafe {
            nk_shapes_packed_poses_f16_best(
                packed_host,
                points,
                centroids,
                frames,
                scales,
                spreads,
                max_radii,
                clouds.start,
                clouds.end,
            )
            .check()
        }
    }

    unsafe fn shapes_unpack(
        packed_host: *const u8,
        packed_device: *const u8,
        index: usize,
        points: *mut [Self; 3],
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_shapes_unpack_f16_best(packed_host, packed_device, index, points.cast(), capabilities.bits(), stream)
                .check()
        }
    }

    const UNBOUNDED: f32 = f32::INFINITY;

    unsafe fn rmsds_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f32,
        results_stride: usize,
        rows: Range<usize>,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_rmsds_packed_f16_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn hausdorffs_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f32,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        limit: f32,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_hausdorffs_packed_f16_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                rotations,
                &limit,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    fn chamfers_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_chamfers_packed_workspace_f16_best(
                row_points,
                column_points,
                &mut workspace,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    unsafe fn chamfers_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f32,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        limit: f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_chamfers_packed_f16_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                rotations,
                &limit,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    fn wassersteinprocrustes_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_wassersteinprocrustes_packed_workspace_f16_best(
                row_points,
                column_points,
                &mut workspace,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    unsafe fn wassersteinprocrustes_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f32,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_wassersteinprocrustes_packed_f16_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                rotations,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    fn gromovwassersteins_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_gromovwassersteins_packed_workspace_f16_best(
                row_points,
                column_points,
                &mut workspace,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    unsafe fn gromovwassersteins_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f32,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_gromovwassersteins_packed_f16_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                rotations,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    fn warpingprocrustes_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_warpingprocrustes_packed_workspace_f16_best(
                row_points,
                column_points,
                &mut workspace,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    unsafe fn warpingprocrustes_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f32,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_warpingprocrustes_packed_f16_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                rotations,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Shapes for f32 {
    type Distance = f64;

    unsafe fn shapes_pack_size(offsets: &[u32], capabilities: Capabilities) -> Result<(usize, usize), Error> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_shapes_pack_size_f32_best(offsets.as_ptr(), offsets.len() - 1, capabilities.bits(), &mut workspace)
        }
        .check()?;
        Ok((workspace.host.fastest_bytes, workspace.device.fastest_bytes))
    }

    unsafe fn shapes_pack(
        points: &[[Self; 3]],
        offsets: &[u32],
        packed_host: *mut u8,
        packed_device: *mut u8,
        clouds: Range<usize>,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_shapes_pack_f32_best(
                points.as_ptr().cast(),
                offsets.as_ptr(),
                offsets.len() - 1,
                packed_host,
                packed_device,
                clouds.start,
                clouds.end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn shapes_pack_normalized(
        points: &[[Self; 3]],
        offsets: &[u32],
        packed_host: *mut u8,
        packed_device: *mut u8,
        clouds: Range<usize>,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_shapes_pack_normalized_f32_best(
                points.as_ptr().cast(),
                offsets.as_ptr(),
                offsets.len() - 1,
                packed_host,
                packed_device,
                clouds.start,
                clouds.end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn shapes_packed_poses(
        packed_host: *const u8,
        points: *mut usize,
        centroids: *mut f64,
        frames: *mut f64,
        scales: *mut f64,
        spreads: *mut f64,
        max_radii: *mut f64,
        clouds: Range<usize>,
    ) -> Result<(), Error> {
        unsafe {
            nk_shapes_packed_poses_f32_best(
                packed_host,
                points,
                centroids,
                frames,
                scales,
                spreads,
                max_radii,
                clouds.start,
                clouds.end,
            )
            .check()
        }
    }

    unsafe fn shapes_unpack(
        packed_host: *const u8,
        packed_device: *const u8,
        index: usize,
        points: *mut [Self; 3],
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_shapes_unpack_f32_best(packed_host, packed_device, index, points.cast(), capabilities.bits(), stream)
                .check()
        }
    }

    const UNBOUNDED: f64 = f64::INFINITY;

    unsafe fn rmsds_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: usize,
        rows: Range<usize>,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_rmsds_packed_f32_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn hausdorffs_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        limit: f64,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_hausdorffs_packed_f32_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                rotations,
                &limit,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    fn chamfers_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_chamfers_packed_workspace_f32_best(
                row_points,
                column_points,
                &mut workspace,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    unsafe fn chamfers_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        limit: f64,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_chamfers_packed_f32_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                rotations,
                &limit,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    fn wassersteinprocrustes_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_wassersteinprocrustes_packed_workspace_f32_best(
                row_points,
                column_points,
                &mut workspace,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    unsafe fn wassersteinprocrustes_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_wassersteinprocrustes_packed_f32_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                rotations,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    fn gromovwassersteins_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_gromovwassersteins_packed_workspace_f32_best(
                row_points,
                column_points,
                &mut workspace,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    unsafe fn gromovwassersteins_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_gromovwassersteins_packed_f32_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                rotations,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    fn warpingprocrustes_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_warpingprocrustes_packed_workspace_f32_best(
                row_points,
                column_points,
                &mut workspace,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    unsafe fn warpingprocrustes_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_warpingprocrustes_packed_f32_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                rotations,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Shapes for f64 {
    type Distance = f64;

    unsafe fn shapes_pack_size(offsets: &[u32], capabilities: Capabilities) -> Result<(usize, usize), Error> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_shapes_pack_size_f64_best(offsets.as_ptr(), offsets.len() - 1, capabilities.bits(), &mut workspace)
        }
        .check()?;
        Ok((workspace.host.fastest_bytes, workspace.device.fastest_bytes))
    }

    unsafe fn shapes_pack(
        points: &[[Self; 3]],
        offsets: &[u32],
        packed_host: *mut u8,
        packed_device: *mut u8,
        clouds: Range<usize>,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_shapes_pack_f64_best(
                points.as_ptr().cast(),
                offsets.as_ptr(),
                offsets.len() - 1,
                packed_host,
                packed_device,
                clouds.start,
                clouds.end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn shapes_pack_normalized(
        points: &[[Self; 3]],
        offsets: &[u32],
        packed_host: *mut u8,
        packed_device: *mut u8,
        clouds: Range<usize>,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_shapes_pack_normalized_f64_best(
                points.as_ptr().cast(),
                offsets.as_ptr(),
                offsets.len() - 1,
                packed_host,
                packed_device,
                clouds.start,
                clouds.end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn shapes_packed_poses(
        packed_host: *const u8,
        points: *mut usize,
        centroids: *mut f64,
        frames: *mut f64,
        scales: *mut f64,
        spreads: *mut f64,
        max_radii: *mut f64,
        clouds: Range<usize>,
    ) -> Result<(), Error> {
        unsafe {
            nk_shapes_packed_poses_f64_best(
                packed_host,
                points,
                centroids,
                frames,
                scales,
                spreads,
                max_radii,
                clouds.start,
                clouds.end,
            )
            .check()
        }
    }

    unsafe fn shapes_unpack(
        packed_host: *const u8,
        packed_device: *const u8,
        index: usize,
        points: *mut [Self; 3],
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_shapes_unpack_f64_best(packed_host, packed_device, index, points.cast(), capabilities.bits(), stream)
                .check()
        }
    }

    const UNBOUNDED: f64 = f64::INFINITY;

    unsafe fn rmsds_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: usize,
        rows: Range<usize>,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_rmsds_packed_f64_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn hausdorffs_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        limit: f64,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_hausdorffs_packed_f64_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                rotations,
                &limit,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    fn chamfers_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_chamfers_packed_workspace_f64_best(
                row_points,
                column_points,
                &mut workspace,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    unsafe fn chamfers_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        limit: f64,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_chamfers_packed_f64_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                rotations,
                &limit,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    fn wassersteinprocrustes_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_wassersteinprocrustes_packed_workspace_f64_best(
                row_points,
                column_points,
                &mut workspace,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    unsafe fn wassersteinprocrustes_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_wassersteinprocrustes_packed_f64_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                rotations,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    fn gromovwassersteins_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_gromovwassersteins_packed_workspace_f64_best(
                row_points,
                column_points,
                &mut workspace,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    unsafe fn gromovwassersteins_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_gromovwassersteins_packed_f64_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                rotations,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    fn warpingprocrustes_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_warpingprocrustes_packed_workspace_f64_best(
                row_points,
                column_points,
                &mut workspace,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    unsafe fn warpingprocrustes_packed(
        a_host: *const u8,
        a_device: *const u8,
        b_host: *const u8,
        b_device: *const u8,
        results: *mut f64,
        results_stride: usize,
        rows: Range<usize>,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_warpingprocrustes_packed_f64_best(
                a_host,
                a_device,
                b_host,
                b_device,
                results,
                results_stride,
                rows.start,
                rows.end,
                rotations,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

// endregion: Shapes impls

// region: ShapesPackedMatrix

/// Point clouds packed onto their principal axes, scored as rows against the columns of another
/// set.
///
/// The host block holds the sizes and poses, which [`shape`](Self::shape) reads once the pack's
/// stream joins, and the device block is what kernels read. Both come from `Alloc`, which the
/// device of a GPU pack must reach, like a [`CudaUnifiedAllocator`](crate::CudaUnifiedAllocator).
#[derive(Debug)]
pub struct ShapesPackedMatrix<Scalar: Shapes, Alloc: Allocator = Global> {
    host: PackedBuffer<Alloc>,
    device: PackedBuffer<Alloc>,
    _marker: PhantomData<Scalar>,
}

/// One packed cloud's pose and bounds, copied from its pack.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShapesPackedPose<Distance> {
    /// Points in the cloud.
    pub points: usize,
    /// Mean input point.
    pub centroid: [Distance; 3],
    /// Unit quaternion (x, y, z, w) rotating the centered cloud onto its principal axes.
    pub frame: [Distance; 4],
    /// What the rotated cloud was divided by: its RMS distance from the centroid for normalized
    /// packs, and 1 otherwise.
    pub scale: Distance,
    /// Descending eigenvalues of the second moments of the packed points.
    pub spreads: [Distance; 3],
    /// Largest packed point norm.
    pub max_radius: Distance,
}

// Safety: both blocks are owned by this value and read through shared references only
unsafe impl<Scalar: Shapes + Send, Alloc: Allocator + Send> Send for ShapesPackedMatrix<Scalar, Alloc> {}
unsafe impl<Scalar: Shapes + Sync, Alloc: Allocator + Sync> Sync for ShapesPackedMatrix<Scalar, Alloc> {}

impl<Scalar: Shapes, Alloc: Allocator + Clone> ShapesPackedMatrix<Scalar, Alloc> {
    /// An empty set of packs owning no allocation, using a custom allocator for both blocks.
    ///
    /// Fill it with [`pack_into`](Self::pack_into).
    pub fn empty_in(alloc: Alloc) -> Self {
        Self {
            host: PackedBuffer::empty_in(alloc.clone()),
            device: PackedBuffer::empty_in(alloc),
            _marker: PhantomData,
        }
    }

    /// Packs every cloud of `points`, as [`pack_into`](Self::pack_into) does, into a buffer
    /// allocated by `alloc`.
    pub fn new_in(points: &[[Scalar; 3]], offsets: &[u32], alloc: Alloc) -> Result<Self, Error> {
        let mut packed = Self::empty_in(alloc);
        packed.pack_into(points, offsets)?;
        Ok(packed)
    }

    /// Packs every cloud of `points`, as [`pack_normalized_into`](Self::pack_normalized_into)
    /// does, into a buffer allocated by `alloc`.
    pub fn new_normalized_in(points: &[[Scalar; 3]], offsets: &[u32], alloc: Alloc) -> Result<Self, Error> {
        let mut packed = Self::empty_in(alloc);
        packed.pack_normalized_into(points, offsets)?;
        Ok(packed)
    }

    /// Packs every cloud of `points` in the layout of the device of `stream`, as
    /// [`pack_into_on`](Self::pack_into_on) does, into two blocks of `alloc`, which must reach that
    /// device, like a [`CudaUnifiedAllocator`](crate::CudaUnifiedAllocator) of `stream`.
    pub fn new_on(
        points: &[[Scalar; 3]],
        offsets: &[u32],
        stream: &Stream<impl Vendor>,
        alloc: Alloc,
    ) -> Result<Self, Error> {
        let mut packed = Self::empty_in(alloc);
        packed.pack_into_on(points, offsets, stream)?;
        Ok(packed)
    }

    /// Packs every cloud of `points` normalized on the device of `stream`, with the operands of
    /// [`new_on`](Self::new_on).
    pub fn new_normalized_on(
        points: &[[Scalar; 3]],
        offsets: &[u32],
        stream: &Stream<impl Vendor>,
        alloc: Alloc,
    ) -> Result<Self, Error> {
        let mut packed = Self::empty_in(alloc);
        packed.pack_normalized_into_on(points, offsets, stream)?;
        Ok(packed)
    }
}

impl<Scalar: Shapes, Alloc: Allocator> ShapesPackedMatrix<Scalar, Alloc> {
    /// Repacks every cloud of `points`, of any sizes, into this matrix's blocks, reusing their
    /// allocations when they fit and reallocating only when they must grow. The clouds are
    /// concatenated, and cloud `i` spans the rows from `offsets[i]` to the next offset, so
    /// `offsets` holds one more entry than there are clouds, rising from 0 to the number of points.
    pub fn pack_into(&mut self, points: &[[Scalar; 3]], offsets: &[u32]) -> Result<(), Error> {
        self.pack_into_on(points, offsets, &CpuStream::default())
    }

    /// [`pack_into`](Self::pack_into) with each cloud divided by its RMS distance from the
    /// centroid, so every kind compares shapes regardless of size.
    pub fn pack_normalized_into(&mut self, points: &[[Scalar; 3]], offsets: &[u32]) -> Result<(), Error> {
        self.pack_normalized_into_on(points, offsets, &CpuStream::default())
    }

    /// [`pack_into`](Self::pack_into) in the layout of the device of `stream`, queued there and
    /// waited for. On a GPU, `points` and both blocks must be reachable by the device, like the
    /// blocks of a [`CudaUnifiedAllocator`](crate::CudaUnifiedAllocator).
    pub fn pack_into_on(
        &mut self,
        points: &[[Scalar; 3]],
        offsets: &[u32],
        stream: &Stream<impl Vendor>,
    ) -> Result<(), Error> {
        self.pack_on(points, offsets, stream, Scalar::shapes_pack)
    }

    /// [`pack_normalized_into`](Self::pack_normalized_into) on the device of `stream`, with the
    /// operands of [`pack_into_on`](Self::pack_into_on).
    pub fn pack_normalized_into_on(
        &mut self,
        points: &[[Scalar; 3]],
        offsets: &[u32],
        stream: &Stream<impl Vendor>,
    ) -> Result<(), Error> {
        self.pack_on(points, offsets, stream, Scalar::shapes_pack_normalized)
    }

    fn pack_on(
        &mut self,
        points: &[[Scalar; 3]],
        offsets: &[u32],
        stream: &Stream<impl Vendor>,
        pack: PackClouds<Scalar>,
    ) -> Result<(), Error> {
        let clouds = self.reset_for_pack(points, offsets, stream.capabilities())?;
        let (host, device) = (self.host.as_ptr().cast_mut(), self.device.as_ptr().cast_mut());
        let packed = stream.scope(|_| unsafe {
            pack(points, offsets, host, device, 0..clouds, stream.capabilities(), stream.as_raw())
        });
        packed.inspect_err(|_| {
            self.host.clear();
            self.device.clear();
        })
    }

    /// Sizes both blocks for the clouds `offsets` cuts `points` into, in the layout of
    /// `capabilities`, and returns how many there are.
    fn reset_for_pack(
        &mut self,
        points: &[[Scalar; 3]],
        offsets: &[u32],
        capabilities: Capabilities,
    ) -> Result<usize, Error> {
        let Some(&last) = offsets.last() else { return Err(Error::DimensionMismatch { expected: 1, got: 0 }) };
        check_len(last as usize, points.len())?;
        let (host_bytes, device_bytes) = unsafe { Scalar::shapes_pack_size(offsets, capabilities) }?;
        self.device.reserve(device_bytes)?;
        self.host.reserve(host_bytes)?;
        self.device.reset_for_pack(device_bytes)?;
        self.host.reset_for_pack(host_bytes)?;
        Ok(offsets.len() - 1)
    }

    /// Returns a reference to the allocator of both blocks.
    pub fn allocator(&self) -> &Alloc {
        self.device.allocator()
    }

    /// Number of packed clouds, read from the host block.
    pub fn clouds(&self) -> usize {
        self.packed_clouds().0
    }

    /// The clouds and the most points in any of them, read from the host block.
    fn packed_clouds(&self) -> (usize, usize) {
        let (mut clouds, mut largest_points) = (0, 0);
        if let Ok(host) = self.host.packed() {
            unsafe { nk_shapes_packed_shape(host, &mut clouds, &mut largest_points, null_mut()) };
        }
        (clouds, largest_points)
    }

    /// The host block, for a raw [`Shapes`] call.
    pub fn host(&self) -> *const u8 {
        self.host.as_ptr()
    }

    /// The device block in the allocator's address space, for a raw [`Shapes`] call.
    pub fn device(&self) -> *const u8 {
        self.device.as_ptr()
    }

    /// Reads the pose and bounds of cloud `index` from the host block once the pack's stream joins.
    pub fn pose(&self, index: usize) -> Result<ShapesPackedPose<Scalar::Distance>, Error> {
        if index >= self.clouds() {
            return Err(Error::IndexOutOfBounds { index, size: self.clouds() });
        }
        let zero = Scalar::Distance::default();
        let mut pose = ShapesPackedPose {
            points: 0,
            centroid: [zero; 3],
            frame: [zero; 4],
            scale: zero,
            spreads: [zero; 3],
            max_radius: zero,
        };
        unsafe {
            Scalar::shapes_packed_poses(
                self.host.packed()?,
                &mut pose.points,
                pose.centroid.as_mut_ptr(),
                pose.frame.as_mut_ptr(),
                &mut pose.scale,
                pose.spreads.as_mut_ptr(),
                &mut pose.max_radius,
                index..index + 1,
            )
        }?;
        Ok(pose)
    }

    /// Writes CPU-packed cloud `index` into `out` as it was packed: interleaved, in its original
    /// pose and scale, within one rounding to `Scalar`.
    ///
    /// Returns `Err` if `index` is out of range or `out` does not hold the cloud's points.
    pub fn unpack(&self, index: usize, out: &mut [[Scalar; 3]]) -> Result<(), Error> {
        check_len(self.pose(index)?.points, out.len())?;
        unsafe {
            Scalar::shapes_unpack(self.host(), self.device(), index, out.as_mut_ptr(), Capabilities::CPUS, null_mut())
        }
    }

    /// The scratch [`chamfers_into_on`](Self::chamfers_into_on) accepts between these clouds and
    /// `columns` on the device of `stream`, all zero when it never takes any.
    pub fn chamfers_workspace<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error> {
        Scalar::chamfers_packed_workspace(self.packed_clouds().1, columns.packed_clouds().1, stream)
    }

    /// The scratch [`wassersteinprocrustes_into_on`](Self::wassersteinprocrustes_into_on) accepts
    /// between these clouds and `columns` on the device of `stream`.
    pub fn wassersteinprocrustes_workspace<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error> {
        Scalar::wassersteinprocrustes_packed_workspace(self.packed_clouds().1, columns.packed_clouds().1, stream)
    }

    /// The scratch [`gromovwassersteins_into_on`](Self::gromovwassersteins_into_on) accepts between
    /// these clouds and `columns` on the device of `stream`.
    pub fn gromovwassersteins_workspace<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error> {
        Scalar::gromovwassersteins_packed_workspace(self.packed_clouds().1, columns.packed_clouds().1, stream)
    }

    /// The scratch [`warpingprocrustes_into_on`](Self::warpingprocrustes_into_on) accepts between
    /// these chains and `columns` on the device of `stream`.
    pub fn warpingprocrustes_workspace<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace, Error> {
        Scalar::warpingprocrustes_packed_workspace(self.packed_clouds().1, columns.packed_clouds().1, stream)
    }

    /// Checks that both sides hold packs and that `results` and `rotations` hold an entry per pair,
    /// returning the bytes between rows of `results` and the rotations pointer, null without them.
    fn check_outputs<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &[Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
    ) -> Result<(usize, *mut f32), Error> {
        self.host.packed()?;
        columns.host.packed()?;
        let pairs = self.clouds().saturating_mul(columns.clouds());
        check_len(pairs, results.len())?;
        let rotations = match rotations {
            Some(rotations) => {
                check_len(pairs, rotations.len())?;
                rotations.as_mut_ptr().cast::<f32>()
            }
            None => null_mut(),
        };
        Ok((columns.clouds() * core::mem::size_of::<Scalar::Distance>(), rotations))
    }

    /// Superposed RMSDs from every cloud of `self` to every cloud of `columns`, each holding the
    /// same number of points, point i matching point i under the best rotation.
    pub fn rmsds_into<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
    ) -> Result<(), Error> {
        CpuStream::default().scope(|scope| self.rmsds_into_on(columns, results, scope))
    }

    /// Hausdorff distances from every cloud of `self` to every cloud of `columns`, the best of the
    /// 8 sign flips of the principal axes, zero between two empty clouds and infinite between an
    /// empty and a non-empty one.
    ///
    /// Fills `results` with __\[rows,columns\]__ distances and, when given, `rotations` with
    /// as many matrices taking each column cloud onto each row cloud.
    ///
    /// Distances up to `limit` are exact; past it, a pair may stop early and report a lower bound
    /// that also lies past it, with that bound's flip in `rotations`.
    /// [`Shapes::UNBOUNDED`] scores every pair exactly.
    ///
    /// Returns `Err` if `results` or `rotations` does not hold __rows × columns__ entries.
    pub fn hausdorffs_into<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
        limit: Scalar::Distance,
    ) -> Result<(), Error> {
        CpuStream::default().scope(|scope| self.hausdorffs_into_on(columns, results, rotations, limit, scope))
    }

    /// Chamfer distances from every cloud of `self` to every cloud of `columns`, the best of the 8
    /// sign flips of the principal axes, with the outputs and conventions of
    /// [`hausdorffs_into`](Self::hausdorffs_into).
    pub fn chamfers_into<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
        limit: Scalar::Distance,
    ) -> Result<(), Error> {
        let cpu = CpuStream::default();
        let bytes = self.chamfers_workspace(columns, &cpu)?.device.fastest_bytes;
        with_workspace_slice(self.allocator(), bytes, |workspace| {
            cpu.scope(|scope| self.chamfers_into_on(columns, results, rotations, limit, workspace, scope))
        })
    }

    /// Wasserstein-Procrustes distances from every cloud of `self` to every cloud of `columns`:
    /// the RMSD of the exact optimal transport plan between uniform weights, after the rotation or
    /// reflection minimizing it.
    ///
    /// The workspace comes from `self`'s allocator for the call. Outputs and conventions match
    /// [`hausdorffs_into`](Self::hausdorffs_into).
    pub fn wassersteinprocrustes_into<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
    ) -> Result<(), Error> {
        let cpu = CpuStream::default();
        let bytes = self.wassersteinprocrustes_workspace(columns, &cpu)?.device.fastest_bytes;
        with_workspace_slice(self.allocator(), bytes, |workspace| {
            cpu.scope(|scope| self.wassersteinprocrustes_into_on(columns, results, rotations, workspace, scope))
        })
    }

    /// Gromov-Wasserstein distances from every cloud of `self` to every cloud of `columns`: the
    /// transport distance between the clouds' own distance matrices, under the best plan found from
    /// the Wasserstein-Procrustes plans and the product plan.
    ///
    /// The workspace comes from `self`'s allocator for the call. Outputs and conventions match
    /// [`hausdorffs_into`](Self::hausdorffs_into).
    pub fn gromovwassersteins_into<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
    ) -> Result<(), Error> {
        let cpu = CpuStream::default();
        let bytes = self.gromovwassersteins_workspace(columns, &cpu)?.device.fastest_bytes;
        with_workspace_slice(self.allocator(), bytes, |workspace| {
            cpu.scope(|scope| self.gromovwassersteins_into_on(columns, results, rotations, workspace, scope))
        })
    }

    /// Warping-Procrustes distances from every chain of `self` to every chain of `columns`: the
    /// root of the least squared residual along an anchored warping path after the best proper
    /// rigid fit, symmetric in its sides.
    ///
    /// The workspace comes from `self`'s allocator for the call. Outputs and conventions match
    /// [`hausdorffs_into`](Self::hausdorffs_into).
    pub fn warpingprocrustes_into<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
    ) -> Result<(), Error> {
        let cpu = CpuStream::default();
        let bytes = self.warpingprocrustes_workspace(columns, &cpu)?.device.fastest_bytes;
        with_workspace_slice(self.allocator(), bytes, |workspace| {
            cpu.scope(|scope| self.warpingprocrustes_into_on(columns, results, rotations, workspace, scope))
        })
    }

    /// [`rmsds_into`](Self::rmsds_into) queued on the stream of `scope`, with its capabilities.
    ///
    /// On a GPU the packs of both sets, `results`, `rotations` and `workspace` must lie in memory
    /// the device reaches, like blocks of a [`CudaUnifiedAllocator`](crate::CudaUnifiedAllocator),
    /// or the runtime's check refuses them with [`Status::DeviceMemoryMismatch`](crate::Status).
    pub fn rmsds_into_on<'scope, OtherAlloc: Allocator>(
        &'scope self,
        columns: &'scope ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &'scope mut [Scalar::Distance],
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<(), Error> {
        let (results_stride, _) = self.check_outputs(columns, results, None)?;
        let stream = scope.stream();
        unsafe {
            Scalar::rmsds_packed(
                self.host(),
                self.device(),
                columns.host(),
                columns.device(),
                results.as_mut_ptr(),
                results_stride,
                0..self.clouds(),
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }

    /// [`hausdorffs_into`](Self::hausdorffs_into) queued on the stream of `scope`, as in
    /// [`rmsds_into_on`](Self::rmsds_into_on).
    pub fn hausdorffs_into_on<'scope, OtherAlloc: Allocator>(
        &'scope self,
        columns: &'scope ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &'scope mut [Scalar::Distance],
        rotations: Option<&'scope mut [[f32; 9]]>,
        limit: Scalar::Distance,
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<(), Error> {
        let (results_stride, rotations) = self.check_outputs(columns, results, rotations)?;
        let stream = scope.stream();
        unsafe {
            Scalar::hausdorffs_packed(
                self.host(),
                self.device(),
                columns.host(),
                columns.device(),
                results.as_mut_ptr(),
                results_stride,
                0..self.clouds(),
                rotations,
                limit,
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }

    /// [`chamfers_into`](Self::chamfers_into) queued on the stream of `scope`, as in
    /// [`rmsds_into_on`](Self::rmsds_into_on), in the caller's `workspace` of a size the
    /// [`Workspace`] of [`Shapes::chamfers_packed_workspace`] accepts on that stream.
    pub fn chamfers_into_on<'scope, OtherAlloc: Allocator>(
        &'scope self,
        columns: &'scope ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &'scope mut [Scalar::Distance],
        rotations: Option<&'scope mut [[f32; 9]]>,
        limit: Scalar::Distance,
        workspace: &'scope mut [u8],
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<(), Error> {
        let (results_stride, rotations) = self.check_outputs(columns, results, rotations)?;
        let stream = scope.stream();
        unsafe {
            Scalar::chamfers_packed(
                self.host(),
                self.device(),
                columns.host(),
                columns.device(),
                results.as_mut_ptr(),
                results_stride,
                0..self.clouds(),
                rotations,
                limit,
                workspace.as_mut_ptr(),
                workspace.len(),
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }

    /// [`wassersteinprocrustes_into`](Self::wassersteinprocrustes_into) queued on the stream of
    /// `scope`, as in [`chamfers_into_on`](Self::chamfers_into_on), with a `workspace` on an
    /// `nk_default_alignment_k` boundary of a size
    /// [`Shapes::wassersteinprocrustes_packed_workspace`] accepts.
    pub fn wassersteinprocrustes_into_on<'scope, OtherAlloc: Allocator>(
        &'scope self,
        columns: &'scope ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &'scope mut [Scalar::Distance],
        rotations: Option<&'scope mut [[f32; 9]]>,
        workspace: &'scope mut [u8],
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<(), Error> {
        let (results_stride, rotations) = self.check_outputs(columns, results, rotations)?;
        let stream = scope.stream();
        unsafe {
            Scalar::wassersteinprocrustes_packed(
                self.host(),
                self.device(),
                columns.host(),
                columns.device(),
                results.as_mut_ptr(),
                results_stride,
                0..self.clouds(),
                rotations,
                workspace.as_mut_ptr(),
                workspace.len(),
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }

    /// [`gromovwassersteins_into`](Self::gromovwassersteins_into) queued on the stream of `scope`,
    /// as in [`wassersteinprocrustes_into_on`](Self::wassersteinprocrustes_into_on), with a
    /// `workspace` of a size [`Shapes::gromovwassersteins_packed_workspace`] accepts.
    pub fn gromovwassersteins_into_on<'scope, OtherAlloc: Allocator>(
        &'scope self,
        columns: &'scope ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &'scope mut [Scalar::Distance],
        rotations: Option<&'scope mut [[f32; 9]]>,
        workspace: &'scope mut [u8],
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<(), Error> {
        let (results_stride, rotations) = self.check_outputs(columns, results, rotations)?;
        let stream = scope.stream();
        unsafe {
            Scalar::gromovwassersteins_packed(
                self.host(),
                self.device(),
                columns.host(),
                columns.device(),
                results.as_mut_ptr(),
                results_stride,
                0..self.clouds(),
                rotations,
                workspace.as_mut_ptr(),
                workspace.len(),
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }

    /// [`warpingprocrustes_into`](Self::warpingprocrustes_into) queued on the stream of `scope`, as
    /// in [`wassersteinprocrustes_into_on`](Self::wassersteinprocrustes_into_on), with a
    /// `workspace` of a size [`Shapes::warpingprocrustes_packed_workspace`] accepts.
    pub fn warpingprocrustes_into_on<'scope, OtherAlloc: Allocator>(
        &'scope self,
        columns: &'scope ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &'scope mut [Scalar::Distance],
        rotations: Option<&'scope mut [[f32; 9]]>,
        workspace: &'scope mut [u8],
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<(), Error> {
        let (results_stride, rotations) = self.check_outputs(columns, results, rotations)?;
        let stream = scope.stream();
        unsafe {
            Scalar::warpingprocrustes_packed(
                self.host(),
                self.device(),
                columns.host(),
                columns.device(),
                results.as_mut_ptr(),
                results_stride,
                0..self.clouds(),
                rotations,
                workspace.as_mut_ptr(),
                workspace.len(),
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }
}

impl<Scalar: Shapes> ShapesPackedMatrix<Scalar, Global> {
    /// Packs every cloud of `points`, as [`pack_into`](Self::pack_into) does, using the global
    /// allocator.
    pub fn new(points: &[[Scalar; 3]], offsets: &[u32]) -> Result<Self, Error> {
        Self::new_in(points, offsets, Global)
    }

    /// Packs every cloud of `points` normalized, as
    /// [`pack_normalized_into`](Self::pack_normalized_into) does, using the global allocator.
    pub fn new_normalized(points: &[[Scalar; 3]], offsets: &[u32]) -> Result<Self, Error> {
        Self::new_normalized_in(points, offsets, Global)
    }
}

#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
impl<Scalar: Shapes + Sync, Alloc: Allocator> ShapesPackedMatrix<Scalar, Alloc> {
    /// Repacks every cloud of `points` like [`pack_into`](Self::pack_into), the clouds split
    /// across `pool`.
    pub fn pack_parallel_into(
        &mut self,
        points: &[[Scalar; 3]],
        offsets: &[u32],
        pool: &mut fu::ThreadPool,
    ) -> Result<(), Error> {
        self.pack_parallel(points, offsets, Scalar::shapes_pack, pool)
    }

    /// Repacks every cloud of `points` like
    /// [`pack_normalized_into`](Self::pack_normalized_into), the clouds split across `pool`.
    pub fn pack_normalized_parallel_into(
        &mut self,
        points: &[[Scalar; 3]],
        offsets: &[u32],
        pool: &mut fu::ThreadPool,
    ) -> Result<(), Error> {
        self.pack_parallel(points, offsets, Scalar::shapes_pack_normalized, pool)
    }

    fn pack_parallel(
        &mut self,
        points: &[[Scalar; 3]],
        offsets: &[u32],
        pack: PackClouds<Scalar>,
        pool: &mut fu::ThreadPool,
    ) -> Result<(), Error> {
        let clouds = self.reset_for_pack(points, offsets, Capabilities::CPUS)?;
        let host = fu::SyncMutPtr::new(self.host.as_ptr().cast_mut());
        let device = fu::SyncMutPtr::new(self.device.as_ptr().cast_mut());
        let failure = WorkerStatus::default();
        let failure = &failure;
        // At least one task, so a pack of no clouds still writes its host block.
        failure.record_dispatch(fu::for_slices(pool, clouds.max(1), move |tasks, _thread| {
            if tasks.is_empty() {
                return;
            }
            if let Err(error) = crate::capabilities::configure_cpu_thread() {
                failure.record(Err(error));
                return;
            }
            let (host, device, clouds) = (host.as_ptr(), device.as_ptr(), tasks.first..tasks.end().min(clouds));
            failure.record(unsafe { pack(points, offsets, host, device, clouds, Capabilities::CPUS, null_mut()) });
        }));
        failure.check().inspect_err(|_| {
            self.host.clear();
            self.device.clear();
        })
    }

    /// [`rmsds_into`](Self::rmsds_into) with the row clouds split across `pool`.
    pub fn rmsds_parallel_into<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        pool: &mut fu::ThreadPool,
    ) -> Result<(), Error> {
        self.rows_parallel(
            columns,
            results,
            None,
            0,
            pool,
            |[a_host, a_device, b_host, b_device], results, stride, row, _, _| unsafe {
                Scalar::rmsds_packed(
                    a_host,
                    a_device,
                    b_host,
                    b_device,
                    results,
                    stride,
                    row..row + 1,
                    Capabilities::CPUS,
                    null_mut(),
                )
            },
        )
    }

    /// [`hausdorffs_into`](Self::hausdorffs_into) with the row clouds split across `pool`.
    pub fn hausdorffs_parallel_into<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
        limit: Scalar::Distance,
        pool: &mut fu::ThreadPool,
    ) -> Result<(), Error> {
        self.rows_parallel(
            columns,
            results,
            rotations,
            0,
            pool,
            |[a_host, a_device, b_host, b_device], results, stride, row, rotations, _| unsafe {
                Scalar::hausdorffs_packed(
                    a_host,
                    a_device,
                    b_host,
                    b_device,
                    results,
                    stride,
                    row..row + 1,
                    rotations,
                    limit,
                    Capabilities::CPUS,
                    null_mut(),
                )
            },
        )
    }

    /// [`chamfers_into`](Self::chamfers_into) with the row clouds split across `pool`.
    pub fn chamfers_parallel_into<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
        limit: Scalar::Distance,
        pool: &mut fu::ThreadPool,
    ) -> Result<(), Error> {
        let workspace_bytes = self.chamfers_workspace(columns, &CpuStream::default())?.device.fastest_bytes;
        self.rows_parallel(
            columns,
            results,
            rotations,
            workspace_bytes,
            pool,
            |[a_host, a_device, b_host, b_device], results, stride, row, rotations, workspace| unsafe {
                Scalar::chamfers_packed(
                    a_host,
                    a_device,
                    b_host,
                    b_device,
                    results,
                    stride,
                    row..row + 1,
                    rotations,
                    limit,
                    workspace,
                    workspace_bytes,
                    Capabilities::CPUS,
                    null_mut(),
                )
            },
        )
    }

    /// [`wassersteinprocrustes_into`](Self::wassersteinprocrustes_into) with the row clouds split
    /// across `pool`, each thread on its own workspace from `self`'s allocator.
    pub fn wassersteinprocrustes_parallel_into<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
        pool: &mut fu::ThreadPool,
    ) -> Result<(), Error> {
        let workspace_bytes =
            self.wassersteinprocrustes_workspace(columns, &CpuStream::default())?.device.fastest_bytes;
        self.rows_parallel(
            columns,
            results,
            rotations,
            workspace_bytes,
            pool,
            |[a_host, a_device, b_host, b_device], results, stride, row, rotations, workspace| unsafe {
                Scalar::wassersteinprocrustes_packed(
                    a_host,
                    a_device,
                    b_host,
                    b_device,
                    results,
                    stride,
                    row..row + 1,
                    rotations,
                    workspace,
                    workspace_bytes,
                    Capabilities::CPUS,
                    null_mut(),
                )
            },
        )
    }

    /// [`gromovwassersteins_into`](Self::gromovwassersteins_into) with the row clouds split across
    /// `pool`, each thread on its own workspace from `self`'s allocator.
    pub fn gromovwassersteins_parallel_into<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
        pool: &mut fu::ThreadPool,
    ) -> Result<(), Error> {
        let workspace_bytes = self.gromovwassersteins_workspace(columns, &CpuStream::default())?.device.fastest_bytes;
        self.rows_parallel(
            columns,
            results,
            rotations,
            workspace_bytes,
            pool,
            |[a_host, a_device, b_host, b_device], results, stride, row, rotations, workspace| unsafe {
                Scalar::gromovwassersteins_packed(
                    a_host,
                    a_device,
                    b_host,
                    b_device,
                    results,
                    stride,
                    row..row + 1,
                    rotations,
                    workspace,
                    workspace_bytes,
                    Capabilities::CPUS,
                    null_mut(),
                )
            },
        )
    }

    /// [`warpingprocrustes_into`](Self::warpingprocrustes_into) with the row chains split across
    /// `pool`, each thread on its own workspace from `self`'s allocator.
    pub fn warpingprocrustes_parallel_into<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
        pool: &mut fu::ThreadPool,
    ) -> Result<(), Error> {
        let workspace_bytes = self.warpingprocrustes_workspace(columns, &CpuStream::default())?.device.fastest_bytes;
        self.rows_parallel(
            columns,
            results,
            rotations,
            workspace_bytes,
            pool,
            |[a_host, a_device, b_host, b_device], results, stride, row, rotations, workspace| unsafe {
                Scalar::warpingprocrustes_packed(
                    a_host,
                    a_device,
                    b_host,
                    b_device,
                    results,
                    stride,
                    row..row + 1,
                    rotations,
                    workspace,
                    workspace_bytes,
                    Capabilities::CPUS,
                    null_mut(),
                )
            },
        )
    }

    /// Runs `kernel` on one row cloud of `self` against every cloud of `columns` per task, each
    /// thread on its own `workspace_bytes` from `self`'s allocator. Every task passes both sides'
    /// blocks and the full outputs, and only its row differs.
    fn rows_parallel<OtherAlloc: Allocator, Kernel>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
        workspace_bytes: usize,
        pool: &mut fu::ThreadPool,
        kernel: Kernel,
    ) -> Result<(), Error>
    where
        Kernel: Fn([*const u8; 4], *mut Scalar::Distance, usize, usize, *mut f32, *mut u8) -> Result<(), Error> + Sync,
    {
        let (results_stride, rotations) = self.check_outputs(columns, results, rotations)?;
        let blocks = [self.host(), self.device(), columns.host(), columns.device()].map(fu::SyncConstPtr::new);
        let results = fu::SyncMutPtr::new(results.as_mut_ptr());
        let rotations = fu::SyncMutPtr::new(rotations);
        let workspace_stride = workspace_bytes.next_multiple_of(DEFAULT_ALIGNMENT);
        let threads = pool.threads_count().max(1);
        with_workspace(self.allocator(), threads * workspace_stride, |workspace| {
            let workspace = fu::SyncMutPtr::new(workspace);
            let kernel = &kernel;
            let failure = WorkerStatus::default();
            let failure = &failure;
            failure.record_dispatch(fu::for_n_dynamic(pool, self.clouds(), move |row, worker| {
                if let Err(error) = crate::capabilities::configure_cpu_thread() {
                    failure.record(Err(error));
                    return;
                }
                failure.record(kernel(
                    blocks.map(|block| block.as_ptr()),
                    results.as_ptr(),
                    results_stride,
                    row,
                    rotations.as_ptr(),
                    unsafe { workspace.get(worker.thread * workspace_stride) },
                ));
            }));
            failure.check()
        })
    }
}

#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
impl<Scalar: Shapes + Sync> ShapesPackedMatrix<Scalar, Global> {
    /// Packs every cloud of `points` across `pool` using the global allocator, the allocating
    /// twin of [`pack_parallel_into`](Self::pack_parallel_into).
    pub fn new_parallel(points: &[[Scalar; 3]], offsets: &[u32], pool: &mut fu::ThreadPool) -> Result<Self, Error> {
        let mut packed = Self::empty_in(Global);
        packed.pack_parallel_into(points, offsets, pool)?;
        Ok(packed)
    }

    /// Packs every cloud of `points` normalized across `pool` using the global allocator, the
    /// allocating twin of [`pack_normalized_parallel_into`](Self::pack_normalized_parallel_into).
    pub fn new_normalized_parallel(
        points: &[[Scalar; 3]],
        offsets: &[u32],
        pool: &mut fu::ThreadPool,
    ) -> Result<Self, Error> {
        let mut packed = Self::empty_in(Global);
        packed.pack_normalized_parallel_into(points, offsets, pool)?;
        Ok(packed)
    }
}

/// Runs `kernel` on [`with_workspace`]'s scratch as a slice, empty when `bytes` is 0.
fn with_workspace_slice<Alloc: Allocator>(
    alloc: &Alloc,
    bytes: usize,
    kernel: impl FnOnce(&mut [u8]) -> Result<(), Error>,
) -> Result<(), Error> {
    with_workspace(alloc, bytes, |workspace| match workspace.is_null() {
        true => kernel(&mut []),
        false => kernel(unsafe { core::slice::from_raw_parts_mut(workspace, bytes) }),
    })
}

/// Runs `kernel` on a workspace of `bytes` from `alloc`, released when it returns, or on null if 0.
pub(crate) fn with_workspace<Alloc: Allocator>(
    alloc: &Alloc,
    bytes: usize,
    kernel: impl FnOnce(*mut u8) -> Result<(), Error>,
) -> Result<(), Error> {
    if bytes == 0 {
        return kernel(null_mut());
    }
    let layout = Layout::from_size_align(bytes, DEFAULT_ALIGNMENT).map_err(|_| Error::AllocationFailed)?;
    let workspace = alloc.allocate(layout).map_err(|_| Error::AllocationFailed)?.cast::<u8>();
    let result = kernel(workspace.as_ptr());
    unsafe { alloc.deallocate(workspace, layout) };
    result
}

// endregion: ShapesPackedMatrix

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        capabilities::{Cuda, Gpu, Hip, Metal, Status, UnifiedAllocator},
        testing::{TestableType, assert_close, assert_slices_close},
        types::{FloatLike, NumberLike},
    };

    /// An irregular cloud, so its principal axes and their order are unambiguous.
    const CLOUD: [[f32; 3]; 7] = [
        [0.0, 0.0, 0.0],
        [3.0, 0.2, 0.1],
        [0.4, 2.0, -0.3],
        [-0.2, 0.3, 1.0],
        [1.5, -1.1, 0.4],
        [-1.7, 0.6, -0.5],
        [0.9, 1.4, 0.8],
    ];

    /// A proper rotation, 40° about (1, 2, 2) / 3.
    fn rotation() -> [[f32; 3]; 3] {
        let (axis, angle) = ([1.0_f32 / 3.0, 2.0 / 3.0, 2.0 / 3.0], 40.0_f32.to_radians());
        let (sine, cosine) = angle.sin_cos();
        let mut matrix = [[0.0_f32; 3]; 3];
        for row in 0..3 {
            for column in 0..3 {
                let identity = if row == column { cosine } else { 0.0 };
                let cross = match (row, column) {
                    (0, 1) => -axis[2],
                    (0, 2) => axis[1],
                    (1, 0) => axis[2],
                    (1, 2) => -axis[0],
                    (2, 0) => -axis[1],
                    (2, 1) => axis[0],
                    _ => 0.0,
                };
                matrix[row][column] = identity + sine * cross + (1.0 - cosine) * axis[row] * axis[column];
            }
        }
        matrix
    }

    /// `CLOUD` rotated by `rotation()` and moved by `shift`, in reverse point order.
    fn moved_cloud(shift: [f32; 3]) -> Vec<[f32; 3]> {
        let rotation = rotation();
        let moved = CLOUD.iter().rev().map(|point| {
            core::array::from_fn(|row| (0..3).map(|k| rotation[row][k] * point[k]).sum::<f32>() + shift[row])
        });
        moved.collect()
    }

    fn convert_cloud<Scalar: FloatLike>(cloud: &[[f32; 3]]) -> Vec<[Scalar; 3]> {
        let convert = |point: &[f32; 3]| point.map(Scalar::from_f32);
        cloud.iter().map(convert).collect()
    }

    /// The accessors report every cloud's pose and bounds, `max_radius` within `tolerance` of the
    /// farthest input point from the centroid.
    fn check_poses<Scalar>(tolerance: f64)
    where
        Scalar: Shapes + FloatLike,
        Scalar::Distance: NumberLike,
    {
        let shifted = convert_cloud::<Scalar>(&moved_cloud([10.0, -4.0, 2.5]));
        let packed = ShapesPackedMatrix::new(&shifted, &[0, 7, 7]).unwrap();
        let (shape, empty) = (packed.pose(0).unwrap(), packed.pose(1).unwrap());
        assert_eq!((packed.clouds(), shape.points, empty.points), (2, 7, 0));
        let centroid = shape.centroid.map(NumberLike::to_f64);
        for axis in 0..3 {
            let mean = shifted.iter().map(|point| point[axis].to_f64()).sum::<f64>() / 7.0;
            assert_close(centroid[axis], mean, 1e-5, 1e-5, "centroid");
        }
        let spreads = shape.spreads.map(NumberLike::to_f64);
        assert!(spreads[0] >= spreads[1] && spreads[1] >= spreads[2] && spreads[2] >= 0.0);
        let frame = shape.frame.map(NumberLike::to_f64);
        assert_close(frame.iter().map(|value| value * value).sum(), 1.0, 1e-5, 0.0, "frame norm");
        let farthest = shifted
            .iter()
            .map(|point| (0..3).map(|axis| (point[axis].to_f64() - centroid[axis]).powi(2)).sum::<f64>())
            .fold(0.0, f64::max)
            .sqrt();
        assert_close(shape.max_radius.to_f64(), farthest, tolerance, 0.0, "max radius");
        assert_close(empty.max_radius.to_f64(), 0.0, 0.0, 0.0, "empty cloud radius");
        assert_eq!(packed.pose(2).err(), Some(Error::IndexOutOfBounds { index: 2, size: 2 }));
    }

    #[test]
    fn shapes_pack_reports_poses() {
        let empty = ShapesPackedMatrix::<f32>::new(&[], &[0]).unwrap();
        assert_eq!(empty.clouds(), 0);
        let mut single = ShapesPackedMatrix::new(&CLOUD, &[0, 7]).unwrap();
        assert_eq!((single.clouds(), single.pose(0).unwrap().points), (1, CLOUD.len()));
        // Repacking replaces every cloud in the buffer the matrix already owns
        single.pack_into(&CLOUD, &[0, 3, 7]).unwrap();
        assert_eq!((single.clouds(), single.pose(1).unwrap().points), (2, 4));
        // Offsets must hold one more entry than there are clouds, rising from 0 to the points
        let malformed: [&[u32]; 4] = [&[], &[1, 7], &[0, 6], &[0, 5, 3, 7]];
        for offsets in malformed {
            let refused = ShapesPackedMatrix::new(&CLOUD, offsets);
            assert!(refused.is_err(), "{offsets:?} packed");
        }
        check_poses::<f64>(1e-5);
        check_poses::<f32>(1e-5);
        check_poses::<f16>(1e-2);
    }

    #[test]
    fn shapes_pack_survives_second_reserve_failure() {
        use core::{alloc::AllocError, cell::Cell, ptr::NonNull};

        struct Limited(Cell<usize>);
        unsafe impl Allocator for Limited {
            fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
                self.0.set(self.0.get().checked_sub(1).ok_or(AllocError)?);
                Global.allocate_zeroed(layout)
            }
            unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
                unsafe { Global.deallocate(ptr, layout) }
            }
        }

        let allocations = Limited(Cell::new(3));
        let mut packed = ShapesPackedMatrix::new_in(&CLOUD, &[0, 7], &allocations).unwrap();
        let mut before = [[0.0; 3]; 7];
        packed.unpack(0, &mut before).unwrap();
        let refused = packed.pack_into(&CLOUD, &[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(refused, Err(Error::AllocationFailed));
        let mut after = [[0.0; 3]; 7];
        packed.unpack(0, &mut after).unwrap();
        assert_eq!(after, before);
    }

    /// Unpacking plain and normalized packs returns every input point within `tolerance`.
    fn check_unpack<Scalar>(tolerance: f64)
    where
        Scalar: Shapes + FloatLike,
    {
        let shifted = convert_cloud::<Scalar>(&moved_cloud([10.0, -4.0, 2.5]));
        let plain = ShapesPackedMatrix::new(&shifted, &[0, 7, 7]).unwrap();
        let normalized = ShapesPackedMatrix::new_normalized(&shifted, &[0, 7]).unwrap();
        let mut unpacked = vec![[Scalar::from_f32(0.0); 3]; 7];
        for packed in [&plain, &normalized] {
            packed.unpack(0, &mut unpacked).unwrap();
            for (point, input) in unpacked.iter().zip(&shifted) {
                for axis in 0..3 {
                    let name = core::any::type_name::<Scalar>();
                    assert_close(point[axis].to_f64(), input[axis].to_f64(), tolerance, 0.0, name);
                }
            }
        }
        plain.unpack(1, &mut []).unwrap();
        let mismatch = Err(Error::ShapeMismatch { axis: 0, expected: 7, got: 6 });
        assert_eq!(plain.unpack(0, &mut unpacked[..6]), mismatch);
    }

    #[test]
    fn shapes_unpack_round_trips() {
        check_unpack::<f64>(1e-5);
        check_unpack::<f32>(1e-5);
        check_unpack::<f16>(1e-2);
    }

    /// Every kind vanishes within `tolerance` between a cloud and its rigid motion, and the
    /// rotations superpose them.
    fn check_rigid_copies<Scalar>(tolerance: f64)
    where
        Scalar: Shapes + FloatLike,
        Scalar::Distance: NumberLike,
    {
        let shift = [1.0_f32, -2.0, 0.5];
        let cloud = convert_cloud::<Scalar>(&CLOUD);
        let moved = convert_cloud::<Scalar>(&moved_cloud(shift));
        let rows = ShapesPackedMatrix::new(&cloud, &[0, 7]).unwrap();
        let columns = ShapesPackedMatrix::new(&moved, &[0, 7]).unwrap();
        let name = core::any::type_name::<Scalar>();
        let mut distances = [Scalar::Distance::default(); 1];
        let mut rotations = [[0.0_f32; 9]; 1];

        rows.rmsds_into(&rows, &mut distances).unwrap();
        assert_close(distances[0].to_f64(), 0.0, tolerance, 0.0, &format!("rmsds_into<{name}>"));
        rows.chamfers_into(&columns, &mut distances, None, Scalar::UNBOUNDED).unwrap();
        assert_close(distances[0].to_f64(), 0.0, tolerance, 0.0, &format!("chamfers_into<{name}>"));
        rows.hausdorffs_into(&columns, &mut distances, None, Scalar::UNBOUNDED).unwrap();
        assert_close(distances[0].to_f64(), 0.0, tolerance, 0.0, &format!("hausdorffs_into<{name}>"));
        rows.gromovwassersteins_into(&columns, &mut distances, None).unwrap();
        assert_close(distances[0].to_f64(), 0.0, tolerance, 0.0, &format!("gromovwassersteins_into<{name}>"));
        rows.wassersteinprocrustes_into(&columns, &mut distances, Some(&mut rotations)).unwrap();
        assert_close(distances[0].to_f64(), 0.0, tolerance, 0.0, &format!("wassersteinprocrustes_into<{name}>"));

        // `CLOUD` was reversed, so row point `i` pairs with column point `6 - i`
        let (row_centroid, column_centroid) = (rows.pose(0).unwrap().centroid, columns.pose(0).unwrap().centroid);
        let rotation = rotations[0];
        for (index, point) in cloud.iter().enumerate() {
            let partner = moved[6 - index];
            for axis in 0..3 {
                let superposed = (0..3)
                    .map(|k| rotation[axis * 3 + k] as f64 * (partner[k].to_f64() - column_centroid[k].to_f64()))
                    .sum::<f64>()
                    + row_centroid[axis].to_f64();
                assert_close(superposed, point[axis].to_f64(), tolerance, 0.0, &format!("superposed<{name}>"));
            }
        }
    }

    #[test]
    fn shapes_rigid_copies_vanish() {
        // Rounding the moved inputs costs at most 3e-7 for `f32` and 1.4e-3 for `f16`
        check_rigid_copies::<f64>(1e-5);
        check_rigid_copies::<f32>(1e-5);
        check_rigid_copies::<f16>(1e-2);
    }

    #[test]
    fn shapes_warpingprocrustes_follows_the_order() {
        let reversed = moved_cloud([0.3, 0.0, -1.0]);
        let in_order: Vec<[f32; 3]> = reversed.iter().rev().copied().collect();
        let rows = ShapesPackedMatrix::new(&CLOUD, &[0, 7]).unwrap();
        let columns = ShapesPackedMatrix::new(&[&in_order[..], &reversed[..]].concat(), &[0, 7, 14]).unwrap();
        let mut distances = [0.0_f64; 2];
        rows.warpingprocrustes_into(&columns, &mut distances, None).unwrap();
        assert!(distances[0] <= 1e-5, "a rigid copy in order scores {}", distances[0]);
        assert!(distances[1] > 0.1, "the reversed copy scores {}", distances[1]);
    }

    #[test]
    fn shapes_normalized_packs_ignore_size() {
        let grown: Vec<[f32; 3]> =
            moved_cloud([1.0, -2.0, 0.5]).iter().map(|point| point.map(|value| value * 3.7)).collect();
        let radius = |cloud: &[[f32; 3]]| {
            let centroid: [f64; 3] =
                core::array::from_fn(|axis| cloud.iter().map(|point| point[axis] as f64).sum::<f64>() / 7.0);
            let squares = cloud.iter().flat_map(|point| (0..3).map(move |axis| point[axis] as f64 - centroid[axis]));
            (squares.map(|delta| delta * delta).sum::<f64>() / 7.0).sqrt()
        };
        let rows = ShapesPackedMatrix::new_normalized(&CLOUD, &[0, 7]).unwrap();
        let columns = ShapesPackedMatrix::new_normalized(&grown, &[0, 7]).unwrap();
        assert_close(rows.pose(0).unwrap().scale, radius(&CLOUD), 0.0, 1e-6, "scale");
        assert_close(columns.pose(0).unwrap().scale, radius(&grown), 0.0, 1e-6, "grown scale");
        let plain_rows = ShapesPackedMatrix::new(&CLOUD, &[0, 7]).unwrap();
        let plain_columns = ShapesPackedMatrix::new(&grown, &[0, 7]).unwrap();
        assert_eq!(plain_rows.pose(0).unwrap().scale, 1.0);
        type Kind = fn(&ShapesPackedMatrix<f32>, &ShapesPackedMatrix<f32>, &mut [f64]) -> Result<(), Error>;
        let kinds: [Kind; 4] = [
            |a, b, results| a.chamfers_into(b, results, None, f64::INFINITY),
            |a, b, results| a.hausdorffs_into(b, results, None, f64::INFINITY),
            |a, b, results| a.wassersteinprocrustes_into(b, results, None),
            |a, b, results| a.gromovwassersteins_into(b, results, None),
        ];
        let tolerance = 1e-5;
        for kind in kinds {
            let (mut normalized, mut plain) = ([0.0_f64; 1], [0.0_f64; 1]);
            kind(&rows, &columns, &mut normalized).unwrap();
            kind(&plain_rows, &plain_columns, &mut plain).unwrap();
            assert!(normalized[0] <= tolerance, "a grown copy scores {} between normalized packs", normalized[0]);
            assert!(
                plain[0] > tolerance * columns.pose(0).unwrap().scale,
                "a grown copy scores {} between plain packs",
                plain[0]
            );
        }
    }

    #[test]
    fn shapes_swapped_sides_match() {
        let (small, large) = (&CLOUD[..5], moved_cloud([0.3, 0.0, -1.0]));
        let rows = ShapesPackedMatrix::new(&[small, &large[..]].concat(), &[0, 5, 12, 12]).unwrap();
        let columns = ShapesPackedMatrix::new(&[&large[..], small].concat(), &[0, 7, 12, 12]).unwrap();
        type Kind = fn(&ShapesPackedMatrix<f32>, &ShapesPackedMatrix<f32>, &mut [f64]) -> Result<(), Error>;
        let kinds: [Kind; 5] = [
            |a, b, results| a.chamfers_into(b, results, None, f64::INFINITY),
            |a, b, results| a.hausdorffs_into(b, results, None, f64::INFINITY),
            |a, b, results| a.wassersteinprocrustes_into(b, results, None),
            |a, b, results| a.gromovwassersteins_into(b, results, None),
            |a, b, results| a.warpingprocrustes_into(b, results, None),
        ];
        for kind in kinds {
            let (mut forward, mut backward) = ([0.0_f64; 9], [0.0_f64; 9]);
            kind(&rows, &columns, &mut forward).unwrap();
            kind(&columns, &rows, &mut backward).unwrap();
            for (row, column) in (0..3).flat_map(|row| (0..3).map(move |column| (row, column))) {
                let (found, wanted) = (forward[row * 3 + column], backward[column * 3 + row]);
                assert_close(found, wanted, f64::atol(), f64::rtol(), &format!("swapped [{row},{column}]"));
            }
            assert_close(forward[8], 0.0, 0.0, 0.0, "two empty clouds");
            assert!(forward[2].is_infinite() && forward[6].is_infinite(), "one empty cloud");
        }
    }

    /// Equal clouds of every dtype score the same across `pool`, RMSD and a Chamfer limit included.
    #[cfg(feature = "parallel")]
    fn check_parallel_dtype<Scalar>()
    where
        Scalar: Shapes + FloatLike + Sync,
        Scalar::Distance: TestableType,
    {
        let topology = fu::Topology::new().unwrap();
        let mut pool = fu::ThreadPool::spawn(&topology, 4).unwrap();
        let (cloud, moved) = (convert_cloud::<Scalar>(&CLOUD), convert_cloud::<Scalar>(&moved_cloud([0.3, 0.0, -1.0])));
        let points = [&cloud[..], &moved[..]].concat();
        let packed = ShapesPackedMatrix::new(&points, &[0, 7, 14]).unwrap();
        let parallel = ShapesPackedMatrix::new_parallel(&points, &[0, 7, 14], &mut pool).unwrap();
        let (mut expected, mut found) = ([Scalar::Distance::default(); 4], [Scalar::Distance::from_f32(f32::NAN); 4]);
        packed.rmsds_into(&packed, &mut expected).unwrap();
        parallel.rmsds_parallel_into(&parallel, &mut found, &mut pool).unwrap();
        assert_slices_close(&found, &expected, "parallel rmsds_into");
        packed.chamfers_into(&packed, &mut expected, None, Scalar::UNBOUNDED).unwrap();
        parallel.chamfers_parallel_into(&parallel, &mut found, None, Scalar::UNBOUNDED, &mut pool).unwrap();
        assert_slices_close(&found, &expected, "parallel chamfers_into");
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn shapes_parallel_covers_every_dtype() {
        check_parallel_dtype::<f64>();
        check_parallel_dtype::<f32>();
        check_parallel_dtype::<f16>();
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn shapes_parallel_matches_serial() {
        // Clouds of 5, 7, 0, 7 and 5 points as rows, and all but the first as columns
        let moved = moved_cloud([0.3, 0.0, -1.0]);
        let points = [&CLOUD[..5], &moved[..], &CLOUD[..], &CLOUD[2..]].concat();
        let (offsets, columns_offsets) = ([0, 5, 12, 12, 19, 24], [0, 7, 7, 14, 19]);
        let topology = fu::Topology::new().unwrap();
        let mut pool = fu::ThreadPool::spawn(&topology, 4).unwrap();
        for parallel in [
            ShapesPackedMatrix::<f32>::new_parallel(&[], &[0], &mut pool).unwrap(),
            ShapesPackedMatrix::new_normalized_parallel(&[], &[0], &mut pool).unwrap(),
        ] {
            assert_eq!(parallel.packed_clouds(), (0, 0));
            parallel.rmsds_into(&parallel, &mut []).unwrap();
        }
        let (rows, columns) = (
            ShapesPackedMatrix::new(&points, &offsets).unwrap(),
            ShapesPackedMatrix::new_normalized(&points[5..], &columns_offsets).unwrap(),
        );
        let (rows_parallel, columns_parallel) = (
            ShapesPackedMatrix::new_parallel(&points, &offsets, &mut pool).unwrap(),
            ShapesPackedMatrix::new_normalized_parallel(&points[5..], &columns_offsets, &mut pool).unwrap(),
        );
        type Serial = fn(
            &ShapesPackedMatrix<f32>,
            &ShapesPackedMatrix<f32>,
            &mut [f64],
            Option<&mut [[f32; 9]]>,
        ) -> Result<(), Error>;
        type Parallel = fn(
            &ShapesPackedMatrix<f32>,
            &ShapesPackedMatrix<f32>,
            &mut [f64],
            Option<&mut [[f32; 9]]>,
            &mut fu::ThreadPool,
        ) -> Result<(), Error>;
        let kinds: [(Serial, Parallel); 7] = [
            (
                |a, b, results, rotations| a.chamfers_into(b, results, rotations, f64::INFINITY),
                |a, b, results, rotations, pool| a.chamfers_parallel_into(b, results, rotations, f64::INFINITY, pool),
            ),
            (
                |a, b, results, rotations| a.hausdorffs_into(b, results, rotations, f64::INFINITY),
                |a, b, results, rotations, pool| a.hausdorffs_parallel_into(b, results, rotations, f64::INFINITY, pool),
            ),
            (
                |a, b, results, rotations| a.chamfers_into(b, results, rotations, 0.75),
                |a, b, results, rotations, pool| a.chamfers_parallel_into(b, results, rotations, 0.75, pool),
            ),
            (
                |a, b, results, rotations| a.hausdorffs_into(b, results, rotations, 0.75),
                |a, b, results, rotations, pool| a.hausdorffs_parallel_into(b, results, rotations, 0.75, pool),
            ),
            (ShapesPackedMatrix::wassersteinprocrustes_into, ShapesPackedMatrix::wassersteinprocrustes_parallel_into),
            (ShapesPackedMatrix::gromovwassersteins_into, ShapesPackedMatrix::gromovwassersteins_parallel_into),
            (ShapesPackedMatrix::warpingprocrustes_into, ShapesPackedMatrix::warpingprocrustes_parallel_into),
        ];
        for (serial, parallel) in kinds {
            let (mut expected, mut found) = ([0.0_f64; 20], [f64::NAN; 20]);
            let (mut expected_rotations, mut found_rotations) = ([[0.0_f32; 9]; 20], [[f32::NAN; 9]; 20]);
            serial(&rows, &columns, &mut expected, Some(&mut expected_rotations)).unwrap();
            parallel(&rows_parallel, &columns_parallel, &mut found, Some(&mut found_rotations), &mut pool).unwrap();
            assert_slices_close(&found, &expected, "parallel distances");
            assert_slices_close(
                found_rotations.as_flattened(),
                expected_rotations.as_flattened(),
                "parallel rotations",
            );
        }
    }

    /// Every `_on` verb, its packs and its outputs on the heap, scores on the stream of the
    /// CPU as the plain verbs do.
    #[test]
    fn shapes_verbs_on_a_stream_match() {
        let stream = CpuStream::default();
        let allocator = Global;
        let points = [CLOUD, CLOUD].concat();
        let packs = ShapesPackedMatrix::new_in(&points, &[0, 7, 14], allocator).unwrap();
        let plain = ShapesPackedMatrix::new(&points, &[0, 7, 14]).unwrap();
        let (mut found, mut expected) = (Vec::new_in(allocator), [0.0_f64; 4]);
        found.resize(4, f64::NAN);
        assert_eq!(packs.clouds(), 2);
        let chamfers_bytes = packs.chamfers_workspace(&packs, &stream).unwrap().device.fastest_bytes;
        let wasserstein_bytes = packs.wassersteinprocrustes_workspace(&packs, &stream).unwrap().device.fastest_bytes;
        let gromov_bytes = packs.gromovwassersteins_workspace(&packs, &stream).unwrap().device.fastest_bytes;
        let warping_bytes = packs.warpingprocrustes_workspace(&packs, &stream).unwrap().device.fastest_bytes;
        let workspace_bytes = chamfers_bytes.max(wasserstein_bytes).max(gromov_bytes).max(warping_bytes);
        let mut workspace = crate::Tensor::<u8>::zeros(&[workspace_bytes]).unwrap();
        let workspace = workspace.as_mut_slice();

        stream
            .scope(|scope| packs.chamfers_into_on(&packs, &mut found, None, f64::INFINITY, workspace, scope))
            .unwrap();
        plain.chamfers_into(&plain, &mut expected, None, f64::INFINITY).unwrap();
        assert_slices_close(&found, &expected, "chamfers_into_on");
        stream.scope(|scope| packs.hausdorffs_into_on(&packs, &mut found, None, f64::INFINITY, scope)).unwrap();
        plain.hausdorffs_into(&plain, &mut expected, None, f64::INFINITY).unwrap();
        assert_slices_close(&found, &expected, "hausdorffs_into_on");
        stream.scope(|scope| packs.rmsds_into_on(&packs, &mut found, scope)).unwrap();
        plain.rmsds_into(&plain, &mut expected).unwrap();
        assert_slices_close(&found, &expected, "rmsds_into_on");
        stream.scope(|scope| packs.wassersteinprocrustes_into_on(&packs, &mut found, None, workspace, scope)).unwrap();
        plain.wassersteinprocrustes_into(&plain, &mut expected, None).unwrap();
        assert_slices_close(&found, &expected, "wassersteinprocrustes_into_on");
        stream.scope(|scope| packs.gromovwassersteins_into_on(&packs, &mut found, None, workspace, scope)).unwrap();
        plain.gromovwassersteins_into(&plain, &mut expected, None).unwrap();
        assert_slices_close(&found, &expected, "gromovwassersteins_into_on");
        stream.scope(|scope| packs.warpingprocrustes_into_on(&packs, &mut found, None, workspace, scope)).unwrap();
        plain.warpingprocrustes_into(&plain, &mut expected, None).unwrap();
        assert_slices_close(&found, &expected, "warpingprocrustes_into_on");
    }

    /// A short workspace and short outputs refuse before any kernel writes.
    #[test]
    fn shapes_verbs_on_a_stream_refuse() {
        let stream = CpuStream::default();
        let packs = ShapesPackedMatrix::new(&CLOUD, &[0, 7]).unwrap();
        let mut results = [0.0_f64; 1];
        let mut short = crate::Tensor::<u8>::zeros(&[1]).unwrap();
        let refused = stream.scope(|scope| {
            packs.wassersteinprocrustes_into_on(&packs, &mut results, None, short.as_mut_slice(), scope)
        });
        assert_eq!(refused, Err(Error::KernelFailed { status: Status::UnexpectedDimensions }));
        let mut empty = [0.0_f64; 0];
        let refused = stream.scope(|scope| packs.rmsds_into_on(&packs, &mut empty, scope));
        assert!(matches!(refused, Err(Error::ShapeMismatch { .. })));
    }

    /// On a device, the owner packs on its stream into unified memory as the CPU does; without one,
    /// a GPU's stream, memory and kernels all report it, and the verbs compile.
    #[test]
    fn shapes_verbs_report_a_missing_gpu() {
        fn check<V: Gpu>(count: Result<usize, Error>) {
            if count.unwrap() != 0 {
                let stream = Stream::<V>::new(0).unwrap();
                let unified = UnifiedAllocator::new(&stream).unwrap();
                let mut points = Vec::new_in(unified);
                // Metal packs f16 alone
                let cloud = CLOUD.map(|point| point.map(f16::from_f32));
                points.extend_from_slice(&cloud);
                let packs = ShapesPackedMatrix::<f16, _>::new_on(&points, &[0, 7], &stream, unified).unwrap();
                let expected = ShapesPackedMatrix::new(&cloud, &[0, 7]).unwrap().pose(0).unwrap();
                let shape = packs.pose(0).unwrap();
                assert_eq!(shape.points, expected.points);
                assert!(shape.centroid.iter().zip(expected.centroid).all(|(a, b)| (a - b).abs() < 1e-3));
                return;
            }
            let missing_gpu = Err(Error::KernelFailed { status: Status::MissingGpu });
            assert_eq!(Stream::<V>::new(0).map(|_| ()), missing_gpu);
            let stream = unsafe { Stream::<V>::from_raw(V::CAPABILITY.into(), null_mut()) };
            // A build without the vendor refuses the allocator, one without a device its memory
            let refused = UnifiedAllocator::new(&stream)
                .and_then(|unified| ShapesPackedMatrix::<f32, _>::new_in(&CLOUD, &[0, 7], unified).map(|_| ()));
            assert!(refused == missing_gpu || refused == Err(Error::AllocationFailed));
            assert_eq!(stream.scope(|_| Ok(())), missing_gpu);
            let packs = ShapesPackedMatrix::new(&CLOUD, &[0, 7]).unwrap();
            let mut results = [0.0_f64; 1];
            // Without a device, the binary's own kernels decide which refusal comes back.
            let refused = stream.scope(|scope| packs.rmsds_into_on(&packs, &mut results, scope));
            let missing_kernel = Err(Error::KernelFailed { status: Status::MissingKernel });
            assert!(refused == missing_gpu || refused == missing_kernel);
        }
        check::<Cuda>(Capabilities::count_devices_cuda());
        check::<Hip>(Capabilities::count_devices_rocm());
        check::<Metal>(Capabilities::count_devices_metal());
    }

    #[test]
    fn shapes_reject_short_outputs() {
        let packed = ShapesPackedMatrix::new(&[&CLOUD[..], &CLOUD[..3]].concat(), &[0, 7, 10]).unwrap();
        let mut results = [0.0_f64; 3];
        let mismatch = Err(Error::ShapeMismatch { axis: 0, expected: 4, got: 3 });
        assert_eq!(packed.chamfers_into(&packed, &mut results, None, f64::INFINITY), mismatch);
        let mut results = [0.0_f64; 4];
        let mut rotations = [[0.0_f32; 9]; 3];
        assert_eq!(packed.hausdorffs_into(&packed, &mut results, Some(&mut rotations), f64::INFINITY), mismatch);
    }
}
