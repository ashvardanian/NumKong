//! Many-to-many shape distances between 3D point clouds of any size.
//!
//! [`ShapesPackedMatrix`] packs every cloud on its own: centered on its centroid and rotated onto
//! its principal axes, so a pack is the same on every machine. Its methods then score every packed
//! cloud of one set, the rows, against every packed cloud of another, the columns:
//!
//! - [`ShapesPackedMatrix::rmsds`]: the root mean square deviation of matched frames after the
//!   best rotation
//! - [`ShapesPackedMatrix::hausdorffs`]: the worst nearest-partner distance either way
//! - [`ShapesPackedMatrix::chamfers`]: the mean nearest-partner distance both ways, halved
//! - [`ShapesPackedMatrix::wassersteinprocrustes`]: the exact transport RMSD after the best
//!   rotation or reflection, on equal sizes at most the Kabsch RMSD of a known correspondence, and
//!   equal to it when that correspondence is an optimal plan
//! - [`ShapesPackedMatrix::gromovwassersteins`]: the transport distance between the clouds' own
//!   distance matrices
//! - [`ShapesPackedMatrix::warpingprocrustes`]: the residual along the best warping path of two
//!   ordered chains after the best proper rigid fit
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
//! Each kind also has a safe `_on` verb, like [`ShapesPackedMatrix::chamfers_on`], which runs the
//! capabilities of a [`Stream::scope`](crate::Stream::scope). Packs built with
//! [`new_in`](ShapesPackedMatrix::new_in) and a [`UnifiedAllocator`](crate::UnifiedAllocator) hold
//! their table and packs in one block a GPU reads as they stand, while the host still packs them.
//!
//! # Example
//!
//! ```rust,no_run
//! use numkong::ShapesPackedMatrix;
//!
//! let tetrahedron = [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
//! let triangle = [[1.0_f32, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
//!
//! let rows = ShapesPackedMatrix::new(&[&tetrahedron[..]]).unwrap();
//! let columns = ShapesPackedMatrix::new(&[&tetrahedron[..], &triangle[..]]).unwrap();
//! let mut distances = [0.0_f64; 2];
//! rows.wassersteinprocrustes(&columns, &mut distances, None).unwrap();
//! assert!(distances[0] < 1e-6);
//! ```
//!
//! File: rust/shapes.rs
//! Author: Ash Vardanian
//! Date: March 8, 2026

use core::{alloc::Layout, ffi::c_void, marker::PhantomData, ptr::null_mut};

#[cfg(feature = "parallel")]
use forkunion as fu;

use crate::{
    capabilities::{Capabilities, Scope, StatusCode, Stream, nk_capability_t, nk_size_t, nk_status_t},
    tensor::{Allocator, DEFAULT_ALIGNMENT, Error, Global, PackedBuffer, check_len},
    types::{StorageElement, f16},
};

#[cfg(feature = "parallel")]
use crate::capabilities::WorkerStatus;

/// The scratch a shape verb accepts: `smallest_bytes`, any size from `fastest_bytes` up, and, when
/// `bytes_per_slot` is not 0, every size between them. Allocating `fastest_bytes` runs at full
/// speed.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Workspace {
    /// The default to allocate; 0 when the call never takes scratch.
    pub fastest_bytes: usize,
    /// The least accepted; 0 when a slower path runs without scratch.
    pub smallest_bytes: usize,
    /// Bytes per additional unit of concurrent work, or 0 for fixed scratch sizes.
    pub bytes_per_slot: usize,
}

// region: FFI

#[link(name = "numkong")]
unsafe extern "C" {
    fn nk_shapes_pack_size_f16_best(
        points: nk_size_t,
        capabilities: nk_capability_t,
        bytes: *mut nk_size_t,
    ) -> nk_status_t;
    fn nk_shapes_pack_size_f32_best(
        points: nk_size_t,
        capabilities: nk_capability_t,
        bytes: *mut nk_size_t,
    ) -> nk_status_t;
    fn nk_shapes_pack_f16_best(
        points: *const f16,
        count: nk_size_t,
        packed: *mut u8,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_pack_f32_best(
        points: *const f32,
        count: nk_size_t,
        packed: *mut u8,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_pack_normalized_f16_best(
        points: *const f16,
        count: nk_size_t,
        packed: *mut u8,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_pack_normalized_f32_best(
        points: *const f32,
        count: nk_size_t,
        packed: *mut u8,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_packed_shape_f16_best(
        packed: *const u8,
        points: *mut nk_size_t,
        centroid: *mut f32,
        frame: *mut f32,
        scale: *mut f32,
        spreads: *mut f32,
        max_radius: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_packed_shape_f32_best(
        packed: *const u8,
        points: *mut nk_size_t,
        centroid: *mut f64,
        frame: *mut f64,
        scale: *mut f64,
        spreads: *mut f64,
        max_radius: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_unpack_f16_best(
        packed: *const u8,
        points: *mut f16,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_unpack_f32_best(
        packed: *const u8,
        points: *mut f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_rmsds_packed_f16_best(
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f32,
        results_stride: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_rmsds_packed_f32_best(
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f64,
        results_stride: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_hausdorffs_packed_f16_best(
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f32,
        results_stride: nk_size_t,
        rotations: *mut f32,
        limit: *const f32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_hausdorffs_packed_f32_best(
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f64,
        results_stride: nk_size_t,
        rotations: *mut f32,
        limit: *const f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_chamfers_packed_f16_best(
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f32,
        results_stride: nk_size_t,
        rotations: *mut f32,
        limit: *const f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_chamfers_packed_f32_best(
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f64,
        results_stride: nk_size_t,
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
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f32,
        results_stride: nk_size_t,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_wassersteinprocrustes_packed_f32_best(
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f64,
        results_stride: nk_size_t,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_gromovwassersteins_packed_f16_best(
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f32,
        results_stride: nk_size_t,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_gromovwassersteins_packed_f32_best(
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f64,
        results_stride: nk_size_t,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_warpingprocrustes_packed_f16_best(
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f32,
        results_stride: nk_size_t,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_warpingprocrustes_packed_f32_best(
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f64,
        results_stride: nk_size_t,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_shapes_pack_size_f64_best(
        points: nk_size_t,
        capabilities: nk_capability_t,
        bytes: *mut nk_size_t,
    ) -> nk_status_t;
    fn nk_shapes_pack_f64_best(
        points: *const f64,
        count: nk_size_t,
        packed: *mut u8,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_pack_normalized_f64_best(
        points: *const f64,
        count: nk_size_t,
        packed: *mut u8,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_packed_shape_f64_best(
        packed: *const u8,
        points: *mut nk_size_t,
        centroid: *mut f64,
        frame: *mut f64,
        scale: *mut f64,
        spreads: *mut f64,
        max_radius: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_shapes_unpack_f64_best(
        packed: *const u8,
        points: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_rmsds_packed_f64_best(
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f64,
        results_stride: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_hausdorffs_packed_f64_best(
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f64,
        results_stride: nk_size_t,
        rotations: *mut f32,
        limit: *const f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_chamfers_packed_f64_best(
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f64,
        results_stride: nk_size_t,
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
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f64,
        results_stride: nk_size_t,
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
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f64,
        results_stride: nk_size_t,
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
        a_packed: *const *const u8,
        rows: nk_size_t,
        b_packed: *const *const u8,
        columns: nk_size_t,
        row_points: nk_size_t,
        column_points: nk_size_t,
        results: *mut f64,
        results_stride: nk_size_t,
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

    /// Returns the bytes a pack of `points` points takes.
    fn shapes_pack_size(points: usize) -> Result<usize, Error>;

    /// Packs one cloud: centers it and rotates it onto its principal axes.
    ///
    /// # Safety
    /// `packed` must have `shapes_pack_size(points.len())` writable bytes on an
    /// `nk_default_alignment_k` boundary.
    unsafe fn shapes_pack(points: &[[Self; 3]], packed: *mut u8) -> Result<(), Error>;

    /// Packs one cloud like [`Shapes::shapes_pack`], also dividing it by its RMS distance from the
    /// centroid, which the pack keeps as its scale, or by 1 when the cloud has no spread.
    ///
    /// # Safety
    /// The contract of [`Shapes::shapes_pack`].
    unsafe fn shapes_pack_normalized(points: &[[Self; 3]], packed: *mut u8) -> Result<(), Error>;

    /// Reads the pose and bounds of a pack into every non-null output: its number of points, its
    /// mean input point, the unit quaternion (x, y, z, w) rotating the centered cloud onto its
    /// principal axes, what the rotated cloud was divided by, the descending eigenvalues of the
    /// packed points' second moments, and the largest packed point norm.
    ///
    /// # Safety
    /// `packed` must point to a pack of `Self`, and the non-null outputs must hold 1, 3, 4, 1, 3
    /// and 1 writable values in that order.
    unsafe fn shapes_packed_shape(
        packed: *const u8,
        points: *mut usize,
        centroid: *mut Self::Distance,
        frame: *mut Self::Distance,
        scale: *mut Self::Distance,
        spreads: *mut Self::Distance,
        max_radius: *mut Self::Distance,
    ) -> Result<(), Error>;

    /// Writes the cloud of a pack back interleaved, in its original pose and scale, within one
    /// rounding to `Self`.
    ///
    /// # Safety
    /// `packed` must point to a pack of `Self`, and `points` must hold as many writable points as
    /// it packed.
    unsafe fn shapes_unpack(packed: *const u8, points: *mut [Self; 3]) -> Result<(), Error>;

    /// The limit that scores every pair exactly.
    const UNBOUNDED: Self::Distance;

    /// Superposed RMSDs between every row cloud and every column cloud of equally many points.
    ///
    /// # Safety
    /// - `a_packed` and `b_packed` must hold `rows` and `columns` pointers to packs of `Self`, of
    ///   up to `row_points` and `column_points` points
    /// - `results` must hold `rows` rows of `columns` distances, `results_stride` bytes apart
    /// - `stream` must be null or a live stream of the group `capabilities` name, null on the CPU,
    ///   and on a GPU everything above must stay alive and untouched until that stream joins
    unsafe fn rmsds_packed(
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut Self::Distance,
        results_stride: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error>;

    /// Hausdorff distances between every row cloud and every column cloud.
    ///
    /// # Safety
    /// The contract of [`Shapes::rmsds_packed`], plus `rotations` must be null or hold
    /// `rows × columns × 9` writable values.
    unsafe fn hausdorffs_packed(
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut Self::Distance,
        results_stride: usize,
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
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut Self::Distance,
        results_stride: usize,
        rotations: *mut f32,
        limit: Self::Distance,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error>;

    /// Reports the scratch Chamfer accepts between clouds of up to `row_points` and `column_points`
    /// points on the device of `stream`, all zero when it never takes any.
    fn chamfers_packed_workspace(row_points: usize, column_points: usize, stream: &Stream) -> Result<Workspace, Error>;

    /// Reports the scratch Wasserstein-Procrustes accepts between clouds of up to `row_points` and
    /// `column_points` points on the device of `stream`.
    fn wassersteinprocrustes_packed_workspace(
        row_points: usize,
        column_points: usize,
        stream: &Stream,
    ) -> Result<Workspace, Error>;

    /// Wasserstein-Procrustes distances between every row cloud and every column cloud.
    ///
    /// # Safety
    /// The contract of [`Shapes::chamfers_packed`], plus `workspace` must have `workspace_bytes`
    /// writable bytes on an `nk_default_alignment_k` boundary.
    unsafe fn wassersteinprocrustes_packed(
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut Self::Distance,
        results_stride: usize,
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
        stream: &Stream,
    ) -> Result<Workspace, Error>;

    /// Gromov-Wasserstein distances between every row cloud and every column cloud.
    ///
    /// # Safety
    /// The contract of [`Shapes::wassersteinprocrustes_packed`].
    unsafe fn gromovwassersteins_packed(
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut Self::Distance,
        results_stride: usize,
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
        stream: &Stream,
    ) -> Result<Workspace, Error>;

    /// Warping-Procrustes distances between every row chain and every column chain.
    ///
    /// # Safety
    /// The contract of [`Shapes::wassersteinprocrustes_packed`].
    unsafe fn warpingprocrustes_packed(
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut Self::Distance,
        results_stride: usize,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error>;
}

// endregion: Shapes trait

// region: Shapes impls

impl Shapes for f16 {
    type Distance = f32;

    fn shapes_pack_size(points: usize) -> Result<usize, Error> {
        let mut bytes = 0;
        unsafe { nk_shapes_pack_size_f16_best(points, Capabilities::CPUS.bits(), &mut bytes) }.check()?;
        Ok(bytes)
    }

    unsafe fn shapes_pack(points: &[[Self; 3]], packed: *mut u8) -> Result<(), Error> {
        unsafe {
            nk_shapes_pack_f16_best(points.as_ptr().cast(), points.len(), packed, Capabilities::CPUS.bits(), null_mut())
                .check()
        }
    }

    unsafe fn shapes_pack_normalized(points: &[[Self; 3]], packed: *mut u8) -> Result<(), Error> {
        unsafe {
            nk_shapes_pack_normalized_f16_best(
                points.as_ptr().cast(),
                points.len(),
                packed,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
            .check()
        }
    }

    unsafe fn shapes_packed_shape(
        packed: *const u8,
        points: *mut usize,
        centroid: *mut f32,
        frame: *mut f32,
        scale: *mut f32,
        spreads: *mut f32,
        max_radius: *mut f32,
    ) -> Result<(), Error> {
        unsafe {
            nk_shapes_packed_shape_f16_best(
                packed,
                points,
                centroid,
                frame,
                scale,
                spreads,
                max_radius,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
            .check()
        }
    }

    unsafe fn shapes_unpack(packed: *const u8, points: *mut [Self; 3]) -> Result<(), Error> {
        unsafe { nk_shapes_unpack_f16_best(packed, points.cast(), Capabilities::CPUS.bits(), null_mut()).check() }
    }

    const UNBOUNDED: f32 = f32::INFINITY;

    unsafe fn rmsds_packed(
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f32,
        results_stride: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_rmsds_packed_f16_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn hausdorffs_packed(
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f32,
        results_stride: usize,
        rotations: *mut f32,
        limit: f32,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_hausdorffs_packed_f16_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
                rotations,
                &limit,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    fn chamfers_packed_workspace(row_points: usize, column_points: usize, stream: &Stream) -> Result<Workspace, Error> {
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
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f32,
        results_stride: usize,
        rotations: *mut f32,
        limit: f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_chamfers_packed_f16_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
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
        stream: &Stream,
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
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f32,
        results_stride: usize,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_wassersteinprocrustes_packed_f16_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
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
        stream: &Stream,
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
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f32,
        results_stride: usize,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_gromovwassersteins_packed_f16_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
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
        stream: &Stream,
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
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f32,
        results_stride: usize,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_warpingprocrustes_packed_f16_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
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

    fn shapes_pack_size(points: usize) -> Result<usize, Error> {
        let mut bytes = 0;
        unsafe { nk_shapes_pack_size_f32_best(points, Capabilities::CPUS.bits(), &mut bytes) }.check()?;
        Ok(bytes)
    }

    unsafe fn shapes_pack(points: &[[Self; 3]], packed: *mut u8) -> Result<(), Error> {
        unsafe {
            nk_shapes_pack_f32_best(points.as_ptr().cast(), points.len(), packed, Capabilities::CPUS.bits(), null_mut())
                .check()
        }
    }

    unsafe fn shapes_pack_normalized(points: &[[Self; 3]], packed: *mut u8) -> Result<(), Error> {
        unsafe {
            nk_shapes_pack_normalized_f32_best(
                points.as_ptr().cast(),
                points.len(),
                packed,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
            .check()
        }
    }

    unsafe fn shapes_packed_shape(
        packed: *const u8,
        points: *mut usize,
        centroid: *mut f64,
        frame: *mut f64,
        scale: *mut f64,
        spreads: *mut f64,
        max_radius: *mut f64,
    ) -> Result<(), Error> {
        unsafe {
            nk_shapes_packed_shape_f32_best(
                packed,
                points,
                centroid,
                frame,
                scale,
                spreads,
                max_radius,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
            .check()
        }
    }

    unsafe fn shapes_unpack(packed: *const u8, points: *mut [Self; 3]) -> Result<(), Error> {
        unsafe { nk_shapes_unpack_f32_best(packed, points.cast(), Capabilities::CPUS.bits(), null_mut()).check() }
    }

    const UNBOUNDED: f64 = f64::INFINITY;

    unsafe fn rmsds_packed(
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f64,
        results_stride: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_rmsds_packed_f32_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn hausdorffs_packed(
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f64,
        results_stride: usize,
        rotations: *mut f32,
        limit: f64,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_hausdorffs_packed_f32_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
                rotations,
                &limit,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    fn chamfers_packed_workspace(row_points: usize, column_points: usize, stream: &Stream) -> Result<Workspace, Error> {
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
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f64,
        results_stride: usize,
        rotations: *mut f32,
        limit: f64,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_chamfers_packed_f32_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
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
        stream: &Stream,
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
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f64,
        results_stride: usize,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_wassersteinprocrustes_packed_f32_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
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
        stream: &Stream,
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
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f64,
        results_stride: usize,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_gromovwassersteins_packed_f32_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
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
        stream: &Stream,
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
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f64,
        results_stride: usize,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_warpingprocrustes_packed_f32_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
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

    fn shapes_pack_size(points: usize) -> Result<usize, Error> {
        let mut bytes = 0;
        unsafe { nk_shapes_pack_size_f64_best(points, Capabilities::CPUS.bits(), &mut bytes) }.check()?;
        Ok(bytes)
    }

    unsafe fn shapes_pack(points: &[[Self; 3]], packed: *mut u8) -> Result<(), Error> {
        unsafe {
            nk_shapes_pack_f64_best(points.as_ptr().cast(), points.len(), packed, Capabilities::CPUS.bits(), null_mut())
                .check()
        }
    }

    unsafe fn shapes_pack_normalized(points: &[[Self; 3]], packed: *mut u8) -> Result<(), Error> {
        unsafe {
            nk_shapes_pack_normalized_f64_best(
                points.as_ptr().cast(),
                points.len(),
                packed,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
            .check()
        }
    }

    unsafe fn shapes_packed_shape(
        packed: *const u8,
        points: *mut usize,
        centroid: *mut f64,
        frame: *mut f64,
        scale: *mut f64,
        spreads: *mut f64,
        max_radius: *mut f64,
    ) -> Result<(), Error> {
        unsafe {
            nk_shapes_packed_shape_f64_best(
                packed,
                points,
                centroid,
                frame,
                scale,
                spreads,
                max_radius,
                Capabilities::CPUS.bits(),
                null_mut(),
            )
            .check()
        }
    }

    unsafe fn shapes_unpack(packed: *const u8, points: *mut [Self; 3]) -> Result<(), Error> {
        unsafe { nk_shapes_unpack_f64_best(packed, points.cast(), Capabilities::CPUS.bits(), null_mut()).check() }
    }

    const UNBOUNDED: f64 = f64::INFINITY;

    unsafe fn rmsds_packed(
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f64,
        results_stride: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_rmsds_packed_f64_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn hausdorffs_packed(
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f64,
        results_stride: usize,
        rotations: *mut f32,
        limit: f64,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_hausdorffs_packed_f64_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
                rotations,
                &limit,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    fn chamfers_packed_workspace(row_points: usize, column_points: usize, stream: &Stream) -> Result<Workspace, Error> {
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
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f64,
        results_stride: usize,
        rotations: *mut f32,
        limit: f64,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_chamfers_packed_f64_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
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
        stream: &Stream,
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
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f64,
        results_stride: usize,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_wassersteinprocrustes_packed_f64_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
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
        stream: &Stream,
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
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f64,
        results_stride: usize,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_gromovwassersteins_packed_f64_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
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
        stream: &Stream,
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
        a_packed: *const *const u8,
        rows: usize,
        b_packed: *const *const u8,
        columns: usize,
        row_points: usize,
        column_points: usize,
        results: *mut f64,
        results_stride: usize,
        rotations: *mut f32,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(), Error> {
        unsafe {
            nk_warpingprocrustes_packed_f64_best(
                a_packed,
                rows,
                b_packed,
                columns,
                row_points,
                column_points,
                results,
                results_stride,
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

/// Point clouds packed one by one onto their principal axes, scored as rows against the columns
/// of another set.
///
/// One allocation holds the pointer to every pack, as the kernels take them, then the packs.
#[derive(Debug)]
pub struct ShapesPackedMatrix<Scalar: Shapes, Alloc: Allocator = Global> {
    buffer: PackedBuffer<Alloc>,
    clouds: usize,
    largest: usize,
    _marker: PhantomData<Scalar>,
}

// Safety: the pointers only reach into the buffer this value owns
unsafe impl<Scalar: Shapes + Send, Alloc: Allocator + Send> Send for ShapesPackedMatrix<Scalar, Alloc> {}
unsafe impl<Scalar: Shapes + Sync, Alloc: Allocator + Sync> Sync for ShapesPackedMatrix<Scalar, Alloc> {}

impl<Scalar: Shapes, Alloc: Allocator> ShapesPackedMatrix<Scalar, Alloc> {
    /// Packs every cloud of `clouds`, of any sizes, using a custom allocator.
    pub fn new_in(clouds: &[&[[Scalar; 3]]], alloc: Alloc) -> Result<Self, Error> {
        Self::pack_in(clouds, alloc, Scalar::shapes_pack)
    }

    /// Packs every cloud of `clouds` like [`new_in`](Self::new_in), each divided by its RMS
    /// distance from the centroid, so every kind compares shapes regardless of size.
    pub fn new_normalized_in(clouds: &[&[[Scalar; 3]]], alloc: Alloc) -> Result<Self, Error> {
        Self::pack_in(clouds, alloc, Scalar::shapes_pack_normalized)
    }

    fn pack_in(
        clouds: &[&[[Scalar; 3]]],
        alloc: Alloc,
        pack_cloud: unsafe fn(&[[Scalar; 3]], *mut u8) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let packed = Self::allocate_in(clouds, alloc)?;
        for (cloud, &pack) in clouds.iter().zip(packed.packs()) {
            unsafe { pack_cloud(cloud, pack.cast_mut()) }?;
        }
        Ok(packed)
    }

    /// Allocates the pointers and the packs of `clouds`, every pointer aimed at its pack and every
    /// pack left for the caller to fill.
    fn allocate_in(clouds: &[&[[Scalar; 3]]], alloc: Alloc) -> Result<Self, Error> {
        let pointers_bytes = clouds.len() * core::mem::size_of::<*const u8>();
        let mut total_bytes = pointers_bytes.next_multiple_of(DEFAULT_ALIGNMENT);
        let mut largest = 0;
        for cloud in clouds {
            largest = largest.max(cloud.len());
            total_bytes = total_bytes
                .checked_add(Scalar::shapes_pack_size(cloud.len())?.next_multiple_of(DEFAULT_ALIGNMENT))
                .ok_or(Error::AllocationFailed)?;
        }
        let mut buffer = PackedBuffer::empty_in(alloc);
        let base = buffer.reset_for_pack(total_bytes)?;
        let mut offset = pointers_bytes.next_multiple_of(DEFAULT_ALIGNMENT);
        for (index, cloud) in clouds.iter().enumerate() {
            unsafe { base.cast::<*const u8>().add(index).write(base.add(offset)) };
            offset += Scalar::shapes_pack_size(cloud.len())?.next_multiple_of(DEFAULT_ALIGNMENT);
        }
        Ok(Self { buffer, clouds: clouds.len(), largest, _marker: PhantomData })
    }

    /// Returns a reference to the allocator.
    pub fn allocator(&self) -> &Alloc {
        self.buffer.allocator()
    }

    /// Number of packed clouds.
    pub fn clouds(&self) -> usize {
        self.clouds
    }

    /// The most points any packed cloud holds, which sizes the workspace of every packed verb, as
    /// the `row_points` or `column_points` of [`Shapes::chamfers_packed_workspace`].
    pub fn largest_cloud_points(&self) -> usize {
        self.largest
    }

    /// Total points across the packed clouds.
    pub fn points(&self) -> usize {
        (0..self.clouds).map(|index| self.cloud_points(index).unwrap_or(0)).sum()
    }

    /// Returns the shape __\[clouds,points\]__, the clouds and their total points.
    pub fn shape(&self) -> (usize, usize) {
        (self.clouds, self.points())
    }

    /// Bytes one packed cloud of `points` points takes, to size a buffer without packing.
    pub fn pack_size(points: usize) -> Result<usize, Error> {
        Scalar::shapes_pack_size(points)
    }

    /// The pointer to every pack, as the `nk_*_packed_*` shape kernels take them.
    pub fn packs(&self) -> &[*const u8] {
        match self.clouds {
            0 => &[],
            clouds => unsafe { core::slice::from_raw_parts(self.buffer.as_ptr().cast::<*const u8>(), clouds) },
        }
    }

    fn pack(&self, index: usize) -> Result<*const u8, Error> {
        self.packs().get(index).copied().ok_or(Error::IndexOutOfBounds { index, size: self.clouds })
    }

    /// Number of points in cloud `index`.
    pub fn cloud_points(&self, index: usize) -> Result<usize, Error> {
        let (pack, mut points, none) = (self.pack(index)?, 0, null_mut());
        unsafe { Scalar::shapes_packed_shape(pack, &mut points, none, none, none, none, none) }?;
        Ok(points)
    }

    /// Mean input point of cloud `index`.
    pub fn centroid(&self, index: usize) -> Result<[Scalar::Distance; 3], Error> {
        let (pack, mut centroid, none) = (self.pack(index)?, [Scalar::Distance::default(); 3], null_mut());
        unsafe { Scalar::shapes_packed_shape(pack, null_mut(), centroid.as_mut_ptr(), none, none, none, none) }?;
        Ok(centroid)
    }

    /// Unit quaternion (x, y, z, w) rotating centered cloud `index` onto its principal axes.
    pub fn frame(&self, index: usize) -> Result<[Scalar::Distance; 4], Error> {
        let (pack, mut frame, none) = (self.pack(index)?, [Scalar::Distance::default(); 4], null_mut());
        unsafe { Scalar::shapes_packed_shape(pack, null_mut(), none, frame.as_mut_ptr(), none, none, none) }?;
        Ok(frame)
    }

    /// What rotated cloud `index` was divided by: its RMS distance from the centroid for normalized
    /// packs, and 1 otherwise.
    pub fn scale(&self, index: usize) -> Result<Scalar::Distance, Error> {
        let (pack, mut scale, none) = (self.pack(index)?, Scalar::Distance::default(), null_mut());
        unsafe { Scalar::shapes_packed_shape(pack, null_mut(), none, none, &mut scale, none, none) }?;
        Ok(scale)
    }

    /// Descending eigenvalues of the second moments of packed cloud `index`.
    pub fn spreads(&self, index: usize) -> Result<[Scalar::Distance; 3], Error> {
        let (pack, mut spreads, none) = (self.pack(index)?, [Scalar::Distance::default(); 3], null_mut());
        unsafe { Scalar::shapes_packed_shape(pack, null_mut(), none, none, none, spreads.as_mut_ptr(), none) }?;
        Ok(spreads)
    }

    /// Largest packed point norm of cloud `index`.
    pub fn max_radius(&self, index: usize) -> Result<Scalar::Distance, Error> {
        let (pack, mut max_radius, none) = (self.pack(index)?, Scalar::Distance::default(), null_mut());
        unsafe { Scalar::shapes_packed_shape(pack, null_mut(), none, none, none, none, &mut max_radius) }?;
        Ok(max_radius)
    }

    /// Writes cloud `index` into `out` as it was packed: interleaved, in its original pose and
    /// scale, within one rounding to `Scalar`.
    ///
    /// Returns `Err` if `index` is out of range or `out` does not hold
    /// [`cloud_points`](Self::cloud_points) points.
    pub fn unpack(&self, index: usize, out: &mut [[Scalar; 3]]) -> Result<(), Error> {
        check_len(self.cloud_points(index)?, out.len())?;
        unsafe { Scalar::shapes_unpack(self.pack(index)?, out.as_mut_ptr()) }
    }

    /// Superposed RMSDs from every cloud of `self` to every cloud of `columns`, each holding the
    /// same number of points, point i matching point i under the best rotation.
    pub fn rmsds<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
    ) -> Result<(), Error> {
        let (results_stride, _) = check_outputs(self.clouds, columns.clouds, results, None)?;
        unsafe {
            Scalar::rmsds_packed(
                self.packs().as_ptr(),
                self.clouds,
                columns.packs().as_ptr(),
                columns.clouds,
                self.largest,
                columns.largest,
                results.as_mut_ptr(),
                results_stride,
                Capabilities::CPUS,
                null_mut(),
            )
        }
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
    pub fn hausdorffs<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
        limit: Scalar::Distance,
    ) -> Result<(), Error> {
        let (results_stride, rotations) = check_outputs(self.clouds, columns.clouds, results, rotations)?;
        unsafe {
            Scalar::hausdorffs_packed(
                self.packs().as_ptr(),
                self.clouds,
                columns.packs().as_ptr(),
                columns.clouds,
                self.largest,
                columns.largest,
                results.as_mut_ptr(),
                results_stride,
                rotations,
                limit,
                Capabilities::CPUS,
                null_mut(),
            )
        }
    }

    /// Chamfer distances from every cloud of `self` to every cloud of `columns`, the best of the 8
    /// sign flips of the principal axes, with the outputs and conventions of
    /// [`hausdorffs`](Self::hausdorffs).
    pub fn chamfers<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
        limit: Scalar::Distance,
    ) -> Result<(), Error> {
        let (results_stride, rotations) = check_outputs(self.clouds, columns.clouds, results, rotations)?;
        let workspace_bytes =
            Scalar::chamfers_packed_workspace(self.largest, columns.largest, &Stream::default(Capabilities::CPUS))?
                .fastest_bytes;
        with_workspace(self.allocator(), workspace_bytes, |workspace| unsafe {
            Scalar::chamfers_packed(
                self.packs().as_ptr(),
                self.clouds,
                columns.packs().as_ptr(),
                columns.clouds,
                self.largest,
                columns.largest,
                results.as_mut_ptr(),
                results_stride,
                rotations,
                limit,
                workspace,
                workspace_bytes,
                Capabilities::CPUS,
                null_mut(),
            )
        })
    }

    /// Wasserstein-Procrustes distances from every cloud of `self` to every cloud of `columns`:
    /// the RMSD of the exact optimal transport plan between uniform weights, after the rotation or
    /// reflection minimizing it.
    ///
    /// The workspace comes from `self`'s allocator for the call. Outputs and conventions match
    /// [`hausdorffs`](Self::hausdorffs).
    pub fn wassersteinprocrustes<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
    ) -> Result<(), Error> {
        let (results_stride, rotations) = check_outputs(self.clouds, columns.clouds, results, rotations)?;
        let workspace_bytes = Scalar::wassersteinprocrustes_packed_workspace(
            self.largest,
            columns.largest,
            &Stream::default(Capabilities::CPUS),
        )?
        .fastest_bytes;
        with_workspace(self.allocator(), workspace_bytes, |workspace| unsafe {
            Scalar::wassersteinprocrustes_packed(
                self.packs().as_ptr(),
                self.clouds,
                columns.packs().as_ptr(),
                columns.clouds,
                self.largest,
                columns.largest,
                results.as_mut_ptr(),
                results_stride,
                rotations,
                workspace,
                workspace_bytes,
                Capabilities::CPUS,
                null_mut(),
            )
        })
    }

    /// Gromov-Wasserstein distances from every cloud of `self` to every cloud of `columns`: the
    /// transport distance between the clouds' own distance matrices, under the best plan found from
    /// the Wasserstein-Procrustes plans and the product plan.
    ///
    /// The workspace comes from `self`'s allocator for the call. Outputs and conventions match
    /// [`hausdorffs`](Self::hausdorffs).
    pub fn gromovwassersteins<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
    ) -> Result<(), Error> {
        let (results_stride, rotations) = check_outputs(self.clouds, columns.clouds, results, rotations)?;
        let workspace_bytes = Scalar::gromovwassersteins_packed_workspace(
            self.largest,
            columns.largest,
            &Stream::default(Capabilities::CPUS),
        )?
        .fastest_bytes;
        with_workspace(self.allocator(), workspace_bytes, |workspace| unsafe {
            Scalar::gromovwassersteins_packed(
                self.packs().as_ptr(),
                self.clouds,
                columns.packs().as_ptr(),
                columns.clouds,
                self.largest,
                columns.largest,
                results.as_mut_ptr(),
                results_stride,
                rotations,
                workspace,
                workspace_bytes,
                Capabilities::CPUS,
                null_mut(),
            )
        })
    }

    /// Warping-Procrustes distances from every chain of `self` to every chain of `columns`: the
    /// root of the least squared residual along an anchored warping path after the best proper
    /// rigid fit, symmetric in its sides.
    ///
    /// The workspace comes from `self`'s allocator for the call. Outputs and conventions match
    /// [`hausdorffs`](Self::hausdorffs).
    pub fn warpingprocrustes<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
    ) -> Result<(), Error> {
        let (results_stride, rotations) = check_outputs(self.clouds, columns.clouds, results, rotations)?;
        let workspace_bytes = Scalar::warpingprocrustes_packed_workspace(
            self.largest,
            columns.largest,
            &Stream::default(Capabilities::CPUS),
        )?
        .fastest_bytes;
        with_workspace(self.allocator(), workspace_bytes, |workspace| unsafe {
            Scalar::warpingprocrustes_packed(
                self.packs().as_ptr(),
                self.clouds,
                columns.packs().as_ptr(),
                columns.clouds,
                self.largest,
                columns.largest,
                results.as_mut_ptr(),
                results_stride,
                rotations,
                workspace,
                workspace_bytes,
                Capabilities::CPUS,
                null_mut(),
            )
        })
    }

    /// [`rmsds`](Self::rmsds) queued on the stream of `scope`, with its capabilities.
    ///
    /// On a GPU the packs of both sets, `results`, `rotations` and `workspace` must lie in memory
    /// the device reaches, like blocks of a [`UnifiedAllocator`](crate::UnifiedAllocator), or the
    /// runtime's check refuses them with [`Status::DeviceMemoryMismatch`](crate::Status).
    pub fn rmsds_on<'scope, OtherAlloc: Allocator>(
        &'scope self,
        scope: &'scope Scope<'scope, '_>,
        columns: &'scope ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &'scope mut [Scalar::Distance],
    ) -> Result<(), Error> {
        let (results_stride, _) = check_outputs(self.clouds, columns.clouds, results, None)?;
        let stream = scope.stream();
        unsafe {
            Scalar::rmsds_packed(
                self.packs().as_ptr(),
                self.clouds,
                columns.packs().as_ptr(),
                columns.clouds,
                self.largest,
                columns.largest,
                results.as_mut_ptr(),
                results_stride,
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }

    /// [`hausdorffs`](Self::hausdorffs) queued on the stream of `scope`, as in
    /// [`rmsds_on`](Self::rmsds_on).
    pub fn hausdorffs_on<'scope, OtherAlloc: Allocator>(
        &'scope self,
        scope: &'scope Scope<'scope, '_>,
        columns: &'scope ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &'scope mut [Scalar::Distance],
        rotations: Option<&'scope mut [[f32; 9]]>,
        limit: Scalar::Distance,
    ) -> Result<(), Error> {
        let (results_stride, rotations) = check_outputs(self.clouds, columns.clouds, results, rotations)?;
        let stream = scope.stream();
        unsafe {
            Scalar::hausdorffs_packed(
                self.packs().as_ptr(),
                self.clouds,
                columns.packs().as_ptr(),
                columns.clouds,
                self.largest,
                columns.largest,
                results.as_mut_ptr(),
                results_stride,
                rotations,
                limit,
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }

    /// [`chamfers`](Self::chamfers) queued on the stream of `scope`, as in
    /// [`rmsds_on`](Self::rmsds_on), in the caller's `workspace` of a size the [`Workspace`] of
    /// [`Shapes::chamfers_packed_workspace`] accepts on that stream.
    pub fn chamfers_on<'scope, OtherAlloc: Allocator>(
        &'scope self,
        scope: &'scope Scope<'scope, '_>,
        columns: &'scope ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &'scope mut [Scalar::Distance],
        rotations: Option<&'scope mut [[f32; 9]]>,
        limit: Scalar::Distance,
        workspace: &'scope mut [u8],
    ) -> Result<(), Error> {
        let (results_stride, rotations) = check_outputs(self.clouds, columns.clouds, results, rotations)?;
        let stream = scope.stream();
        unsafe {
            Scalar::chamfers_packed(
                self.packs().as_ptr(),
                self.clouds,
                columns.packs().as_ptr(),
                columns.clouds,
                self.largest,
                columns.largest,
                results.as_mut_ptr(),
                results_stride,
                rotations,
                limit,
                workspace.as_mut_ptr(),
                workspace.len(),
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }

    /// [`wassersteinprocrustes`](Self::wassersteinprocrustes) queued on the stream of `scope`, as
    /// in [`chamfers_on`](Self::chamfers_on), with a `workspace` on an `nk_default_alignment_k`
    /// boundary of a size [`Shapes::wassersteinprocrustes_packed_workspace`] accepts.
    pub fn wassersteinprocrustes_on<'scope, OtherAlloc: Allocator>(
        &'scope self,
        scope: &'scope Scope<'scope, '_>,
        columns: &'scope ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &'scope mut [Scalar::Distance],
        rotations: Option<&'scope mut [[f32; 9]]>,
        workspace: &'scope mut [u8],
    ) -> Result<(), Error> {
        let (results_stride, rotations) = check_outputs(self.clouds, columns.clouds, results, rotations)?;
        let stream = scope.stream();
        unsafe {
            Scalar::wassersteinprocrustes_packed(
                self.packs().as_ptr(),
                self.clouds,
                columns.packs().as_ptr(),
                columns.clouds,
                self.largest,
                columns.largest,
                results.as_mut_ptr(),
                results_stride,
                rotations,
                workspace.as_mut_ptr(),
                workspace.len(),
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }

    /// [`gromovwassersteins`](Self::gromovwassersteins) queued on the stream of `scope`, as in
    /// [`wassersteinprocrustes_on`](Self::wassersteinprocrustes_on), with a `workspace` of a size
    /// [`Shapes::gromovwassersteins_packed_workspace`] accepts.
    pub fn gromovwassersteins_on<'scope, OtherAlloc: Allocator>(
        &'scope self,
        scope: &'scope Scope<'scope, '_>,
        columns: &'scope ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &'scope mut [Scalar::Distance],
        rotations: Option<&'scope mut [[f32; 9]]>,
        workspace: &'scope mut [u8],
    ) -> Result<(), Error> {
        let (results_stride, rotations) = check_outputs(self.clouds, columns.clouds, results, rotations)?;
        let stream = scope.stream();
        unsafe {
            Scalar::gromovwassersteins_packed(
                self.packs().as_ptr(),
                self.clouds,
                columns.packs().as_ptr(),
                columns.clouds,
                self.largest,
                columns.largest,
                results.as_mut_ptr(),
                results_stride,
                rotations,
                workspace.as_mut_ptr(),
                workspace.len(),
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }

    /// [`warpingprocrustes`](Self::warpingprocrustes) queued on the stream of `scope`, as in
    /// [`wassersteinprocrustes_on`](Self::wassersteinprocrustes_on), with a `workspace` of a size
    /// [`Shapes::warpingprocrustes_packed_workspace`] accepts.
    pub fn warpingprocrustes_on<'scope, OtherAlloc: Allocator>(
        &'scope self,
        scope: &'scope Scope<'scope, '_>,
        columns: &'scope ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &'scope mut [Scalar::Distance],
        rotations: Option<&'scope mut [[f32; 9]]>,
        workspace: &'scope mut [u8],
    ) -> Result<(), Error> {
        let (results_stride, rotations) = check_outputs(self.clouds, columns.clouds, results, rotations)?;
        let stream = scope.stream();
        unsafe {
            Scalar::warpingprocrustes_packed(
                self.packs().as_ptr(),
                self.clouds,
                columns.packs().as_ptr(),
                columns.clouds,
                self.largest,
                columns.largest,
                results.as_mut_ptr(),
                results_stride,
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
    /// Packs every cloud of `clouds`, of any sizes, using the global allocator.
    pub fn new(clouds: &[&[[Scalar; 3]]]) -> Result<Self, Error> {
        Self::new_in(clouds, Global)
    }

    /// Packs every cloud of `clouds` normalized, using the global allocator.
    pub fn new_normalized(clouds: &[&[[Scalar; 3]]]) -> Result<Self, Error> {
        Self::new_normalized_in(clouds, Global)
    }
}

#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
impl<Scalar: Shapes + Sync, Alloc: Allocator> ShapesPackedMatrix<Scalar, Alloc> {
    /// Packs every cloud of `clouds` like [`new_in`](Self::new_in), the clouds split across `pool`.
    pub fn new_parallel_in(clouds: &[&[[Scalar; 3]]], alloc: Alloc, pool: &mut fu::ThreadPool) -> Result<Self, Error> {
        Self::pack_parallel_in(clouds, alloc, Scalar::shapes_pack, pool)
    }

    /// Packs every cloud of `clouds` like [`new_normalized_in`](Self::new_normalized_in), the
    /// clouds split across `pool`.
    pub fn new_normalized_parallel_in(
        clouds: &[&[[Scalar; 3]]],
        alloc: Alloc,
        pool: &mut fu::ThreadPool,
    ) -> Result<Self, Error> {
        Self::pack_parallel_in(clouds, alloc, Scalar::shapes_pack_normalized, pool)
    }

    fn pack_parallel_in(
        clouds: &[&[[Scalar; 3]]],
        alloc: Alloc,
        pack_cloud: unsafe fn(&[[Scalar; 3]], *mut u8) -> Result<(), Error>,
        pool: &mut fu::ThreadPool,
    ) -> Result<Self, Error> {
        let packed = Self::allocate_in(clouds, alloc)?;
        let packs = fu::SyncConstPtr::new(packed.packs().as_ptr());
        let failure = WorkerStatus::default();
        let failure = &failure;
        failure.record_dispatch(fu::for_n_dynamic(pool, clouds.len(), move |cloud, _thread| {
            if let Err(error) = crate::capabilities::configure_cpu_thread() {
                failure.record(Err(error));
                return;
            }
            failure.record(unsafe { pack_cloud(clouds[cloud], packs.get(cloud).cast_mut()) });
        }));
        failure.check()?;
        Ok(packed)
    }

    /// [`rmsds`](Self::rmsds) with the row clouds split across `pool`.
    pub fn rmsds_parallel<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        pool: &mut fu::ThreadPool,
    ) -> Result<(), Error> {
        let (row_points, column_points) = (self.largest, columns.largest);
        self.rows_parallel(
            columns,
            results,
            None,
            0,
            pool,
            |row_packs, column_packs, count, results, results_stride, _, _| unsafe {
                Scalar::rmsds_packed(
                    row_packs,
                    1,
                    column_packs,
                    count,
                    row_points,
                    column_points,
                    results,
                    results_stride,
                    Capabilities::CPUS,
                    null_mut(),
                )
            },
        )
    }

    /// [`hausdorffs`](Self::hausdorffs) with the row clouds split across `pool`.
    pub fn hausdorffs_parallel<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
        limit: Scalar::Distance,
        pool: &mut fu::ThreadPool,
    ) -> Result<(), Error> {
        let (row_points, column_points) = (self.largest, columns.largest);
        self.rows_parallel(
            columns,
            results,
            rotations,
            0,
            pool,
            |row_packs, column_packs, count, results, results_stride, rotations, _| unsafe {
                Scalar::hausdorffs_packed(
                    row_packs,
                    1,
                    column_packs,
                    count,
                    row_points,
                    column_points,
                    results,
                    results_stride,
                    rotations,
                    limit,
                    Capabilities::CPUS,
                    null_mut(),
                )
            },
        )
    }

    /// [`chamfers`](Self::chamfers) with the row clouds split across `pool`.
    pub fn chamfers_parallel<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
        limit: Scalar::Distance,
        pool: &mut fu::ThreadPool,
    ) -> Result<(), Error> {
        let workspace_bytes =
            Scalar::chamfers_packed_workspace(self.largest, columns.largest, &Stream::default(Capabilities::CPUS))?
                .fastest_bytes;
        let (row_points, column_points) = (self.largest, columns.largest);
        self.rows_parallel(
            columns,
            results,
            rotations,
            workspace_bytes,
            pool,
            |row_packs, column_packs, count, results, results_stride, rotations, workspace| unsafe {
                Scalar::chamfers_packed(
                    row_packs,
                    1,
                    column_packs,
                    count,
                    row_points,
                    column_points,
                    results,
                    results_stride,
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

    /// [`wassersteinprocrustes`](Self::wassersteinprocrustes) with the row clouds split across
    /// `pool`, each thread on its own workspace from `self`'s allocator.
    pub fn wassersteinprocrustes_parallel<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
        pool: &mut fu::ThreadPool,
    ) -> Result<(), Error> {
        let workspace_bytes = Scalar::wassersteinprocrustes_packed_workspace(
            self.largest,
            columns.largest,
            &Stream::default(Capabilities::CPUS),
        )?
        .fastest_bytes;
        let (row_points, column_points) = (self.largest, columns.largest);
        self.rows_parallel(
            columns,
            results,
            rotations,
            workspace_bytes,
            pool,
            |row_packs, column_packs, count, results, results_stride, rotations, workspace| unsafe {
                Scalar::wassersteinprocrustes_packed(
                    row_packs,
                    1,
                    column_packs,
                    count,
                    row_points,
                    column_points,
                    results,
                    results_stride,
                    rotations,
                    workspace,
                    workspace_bytes,
                    Capabilities::CPUS,
                    null_mut(),
                )
            },
        )
    }

    /// [`gromovwassersteins`](Self::gromovwassersteins) with the row clouds split across
    /// `pool`, each thread on its own workspace from `self`'s allocator.
    pub fn gromovwassersteins_parallel<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
        pool: &mut fu::ThreadPool,
    ) -> Result<(), Error> {
        let workspace_bytes = Scalar::gromovwassersteins_packed_workspace(
            self.largest,
            columns.largest,
            &Stream::default(Capabilities::CPUS),
        )?
        .fastest_bytes;
        let (row_points, column_points) = (self.largest, columns.largest);
        self.rows_parallel(
            columns,
            results,
            rotations,
            workspace_bytes,
            pool,
            |row_packs, column_packs, count, results, results_stride, rotations, workspace| unsafe {
                Scalar::gromovwassersteins_packed(
                    row_packs,
                    1,
                    column_packs,
                    count,
                    row_points,
                    column_points,
                    results,
                    results_stride,
                    rotations,
                    workspace,
                    workspace_bytes,
                    Capabilities::CPUS,
                    null_mut(),
                )
            },
        )
    }

    /// [`warpingprocrustes`](Self::warpingprocrustes) with the row chains split across `pool`,
    /// each thread on its own workspace from `self`'s allocator.
    pub fn warpingprocrustes_parallel<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
        pool: &mut fu::ThreadPool,
    ) -> Result<(), Error> {
        let workspace_bytes = Scalar::warpingprocrustes_packed_workspace(
            self.largest,
            columns.largest,
            &Stream::default(Capabilities::CPUS),
        )?
        .fastest_bytes;
        let (row_points, column_points) = (self.largest, columns.largest);
        self.rows_parallel(
            columns,
            results,
            rotations,
            workspace_bytes,
            pool,
            |row_packs, column_packs, count, results, results_stride, rotations, workspace| unsafe {
                Scalar::warpingprocrustes_packed(
                    row_packs,
                    1,
                    column_packs,
                    count,
                    row_points,
                    column_points,
                    results,
                    results_stride,
                    rotations,
                    workspace,
                    workspace_bytes,
                    Capabilities::CPUS,
                    null_mut(),
                )
            },
        )
    }

    /// Runs `kernel` on one row cloud of `self` against one tile of `columns` per task, sized so
    /// one row fills the pool, each thread on its own `workspace_bytes` from `self`'s allocator.
    fn rows_parallel<OtherAlloc: Allocator>(
        &self,
        columns: &ShapesPackedMatrix<Scalar, OtherAlloc>,
        results: &mut [Scalar::Distance],
        rotations: Option<&mut [[f32; 9]]>,
        workspace_bytes: usize,
        pool: &mut fu::ThreadPool,
        kernel: impl Fn(
            *const *const u8,
            *const *const u8,
            usize,
            *mut Scalar::Distance,
            usize,
            *mut f32,
            *mut u8,
        ) -> Result<(), Error>
        + Sync,
    ) -> Result<(), Error> {
        let (results_stride, rotations) = check_outputs(self.clouds, columns.clouds, results, rotations)?;
        let (rows, column_count) = (self.clouds, columns.clouds);
        let row_packs = fu::SyncConstPtr::new(self.packs().as_ptr());
        let column_packs = fu::SyncConstPtr::new(columns.packs().as_ptr());
        let results = fu::SyncMutPtr::new(results.as_mut_ptr());
        let rotations = fu::SyncMutPtr::new(rotations);
        let workspace_stride = workspace_bytes.next_multiple_of(DEFAULT_ALIGNMENT);
        let threads = pool.threads_count().max(1);
        let tile = column_count.div_ceil(threads).max(1);
        let tiles_per_row = column_count.div_ceil(tile);
        with_workspace(self.allocator(), threads * workspace_stride, |workspace| {
            let workspace = fu::SyncMutPtr::new(workspace);
            let kernel = &kernel;
            let failure = WorkerStatus::default();
            let failure = &failure;
            failure.record_dispatch(fu::for_n_dynamic(pool, rows * tiles_per_row, move |task, thread| {
                if let Err(error) = crate::capabilities::configure_cpu_thread() {
                    failure.record(Err(error));
                    return;
                }
                let (row, first) = (task / tiles_per_row, task % tiles_per_row * tile);
                let count = tile.min(column_count - first);
                let rotations_tile = match rotations.as_ptr().is_null() {
                    true => null_mut(),
                    false => unsafe { rotations.get((row * column_count + first) * 9) },
                };
                failure.record(unsafe {
                    kernel(
                        row_packs.as_ptr().add(row),
                        column_packs.as_ptr().add(first),
                        count,
                        results.as_ptr().cast::<u8>().add(row * results_stride).cast::<Scalar::Distance>().add(first),
                        results_stride,
                        rotations_tile,
                        workspace.get(thread.thread * workspace_stride),
                    )
                });
            }));
            failure.check()
        })
    }
}

#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
impl<Scalar: Shapes + Sync> ShapesPackedMatrix<Scalar, Global> {
    /// Packs every cloud of `clouds` across `pool`, using the global allocator.
    pub fn new_parallel(clouds: &[&[[Scalar; 3]]], pool: &mut fu::ThreadPool) -> Result<Self, Error> {
        Self::new_parallel_in(clouds, Global, pool)
    }

    /// Packs every cloud of `clouds` normalized across `pool`, using the global allocator.
    pub fn new_normalized_parallel(clouds: &[&[[Scalar; 3]]], pool: &mut fu::ThreadPool) -> Result<Self, Error> {
        Self::new_normalized_parallel_in(clouds, Global, pool)
    }
}

/// Checks that `results` and `rotations` hold `rows × columns` entries, returning the bytes between
/// rows of `results` and the rotations pointer, null without them.
fn check_outputs<Distance>(
    rows: usize,
    columns: usize,
    results: &[Distance],
    rotations: Option<&mut [[f32; 9]]>,
) -> Result<(usize, *mut f32), Error> {
    let pairs = rows.saturating_mul(columns);
    check_len(pairs, results.len())?;
    let rotations = match rotations {
        Some(rotations) => {
            check_len(pairs, rotations.len())?;
            rotations.as_mut_ptr().cast::<f32>()
        }
        None => null_mut(),
    };
    Ok((columns * core::mem::size_of::<Distance>(), rotations))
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
        capabilities::{Capability, Status, Stream, UnifiedAllocator},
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
        let packed = ShapesPackedMatrix::new(&[&shifted[..], &[]]).unwrap();
        assert_eq!(packed.shape(), (2, 7));
        assert_eq!((packed.cloud_points(0).unwrap(), packed.cloud_points(1).unwrap()), (7, 0));
        let centroid = packed.centroid(0).unwrap().map(NumberLike::to_f64);
        for axis in 0..3 {
            let mean = shifted.iter().map(|point| point[axis].to_f64()).sum::<f64>() / 7.0;
            assert_close(centroid[axis], mean, 1e-5, 1e-5, "centroid");
        }
        let spreads = packed.spreads(0).unwrap().map(NumberLike::to_f64);
        assert!(spreads[0] >= spreads[1] && spreads[1] >= spreads[2] && spreads[2] >= 0.0);
        let frame = packed.frame(0).unwrap().map(NumberLike::to_f64);
        assert_close(frame.iter().map(|value| value * value).sum(), 1.0, 1e-5, 0.0, "frame norm");
        let farthest = shifted
            .iter()
            .map(|point| (0..3).map(|axis| (point[axis].to_f64() - centroid[axis]).powi(2)).sum::<f64>())
            .fold(0.0, f64::max)
            .sqrt();
        assert_close(packed.max_radius(0).unwrap().to_f64(), farthest, tolerance, 0.0, "max radius");
        assert_close(packed.max_radius(1).unwrap().to_f64(), 0.0, 0.0, 0.0, "empty cloud radius");
        assert!(matches!(packed.cloud_points(2), Err(Error::IndexOutOfBounds { index: 2, size: 2 })));
    }

    #[test]
    fn shapes_pack_reports_poses() {
        check_poses::<f64>(1e-5);
        check_poses::<f32>(1e-5);
        check_poses::<f16>(1e-2);
    }

    /// Unpacking plain and normalized packs returns every input point within `tolerance`.
    fn check_unpack<Scalar>(tolerance: f64)
    where
        Scalar: Shapes + FloatLike,
    {
        let shifted = convert_cloud::<Scalar>(&moved_cloud([10.0, -4.0, 2.5]));
        let plain = ShapesPackedMatrix::new(&[&shifted[..], &[]]).unwrap();
        let normalized = ShapesPackedMatrix::new_normalized(&[&shifted[..]]).unwrap();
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
        let rows = ShapesPackedMatrix::new(&[&cloud[..]]).unwrap();
        let columns = ShapesPackedMatrix::new(&[&moved[..]]).unwrap();
        let name = core::any::type_name::<Scalar>();
        let mut distances = [Scalar::Distance::default(); 1];
        let mut rotations = [[0.0_f32; 9]; 1];

        rows.rmsds(&rows, &mut distances).unwrap();
        assert_close(distances[0].to_f64(), 0.0, tolerance, 0.0, &format!("rmsds<{name}>"));
        rows.chamfers(&columns, &mut distances, None, Scalar::UNBOUNDED).unwrap();
        assert_close(distances[0].to_f64(), 0.0, tolerance, 0.0, &format!("chamfers<{name}>"));
        rows.hausdorffs(&columns, &mut distances, None, Scalar::UNBOUNDED).unwrap();
        assert_close(distances[0].to_f64(), 0.0, tolerance, 0.0, &format!("hausdorffs<{name}>"));
        rows.gromovwassersteins(&columns, &mut distances, None).unwrap();
        assert_close(distances[0].to_f64(), 0.0, tolerance, 0.0, &format!("gromovwassersteins<{name}>"));
        rows.wassersteinprocrustes(&columns, &mut distances, Some(&mut rotations)).unwrap();
        assert_close(distances[0].to_f64(), 0.0, tolerance, 0.0, &format!("wassersteinprocrustes<{name}>"));

        // `CLOUD` was reversed, so row point `i` pairs with column point `6 - i`
        let (row_centroid, column_centroid) = (rows.centroid(0).unwrap(), columns.centroid(0).unwrap());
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
        let rows = ShapesPackedMatrix::new(&[&CLOUD[..]]).unwrap();
        let columns = ShapesPackedMatrix::new(&[&in_order[..], &reversed[..]]).unwrap();
        let mut distances = [0.0_f64; 2];
        rows.warpingprocrustes(&columns, &mut distances, None).unwrap();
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
        let rows = ShapesPackedMatrix::new_normalized(&[&CLOUD[..]]).unwrap();
        let columns = ShapesPackedMatrix::new_normalized(&[&grown[..]]).unwrap();
        assert_close(rows.scale(0).unwrap(), radius(&CLOUD), 0.0, 1e-6, "scale");
        assert_close(columns.scale(0).unwrap(), radius(&grown), 0.0, 1e-6, "grown scale");
        let plain_rows = ShapesPackedMatrix::new(&[&CLOUD[..]]).unwrap();
        let plain_columns = ShapesPackedMatrix::new(&[&grown[..]]).unwrap();
        assert_eq!(plain_rows.scale(0).unwrap(), 1.0);
        type Kind = fn(&ShapesPackedMatrix<f32>, &ShapesPackedMatrix<f32>, &mut [f64]) -> Result<(), Error>;
        let kinds: [Kind; 4] = [
            |a, b, results| a.chamfers(b, results, None, f64::INFINITY),
            |a, b, results| a.hausdorffs(b, results, None, f64::INFINITY),
            |a, b, results| a.wassersteinprocrustes(b, results, None),
            |a, b, results| a.gromovwassersteins(b, results, None),
        ];
        let tolerance = 1e-5;
        for kind in kinds {
            let (mut normalized, mut plain) = ([0.0_f64; 1], [0.0_f64; 1]);
            kind(&rows, &columns, &mut normalized).unwrap();
            kind(&plain_rows, &plain_columns, &mut plain).unwrap();
            assert!(normalized[0] <= tolerance, "a grown copy scores {} between normalized packs", normalized[0]);
            assert!(
                plain[0] > tolerance * columns.scale(0).unwrap(),
                "a grown copy scores {} between plain packs",
                plain[0]
            );
        }
    }

    #[test]
    fn shapes_swapped_sides_match() {
        let small = &CLOUD[..5];
        let large = moved_cloud([0.3, 0.0, -1.0]);
        let empty: &[[f32; 3]] = &[];
        let rows = ShapesPackedMatrix::new(&[small, &large[..], empty]).unwrap();
        let columns = ShapesPackedMatrix::new(&[&large[..], small, empty]).unwrap();
        type Kind = fn(&ShapesPackedMatrix<f32>, &ShapesPackedMatrix<f32>, &mut [f64]) -> Result<(), Error>;
        let kinds: [Kind; 5] = [
            |a, b, results| a.chamfers(b, results, None, f64::INFINITY),
            |a, b, results| a.hausdorffs(b, results, None, f64::INFINITY),
            |a, b, results| a.wassersteinprocrustes(b, results, None),
            |a, b, results| a.gromovwassersteins(b, results, None),
            |a, b, results| a.warpingprocrustes(b, results, None),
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
        let packed = ShapesPackedMatrix::new(&[&cloud[..], &moved[..]]).unwrap();
        let parallel = ShapesPackedMatrix::new_parallel(&[&cloud[..], &moved[..]], &mut pool).unwrap();
        let (mut expected, mut found) = ([Scalar::Distance::default(); 4], [Scalar::Distance::from_f32(f32::NAN); 4]);
        packed.rmsds(&packed, &mut expected).unwrap();
        parallel.rmsds_parallel(&parallel, &mut found, &mut pool).unwrap();
        assert_slices_close(&found, &expected, "parallel rmsds");
        packed.chamfers(&packed, &mut expected, None, Scalar::UNBOUNDED).unwrap();
        parallel.chamfers_parallel(&parallel, &mut found, None, Scalar::UNBOUNDED, &mut pool).unwrap();
        assert_slices_close(&found, &expected, "parallel chamfers");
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
        let large = moved_cloud([0.3, 0.0, -1.0]);
        let empty: &[[f32; 3]] = &[];
        let clouds = [&CLOUD[..5], &large[..], empty, &CLOUD[..], &CLOUD[2..]];
        let topology = fu::Topology::new().unwrap();
        let mut pool = fu::ThreadPool::spawn(&topology, 4).unwrap();
        let (rows, columns) =
            (ShapesPackedMatrix::new(&clouds).unwrap(), ShapesPackedMatrix::new_normalized(&clouds[1..]).unwrap());
        let (rows_parallel, columns_parallel) = (
            ShapesPackedMatrix::new_parallel(&clouds, &mut pool).unwrap(),
            ShapesPackedMatrix::new_normalized_parallel(&clouds[1..], &mut pool).unwrap(),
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
                |a, b, results, rotations| a.chamfers(b, results, rotations, f64::INFINITY),
                |a, b, results, rotations, pool| a.chamfers_parallel(b, results, rotations, f64::INFINITY, pool),
            ),
            (
                |a, b, results, rotations| a.hausdorffs(b, results, rotations, f64::INFINITY),
                |a, b, results, rotations, pool| a.hausdorffs_parallel(b, results, rotations, f64::INFINITY, pool),
            ),
            (
                |a, b, results, rotations| a.chamfers(b, results, rotations, 0.75),
                |a, b, results, rotations, pool| a.chamfers_parallel(b, results, rotations, 0.75, pool),
            ),
            (
                |a, b, results, rotations| a.hausdorffs(b, results, rotations, 0.75),
                |a, b, results, rotations, pool| a.hausdorffs_parallel(b, results, rotations, 0.75, pool),
            ),
            (ShapesPackedMatrix::wassersteinprocrustes, ShapesPackedMatrix::wassersteinprocrustes_parallel),
            (ShapesPackedMatrix::gromovwassersteins, ShapesPackedMatrix::gromovwassersteins_parallel),
            (ShapesPackedMatrix::warpingprocrustes, ShapesPackedMatrix::warpingprocrustes_parallel),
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

    /// Every `_on` verb, its packs and its outputs in unified memory, scores on the stream of the
    /// CPU as the plain verbs do.
    #[test]
    fn shapes_verbs_on_a_stream_match() {
        let stream = Stream::default(Capabilities::enabled_cpu());
        let allocator = UnifiedAllocator::new(&stream);
        let clouds = [&CLOUD[..], &CLOUD[..]];
        let packs = ShapesPackedMatrix::new_in(&clouds, allocator).unwrap();
        let plain = ShapesPackedMatrix::new(&clouds).unwrap();
        let (mut found, mut expected) = (Vec::new_in(allocator), [0.0_f64; 4]);
        found.resize(4, f64::NAN);
        let mut workspace = Vec::new_in(allocator);
        let largest = packs.largest_cloud_points();
        assert_eq!((largest, packs.points()), (7, 14));
        let chamfers_bytes = f32::chamfers_packed_workspace(largest, largest, &stream).unwrap().fastest_bytes;
        let wasserstein_bytes =
            f32::wassersteinprocrustes_packed_workspace(largest, largest, &stream).unwrap().fastest_bytes;
        let gromov_bytes = f32::gromovwassersteins_packed_workspace(largest, largest, &stream).unwrap().fastest_bytes;
        let warping_bytes = f32::warpingprocrustes_packed_workspace(largest, largest, &stream).unwrap().fastest_bytes;
        workspace.resize(chamfers_bytes.max(wasserstein_bytes).max(gromov_bytes).max(warping_bytes), 0_u8);

        stream
            .scope(|scope| packs.chamfers_on(scope, &packs, &mut found, None, f64::INFINITY, &mut workspace))
            .unwrap();
        plain.chamfers(&plain, &mut expected, None, f64::INFINITY).unwrap();
        assert_slices_close(&found, &expected, "chamfers_on");
        stream.scope(|scope| packs.hausdorffs_on(scope, &packs, &mut found, None, f64::INFINITY)).unwrap();
        plain.hausdorffs(&plain, &mut expected, None, f64::INFINITY).unwrap();
        assert_slices_close(&found, &expected, "hausdorffs_on");
        stream.scope(|scope| packs.rmsds_on(scope, &packs, &mut found)).unwrap();
        plain.rmsds(&plain, &mut expected).unwrap();
        assert_slices_close(&found, &expected, "rmsds_on");
        stream.scope(|scope| packs.wassersteinprocrustes_on(scope, &packs, &mut found, None, &mut workspace)).unwrap();
        plain.wassersteinprocrustes(&plain, &mut expected, None).unwrap();
        assert_slices_close(&found, &expected, "wassersteinprocrustes_on");
        stream.scope(|scope| packs.gromovwassersteins_on(scope, &packs, &mut found, None, &mut workspace)).unwrap();
        plain.gromovwassersteins(&plain, &mut expected, None).unwrap();
        assert_slices_close(&found, &expected, "gromovwassersteins_on");
        stream.scope(|scope| packs.warpingprocrustes_on(scope, &packs, &mut found, None, &mut workspace)).unwrap();
        plain.warpingprocrustes(&plain, &mut expected, None).unwrap();
        assert_slices_close(&found, &expected, "warpingprocrustes_on");
    }

    /// A short workspace and short outputs refuse before any kernel writes.
    #[test]
    fn shapes_verbs_on_a_stream_refuse() {
        let stream = Stream::default(Capabilities::enabled_cpu());
        let packs = ShapesPackedMatrix::new(&[&CLOUD[..]]).unwrap();
        let mut results = [0.0_f64; 1];
        let mut short = Vec::new_in(UnifiedAllocator::new(&stream));
        short.push(0_u8);
        let refused =
            stream.scope(|scope| packs.wassersteinprocrustes_on(scope, &packs, &mut results, None, &mut short));
        assert_eq!(refused, Err(Error::KernelFailed { status: Status::UnexpectedDimensions }));
        let mut empty = [0.0_f64; 0];
        let refused = stream.scope(|scope| packs.rmsds_on(scope, &packs, &mut empty));
        assert!(matches!(refused, Err(Error::ShapeMismatch { .. })));
    }

    /// Without a device, a GPU's stream, memory and kernels all report it, and the verbs compile.
    #[test]
    fn shapes_verbs_report_a_missing_gpu() {
        for (count_devices, vendor) in [
            (Capabilities::count_devices_cuda as fn() -> Result<usize, Error>, Capability::Cuda),
            (Capabilities::count_devices_rocm, Capability::Rocm),
            (Capabilities::count_devices_metal, Capability::Metal),
        ] {
            if count_devices().unwrap() != 0 {
                continue;
            }
            let gpu = Capabilities::from(vendor);
            let missing_gpu = Err(Error::KernelFailed { status: Status::MissingGpu });
            assert_eq!(Stream::new(gpu, 0).map(|_| ()), missing_gpu);
            let stream = Stream::default(gpu);
            assert_eq!(
                ShapesPackedMatrix::<f32, _>::new_in(&[&CLOUD[..]], UnifiedAllocator::new(&stream)).map(|_| ()),
                Err(Error::AllocationFailed)
            );
            assert_eq!(stream.scope(|_| Ok(())), missing_gpu);
            let packs = ShapesPackedMatrix::new(&[&CLOUD[..]]).unwrap();
            let mut results = [0.0_f64; 1];
            // Without a device, the binary's own kernels decide which refusal comes back.
            let refused = stream.scope(|scope| packs.rmsds_on(scope, &packs, &mut results));
            let missing_kernel = Err(Error::KernelFailed { status: Status::MissingKernel });
            assert!(refused == missing_gpu || refused == missing_kernel);
        }
    }

    #[test]
    fn shapes_reject_short_outputs() {
        let packed = ShapesPackedMatrix::new(&[&CLOUD[..], &CLOUD[..3]]).unwrap();
        let mut results = [0.0_f64; 3];
        let mismatch = Err(Error::ShapeMismatch { axis: 0, expected: 4, got: 3 });
        assert_eq!(packed.chamfers(&packed, &mut results, None, f64::INFINITY), mismatch);
        let mut results = [0.0_f64; 4];
        let mut rotations = [[0.0_f32; 9]; 3];
        assert_eq!(packed.hausdorffs(&packed, &mut results, Some(&mut rotations), f64::INFINITY), mismatch);
    }
}
