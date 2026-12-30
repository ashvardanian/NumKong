//! Alignments, dynamic time warping and superpositions of ordered chains.
//!
//! - [`Alignments::alignment`]: the semiglobal alignment of a similarity matrix with affine gaps,
//!   whose leading and trailing gaps are free, and its matched pairs
//! - [`Alignments::warping`]: the dynamic time warping of a cost matrix, anchored at both corners
//! - [`Alignments::superposition`]: the proper rotation and translation taking paired points of one
//!   chain onto another, `b ≈ R × a + t`
//!
//! Matrices are row-major, `rows × columns` long. Paths are written into the caller's `path_rows`
//! and `path_columns`, each at least `rows + columns` long, first pair first, and the dynamic
//! programs take a workspace of the size [`Alignments::alignment_workspace`] reports, aligned to
//! [`crate::DEFAULT_ALIGNMENT`]. Each verb has an `_on` twin, queued on the stream of a
//! [`crate::Scope`].
//!
//! # Example
//!
//! ```rust,no_run
//! use numkong::{Alignments, CPUStream, DEFAULT_ALIGNMENT};
//!
//! let costs = [0.0_f64, 1.0, 1.0, 0.0];
//! let bytes = f64::alignment_workspace(2, 2, &CPUStream::default()).unwrap().device.fastest_bytes;
//! let mut backing = vec![0_u8; bytes + DEFAULT_ALIGNMENT];
//! let offset = backing.as_ptr().align_offset(DEFAULT_ALIGNMENT);
//! let (mut rows, mut columns) = ([0_u32; 4], [0_u32; 4]);
//! let workspace = &mut backing[offset..offset + bytes];
//! let (count, cost) = f64::warping(&costs, 2, 2, &mut rows, &mut columns, workspace).unwrap();
//! assert_eq!(count, 2);
//! assert!(cost.abs() < 1e-12);
//! ```
//!
//! File: rust/alignments.rs
//! Author: Ash Vardanian
//! Date: November 30, 2026

use core::{ffi::c_void, mem::size_of, ptr::null};

use crate::{
    capabilities::{
        CPUStream, Result, Scope, Status, StatusCode, Stream, Vendor, Workspace, fail, nk_capability_t, nk_size_t,
        nk_status_t,
    },
    tensor::check_len,
};

#[link(name = "numkong")]
unsafe extern "C" {
    fn nk_alignment_workspace_f64_best(
        rows: nk_size_t,
        columns: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_alignment_f64_best(
        similarities: *const f64,
        rows: nk_size_t,
        columns: nk_size_t,
        similarities_stride: nk_size_t,
        band_begins: *const u32,
        band_ends: *const u32,
        gap_open: f64,
        gap_extend: f64,
        path_rows: *mut u32,
        path_columns: *mut u32,
        path_capacity: nk_size_t,
        path_count: *mut nk_size_t,
        result: *mut f64,
        workspace: *mut c_void,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_warping_f64_best(
        costs: *const f64,
        rows: nk_size_t,
        columns: nk_size_t,
        costs_stride: nk_size_t,
        band_begins: *const u32,
        band_ends: *const u32,
        path_rows: *mut u32,
        path_columns: *mut u32,
        path_capacity: nk_size_t,
        path_count: *mut nk_size_t,
        result: *mut f64,
        workspace: *mut c_void,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_superposition_f64_best(
        a_points: *const f64,
        a_count: nk_size_t,
        b_points: *const f64,
        b_count: nk_size_t,
        pairs_a: *const u32,
        pairs_b: *const u32,
        pairs: nk_size_t,
        rotation: *mut f64,
        translation: *mut f64,
        rmsd: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_alignment_workspace_f32_best(
        rows: nk_size_t,
        columns: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_alignment_f32_best(
        similarities: *const f32,
        rows: nk_size_t,
        columns: nk_size_t,
        similarities_stride: nk_size_t,
        band_begins: *const u32,
        band_ends: *const u32,
        gap_open: f64,
        gap_extend: f64,
        path_rows: *mut u32,
        path_columns: *mut u32,
        path_capacity: nk_size_t,
        path_count: *mut nk_size_t,
        result: *mut f64,
        workspace: *mut c_void,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_warping_f32_best(
        costs: *const f32,
        rows: nk_size_t,
        columns: nk_size_t,
        costs_stride: nk_size_t,
        band_begins: *const u32,
        band_ends: *const u32,
        path_rows: *mut u32,
        path_columns: *mut u32,
        path_capacity: nk_size_t,
        path_count: *mut nk_size_t,
        result: *mut f64,
        workspace: *mut c_void,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_superposition_f32_best(
        a_points: *const f32,
        a_count: nk_size_t,
        b_points: *const f32,
        b_count: nk_size_t,
        pairs_a: *const u32,
        pairs_b: *const u32,
        pairs: nk_size_t,
        rotation: *mut f64,
        translation: *mut f64,
        rmsd: *mut f64,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
}

type WorkspaceKernel =
    unsafe extern "C" fn(nk_size_t, nk_size_t, *mut Workspace, nk_capability_t, *mut c_void) -> nk_status_t;
type AlignmentKernel<Scalar> = unsafe extern "C" fn(
    *const Scalar,
    nk_size_t,
    nk_size_t,
    nk_size_t,
    *const u32,
    *const u32,
    f64,
    f64,
    *mut u32,
    *mut u32,
    nk_size_t,
    *mut nk_size_t,
    *mut f64,
    *mut c_void,
    nk_size_t,
    nk_capability_t,
    *mut c_void,
) -> nk_status_t;
type WarpingKernel<Scalar> = unsafe extern "C" fn(
    *const Scalar,
    nk_size_t,
    nk_size_t,
    nk_size_t,
    *const u32,
    *const u32,
    *mut u32,
    *mut u32,
    nk_size_t,
    *mut nk_size_t,
    *mut f64,
    *mut c_void,
    nk_size_t,
    nk_capability_t,
    *mut c_void,
) -> nk_status_t;
type SuperpositionKernel<Scalar> = unsafe extern "C" fn(
    *const Scalar,
    nk_size_t,
    *const Scalar,
    nk_size_t,
    *const u32,
    *const u32,
    nk_size_t,
    *mut f64,
    *mut f64,
    *mut f64,
    nk_capability_t,
    *mut c_void,
) -> nk_status_t;

mod private {
    use super::{AlignmentKernel, SuperpositionKernel, WarpingKernel, WorkspaceKernel};

    /// The C kernels of one input type.
    pub trait Sealed: Sized + Copy {
        const WORKSPACE: WorkspaceKernel;
        const ALIGNMENT: AlignmentKernel<Self>;
        const WARPING: WarpingKernel<Self>;
        const SUPERPOSITION: SuperpositionKernel<Self>;
    }
    impl Sealed for f64 {
        const WORKSPACE: WorkspaceKernel = super::nk_alignment_workspace_f64_best;
        const ALIGNMENT: AlignmentKernel<Self> = super::nk_alignment_f64_best;
        const WARPING: WarpingKernel<Self> = super::nk_warping_f64_best;
        const SUPERPOSITION: SuperpositionKernel<Self> = super::nk_superposition_f64_best;
    }
    impl Sealed for f32 {
        const WORKSPACE: WorkspaceKernel = super::nk_alignment_workspace_f32_best;
        const ALIGNMENT: AlignmentKernel<Self> = super::nk_alignment_f32_best;
        const WARPING: WarpingKernel<Self> = super::nk_warping_f32_best;
        const SUPERPOSITION: SuperpositionKernel<Self> = super::nk_superposition_f32_best;
    }
}

/// A proper rigid fit: `b ≈ rotation × a + translation`, with the RMSD of the fitted pairs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Superposition {
    /// Row-major 3 × 3 rotation.
    pub rotation: [f64; 9],
    /// Translation applied after the rotation.
    pub translation: [f64; 3],
    /// Root mean squared distance of the fitted pairs.
    pub rmsd: f64,
}

/// The alignment kernels, for `f32` and `f64` inputs, which reduce in plain and compensated `f64`.
///
/// # Errors
///
/// [`Status::UnexpectedDimensions`] when a matrix is not `rows × columns` long or a path is shorter
/// than `rows + columns`, and the kernel's status when it refuses, like on a short or misaligned
/// workspace or a pair index past its chain.
pub trait Alignments: private::Sealed {
    /// The workspace [`Alignments::alignment`] and [`Alignments::warping`] accept on the device of
    /// `stream`, and their `_on` twins on that stream.
    fn alignment_workspace(rows: usize, columns: usize, stream: &Stream<impl Vendor>) -> Result<Workspace> {
        let mut workspace = Workspace::default();
        unsafe { Self::WORKSPACE(rows, columns, &mut workspace, stream.capabilities().bits(), stream.as_raw()) }
            .check()?;
        Ok(workspace)
    }

    /// Aligns the rows and columns of `similarities` with gaps costing `gap_open` for their first
    /// step and `gap_extend` for each further one, returning the number of matched pairs written
    /// to `path_rows` and `path_columns`, and the score.
    fn alignment(
        similarities: &[Self],
        rows: usize,
        columns: usize,
        gap_open: f64,
        gap_extend: f64,
        path_rows: &mut [u32],
        path_columns: &mut [u32],
        workspace: &mut [u8],
    ) -> Result<(usize, f64)> {
        let (mut count, mut score, stream) = (0, 0.0, CPUStream::default());
        alignment_with(
            similarities,
            rows,
            columns,
            gap_open,
            gap_extend,
            path_rows,
            path_columns,
            &mut count,
            &mut score,
            workspace,
            &stream,
        )?;
        Ok((count, score))
    }

    /// Warps the rows of `costs` onto its columns, returning the number of path cells written to
    /// `path_rows` and `path_columns`, and the cost, `+∞` when no path exists.
    fn warping(
        costs: &[Self],
        rows: usize,
        columns: usize,
        path_rows: &mut [u32],
        path_columns: &mut [u32],
        workspace: &mut [u8],
    ) -> Result<(usize, f64)> {
        let (mut count, mut cost, stream) = (0, 0.0, CPUStream::default());
        warping_with(costs, rows, columns, path_rows, path_columns, &mut count, &mut cost, workspace, &stream)?;
        Ok((count, cost))
    }

    /// Fits the points `a[pairs_a[i]]` onto `b[pairs_b[i]]` by a proper rotation and translation.
    fn superposition(a: &[[Self; 3]], b: &[[Self; 3]], pairs_a: &[u32], pairs_b: &[u32]) -> Result<Superposition> {
        let mut fit = Superposition { rotation: [0.0; 9], translation: [0.0; 3], rmsd: 0.0 };
        superposition_with(a, b, pairs_a, pairs_b, &mut fit, &CPUStream::default())?;
        Ok(fit)
    }

    /// [`alignment`](Self::alignment) queued on the stream of `scope`, with its capabilities,
    /// writing the matched pairs into `path_count` and the score into `score` by the time the
    /// stream joins.
    ///
    /// On a GPU every operand must lie in memory the device reaches, like blocks of a
    /// [`CUDAUnifiedAllocator`](crate::CUDAUnifiedAllocator), or the runtime's check refuses them
    /// with [`Status::DeviceMemoryMismatch`](crate::Status).
    fn alignment_on<'scope>(
        similarities: &'scope [Self],
        rows: usize,
        columns: usize,
        gap_open: f64,
        gap_extend: f64,
        path_rows: &'scope mut [u32],
        path_columns: &'scope mut [u32],
        path_count: &'scope mut usize,
        score: &'scope mut f64,
        workspace: &'scope mut [u8],
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<()> {
        let stream = scope.stream();
        alignment_with(
            similarities,
            rows,
            columns,
            gap_open,
            gap_extend,
            path_rows,
            path_columns,
            path_count,
            score,
            workspace,
            stream,
        )
    }

    /// [`warping`](Self::warping) queued on the stream of `scope`, as in
    /// [`alignment_on`](Self::alignment_on), writing the path length into `path_count` and the cost
    /// into `cost`.
    fn warping_on<'scope>(
        costs: &'scope [Self],
        rows: usize,
        columns: usize,
        path_rows: &'scope mut [u32],
        path_columns: &'scope mut [u32],
        path_count: &'scope mut usize,
        cost: &'scope mut f64,
        workspace: &'scope mut [u8],
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<()> {
        warping_with(costs, rows, columns, path_rows, path_columns, path_count, cost, workspace, scope.stream())
    }

    /// [`superposition`](Self::superposition) queued on the stream of `scope`, as in
    /// [`alignment_on`](Self::alignment_on), writing the fit into `fit`.
    fn superposition_on<'scope>(
        a: &'scope [[Self; 3]],
        b: &'scope [[Self; 3]],
        pairs_a: &'scope [u32],
        pairs_b: &'scope [u32],
        fit: &'scope mut Superposition,
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<()> {
        superposition_with(a, b, pairs_a, pairs_b, fit, scope.stream())
    }
}

/// [`Alignments::alignment`] queued on `stream`.
fn alignment_with<Scalar: Alignments>(
    similarities: &[Scalar],
    rows: usize,
    columns: usize,
    gap_open: f64,
    gap_extend: f64,
    path_rows: &mut [u32],
    path_columns: &mut [u32],
    path_count: &mut usize,
    score: &mut f64,
    workspace: &mut [u8],
    stream: &Stream<impl Vendor>,
) -> Result<()> {
    check_len(cells(rows, columns)?, similarities.len())?;
    let capacity = path_capacity(rows, columns, path_rows, path_columns)?;
    unsafe {
        Scalar::ALIGNMENT(
            similarities.as_ptr(),
            rows,
            columns,
            columns * size_of::<Scalar>(),
            null(),
            null(),
            gap_open,
            gap_extend,
            path_rows.as_mut_ptr(),
            path_columns.as_mut_ptr(),
            capacity,
            path_count,
            score,
            workspace.as_mut_ptr().cast(),
            workspace.len(),
            stream.capabilities().bits(),
            stream.as_raw(),
        )
    }
    .check()
}

/// [`Alignments::warping`] queued on `stream`.
fn warping_with<Scalar: Alignments>(
    costs: &[Scalar],
    rows: usize,
    columns: usize,
    path_rows: &mut [u32],
    path_columns: &mut [u32],
    path_count: &mut usize,
    cost: &mut f64,
    workspace: &mut [u8],
    stream: &Stream<impl Vendor>,
) -> Result<()> {
    check_len(cells(rows, columns)?, costs.len())?;
    let capacity = path_capacity(rows, columns, path_rows, path_columns)?;
    unsafe {
        Scalar::WARPING(
            costs.as_ptr(),
            rows,
            columns,
            columns * size_of::<Scalar>(),
            null(),
            null(),
            path_rows.as_mut_ptr(),
            path_columns.as_mut_ptr(),
            capacity,
            path_count,
            cost,
            workspace.as_mut_ptr().cast(),
            workspace.len(),
            stream.capabilities().bits(),
            stream.as_raw(),
        )
    }
    .check()
}

/// [`Alignments::superposition`] queued on `stream`.
fn superposition_with<Scalar: Alignments>(
    a: &[[Scalar; 3]],
    b: &[[Scalar; 3]],
    pairs_a: &[u32],
    pairs_b: &[u32],
    fit: &mut Superposition,
    stream: &Stream<impl Vendor>,
) -> Result<()> {
    check_len(pairs_a.len(), pairs_b.len())?;
    unsafe {
        Scalar::SUPERPOSITION(
            a.as_ptr().cast(),
            a.len(),
            b.as_ptr().cast(),
            b.len(),
            pairs_a.as_ptr(),
            pairs_b.as_ptr(),
            pairs_a.len(),
            fit.rotation.as_mut_ptr(),
            fit.translation.as_mut_ptr(),
            &mut fit.rmsd,
            stream.capabilities().bits(),
            stream.as_raw(),
        )
    }
    .check()
}

impl Alignments for f64 {}
impl Alignments for f32 {}

/// The `rows × columns` cells of a matrix, or [`Status::UnexpectedDimensions`] past `usize`.
fn cells(rows: usize, columns: usize) -> Result<usize> {
    rows.checked_mul(columns).ok_or(fail(Status::UnexpectedDimensions, "the matrix size overflows"))
}

/// The room both path slices share, refused below `rows + columns`.
fn path_capacity(rows: usize, columns: usize, path_rows: &[u32], path_columns: &[u32]) -> Result<usize> {
    let capacity = path_rows.len().min(path_columns.len());
    let walk = rows.checked_add(columns).ok_or(fail(Status::UnexpectedDimensions, "the path length overflows"))?;
    match capacity >= walk {
        true => Ok(capacity),
        false => Err(fail(Status::UnexpectedDimensions, "the path must hold the rows and columns together")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{TestableType, assert_close};

    /// A workspace for the dynamic programs with room to align it to [`crate::DEFAULT_ALIGNMENT`].
    fn workspace(bytes: usize) -> Vec<u8> {
        vec![0_u8; bytes + crate::DEFAULT_ALIGNMENT]
    }

    fn aligned(storage: &mut [u8]) -> &mut [u8] {
        let offset = storage.as_ptr().align_offset(crate::DEFAULT_ALIGNMENT);
        &mut storage[offset..]
    }

    #[test]
    fn warping_walks_the_cheap_diagonal() {
        let costs = [0.0_f64, 5.0, 5.0, 5.0, 0.0, 5.0, 5.0, 5.0, 0.0];
        let mut storage =
            workspace(f64::alignment_workspace(3, 3, &CPUStream::default()).unwrap().device.fastest_bytes);
        let (mut rows, mut columns) = ([0_u32; 6], [0_u32; 6]);
        let (count, cost) = f64::warping(&costs, 3, 3, &mut rows, &mut columns, aligned(&mut storage)).unwrap();
        assert_eq!(count, 3);
        assert_close(cost, 0.0, f64::atol(), f64::rtol(), "diagonal cost");
        assert_eq!(&rows[..3], &[0, 1, 2]);
        let mut short = ([0_u32; 5], [0_u32; 5]);
        assert!(f64::warping(&costs, 3, 3, &mut short.0, &mut short.1, aligned(&mut storage)).is_err());
    }

    #[test]
    fn alignment_skips_a_bad_row() {
        let similarities = [1.0_f32, -1.0, -1.0, -1.0, -1.0, 1.0];
        let mut storage =
            workspace(f32::alignment_workspace(3, 2, &CPUStream::default()).unwrap().device.fastest_bytes);
        let (mut rows, mut columns) = ([0_u32; 5], [0_u32; 5]);
        let (count, score) =
            f32::alignment(&similarities, 3, 2, 0.25, 0.25, &mut rows, &mut columns, aligned(&mut storage)).unwrap();
        assert_eq!(count, 2);
        assert_eq!((rows[0], columns[0], rows[1], columns[1]), (0, 0, 2, 1));
        assert!((score - 1.75).abs() < 1e-12);
    }

    #[test]
    fn superposition_recovers_a_quarter_turn() {
        let a = [[1.0_f64, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [1.0, 1.0, 1.0]];
        let b: Vec<[f64; 3]> = a.iter().map(|p| [-p[1] + 4.0, p[0], p[2] - 1.0]).collect();
        let pairs = [0_u32, 1, 2, 3];
        let fit = f64::superposition(&a, &b, &pairs, &pairs).unwrap();
        let expected = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];
        for (got, want) in fit.rotation.iter().zip(expected) {
            assert!((got - want).abs() < 1e-9);
        }
        assert!((fit.translation[0] - 4.0).abs() < 1e-9 && fit.rmsd < 1e-9);
        assert!(f64::superposition(&a, &b[..3], &pairs, &pairs).is_err());
    }

    /// The `_on` verbs, every operand and output in unified memory, write what the CPU verbs
    /// return, on the CPU's stream and the first GPU's.
    #[test]
    fn alignments_on_a_stream_match() {
        use crate::{Allocator, Global, StreamAllocator, Tensor, capabilities::on_first_gpu};

        fn check<Alloc: StreamAllocator + Allocator + Copy>(unified: Alloc) {
            let stream = unified.stream();
            let (rows, columns) = (5, 7);
            let mut scores = Vec::new_in(unified);
            scores.extend((0..rows * columns).map(|i| ((i * 13 % 17) as f32 - 8.0) * 0.5));
            let (mut path_rows, mut path_columns) = (Vec::new_in(unified), Vec::new_in(unified));
            path_rows.resize(rows + columns, u32::MAX);
            path_columns.resize(rows + columns, u32::MAX);
            // A tensor aligns its bytes as scratch must be, which a `Vec` of them never promises
            let mut scratch = Tensor::<u8, _>::zeros_in(
                &[f32::alignment_workspace(rows, columns, stream).unwrap().device.fastest_bytes],
                unified,
            )
            .unwrap();
            let (mut count, mut result) = (Box::new_in(usize::MAX, unified), Box::new_in(f64::NAN, unified));
            let mut storage =
                workspace(f32::alignment_workspace(rows, columns, &CPUStream::default()).unwrap().device.fastest_bytes);
            let (mut expected_rows, mut expected_columns) = ([0_u32; 12], [0_u32; 12]);

            stream
                .scope(|scope| {
                    f32::alignment_on(
                        &scores,
                        rows,
                        columns,
                        0.5,
                        0.25,
                        &mut path_rows,
                        &mut path_columns,
                        &mut count,
                        &mut result,
                        scratch.as_mut_slice(),
                        scope,
                    )
                })
                .unwrap();
            let (expected_count, expected_score) = f32::alignment(
                &scores,
                rows,
                columns,
                0.5,
                0.25,
                &mut expected_rows,
                &mut expected_columns,
                aligned(&mut storage),
            )
            .unwrap();
            assert_eq!(*count, expected_count);
            assert_eq!(
                (&path_rows[..*count], &path_columns[..*count]),
                (&expected_rows[..*count], &expected_columns[..*count])
            );
            assert_close(*result, expected_score, f64::atol(), f64::rtol(), "alignment_on score");

            stream
                .scope(|scope| {
                    f32::warping_on(
                        &scores,
                        rows,
                        columns,
                        &mut path_rows,
                        &mut path_columns,
                        &mut count,
                        &mut result,
                        scratch.as_mut_slice(),
                        scope,
                    )
                })
                .unwrap();
            let (expected_count, expected_cost) =
                f32::warping(&scores, rows, columns, &mut expected_rows, &mut expected_columns, aligned(&mut storage))
                    .unwrap();
            assert_eq!(*count, expected_count);
            assert_eq!(
                (&path_rows[..*count], &path_columns[..*count]),
                (&expected_rows[..*count], &expected_columns[..*count])
            );
            assert_close(*result, expected_cost, f64::atol(), f64::rtol(), "warping_on cost");

            let (mut a, mut b, mut indices) = (Vec::new_in(unified), Vec::new_in(unified), Vec::new_in(unified));
            a.extend([[1.0_f32, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [1.0, 1.0, 1.0], [-2.0, 0.5, 1.5]]);
            b.extend(a.iter().map(|p| [-p[1] + 4.0, p[0], p[2] - 1.0]));
            indices.extend(0..5_u32);
            let unset = Superposition { rotation: [f64::NAN; 9], translation: [f64::NAN; 3], rmsd: f64::NAN };
            let mut fit = Box::new_in(unset, unified);
            stream.scope(|scope| f32::superposition_on(&a, &b, &indices, &indices, &mut fit, scope)).unwrap();
            let expected = f32::superposition(&a, &b, &indices, &indices).unwrap();
            let found = fit.rotation.iter().chain(&fit.translation).chain([&fit.rmsd]);
            for (found, wanted) in
                found.zip(expected.rotation.iter().chain(&expected.translation).chain([&expected.rmsd]))
            {
                assert_close(*found, *wanted, 1e-6, 0.0, "superposition_on");
            }
        }
        check(Global);
        on_first_gpu(|unified| check(unified), |unified| check(unified), |unified| check(unified));
    }
}
