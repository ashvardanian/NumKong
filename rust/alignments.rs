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
//! programs take a workspace of [`Alignments::workspace_bytes`] bytes, aligned to
//! [`crate::DEFAULT_ALIGNMENT`].
//!
//! # Example
//!
//! ```rust,no_run
//! use numkong::{Alignments, DEFAULT_ALIGNMENT};
//!
//! let costs = [0.0_f64, 1.0, 1.0, 0.0];
//! let bytes = f64::workspace_bytes(2, 2).unwrap();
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

use core::{
    ffi::c_void,
    mem::size_of,
    ptr::{null, null_mut},
};

use crate::{
    capabilities::{Capabilities, StatusCode, nk_capability_t, nk_size_t, nk_status_t},
    tensor::{Error, check_len},
};

/// The workspace record the C queries fill, public only so the sealed kernel constants may name it.
#[repr(C)]
#[derive(Default)]
pub struct WorkspaceRecord {
    fastest_bytes: nk_size_t,
    smallest_bytes: nk_size_t,
    bytes_per_slot: nk_size_t,
}

#[link(name = "numkong")]
unsafe extern "C" {
    fn nk_alignment_workspace_f64_best(
        rows: nk_size_t,
        columns: nk_size_t,
        workspace: *mut WorkspaceRecord,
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
        workspace: *mut WorkspaceRecord,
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
    unsafe extern "C" fn(nk_size_t, nk_size_t, *mut WorkspaceRecord, nk_capability_t, *mut c_void) -> nk_status_t;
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
    use super::{AlignmentKernel, WarpingKernel, SuperpositionKernel, WorkspaceKernel};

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
/// [`Error::ShapeMismatch`] when a matrix is not `rows × columns` long or a path is shorter than
/// `rows + columns`, and [`Error::KernelFailed`] when the kernel refuses, like on a short or
/// misaligned workspace or a pair index past its chain.
pub trait Alignments: private::Sealed {
    /// The workspace bytes [`Alignments::alignment`] and [`Alignments::warping`] take.
    fn workspace_bytes(rows: usize, columns: usize) -> Result<usize, Error> {
        let mut record = WorkspaceRecord::default();
        unsafe { Self::WORKSPACE(rows, columns, &mut record, Capabilities::CPUS.bits(), null_mut()) }.check()?;
        Ok(record.fastest_bytes)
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
    ) -> Result<(usize, f64), Error> {
        check_len(cells(rows, columns)?, similarities.len())?;
        let capacity = path_capacity(rows, columns, path_rows, path_columns)?;
        let (mut count, mut result) = (0, 0.0);
        unsafe {
            Self::ALIGNMENT(
                similarities.as_ptr(),
                rows,
                columns,
                columns * size_of::<Self>(),
                null(),
                null(),
                gap_open,
                gap_extend,
                path_rows.as_mut_ptr(),
                path_columns.as_mut_ptr(),
                capacity,
                &mut count,
                &mut result,
                workspace.as_mut_ptr().cast(),
                workspace.len(),
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok((count, result))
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
    ) -> Result<(usize, f64), Error> {
        check_len(cells(rows, columns)?, costs.len())?;
        let capacity = path_capacity(rows, columns, path_rows, path_columns)?;
        let (mut count, mut result) = (0, 0.0);
        unsafe {
            Self::WARPING(
                costs.as_ptr(),
                rows,
                columns,
                columns * size_of::<Self>(),
                null(),
                null(),
                path_rows.as_mut_ptr(),
                path_columns.as_mut_ptr(),
                capacity,
                &mut count,
                &mut result,
                workspace.as_mut_ptr().cast(),
                workspace.len(),
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok((count, result))
    }

    /// Fits the points `a[pairs_a[i]]` onto `b[pairs_b[i]]` by a proper rotation and translation.
    fn superposition(
        a: &[[Self; 3]],
        b: &[[Self; 3]],
        pairs_a: &[u32],
        pairs_b: &[u32],
    ) -> Result<Superposition, Error> {
        check_len(pairs_a.len(), pairs_b.len())?;
        let mut fit = Superposition { rotation: [0.0; 9], translation: [0.0; 3], rmsd: 0.0 };
        unsafe {
            Self::SUPERPOSITION(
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
                Capabilities::CPUS.bits(),
                null_mut(),
            )
        }
        .check()?;
        Ok(fit)
    }
}

impl Alignments for f64 {}
impl Alignments for f32 {}

/// The room both path slices share, refused below `rows + columns`.
/// The `rows × columns` cells of a matrix, or [`Error::InvalidShape`] past `usize`.
fn cells(rows: usize, columns: usize) -> Result<usize, Error> {
    rows.checked_mul(columns).ok_or(Error::InvalidShape {
        axis: 1,
        size: columns,
        reason: "matrix size overflows usize",
    })
}

fn path_capacity(rows: usize, columns: usize, path_rows: &[u32], path_columns: &[u32]) -> Result<usize, Error> {
    let capacity = path_rows.len().min(path_columns.len());
    let walk = rows.checked_add(columns).ok_or(Error::InvalidShape {
        axis: 1,
        size: columns,
        reason: "path length overflows usize",
    })?;
    match capacity >= walk {
        true => Ok(capacity),
        false => Err(Error::ShapeMismatch { axis: 0, expected: walk, got: capacity }),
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
        let mut storage = workspace(f64::workspace_bytes(3, 3).unwrap());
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
        let mut storage = workspace(f32::workspace_bytes(3, 2).unwrap());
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
}
