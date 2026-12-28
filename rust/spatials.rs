//! Batched angular and Euclidean distances over pre-packed matrices.
//!
//! This module provides:
//!
//! - [`Angulars`] / [`Euclideans`]: Low-level per-scalar batched distance traits — FFI-backed
//! - [`AngularsPackedOps`] / [`EuclideansPackedOps`]: `C = dist(A, Bᵀ)` for any [`ReadableTensor`]
//! - `AngularsPackedParallelOps` / `EuclideansPackedParallelOps`: the same over a thread pool
//! - [`SymmetricAngularsOps`] / [`SymmetricEuclideansOps`]: self-distance upper triangle
//!
//! The right-hand operand is a [`DotsPackedMatrix`] from the [`crate::dots`] module.
//!
//! File: rust/spatials.rs
//! Author: Ash Vardanian
//! Date: July 20, 2026
use core::ffi::c_void;
#[cfg(feature = "parallel")]
use core::ptr::null_mut;

#[cfg(feature = "parallel")]
use forkunion as fu;

use crate::{
    capabilities::{
        CPU, CPUStream, Capabilities, Result, Scope, Status, StatusCode, Stream, StreamAllocator, Vendor, Workspace,
        fail, nk_capability_t, nk_size_t, nk_status_t,
    },
    tensor::{Allocator, ReadableTensor, Tensor, TensorView, WritableTensor},
    types::{PlainDType, bf16, e2m1x2, e2m3, e3m2, e4m3, e5m2, f16, i4x2, u4x2},
};

#[cfg(feature = "parallel")]
use crate::capabilities::WorkerStatus;
#[cfg(feature = "parallel")]
use crate::dots::compute_thread_rows;
use crate::dots::{
    Dots, DotsPackedMatrix, PackedWorkspaceKernel, SymmetricWorkspaceKernel, validate_matrix_input,
    validate_matrix_output,
};

#[link(name = "numkong")]
unsafe extern "C" {

    // Batched angular distances
    fn nk_angulars_packed_workspace_f32_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_workspace_f32_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_f32_best(
        queries: *const f32,
        packed: *const u8,
        output: *mut f64,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_f32_best(
        vectors: *const f32,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f64,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_workspace_f64_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_workspace_f64_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_f64_best(
        queries: *const f64,
        packed: *const u8,
        output: *mut f64,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_f64_best(
        vectors: *const f64,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f64,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_workspace_f16_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_workspace_f16_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_f16_best(
        queries: *const u16,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_f16_best(
        vectors: *const u16,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_workspace_bf16_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_workspace_bf16_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_bf16_best(
        queries: *const u16,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_bf16_best(
        vectors: *const u16,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_workspace_i8_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_workspace_i8_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_i8_best(
        queries: *const i8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_i8_best(
        vectors: *const i8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_workspace_u8_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_workspace_u8_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_u8_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_u8_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_workspace_e4m3_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_workspace_e4m3_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_e4m3_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_e4m3_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_workspace_e5m2_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_workspace_e5m2_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_e5m2_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_e5m2_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_workspace_e2m3_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_workspace_e2m3_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_e2m3_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_e2m3_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_workspace_e2m1_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_workspace_e2m1_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_e2m1_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_e2m1_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_workspace_e3m2_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_workspace_e3m2_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_e3m2_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_e3m2_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_workspace_i4_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_workspace_i4_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_i4_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_i4_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_workspace_u4_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_workspace_u4_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_packed_u4_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_angulars_symmetric_u4_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    // Batched euclidean distances
    fn nk_euclideans_packed_workspace_f32_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_workspace_f32_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_f32_best(
        queries: *const f32,
        packed: *const u8,
        output: *mut f64,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_f32_best(
        vectors: *const f32,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f64,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_workspace_f64_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_workspace_f64_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_f64_best(
        queries: *const f64,
        packed: *const u8,
        output: *mut f64,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_f64_best(
        vectors: *const f64,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f64,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_workspace_f16_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_workspace_f16_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_f16_best(
        queries: *const u16,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_f16_best(
        vectors: *const u16,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_workspace_bf16_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_workspace_bf16_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_bf16_best(
        queries: *const u16,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_bf16_best(
        vectors: *const u16,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_workspace_i8_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_workspace_i8_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_i8_best(
        queries: *const i8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_i8_best(
        vectors: *const i8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_workspace_u8_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_workspace_u8_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_u8_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_u8_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_workspace_e4m3_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_workspace_e4m3_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_e4m3_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_e4m3_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_workspace_e5m2_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_workspace_e5m2_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_e5m2_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_e5m2_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_workspace_e2m3_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_workspace_e2m3_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_e2m3_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_e2m3_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_workspace_e2m1_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_workspace_e2m1_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_e2m1_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_e2m1_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_workspace_e3m2_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_workspace_e3m2_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_e3m2_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_e3m2_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_workspace_i4_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_workspace_i4_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_i4_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_i4_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_workspace_u4_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_workspace_u4_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_packed_u4_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        query_stride: nk_size_t,
        output_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_euclideans_symmetric_u4_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut f32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
}

// region: Angulars Trait

/// Low-level trait for batched __angular distance__ operations.
///
/// Given A ∈ ℝᵐˣᵏ and packed B ∈ ℝⁿˣᵏ, computes C ∈ ℝᵐˣⁿ where:
/// Cᵢⱼ = 1 − cos(θᵢⱼ) = 1 − (aᵢ · bⱼ) / (‖aᵢ‖ × ‖bⱼ‖)
///
/// Packing reuses `Dots::dots_pack` for optimal memory layout.
///
/// # When to use
///
/// Angular distance, also called cosine, is the standard similarity metric for embeddings from
/// neural language / vision models. The accumulator is widened during the dot-product step — `f32`
/// inputs accumulate in `f64`, `f16` / `bf16` in `f32`, `i8` / `u8` in `i32` / `u32` — then
/// normalised back down to [`Self::SpatialResult`]. Pre-packing the corpus is the standard pattern
/// for repeated-query retrieval.
///
/// # Errors
///
/// The kernel's [`Status`] when it refuses to run, like on a buffer of another
/// shape.
pub trait Angulars: Dots {
    /// Result type for angular distances.
    type SpatialResult: PlainDType;

    #[doc(hidden)]
    const ANGULARS_PACKED_WORKSPACE: PackedWorkspaceKernel;
    #[doc(hidden)]
    const ANGULARS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel;

    /// The scratch [`angulars_packed`](Self::angulars_packed) accepts on `stream` for `rows`,
    /// `columns` and `depth`, none on the CPU.
    fn angulars_packed_workspace(
        rows: usize,
        columns: usize,
        depth: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace> {
        let mut workspace = Workspace::default();
        let capabilities = stream.capabilities().bits();
        unsafe { Self::ANGULARS_PACKED_WORKSPACE(rows, columns, depth, &mut workspace, capabilities, stream.as_raw()) }
            .check()?;
        Ok(workspace)
    }

    /// The scratch [`angulars_symmetric`](Self::angulars_symmetric) accepts on `stream` for the
    /// rows from `rows_begin` to `rows_end`, none on the CPU.
    fn angulars_symmetric_workspace(
        vector_count: usize,
        depth: usize,
        rows_begin: usize,
        rows_end: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace> {
        let mut workspace = Workspace::default();
        let capabilities = stream.capabilities().bits();
        unsafe {
            Self::ANGULARS_SYMMETRIC_WORKSPACE(
                vector_count,
                depth,
                rows_begin,
                rows_end,
                &mut workspace,
                capabilities,
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    /// Computes angular distances between A rows and packed B columns.
    ///
    /// # Safety
    /// - `a` must point to valid memory for `rows * depth` elements with given stride
    /// - `packed` must be a buffer filled by `Dots::dots_pack`
    /// - `c` must point to valid memory for `rows` × `columns` result elements with given stride
    /// - `workspace` must point to `workspace_bytes` writable bytes on a `DEFAULT_ALIGNMENT`
    ///   boundary, a size the [`Workspace`] of
    ///   [`angulars_packed_workspace`](Self::angulars_packed_workspace) accepts
    /// - `stream` must be null or a live stream of the group `capabilities` name, null on the CPU,
    ///   and on a GPU everything above must stay alive and untouched until that stream joins
    unsafe fn angulars_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()>;

    /// Computes symmetric angular distance matrix.
    ///
    /// # Safety
    /// - `vectors` must point to valid memory for `vector_count * depth` elements
    /// - `result` must point to valid memory for `vector_count * vector_count` result elements
    /// - `workspace` must point to `workspace_bytes` writable bytes on a `DEFAULT_ALIGNMENT`
    ///   boundary, a size the [`Workspace`] of
    ///   [`angulars_symmetric_workspace`](Self::angulars_symmetric_workspace) accepts
    /// - `stream` must be null or a live stream of the group `capabilities` name, null on the CPU,
    ///   and on a GPU everything above must stay alive and untouched until that stream joins
    unsafe fn angulars_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()>;
}

/// Low-level trait for batched __euclidean distance__ operations.
///
/// Given A ∈ ℝᵐˣᵏ and packed B ∈ ℝⁿˣᵏ, computes C ∈ ℝᵐˣⁿ where:
/// Cᵢⱼ = √(max(0, ‖aᵢ‖² + ‖bⱼ‖² − 2 · aᵢ · bⱼ))
///
/// Packing reuses `Dots::dots_pack` for optimal memory layout.
///
/// # When to use
///
/// Use for ℓ₂ distance in k-NN / clustering / metric learning. The kernel computes `‖a‖² + ‖b‖² − 2
/// a·b` in the widened accumulator domain (`f32 × f32 → f64`, `f16 × f16 → f32`, `i8 × i8 → i32`,
/// …) before the square-root, so numerical cancellation is bounded. Pre-pack the reference matrix
/// once when queries are repeated against the same corpus.
///
/// # Errors
///
/// The kernel's [`Status`] when it refuses to run, like on a buffer of another
/// shape.
pub trait Euclideans: Dots {
    /// Result type for euclidean distances.
    type SpatialResult: PlainDType;

    #[doc(hidden)]
    const EUCLIDEANS_PACKED_WORKSPACE: PackedWorkspaceKernel;
    #[doc(hidden)]
    const EUCLIDEANS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel;

    /// The scratch [`euclideans_packed`](Self::euclideans_packed) accepts on `stream` for `rows`,
    /// `columns` and `depth`, none on the CPU.
    fn euclideans_packed_workspace(
        rows: usize,
        columns: usize,
        depth: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace> {
        let mut workspace = Workspace::default();
        let capabilities = stream.capabilities().bits();
        unsafe {
            Self::EUCLIDEANS_PACKED_WORKSPACE(rows, columns, depth, &mut workspace, capabilities, stream.as_raw())
        }
        .check()?;
        Ok(workspace)
    }

    /// The scratch [`euclideans_symmetric`](Self::euclideans_symmetric) accepts on `stream` for the
    /// rows from `rows_begin` to `rows_end`, none on the CPU.
    fn euclideans_symmetric_workspace(
        vector_count: usize,
        depth: usize,
        rows_begin: usize,
        rows_end: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace> {
        let mut workspace = Workspace::default();
        let capabilities = stream.capabilities().bits();
        unsafe {
            Self::EUCLIDEANS_SYMMETRIC_WORKSPACE(
                vector_count,
                depth,
                rows_begin,
                rows_end,
                &mut workspace,
                capabilities,
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    /// Computes euclidean distances between A rows and packed B columns.
    ///
    /// # Safety
    /// - `a` must point to valid memory for `rows * depth` elements with given stride
    /// - `packed` must be a buffer filled by `Dots::dots_pack`
    /// - `c` must point to valid memory for `rows` × `columns` result elements with given stride
    /// - `workspace` must point to `workspace_bytes` writable bytes on a `DEFAULT_ALIGNMENT`
    ///   boundary, a size the [`Workspace`] of
    ///   [`euclideans_packed_workspace`](Self::euclideans_packed_workspace) accepts
    /// - `stream` must be null or a live stream of the group `capabilities` name, null on the CPU,
    ///   and on a GPU everything above must stay alive and untouched until that stream joins
    unsafe fn euclideans_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()>;

    /// Computes symmetric euclidean distance matrix.
    ///
    /// # Safety
    /// - `vectors` must point to valid memory for `vector_count * depth` elements
    /// - `result` must point to valid memory for `vector_count * vector_count` result elements
    /// - `workspace` must point to `workspace_bytes` writable bytes on a `DEFAULT_ALIGNMENT`
    ///   boundary, a size the [`Workspace`] of
    ///   [`euclideans_symmetric_workspace`](Self::euclideans_symmetric_workspace) accepts
    /// - `stream` must be null or a live stream of the group `capabilities` name, null on the CPU,
    ///   and on a GPU everything above must stay alive and untouched until that stream joins
    unsafe fn euclideans_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()>;
}

impl Angulars for f32 {
    type SpatialResult = f64;

    const ANGULARS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_angulars_packed_workspace_f32_best;
    const ANGULARS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_angulars_symmetric_workspace_f32_best;

    unsafe fn angulars_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_packed_f32_best(
                queries,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn angulars_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_symmetric_f32_best(
                vectors,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Euclideans for f32 {
    type SpatialResult = f64;

    const EUCLIDEANS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_euclideans_packed_workspace_f32_best;
    const EUCLIDEANS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_euclideans_symmetric_workspace_f32_best;

    unsafe fn euclideans_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_packed_f32_best(
                queries,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn euclideans_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_symmetric_f32_best(
                vectors,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Angulars for f64 {
    type SpatialResult = f64;

    const ANGULARS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_angulars_packed_workspace_f64_best;
    const ANGULARS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_angulars_symmetric_workspace_f64_best;

    unsafe fn angulars_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_packed_f64_best(
                queries,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn angulars_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_symmetric_f64_best(
                vectors,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Euclideans for f64 {
    type SpatialResult = f64;

    const EUCLIDEANS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_euclideans_packed_workspace_f64_best;
    const EUCLIDEANS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_euclideans_symmetric_workspace_f64_best;

    unsafe fn euclideans_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_packed_f64_best(
                queries,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn euclideans_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_symmetric_f64_best(
                vectors,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Angulars for f16 {
    type SpatialResult = f32;

    const ANGULARS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_angulars_packed_workspace_f16_best;
    const ANGULARS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_angulars_symmetric_workspace_f16_best;

    unsafe fn angulars_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_packed_f16_best(
                queries as *const u16,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn angulars_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_symmetric_f16_best(
                vectors as *const u16,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Euclideans for f16 {
    type SpatialResult = f32;

    const EUCLIDEANS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_euclideans_packed_workspace_f16_best;
    const EUCLIDEANS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_euclideans_symmetric_workspace_f16_best;

    unsafe fn euclideans_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_packed_f16_best(
                queries as *const u16,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn euclideans_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_symmetric_f16_best(
                vectors as *const u16,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Angulars for bf16 {
    type SpatialResult = f32;

    const ANGULARS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_angulars_packed_workspace_bf16_best;
    const ANGULARS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_angulars_symmetric_workspace_bf16_best;

    unsafe fn angulars_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_packed_bf16_best(
                queries as *const u16,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn angulars_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_symmetric_bf16_best(
                vectors as *const u16,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Euclideans for bf16 {
    type SpatialResult = f32;

    const EUCLIDEANS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_euclideans_packed_workspace_bf16_best;
    const EUCLIDEANS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_euclideans_symmetric_workspace_bf16_best;

    unsafe fn euclideans_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_packed_bf16_best(
                queries as *const u16,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn euclideans_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_symmetric_bf16_best(
                vectors as *const u16,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Angulars for i8 {
    type SpatialResult = f32;

    const ANGULARS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_angulars_packed_workspace_i8_best;
    const ANGULARS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_angulars_symmetric_workspace_i8_best;

    unsafe fn angulars_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_packed_i8_best(
                queries,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn angulars_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_symmetric_i8_best(
                vectors,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Euclideans for i8 {
    type SpatialResult = f32;

    const EUCLIDEANS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_euclideans_packed_workspace_i8_best;
    const EUCLIDEANS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_euclideans_symmetric_workspace_i8_best;

    unsafe fn euclideans_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_packed_i8_best(
                queries,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn euclideans_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_symmetric_i8_best(
                vectors,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Angulars for u8 {
    type SpatialResult = f32;

    const ANGULARS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_angulars_packed_workspace_u8_best;
    const ANGULARS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_angulars_symmetric_workspace_u8_best;

    unsafe fn angulars_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_packed_u8_best(
                queries,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn angulars_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_symmetric_u8_best(
                vectors,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Euclideans for u8 {
    type SpatialResult = f32;

    const EUCLIDEANS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_euclideans_packed_workspace_u8_best;
    const EUCLIDEANS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_euclideans_symmetric_workspace_u8_best;

    unsafe fn euclideans_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_packed_u8_best(
                queries,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn euclideans_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_symmetric_u8_best(
                vectors,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Angulars for e4m3 {
    type SpatialResult = f32;

    const ANGULARS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_angulars_packed_workspace_e4m3_best;
    const ANGULARS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_angulars_symmetric_workspace_e4m3_best;

    unsafe fn angulars_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_packed_e4m3_best(
                queries as *const u8,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn angulars_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_symmetric_e4m3_best(
                vectors as *const u8,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Euclideans for e4m3 {
    type SpatialResult = f32;

    const EUCLIDEANS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_euclideans_packed_workspace_e4m3_best;
    const EUCLIDEANS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_euclideans_symmetric_workspace_e4m3_best;

    unsafe fn euclideans_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_packed_e4m3_best(
                queries as *const u8,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn euclideans_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_symmetric_e4m3_best(
                vectors as *const u8,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Angulars for e5m2 {
    type SpatialResult = f32;

    const ANGULARS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_angulars_packed_workspace_e5m2_best;
    const ANGULARS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_angulars_symmetric_workspace_e5m2_best;

    unsafe fn angulars_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_packed_e5m2_best(
                queries as *const u8,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn angulars_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_symmetric_e5m2_best(
                vectors as *const u8,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Euclideans for e5m2 {
    type SpatialResult = f32;

    const EUCLIDEANS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_euclideans_packed_workspace_e5m2_best;
    const EUCLIDEANS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_euclideans_symmetric_workspace_e5m2_best;

    unsafe fn euclideans_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_packed_e5m2_best(
                queries as *const u8,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn euclideans_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_symmetric_e5m2_best(
                vectors as *const u8,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Angulars for e2m3 {
    type SpatialResult = f32;

    const ANGULARS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_angulars_packed_workspace_e2m3_best;
    const ANGULARS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_angulars_symmetric_workspace_e2m3_best;

    unsafe fn angulars_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_packed_e2m3_best(
                queries as *const u8,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn angulars_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_symmetric_e2m3_best(
                vectors as *const u8,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Angulars for e2m1x2 {
    type SpatialResult = f32;

    const ANGULARS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_angulars_packed_workspace_e2m1_best;
    const ANGULARS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_angulars_symmetric_workspace_e2m1_best;

    unsafe fn angulars_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_packed_e2m1_best(
                queries as *const u8,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn angulars_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_symmetric_e2m1_best(
                vectors as *const u8,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Euclideans for e2m3 {
    type SpatialResult = f32;

    const EUCLIDEANS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_euclideans_packed_workspace_e2m3_best;
    const EUCLIDEANS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_euclideans_symmetric_workspace_e2m3_best;

    unsafe fn euclideans_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_packed_e2m3_best(
                queries as *const u8,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn euclideans_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_symmetric_e2m3_best(
                vectors as *const u8,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Euclideans for e2m1x2 {
    type SpatialResult = f32;

    const EUCLIDEANS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_euclideans_packed_workspace_e2m1_best;
    const EUCLIDEANS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_euclideans_symmetric_workspace_e2m1_best;

    unsafe fn euclideans_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_packed_e2m1_best(
                queries as *const u8,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn euclideans_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_symmetric_e2m1_best(
                vectors as *const u8,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Angulars for e3m2 {
    type SpatialResult = f32;

    const ANGULARS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_angulars_packed_workspace_e3m2_best;
    const ANGULARS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_angulars_symmetric_workspace_e3m2_best;

    unsafe fn angulars_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_packed_e3m2_best(
                queries as *const u8,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn angulars_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_symmetric_e3m2_best(
                vectors as *const u8,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Euclideans for e3m2 {
    type SpatialResult = f32;

    const EUCLIDEANS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_euclideans_packed_workspace_e3m2_best;
    const EUCLIDEANS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_euclideans_symmetric_workspace_e3m2_best;

    unsafe fn euclideans_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::SpatialResult,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_packed_e3m2_best(
                queries as *const u8,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn euclideans_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::SpatialResult,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_symmetric_e3m2_best(
                vectors as *const u8,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}
// Manual impls for 4-bit packed types: k must be multiplied by 2, storage to nibbles.

impl Angulars for u4x2 {
    type SpatialResult = f32;

    const ANGULARS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_angulars_packed_workspace_u4_best;
    const ANGULARS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_angulars_symmetric_workspace_u4_best;
    unsafe fn angulars_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut f32,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_packed_u4_best(
                queries as *const u8,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
    unsafe fn angulars_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut f32,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_symmetric_u4_best(
                vectors as *const u8,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}
impl Euclideans for u4x2 {
    type SpatialResult = f32;

    const EUCLIDEANS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_euclideans_packed_workspace_u4_best;
    const EUCLIDEANS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_euclideans_symmetric_workspace_u4_best;
    unsafe fn euclideans_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut f32,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_packed_u4_best(
                queries as *const u8,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
    unsafe fn euclideans_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut f32,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_symmetric_u4_best(
                vectors as *const u8,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}
impl Angulars for i4x2 {
    type SpatialResult = f32;

    const ANGULARS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_angulars_packed_workspace_i4_best;
    const ANGULARS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_angulars_symmetric_workspace_i4_best;
    unsafe fn angulars_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut f32,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_packed_i4_best(
                queries as *const u8,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
    unsafe fn angulars_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut f32,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_angulars_symmetric_i4_best(
                vectors as *const u8,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}
impl Euclideans for i4x2 {
    type SpatialResult = f32;

    const EUCLIDEANS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_euclideans_packed_workspace_i4_best;
    const EUCLIDEANS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_euclideans_symmetric_workspace_i4_best;
    unsafe fn euclideans_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut f32,
        rows: usize,
        columns: usize,
        depth: usize,
        query_stride: usize,
        output_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_packed_i4_best(
                queries as *const u8,
                packed,
                output,
                rows,
                columns,
                depth,
                query_stride,
                output_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
    unsafe fn euclideans_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut f32,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_euclideans_symmetric_i4_best(
                vectors as *const u8,
                vector_count,
                depth,
                stride,
                result,
                result_stride,
                rows_begin,
                rows_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

// endregion: Angulars Trait

// region: Tensor Spatial Distances

impl<Scalar: Angulars, Alloc: Allocator + Clone, const MAX_RANK: usize> Tensor<Scalar, Alloc, MAX_RANK> {
    /// Computes angular distances between rows of self and packed B matrix.
    pub fn angulars_packed<PackedAlloc: StreamAllocator<Vendor = CPU>>(
        &self,
        packed_right: &DotsPackedMatrix<Scalar, PackedAlloc>,
    ) -> Result<Tensor<Scalar::SpatialResult, Alloc, MAX_RANK>> {
        AngularsPackedOps::angulars_packed(self, packed_right)
    }
}

impl<Scalar: Euclideans, Alloc: Allocator + Clone, const MAX_RANK: usize> Tensor<Scalar, Alloc, MAX_RANK> {
    /// Computes euclidean distances between rows of self and packed B matrix.
    pub fn euclideans_packed<PackedAlloc: StreamAllocator<Vendor = CPU>>(
        &self,
        packed_right: &DotsPackedMatrix<Scalar, PackedAlloc>,
    ) -> Result<Tensor<Scalar::SpatialResult, Alloc, MAX_RANK>> {
        EuclideansPackedOps::euclideans_packed(self, packed_right)
    }
}

// Parallel spatial distance implementations
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
impl<Scalar: Angulars + Clone + Send + Sync, Alloc: Allocator + Clone, const MAX_RANK: usize>
    Tensor<Scalar, Alloc, MAX_RANK>
where
    Scalar::SpatialResult: Send + Sync,
{
    /// Parallel symmetric angular distance matrix.
    pub fn angulars_symmetric_parallel(
        &self,
        pool: &mut fu::ThreadPool,
    ) -> Result<Tensor<Scalar::SpatialResult, Alloc, MAX_RANK>> {
        let (vector_count, _) = validate_matrix_input(self)?;
        let mut result =
            Tensor::full_in(&[vector_count, vector_count], Scalar::SpatialResult::default(), self.allocator().clone())?;
        self.angulars_symmetric_parallel_into(&mut result, pool)?;
        Ok(result)
    }

    /// Parallel symmetric angular distances into pre-allocated output.
    /// Only the upper triangle is written.
    pub fn angulars_symmetric_parallel_into<OutputTensor, const OUTPUT_MAX_RANK: usize>(
        &self,
        output: &mut OutputTensor,
        pool: &mut fu::ThreadPool,
    ) -> Result<()>
    where
        OutputTensor: WritableTensor<Scalar::SpatialResult, OUTPUT_MAX_RANK>,
    {
        let (vector_count, depth) = validate_matrix_input(self)?;
        validate_matrix_output::<Scalar::SpatialResult, _, OUTPUT_MAX_RANK>(output, vector_count, vector_count)?;
        let num_threads = pool.threads_count().max(1);
        let vectors_ptr = fu::SyncConstPtr::new(self.as_ptr());
        let result_ptr = fu::SyncMutPtr::new(output.as_mut_ptr());
        let stride = self.stride_bytes(0) as usize;
        let result_stride = output.stride_bytes(0) as usize;

        let failure = WorkerStatus::default();
        let failure = &failure;
        pool.broadcast(move |thread_index, _colocation_index| {
            if let Err(error) = crate::capabilities::configure_cpu_thread() {
                failure.record(Err(error));
                return;
            }
            let (rows_begin, rows_end) = compute_thread_rows(thread_index, num_threads, vector_count);
            unsafe {
                failure.record(Scalar::angulars_symmetric(
                    vectors_ptr.as_ptr(),
                    vector_count,
                    depth,
                    stride,
                    result_ptr.as_ptr(),
                    result_stride,
                    rows_begin,
                    rows_end,
                    null_mut(),
                    0,
                    Capabilities::CPUS,
                    null_mut(),
                ));
            }
        });
        failure.check()
    }
}

#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
impl<Scalar: Euclideans + Clone + Send + Sync, Alloc: Allocator + Clone, const MAX_RANK: usize>
    Tensor<Scalar, Alloc, MAX_RANK>
where
    Scalar::SpatialResult: Send + Sync,
{
    /// Parallel symmetric euclidean distance matrix.
    pub fn euclideans_symmetric_parallel(
        &self,
        pool: &mut fu::ThreadPool,
    ) -> Result<Tensor<Scalar::SpatialResult, Alloc, MAX_RANK>> {
        let (vector_count, _) = validate_matrix_input(self)?;
        let mut result =
            Tensor::full_in(&[vector_count, vector_count], Scalar::SpatialResult::default(), self.allocator().clone())?;
        self.euclideans_symmetric_parallel_into(&mut result, pool)?;
        Ok(result)
    }

    /// Parallel symmetric euclidean distances into pre-allocated output.
    /// Only the upper triangle is written.
    pub fn euclideans_symmetric_parallel_into<OutputTensor, const OUTPUT_MAX_RANK: usize>(
        &self,
        output: &mut OutputTensor,
        pool: &mut fu::ThreadPool,
    ) -> Result<()>
    where
        OutputTensor: WritableTensor<Scalar::SpatialResult, OUTPUT_MAX_RANK>,
    {
        let (vector_count, depth) = validate_matrix_input(self)?;
        validate_matrix_output::<Scalar::SpatialResult, _, OUTPUT_MAX_RANK>(output, vector_count, vector_count)?;
        let num_threads = pool.threads_count().max(1);
        let vectors_ptr = fu::SyncConstPtr::new(self.as_ptr());
        let result_ptr = fu::SyncMutPtr::new(output.as_mut_ptr());
        let stride = self.stride_bytes(0) as usize;
        let result_stride = output.stride_bytes(0) as usize;

        let failure = WorkerStatus::default();
        let failure = &failure;
        pool.broadcast(move |thread_index, _colocation_index| {
            if let Err(error) = crate::capabilities::configure_cpu_thread() {
                failure.record(Err(error));
                return;
            }
            let (rows_begin, rows_end) = compute_thread_rows(thread_index, num_threads, vector_count);
            unsafe {
                failure.record(Scalar::euclideans_symmetric(
                    vectors_ptr.as_ptr(),
                    vector_count,
                    depth,
                    stride,
                    result_ptr.as_ptr(),
                    result_stride,
                    rows_begin,
                    rows_end,
                    null_mut(),
                    0,
                    Capabilities::CPUS,
                    null_mut(),
                ));
            }
        });
        failure.check()
    }
}

// endregion: Tensor Spatial Distances

// region: Angulars Packed Ops

/// Extension trait: packed angular distances (`C = angular(A, Bᵀ)`) for any immutable tensor
/// reference — owned [`Tensor`], borrowed [`TensorView`], or [`TensorSpan`](crate::TensorSpan).
///
/// Blanket-implemented for every [`ReadableTensor`], so an `A` operand backed by an mmap'd view can
/// score against a pre-packed [`DotsPackedMatrix`] without first materializing an owned copy. The
/// allocating entry point allocates its result through a clone of `self`'s allocator.
pub trait AngularsPackedOps<Scalar: Angulars, const MAX_RANK: usize>: ReadableTensor<Scalar, MAX_RANK> {
    /// Angular distances: C = angular(self, packed_rightᵀ)
    ///
    /// self must be 2D __\[m,k\]__ with contiguous rows. packed_right contains B __\[n,k\]__
    /// packed. Returns C __\[m,n\]__, allocated like `self`.
    ///
    /// Returns `Err` if:
    /// - self is not 2D
    /// - self has non-contiguous rows
    /// - inner dimensions don't match
    /// - output allocation fails
    /// - the kernel refuses `packed_right`, like one of another shape
    fn angulars_packed<PackedAlloc: StreamAllocator<Vendor = CPU>>(
        &self,
        packed_right: &DotsPackedMatrix<Scalar, PackedAlloc>,
    ) -> Result<Tensor<Scalar::SpatialResult, Self::Alloc, MAX_RANK>>
    where
        Self::Alloc: Clone,
    {
        let (rows, _) = validate_matrix_input(self)?;
        let columns = packed_right.shape()?.columns;
        let mut output = Tensor::full_in(&[rows, columns], Scalar::SpatialResult::default(), self.allocator().clone())?;
        self.angulars_packed_into(packed_right, &mut output)?;
        Ok(output)
    }

    /// Angular distances into an existing output, avoiding allocation.
    ///
    /// Any [`WritableTensor`] with contiguous rows works, including a mutable tensor or a span.
    /// Provide one row per query and one column per packed vector. The kernel overwrites
    /// every output element without reading its previous value.
    fn angulars_packed_into<PackedAlloc, OutputTensor, const OUTPUT_MAX_RANK: usize>(
        &self,
        packed_right: &DotsPackedMatrix<Scalar, PackedAlloc>,
        output: &mut OutputTensor,
    ) -> Result<()>
    where
        PackedAlloc: StreamAllocator<Vendor = CPU>,
        OutputTensor: WritableTensor<Scalar::SpatialResult, OUTPUT_MAX_RANK>,
    {
        CPUStream::default().scope(|scope| self.angulars_packed_into_on(packed_right, output, &mut [], scope))
    }

    /// Queue [`angulars_packed_into`](Self::angulars_packed_into) on the scoped stream.
    ///
    /// The query rows must have the pack's depth, and `results` must have one row per query and one
    /// column per packed vector. A pack from a stream of other capabilities returns
    /// [`Status::MissingKernel`](crate::Status), as its device takes another layout.
    /// The CPU kernels refuse a pack of another shape, but a GPU launch never checks the sizes
    /// against the pack and relies on the caller to match it.
    ///
    /// On a GPU the queries, `packed_right` and `results` must all lie in memory the device
    /// reaches, such as blocks from a [`CUDAUnifiedAllocator`](crate::CUDAUnifiedAllocator).
    /// Otherwise the runtime reports [`Status::DeviceMemoryMismatch`](crate::Status). The scope
    /// holds every borrow until queued work completes.
    ///
    /// A GPU may need `workspace`, memory it reaches on a `DEFAULT_ALIGNMENT` boundary of a size
    /// the [`Workspace`] of [`Angulars::angulars_packed_workspace`] accepts, and an empty one is
    /// enough where that asks for none, as on the CPU.
    fn angulars_packed_into_on<
        'scope,
        V: Vendor,
        PackedAlloc: StreamAllocator<Vendor = V>,
        Results,
        const RESULTS_MAX_RANK: usize,
    >(
        &'scope self,
        packed_right: &'scope DotsPackedMatrix<Scalar, PackedAlloc>,
        results: &'scope mut Results,
        workspace: &'scope mut [u8],
        scope: &'scope Scope<'scope, '_, V>,
    ) -> Result<()>
    where
        Results: WritableTensor<Scalar::SpatialResult, RESULTS_MAX_RANK>,
    {
        let (row_count, depth) = validate_matrix_input(self)?;
        let &[_, columns] = results.shape() else {
            return Err(fail(Status::UnexpectedDimensions, "the results must have 2 dimensions"));
        };
        validate_matrix_output::<Scalar::SpatialResult, _, RESULTS_MAX_RANK>(results, row_count, columns)?;
        let stream = scope.stream();
        unsafe {
            Scalar::angulars_packed(
                self.as_ptr(),
                packed_right.packed_for(stream.capabilities())?,
                results.as_mut_ptr(),
                row_count,
                columns,
                depth,
                self.stride_bytes(0) as usize,
                results.stride_bytes(0) as usize,
                workspace.as_mut_ptr(),
                workspace.len(),
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }
}

impl<Scalar: Angulars, const MAX_RANK: usize, A: ReadableTensor<Scalar, MAX_RANK>> AngularsPackedOps<Scalar, MAX_RANK>
    for A
{
}

/// Extension trait: parallel packed angular distances for any immutable tensor reference.
///
/// The parallel counterpart of [`AngularsPackedOps`], blanket-implemented for every
/// [`ReadableTensor`] whose scalar can cross thread boundaries.
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
pub trait AngularsPackedParallelOps<Scalar, const MAX_RANK: usize>: ReadableTensor<Scalar, MAX_RANK>
where
    Scalar: Angulars + Clone + Send + Sync,
    Scalar::SpatialResult: Send + Sync,
{
    /// Parallel angular distances into pre-allocated output.
    ///
    /// Distributes rows of A across threads; each computes its portion of C.
    ///
    /// # Arguments
    /// - `packed_right` - Pre-packed B matrix from `DotsPackedMatrix::new[_transposed]`
    /// - `c` - Pre-allocated output tensor of shape [m, n]
    /// - `pool` - Pre-constructed thread pool
    ///
    /// The output may be a `&mut Tensor<...>` or a `&mut TensorSpan<...>` — any
    /// writable tensor container that implements [`WritableTensor`]. The kernel
    /// overwrites `c` and need not see initialized memory.
    ///
    /// # Example
    /// ```ignore
    /// use numkong::{DotsPackedMatrix, Tensor};
    /// use forkunion::ThreadPool;
    ///
    /// let topology = forkunion::Topology::new().unwrap();
    /// let mut pool = ThreadPool::spawn(&topology, 4).unwrap();
    /// let a = Tensor::<f32>::full(&[1024, 512], 1.0).unwrap();
    /// let b = Tensor::<f32>::full(&[256, 512], 1.0).unwrap();
    /// let b_packed = DotsPackedMatrix::new(&b).unwrap();
    /// let mut output = Tensor::<f32>::full(&[1024, 256], 0.0).unwrap();
    /// a.angulars_packed_parallel_into(&b_packed, &mut output, &mut pool).unwrap();
    /// ```
    fn angulars_packed_parallel_into<PackedAlloc, OutputTensor, const OUTPUT_MAX_RANK: usize>(
        &self,
        packed_right: &DotsPackedMatrix<Scalar, PackedAlloc>,
        output: &mut OutputTensor,
        pool: &mut fu::ThreadPool,
    ) -> Result<()>
    where
        PackedAlloc: StreamAllocator<Vendor = CPU>,
        OutputTensor: WritableTensor<Scalar::SpatialResult, OUTPUT_MAX_RANK>,
    {
        let (rows, depth) = validate_matrix_input(self)?;
        let &[_, columns] = output.shape() else {
            return Err(fail(Status::UnexpectedDimensions, "the output must have 2 dimensions"));
        };
        validate_matrix_output::<Scalar::SpatialResult, _, OUTPUT_MAX_RANK>(output, rows, columns)?;

        let queries_ptr = fu::SyncConstPtr::new(self.as_ptr());
        let output_ptr = fu::SyncMutPtr::new(output.as_mut_ptr());
        let packed_ptr = fu::SyncConstPtr::new(packed_right.packed_for(Capabilities::CPUS)?);
        let query_stride = self.stride_bytes(0) as usize;
        let output_stride = output.stride_bytes(0) as usize;
        let num_threads = pool.threads_count().max(1);
        let rows_per_thread = rows.div_ceil(num_threads);

        let failure = WorkerStatus::default();
        let failure = &failure;
        pool.broadcast(move |thread_index, _colocation_index| {
            if let Err(error) = crate::capabilities::configure_cpu_thread() {
                failure.record(Err(error));
                return;
            }
            let row_start = thread_index * rows_per_thread;
            if row_start >= rows {
                return;
            }
            let row_end = (row_start + rows_per_thread).min(rows);
            unsafe {
                let a_row = (queries_ptr.as_ptr() as *const u8).add(row_start * query_stride) as *const Scalar;
                let c_row =
                    (output_ptr.as_ptr() as *mut u8).add(row_start * output_stride) as *mut Scalar::SpatialResult;
                failure.record(Scalar::angulars_packed(
                    a_row,
                    packed_ptr.as_ptr(),
                    c_row,
                    row_end - row_start,
                    columns,
                    depth,
                    query_stride,
                    output_stride,
                    null_mut(),
                    0,
                    Capabilities::CPUS,
                    null_mut(),
                ));
            }
        });
        failure.check()
    }

    /// Parallel angular distances with allocation.
    fn angulars_packed_parallel<PackedAlloc: StreamAllocator<Vendor = CPU>>(
        &self,
        packed_right: &DotsPackedMatrix<Scalar, PackedAlloc>,
        pool: &mut fu::ThreadPool,
    ) -> Result<Tensor<Scalar::SpatialResult, Self::Alloc, MAX_RANK>>
    where
        Self::Alloc: Clone,
    {
        let (rows, _) = validate_matrix_input(self)?;
        let columns = packed_right.shape()?.columns;
        let mut output = Tensor::full_in(&[rows, columns], Scalar::SpatialResult::default(), self.allocator().clone())?;
        self.angulars_packed_parallel_into(packed_right, &mut output, pool)?;
        Ok(output)
    }
}

#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
impl<Scalar, const MAX_RANK: usize, A> AngularsPackedParallelOps<Scalar, MAX_RANK> for A
where
    Scalar: Angulars + Clone + Send + Sync,
    Scalar::SpatialResult: Send + Sync,
    A: ReadableTensor<Scalar, MAX_RANK>,
{
}

// endregion: Angulars Packed Ops

// region: Euclideans Packed Ops

/// Extension trait: packed euclidean distances (`C = euclidean(A, Bᵀ)`) for any immutable tensor
/// reference — owned [`Tensor`], borrowed [`TensorView`], or [`TensorSpan`](crate::TensorSpan).
///
/// Blanket-implemented for every [`ReadableTensor`], so an `A` operand backed by an mmap'd view can
/// score against a pre-packed [`DotsPackedMatrix`] without first materializing an owned copy. The
/// allocating entry point allocates its result through a clone of `self`'s allocator.
pub trait EuclideansPackedOps<Scalar: Euclideans, const MAX_RANK: usize>: ReadableTensor<Scalar, MAX_RANK> {
    /// Euclidean distances: C = euclidean(self, packed_rightᵀ)
    ///
    /// self must be 2D __\[m,k\]__ with contiguous rows. packed_right contains B __\[n,k\]__
    /// packed. Returns C __\[m,n\]__, allocated like `self`.
    ///
    /// Returns `Err` if:
    /// - self is not 2D
    /// - self has non-contiguous rows
    /// - inner dimensions don't match
    /// - output allocation fails
    /// - the kernel refuses `packed_right`, like one of another shape
    fn euclideans_packed<PackedAlloc: StreamAllocator<Vendor = CPU>>(
        &self,
        packed_right: &DotsPackedMatrix<Scalar, PackedAlloc>,
    ) -> Result<Tensor<Scalar::SpatialResult, Self::Alloc, MAX_RANK>>
    where
        Self::Alloc: Clone,
    {
        let (rows, _) = validate_matrix_input(self)?;
        let columns = packed_right.shape()?.columns;
        let mut output = Tensor::full_in(&[rows, columns], Scalar::SpatialResult::default(), self.allocator().clone())?;
        self.euclideans_packed_into(packed_right, &mut output)?;
        Ok(output)
    }

    /// Euclidean distances into an existing output, avoiding allocation.
    ///
    /// Any [`WritableTensor`] with contiguous rows works, including a mutable tensor or a span.
    /// Provide one row per query and one column per packed vector. The kernel overwrites
    /// every output element without reading its previous value.
    fn euclideans_packed_into<PackedAlloc, OutputTensor, const OUTPUT_MAX_RANK: usize>(
        &self,
        packed_right: &DotsPackedMatrix<Scalar, PackedAlloc>,
        output: &mut OutputTensor,
    ) -> Result<()>
    where
        PackedAlloc: StreamAllocator<Vendor = CPU>,
        OutputTensor: WritableTensor<Scalar::SpatialResult, OUTPUT_MAX_RANK>,
    {
        CPUStream::default().scope(|scope| self.euclideans_packed_into_on(packed_right, output, &mut [], scope))
    }

    /// Queue [`euclideans_packed_into`](Self::euclideans_packed_into) on the scoped stream.
    ///
    /// The query rows must have the pack's depth, and `results` must have one row per query and one
    /// column per packed vector. A pack from a stream of other capabilities returns
    /// [`Status::MissingKernel`](crate::Status), as its device takes another layout.
    /// The CPU kernels refuse a pack of another shape, but a GPU launch never checks the sizes
    /// against the pack and relies on the caller to match it.
    ///
    /// On a GPU the queries, `packed_right` and `results` must all lie in memory the device
    /// reaches, such as blocks from a [`CUDAUnifiedAllocator`](crate::CUDAUnifiedAllocator).
    /// Otherwise the runtime reports [`Status::DeviceMemoryMismatch`](crate::Status). The scope
    /// holds every borrow until queued work completes.
    ///
    /// A GPU may need `workspace`, memory it reaches on a `DEFAULT_ALIGNMENT` boundary of a size
    /// the [`Workspace`] of [`Euclideans::euclideans_packed_workspace`] accepts, and an empty one
    /// is enough where that asks for none, as on the CPU.
    fn euclideans_packed_into_on<
        'scope,
        V: Vendor,
        PackedAlloc: StreamAllocator<Vendor = V>,
        Results,
        const RESULTS_MAX_RANK: usize,
    >(
        &'scope self,
        packed_right: &'scope DotsPackedMatrix<Scalar, PackedAlloc>,
        results: &'scope mut Results,
        workspace: &'scope mut [u8],
        scope: &'scope Scope<'scope, '_, V>,
    ) -> Result<()>
    where
        Results: WritableTensor<Scalar::SpatialResult, RESULTS_MAX_RANK>,
    {
        let (row_count, depth) = validate_matrix_input(self)?;
        let &[_, columns] = results.shape() else {
            return Err(fail(Status::UnexpectedDimensions, "the results must have 2 dimensions"));
        };
        validate_matrix_output::<Scalar::SpatialResult, _, RESULTS_MAX_RANK>(results, row_count, columns)?;
        let stream = scope.stream();
        unsafe {
            Scalar::euclideans_packed(
                self.as_ptr(),
                packed_right.packed_for(stream.capabilities())?,
                results.as_mut_ptr(),
                row_count,
                columns,
                depth,
                self.stride_bytes(0) as usize,
                results.stride_bytes(0) as usize,
                workspace.as_mut_ptr(),
                workspace.len(),
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }
}

impl<Scalar: Euclideans, const MAX_RANK: usize, A: ReadableTensor<Scalar, MAX_RANK>>
    EuclideansPackedOps<Scalar, MAX_RANK> for A
{
}

/// Extension trait: parallel packed euclidean distances for any immutable tensor reference.
///
/// The parallel counterpart of [`EuclideansPackedOps`], blanket-implemented for every
/// [`ReadableTensor`] whose scalar can cross thread boundaries.
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
pub trait EuclideansPackedParallelOps<Scalar, const MAX_RANK: usize>: ReadableTensor<Scalar, MAX_RANK>
where
    Scalar: Euclideans + Clone + Send + Sync,
    Scalar::SpatialResult: Send + Sync,
{
    /// Parallel euclidean distances into pre-allocated output.
    ///
    /// Distributes rows of A across threads; each computes its portion of C.
    ///
    /// # Arguments
    /// - `packed_right` - Pre-packed B matrix from `DotsPackedMatrix::new[_transposed]`
    /// - `c` - Pre-allocated output tensor of shape [m, n]
    /// - `pool` - Pre-constructed thread pool
    ///
    /// The output may be a `&mut Tensor<...>` or a `&mut TensorSpan<...>` — any
    /// writable tensor container that implements [`WritableTensor`]. The kernel
    /// overwrites `c` and need not see initialized memory.
    ///
    /// # Example
    /// ```ignore
    /// use numkong::{DotsPackedMatrix, Tensor};
    /// use forkunion::ThreadPool;
    ///
    /// let topology = forkunion::Topology::new().unwrap();
    /// let mut pool = ThreadPool::spawn(&topology, 4).unwrap();
    /// let a = Tensor::<f32>::full(&[1024, 512], 1.0).unwrap();
    /// let b = Tensor::<f32>::full(&[256, 512], 1.0).unwrap();
    /// let b_packed = DotsPackedMatrix::new(&b).unwrap();
    /// let mut output = Tensor::<f32>::full(&[1024, 256], 0.0).unwrap();
    /// a.euclideans_packed_parallel_into(&b_packed, &mut output, &mut pool).unwrap();
    /// ```
    fn euclideans_packed_parallel_into<PackedAlloc, OutputTensor, const OUTPUT_MAX_RANK: usize>(
        &self,
        packed_right: &DotsPackedMatrix<Scalar, PackedAlloc>,
        output: &mut OutputTensor,
        pool: &mut fu::ThreadPool,
    ) -> Result<()>
    where
        PackedAlloc: StreamAllocator<Vendor = CPU>,
        OutputTensor: WritableTensor<Scalar::SpatialResult, OUTPUT_MAX_RANK>,
    {
        let (rows, depth) = validate_matrix_input(self)?;
        let &[_, columns] = output.shape() else {
            return Err(fail(Status::UnexpectedDimensions, "the output must have 2 dimensions"));
        };
        validate_matrix_output::<Scalar::SpatialResult, _, OUTPUT_MAX_RANK>(output, rows, columns)?;

        let queries_ptr = fu::SyncConstPtr::new(self.as_ptr());
        let output_ptr = fu::SyncMutPtr::new(output.as_mut_ptr());
        let packed_ptr = fu::SyncConstPtr::new(packed_right.packed_for(Capabilities::CPUS)?);
        let query_stride = self.stride_bytes(0) as usize;
        let output_stride = output.stride_bytes(0) as usize;
        let num_threads = pool.threads_count().max(1);
        let rows_per_thread = rows.div_ceil(num_threads);

        let failure = WorkerStatus::default();
        let failure = &failure;
        pool.broadcast(move |thread_index, _colocation_index| {
            if let Err(error) = crate::capabilities::configure_cpu_thread() {
                failure.record(Err(error));
                return;
            }
            let row_start = thread_index * rows_per_thread;
            if row_start >= rows {
                return;
            }
            let row_end = (row_start + rows_per_thread).min(rows);
            unsafe {
                let a_row = (queries_ptr.as_ptr() as *const u8).add(row_start * query_stride) as *const Scalar;
                let c_row =
                    (output_ptr.as_ptr() as *mut u8).add(row_start * output_stride) as *mut Scalar::SpatialResult;
                failure.record(Scalar::euclideans_packed(
                    a_row,
                    packed_ptr.as_ptr(),
                    c_row,
                    row_end - row_start,
                    columns,
                    depth,
                    query_stride,
                    output_stride,
                    null_mut(),
                    0,
                    Capabilities::CPUS,
                    null_mut(),
                ));
            }
        });
        failure.check()
    }

    /// Parallel euclidean distances with allocation.
    fn euclideans_packed_parallel<PackedAlloc: StreamAllocator<Vendor = CPU>>(
        &self,
        packed_right: &DotsPackedMatrix<Scalar, PackedAlloc>,
        pool: &mut fu::ThreadPool,
    ) -> Result<Tensor<Scalar::SpatialResult, Self::Alloc, MAX_RANK>>
    where
        Self::Alloc: Clone,
    {
        let (rows, _) = validate_matrix_input(self)?;
        let columns = packed_right.shape()?.columns;
        let mut output = Tensor::full_in(&[rows, columns], Scalar::SpatialResult::default(), self.allocator().clone())?;
        self.euclideans_packed_parallel_into(packed_right, &mut output, pool)?;
        Ok(output)
    }
}

#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
impl<Scalar, const MAX_RANK: usize, A> EuclideansPackedParallelOps<Scalar, MAX_RANK> for A
where
    Scalar: Euclideans + Clone + Send + Sync,
    Scalar::SpatialResult: Send + Sync,
    A: ReadableTensor<Scalar, MAX_RANK>,
{
}

// endregion: Euclideans Packed Ops

// region: TensorView
impl<'queries, Scalar: Angulars, const MAX_RANK: usize, Alloc: Allocator>
    TensorView<'queries, Scalar, MAX_RANK, Alloc>
{
    /// Computes symmetric angular distance matrix for a set of vectors.
    pub fn angulars_symmetric(&self) -> Result<Tensor<Scalar::SpatialResult, Alloc, MAX_RANK>>
    where
        Alloc: Clone,
    {
        let (vector_count, _) = validate_matrix_input(self)?;
        let mut result =
            Tensor::full_in(&[vector_count, vector_count], Scalar::SpatialResult::default(), self.allocator().clone())?;
        self.angulars_symmetric_into(&mut result)?;
        Ok(result)
    }

    /// Computes symmetric angular distances into pre-allocated output, touching only the upper
    /// triangle of it.
    pub fn angulars_symmetric_into<OutputTensor, const OUTPUT_MAX_RANK: usize>(
        &self,
        output: &mut OutputTensor,
    ) -> Result<()>
    where
        OutputTensor: WritableTensor<Scalar::SpatialResult, OUTPUT_MAX_RANK>,
    {
        CPUStream::default().scope(|scope| self.angulars_symmetric_into_on(output, &mut [], scope))
    }
}

impl<'queries, Scalar: Euclideans, const MAX_RANK: usize, Alloc: Allocator>
    TensorView<'queries, Scalar, MAX_RANK, Alloc>
{
    /// Computes symmetric euclidean distance matrix for a set of vectors.
    pub fn euclideans_symmetric(&self) -> Result<Tensor<Scalar::SpatialResult, Alloc, MAX_RANK>>
    where
        Alloc: Clone,
    {
        let (vector_count, _) = validate_matrix_input(self)?;
        let mut result =
            Tensor::full_in(&[vector_count, vector_count], Scalar::SpatialResult::default(), self.allocator().clone())?;
        self.euclideans_symmetric_into(&mut result)?;
        Ok(result)
    }

    /// Computes symmetric euclidean distances into pre-allocated output, touching only the upper
    /// triangle of it.
    pub fn euclideans_symmetric_into<OutputTensor, const OUTPUT_MAX_RANK: usize>(
        &self,
        output: &mut OutputTensor,
    ) -> Result<()>
    where
        OutputTensor: WritableTensor<Scalar::SpatialResult, OUTPUT_MAX_RANK>,
    {
        CPUStream::default().scope(|scope| self.euclideans_symmetric_into_on(output, &mut [], scope))
    }
}

// endregion: TensorView

// region: Symmetric Extension Traits
/// Extension trait: symmetric angular-distance matrix for any [`ReadableTensor`] implementor.
pub trait SymmetricAngularsOps<Scalar: Angulars, const MAX_RANK: usize>: ReadableTensor<Scalar, MAX_RANK> {
    /// Computes the upper triangle of the symmetric angular-distance matrix of the rows
    /// with themselves.
    fn angulars_symmetric(&self) -> Result<Tensor<Scalar::SpatialResult, Self::Alloc, MAX_RANK>>
    where
        Self::Alloc: Clone,
    {
        self.view().angulars_symmetric()
    }

    /// Writes the symmetric angular-distance matrix into pre-allocated output, touching only the
    /// upper triangle of it.
    fn angulars_symmetric_into<Out, const OUTPUT_MAX_RANK: usize>(&self, output: &mut Out) -> Result<()>
    where
        Out: WritableTensor<Scalar::SpatialResult, OUTPUT_MAX_RANK>,
    {
        self.view().angulars_symmetric_into(output)
    }

    /// [`angulars_symmetric_into`](Self::angulars_symmetric_into) queued on the stream of `scope`,
    /// its operands in memory the device reaches, as [`crate::DotsPackedOps::dots_packed_into_on`]
    /// asks.
    /// Its `workspace` is one [`Angulars::angulars_symmetric_workspace`] accepts for every row.
    fn angulars_symmetric_into_on<'scope, Out, const OUTPUT_MAX_RANK: usize>(
        &'scope self,
        output: &'scope mut Out,
        workspace: &'scope mut [u8],
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<()>
    where
        Out: WritableTensor<Scalar::SpatialResult, OUTPUT_MAX_RANK>,
    {
        let (vector_count, depth) = validate_matrix_input(self)?;
        validate_matrix_output::<Scalar::SpatialResult, _, OUTPUT_MAX_RANK>(output, vector_count, vector_count)?;
        let stream = scope.stream();
        unsafe {
            Scalar::angulars_symmetric(
                self.as_ptr(),
                vector_count,
                depth,
                self.stride_bytes(0) as usize,
                output.as_mut_ptr(),
                output.stride_bytes(0) as usize,
                0,
                vector_count,
                workspace.as_mut_ptr(),
                workspace.len(),
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }
}

impl<Scalar: Angulars, const R: usize, OutputTensor: ReadableTensor<Scalar, R>> SymmetricAngularsOps<Scalar, R>
    for OutputTensor
{
}

/// Extension trait: symmetric euclidean distance matrix for any [`ReadableTensor`] implementor.
///
/// Blanket-implemented for every `ReadableTensor<Scalar, R>`, which means
/// `vectors.euclideans_symmetric()` compiles whether `vectors` is an owned [`Tensor`] or a
/// borrowed view. The kernel only writes the upper triangle, including the diagonal — the lower
/// triangle is left alone and callers should mirror it themselves if required.
///
/// Prefer this trait when working through a generic `ReadableTensor`; reach for the inherent
/// [`TensorView::euclideans_symmetric`] method when you already hold a view.
pub trait SymmetricEuclideansOps<Scalar: Euclideans, const MAX_RANK: usize>: ReadableTensor<Scalar, MAX_RANK> {
    /// Computes the upper triangle of the symmetric Euclidean-distance matrix of the rows
    /// with themselves.
    fn euclideans_symmetric(&self) -> Result<Tensor<Scalar::SpatialResult, Self::Alloc, MAX_RANK>>
    where
        Self::Alloc: Clone,
    {
        self.view().euclideans_symmetric()
    }

    /// Writes the symmetric euclidean-distance matrix into pre-allocated output, touching only the
    /// upper triangle of it.
    fn euclideans_symmetric_into<Out, const OUTPUT_MAX_RANK: usize>(&self, output: &mut Out) -> Result<()>
    where
        Out: WritableTensor<Scalar::SpatialResult, OUTPUT_MAX_RANK>,
    {
        self.view().euclideans_symmetric_into(output)
    }

    /// [`euclideans_symmetric_into`](Self::euclideans_symmetric_into) queued on the stream of
    /// `scope`, its operands in memory the device reaches, as
    /// [`crate::DotsPackedOps::dots_packed_into_on`] asks.
    /// Its `workspace` is one [`Euclideans::euclideans_symmetric_workspace`] accepts for every row.
    fn euclideans_symmetric_into_on<'scope, Out, const OUTPUT_MAX_RANK: usize>(
        &'scope self,
        output: &'scope mut Out,
        workspace: &'scope mut [u8],
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<()>
    where
        Out: WritableTensor<Scalar::SpatialResult, OUTPUT_MAX_RANK>,
    {
        let (vector_count, depth) = validate_matrix_input(self)?;
        validate_matrix_output::<Scalar::SpatialResult, _, OUTPUT_MAX_RANK>(output, vector_count, vector_count)?;
        let stream = scope.stream();
        unsafe {
            Scalar::euclideans_symmetric(
                self.as_ptr(),
                vector_count,
                depth,
                self.stride_bytes(0) as usize,
                output.as_mut_ptr(),
                output.stride_bytes(0) as usize,
                0,
                vector_count,
                workspace.as_mut_ptr(),
                workspace.len(),
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }
}

impl<Scalar: Euclideans, const R: usize, OutputTensor: ReadableTensor<Scalar, R>> SymmetricEuclideansOps<Scalar, R>
    for OutputTensor
{
}
// endregion: Symmetric Extension Traits

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capabilities::{CPUStream, GPU, UnifiedAllocator, on_first_gpu};
    use crate::testing::{
        DIMS, TestableType, align_depth, assert_close, assert_slices_close, assert_upper_triangle_close, init_thread,
    };
    use crate::types::NumberLike;

    fn check_angulars_packed<Scalar: TestableType + Angulars>()
    where
        Scalar::SpatialResult: TestableType,
    {
        init_thread();
        let tol = Scalar::atol();
        for &(rows, columns, depth) in DIMS {
            let depth = align_depth::<Scalar>(depth);
            let a = Tensor::<Scalar>::full(&[rows, depth], Scalar::one()).unwrap();
            let b = Tensor::<Scalar>::full(&[columns, depth], Scalar::one()).unwrap();
            let b_packed = DotsPackedMatrix::new(&b).unwrap();
            let output = a.angulars_packed(&b_packed).unwrap();
            assert_eq!(output.shape(), &[rows, columns], "shape @ ({rows},{columns},{depth})");
            for (i, &v) in output.as_slice().iter().enumerate() {
                assert!(v.to_f64().abs() <= tol, "({rows},{columns},{depth})[{i}]: {} vs 0.0 (tol={tol})", v.to_f64());
            }
            let mut into_tensor =
                Tensor::<Scalar::SpatialResult>::full(&[rows, columns], Scalar::SpatialResult::from_f32(f32::NAN))
                    .unwrap();
            a.angulars_packed_into(&b_packed, &mut into_tensor).unwrap();
            let tag = format!("_into(Tensor) @ ({rows},{columns},{depth})");
            assert_slices_close(into_tensor.as_slice(), output.as_slice(), &tag);
            let mut into_span_buf =
                Tensor::<Scalar::SpatialResult>::full(&[rows, columns], Scalar::SpatialResult::from_f32(f32::NAN))
                    .unwrap();
            a.angulars_packed_into(&b_packed, &mut into_span_buf.span()).unwrap();
            let tag = format!("_into(span) @ ({rows},{columns},{depth})");
            assert_slices_close(into_span_buf.as_slice(), output.as_slice(), &tag);
        }
    }

    fn check_euclideans_packed<Scalar: TestableType + Euclideans>()
    where
        Scalar::SpatialResult: TestableType,
    {
        init_thread();
        let tol = Scalar::atol();
        for &(rows, columns, depth) in DIMS {
            let depth = align_depth::<Scalar>(depth);
            let a = Tensor::<Scalar>::full(&[rows, depth], Scalar::one()).unwrap();
            let b = Tensor::<Scalar>::full(&[columns, depth], Scalar::one()).unwrap();
            let b_packed = DotsPackedMatrix::new(&b).unwrap();
            let output = a.euclideans_packed(&b_packed).unwrap();
            assert_eq!(output.shape(), &[rows, columns], "shape @ ({rows},{columns},{depth})");
            for (i, &v) in output.as_slice().iter().enumerate() {
                assert!(v.to_f64().abs() <= tol, "({rows},{columns},{depth})[{i}]: {} vs 0.0 (tol={tol})", v.to_f64());
            }
            let mut into_tensor =
                Tensor::<Scalar::SpatialResult>::full(&[rows, columns], Scalar::SpatialResult::from_f32(f32::NAN))
                    .unwrap();
            a.euclideans_packed_into(&b_packed, &mut into_tensor).unwrap();
            let tag = format!("_into(Tensor) @ ({rows},{columns},{depth})");
            assert_slices_close(into_tensor.as_slice(), output.as_slice(), &tag);
            let mut into_span_buf =
                Tensor::<Scalar::SpatialResult>::full(&[rows, columns], Scalar::SpatialResult::from_f32(f32::NAN))
                    .unwrap();
            a.euclideans_packed_into(&b_packed, &mut into_span_buf.span()).unwrap();
            let tag = format!("_into(span) @ ({rows},{columns},{depth})");
            assert_slices_close(into_span_buf.as_slice(), output.as_slice(), &tag);
        }
    }

    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    fn check_angulars_packed_parallel<Scalar: TestableType + Angulars + Send + Sync>()
    where
        Scalar::SpatialResult: TestableType + Send + Sync,
    {
        init_thread();
        let topology = fu::Topology::new().unwrap();
        let mut pool = fu::ThreadPool::spawn(&topology, 4).unwrap();
        for &(rows, columns, depth) in DIMS {
            let a = Tensor::<Scalar>::full(&[rows, depth], Scalar::one()).unwrap();
            let b = Tensor::<Scalar>::full(&[columns, depth], Scalar::one()).unwrap();
            let b_packed = DotsPackedMatrix::new(&b).unwrap();
            let serial = a.angulars_packed(&b_packed).unwrap();
            let parallel = a.angulars_packed_parallel(&b_packed, &mut pool).unwrap();
            let tag = format!("parallel @ ({rows},{columns},{depth})");
            assert_slices_close(parallel.as_slice(), serial.as_slice(), &tag);
        }
    }

    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    fn check_euclideans_packed_parallel<Scalar: TestableType + Euclideans + Send + Sync>()
    where
        Scalar::SpatialResult: TestableType + Send + Sync,
    {
        init_thread();
        let topology = fu::Topology::new().unwrap();
        let mut pool = fu::ThreadPool::spawn(&topology, 4).unwrap();
        for &(rows, columns, depth) in DIMS {
            let a = Tensor::<Scalar>::full(&[rows, depth], Scalar::one()).unwrap();
            let b = Tensor::<Scalar>::full(&[columns, depth], Scalar::one()).unwrap();
            let b_packed = DotsPackedMatrix::new(&b).unwrap();
            let serial = a.euclideans_packed(&b_packed).unwrap();
            let parallel = a.euclideans_packed_parallel(&b_packed, &mut pool).unwrap();
            let tag = format!("parallel @ ({rows},{columns},{depth})");
            assert_slices_close(parallel.as_slice(), serial.as_slice(), &tag);
            // Exercise _parallel_into on a span.
            let mut into_span =
                Tensor::<Scalar::SpatialResult>::full(&[rows, columns], Scalar::SpatialResult::from_f32(f32::NAN))
                    .unwrap();
            a.euclideans_packed_parallel_into(&b_packed, &mut into_span.span(), &mut pool).unwrap();
            assert_slices_close(into_span.as_slice(), serial.as_slice(), "_parallel_into(span)");
        }
    }

    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    fn check_spatials_symmetric_parallel<Scalar: TestableType + Angulars + Euclideans + Send + Sync>()
    where
        <Scalar as Angulars>::SpatialResult: TestableType + Send + Sync,
        <Scalar as Euclideans>::SpatialResult: TestableType + Send + Sync,
    {
        init_thread();
        let topology = fu::Topology::new().unwrap();
        let mut pool = fu::ThreadPool::spawn(&topology, 4).unwrap();
        for &(num_vectors, _, depth) in DIMS {
            let depth = align_depth::<Scalar>(depth);
            let vectors = Tensor::<Scalar>::full(&[num_vectors, depth], Scalar::one()).unwrap();

            // angulars
            let serial_a = vectors.view().angulars_symmetric().unwrap();
            let parallel_a = vectors.angulars_symmetric_parallel(&mut pool).unwrap();
            assert_upper_triangle_close(
                parallel_a.as_slice(),
                serial_a.as_slice(),
                num_vectors,
                "angulars_symmetric_parallel",
            );
            let mut into_span_a = Tensor::<<Scalar as Angulars>::SpatialResult>::full(
                &[num_vectors, num_vectors],
                <Scalar as Angulars>::SpatialResult::from_f32(f32::NAN),
            )
            .unwrap();
            vectors.angulars_symmetric_parallel_into(&mut into_span_a.span(), &mut pool).unwrap();
            assert_upper_triangle_close(
                into_span_a.as_slice(),
                serial_a.as_slice(),
                num_vectors,
                "angulars_symmetric_parallel_into(span)",
            );

            // euclideans
            let serial_e = vectors.view().euclideans_symmetric().unwrap();
            let parallel_e = vectors.euclideans_symmetric_parallel(&mut pool).unwrap();
            assert_upper_triangle_close(
                parallel_e.as_slice(),
                serial_e.as_slice(),
                num_vectors,
                "euclideans_symmetric_parallel",
            );
            let mut into_span_e = Tensor::<<Scalar as Euclideans>::SpatialResult>::full(
                &[num_vectors, num_vectors],
                <Scalar as Euclideans>::SpatialResult::from_f32(f32::NAN),
            )
            .unwrap();
            vectors.euclideans_symmetric_parallel_into(&mut into_span_e.span(), &mut pool).unwrap();
            assert_upper_triangle_close(
                into_span_e.as_slice(),
                serial_e.as_slice(),
                num_vectors,
                "euclideans_symmetric_parallel_into(span)",
            );
        }
    }

    fn check_angulars_symmetric<Scalar: TestableType + Angulars>()
    where
        Scalar::SpatialResult: TestableType + 'static,
    {
        init_thread();
        let tolerance = Scalar::atol();
        for &(num_vectors, _num_targets, depth) in DIMS {
            let depth = align_depth::<Scalar>(depth);
            let vectors = Tensor::<Scalar>::full(&[num_vectors, depth], Scalar::one()).unwrap();
            let mut gram_matrix =
                Tensor::<Scalar::SpatialResult>::full(&[num_vectors, num_vectors], Scalar::SpatialResult::one())
                    .unwrap();
            let stream = CPUStream::default();
            stream.scope(|scope| vectors.angulars_symmetric_into_on(&mut gram_matrix, &mut [], scope)).unwrap();
            assert_eq!(gram_matrix.shape(), &[num_vectors, num_vectors]);
            let gram_values = gram_matrix.as_slice();
            for i in 0..num_vectors {
                for j in i..num_vectors {
                    let value = gram_values[i * num_vectors + j];
                    assert!(value.to_f64().abs() <= tolerance, "angular symmetric [{i},{j}]: {}", value.to_f64());
                }
            }
            let mut into_tensor = Tensor::<Scalar::SpatialResult>::full(
                &[num_vectors, num_vectors],
                Scalar::SpatialResult::from_f32(f32::NAN),
            )
            .unwrap();
            vectors.angulars_symmetric_into(&mut into_tensor).unwrap();
            assert_upper_triangle_close(
                into_tensor.as_slice(),
                gram_matrix.as_slice(),
                num_vectors,
                "angulars_symmetric_into(Tensor)",
            );
            let mut into_span_buf = Tensor::<Scalar::SpatialResult>::full(
                &[num_vectors, num_vectors],
                Scalar::SpatialResult::from_f32(f32::NAN),
            )
            .unwrap();
            vectors.view().angulars_symmetric_into(&mut into_span_buf.span()).unwrap();
            assert_upper_triangle_close(
                into_span_buf.as_slice(),
                gram_matrix.as_slice(),
                num_vectors,
                "angulars_symmetric_into(span)",
            );
        }
    }

    fn check_euclideans_symmetric<Scalar: TestableType + Euclideans>()
    where
        Scalar::SpatialResult: TestableType + 'static,
    {
        init_thread();
        let tolerance = Scalar::atol();
        for &(num_vectors, _num_targets, depth) in DIMS {
            let depth = align_depth::<Scalar>(depth);
            let vectors = Tensor::<Scalar>::full(&[num_vectors, depth], Scalar::one()).unwrap();
            let mut gram_matrix =
                Tensor::<Scalar::SpatialResult>::full(&[num_vectors, num_vectors], Scalar::SpatialResult::one())
                    .unwrap();
            let stream = CPUStream::default();
            stream.scope(|scope| vectors.euclideans_symmetric_into_on(&mut gram_matrix, &mut [], scope)).unwrap();
            assert_eq!(gram_matrix.shape(), &[num_vectors, num_vectors]);
            let gram_values = gram_matrix.as_slice();
            for i in 0..num_vectors {
                for j in i..num_vectors {
                    let value = gram_values[i * num_vectors + j];
                    assert!(value.to_f64().abs() <= tolerance, "euclidean symmetric [{i},{j}]: {}", value.to_f64());
                }
            }
            let mut into_tensor = Tensor::<Scalar::SpatialResult>::full(
                &[num_vectors, num_vectors],
                Scalar::SpatialResult::from_f32(f32::NAN),
            )
            .unwrap();
            vectors.euclideans_symmetric_into(&mut into_tensor).unwrap();
            assert_upper_triangle_close(
                into_tensor.as_slice(),
                gram_matrix.as_slice(),
                num_vectors,
                "euclideans_symmetric_into(Tensor)",
            );
            let mut into_span_buf = Tensor::<Scalar::SpatialResult>::full(
                &[num_vectors, num_vectors],
                Scalar::SpatialResult::from_f32(f32::NAN),
            )
            .unwrap();
            vectors.view().euclideans_symmetric_into(&mut into_span_buf.span()).unwrap();
            assert_upper_triangle_close(
                into_span_buf.as_slice(),
                gram_matrix.as_slice(),
                num_vectors,
                "euclideans_symmetric_into(span)",
            );
        }
    }

    #[test]
    fn angulars_packed_of_equal_rows_are_zero_across_types() {
        check_angulars_packed::<f32>();
        check_angulars_packed::<f64>();
        check_angulars_packed::<f16>();
        check_angulars_packed::<bf16>();
        check_angulars_packed::<e4m3>();
        check_angulars_packed::<e5m2>();
        check_angulars_packed::<e2m3>();
        check_angulars_packed::<e3m2>();
        check_angulars_packed::<i8>();
        check_angulars_packed::<u8>();
        check_angulars_packed::<i4x2>();
        check_angulars_packed::<u4x2>();
    }

    #[test]
    fn euclideans_packed_of_equal_rows_are_zero_across_types() {
        check_euclideans_packed::<f32>();
        check_euclideans_packed::<f64>();
        check_euclideans_packed::<f16>();
        check_euclideans_packed::<bf16>();
        check_euclideans_packed::<e4m3>();
        check_euclideans_packed::<e5m2>();
        check_euclideans_packed::<e2m3>();
        check_euclideans_packed::<e3m2>();
        check_euclideans_packed::<i8>();
        check_euclideans_packed::<u8>();
        check_euclideans_packed::<i4x2>();
        check_euclideans_packed::<u4x2>();
    }

    /// The `AngularsPackedOps` blanket impl must route a borrowed `TensorView` / `TensorSpan`
    /// `A` operand through the same kernel as an owned `Tensor`. Non-uniform data guards against
    /// a routing bug hiding behind a constant fill.
    #[test]
    fn angulars_packed_accepts_views_and_spans() {
        init_thread();
        let (rows, columns, depth) = (3usize, 4usize, 5usize);
        let a_data: Vec<f32> = (0..rows * depth).map(|i| i as f32 * 0.5 - 1.0).collect();
        let b_data: Vec<f32> = (0..columns * depth).map(|i| i as f32 * 0.25 + 0.3).collect();
        let mut a = Tensor::<f32>::from_slice(&a_data, &[rows, depth]).unwrap();
        let b = Tensor::<f32>::from_slice(&b_data, &[columns, depth]).unwrap();
        let packed = DotsPackedMatrix::new(&b).unwrap();

        let expected = a.angulars_packed(&packed).unwrap();
        assert_slices_close(a.view().angulars_packed(&packed).unwrap().as_slice(), expected.as_slice(), "view A");
        assert_slices_close(a.span().angulars_packed(&packed).unwrap().as_slice(), expected.as_slice(), "span A");
        let mut into = Tensor::<f64>::full(&[rows, columns], f64::NAN).unwrap();
        a.view().angulars_packed_into(&packed, &mut into.span()).unwrap();
        assert_slices_close(into.as_slice(), expected.as_slice(), "view A into span");
    }

    /// The `EuclideansPackedOps` blanket impl must route a borrowed `TensorView` / `TensorSpan`
    /// `A` operand through the same kernel as an owned `Tensor`.
    #[test]
    fn euclideans_packed_accepts_views_and_spans() {
        init_thread();
        let (rows, columns, depth) = (3usize, 4usize, 5usize);
        let a_data: Vec<f32> = (0..rows * depth).map(|i| i as f32 * 0.5 - 1.0).collect();
        let b_data: Vec<f32> = (0..columns * depth).map(|i| i as f32 * 0.25 + 0.3).collect();
        let mut a = Tensor::<f32>::from_slice(&a_data, &[rows, depth]).unwrap();
        let b = Tensor::<f32>::from_slice(&b_data, &[columns, depth]).unwrap();
        let packed = DotsPackedMatrix::new(&b).unwrap();

        let expected = a.euclideans_packed(&packed).unwrap();
        assert_slices_close(a.view().euclideans_packed(&packed).unwrap().as_slice(), expected.as_slice(), "view A");
        assert_slices_close(a.span().euclideans_packed(&packed).unwrap().as_slice(), expected.as_slice(), "span A");
        let mut into = Tensor::<f64>::full(&[rows, columns], f64::NAN).unwrap();
        a.view().euclideans_packed_into(&packed, &mut into.span()).unwrap();
        assert_slices_close(into.as_slice(), expected.as_slice(), "view A into span");
    }

    #[test]
    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    fn spatials_packed_parallel_match_serial() {
        check_angulars_packed_parallel::<f32>();
        check_euclideans_packed_parallel::<f32>();
    }

    #[test]
    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    fn spatials_symmetric_parallel_match_serial() {
        check_spatials_symmetric_parallel::<f32>();
    }

    #[test]
    fn angulars_symmetric_of_equal_rows_are_zero_across_types() {
        check_angulars_symmetric::<f32>();
        check_angulars_symmetric::<f64>();
        check_angulars_symmetric::<f16>();
        check_angulars_symmetric::<bf16>();
        check_angulars_symmetric::<e4m3>();
        check_angulars_symmetric::<e5m2>();
        check_angulars_symmetric::<e2m3>();
        check_angulars_symmetric::<e3m2>();
        check_angulars_symmetric::<i8>();
        check_angulars_symmetric::<u8>();
        check_angulars_symmetric::<i4x2>();
        check_angulars_symmetric::<u4x2>();
    }

    #[test]
    fn euclideans_symmetric_of_equal_rows_are_zero_across_types() {
        check_euclideans_symmetric::<f32>();
        check_euclideans_symmetric::<f64>();
        check_euclideans_symmetric::<f16>();
        check_euclideans_symmetric::<bf16>();
        check_euclideans_symmetric::<e4m3>();
        check_euclideans_symmetric::<e5m2>();
        check_euclideans_symmetric::<e2m3>();
        check_euclideans_symmetric::<e3m2>();
        check_euclideans_symmetric::<i8>();
        check_euclideans_symmetric::<u8>();
        check_euclideans_symmetric::<i4x2>();
        check_euclideans_symmetric::<u4x2>();
    }

    /// The `_on` verbs over unified memory score as the CPU verbs do within the bounds of their
    /// F32 inputs, on the first GPU's stream.
    #[test]
    fn spatials_verbs_on_a_stream_match() {
        init_thread();
        fn check<V: GPU>(unified: UnifiedAllocator<'_, V>) {
            let stream = unified.stream();
            let (rows, columns, depth) = (33, 17, 64);
            let values: Vec<f32> = (0..rows * depth).map(|i| (i % 7) as f32 - 3.0).collect();
            let queries = Tensor::<f32, _>::from_slice_in(&values, &[rows, depth], unified).unwrap();
            let database =
                Tensor::<f32, _>::from_slice_in(&values[..columns * depth], &[columns, depth], unified).unwrap();
            let packed = DotsPackedMatrix::new_in(&database, unified).unwrap();
            let plain = DotsPackedMatrix::new(&database).unwrap();
            // Symmetric verbs write only the upper triangle of their square outputs.
            let check = |found: &[f64], expected: &[f64], width: usize, tag: &str| {
                for (index, (&found, &expected)) in found.iter().zip(expected).enumerate() {
                    if width != rows || index % width >= index / width {
                        assert_close(found, expected, f32::atol(), f32::rtol(), &format!("{tag}[{index}]"));
                    }
                }
            };
            let mut found = Tensor::<f64, _>::full_in(&[rows, columns], f64::NAN, unified).unwrap();
            stream.scope(|scope| queries.angulars_packed_into_on(&packed, &mut found, &mut [], scope)).unwrap();
            check(
                found.as_slice(),
                queries.angulars_packed(&plain).unwrap().as_slice(),
                columns,
                "angulars_packed_into_on",
            );
            stream.scope(|scope| queries.euclideans_packed_into_on(&packed, &mut found, &mut [], scope)).unwrap();
            check(
                found.as_slice(),
                queries.euclideans_packed(&plain).unwrap().as_slice(),
                columns,
                "euclideans_packed_into_on",
            );
            let mut found = Tensor::<f64, _>::full_in(&[rows, rows], f64::NAN, unified).unwrap();
            stream.scope(|scope| queries.angulars_symmetric_into_on(&mut found, &mut [], scope)).unwrap();
            check(
                found.as_slice(),
                queries.angulars_symmetric().unwrap().as_slice(),
                rows,
                "angulars_symmetric_into_on",
            );
            stream.scope(|scope| queries.euclideans_symmetric_into_on(&mut found, &mut [], scope)).unwrap();
            check(
                found.as_slice(),
                queries.euclideans_symmetric().unwrap().as_slice(),
                rows,
                "euclideans_symmetric_into_on",
            );
        }
        on_first_gpu(check, check, check);
    }
}
