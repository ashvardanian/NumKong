//! Batched dot products over pre-packed matrices, the GEMM core that `dots` shares.
//!
//! This module provides:
//!
//! - [`Dots`]: Low-level per-scalar batched dot-product trait — FFI-backed
//! - [`DotsPackedMatrix`]: Pre-packed right-hand operand reused across many multiplies
//! - [`DotsPackedOps`] / `DotsPackedParallelOps`: `C = A × Bᵀ` for any [`ReadableTensor`]
//! - [`DotsGradients`] / [`DotsPackedGradientsOps`]: the gradient of B, for training `C = A × Bᵀ`
//! - [`SymmetricDotsOps`]: `C = A × Aᵀ`, upper triangle, for any [`ReadableTensor`]
//!
//! The `spatials` (angular/euclidean) and `sets` (hamming/jaccard) modules build on the
//! `DotsPackedMatrix` and validators re-exported here.
//!
//! File: rust/dots.rs
//! Author: Ash Vardanian
//! Date: July 20, 2026
use core::{ffi::c_void, marker::PhantomData, ptr::null_mut};

#[cfg(feature = "parallel")]
use forkunion as fu;

use crate::{
    capabilities::{
        CPU, CPUStream, Capabilities, Result, Scope, Status, StatusCode, Stream, StreamAllocator, Vendor, Workspace,
        fail, nk_capability_t, nk_size_t, nk_status_t,
    },
    shapes::with_workspace,
    tensor::{Allocator, Global, PackedBuffer, ReadableTensor, Tensor, TensorView, WritableTensor},
    types::{PlainDType, bf16, e2m1x2, e2m3, e3m2, e4m3, e5m2, f16, i4x2, u1x8, u4x2},
};

#[cfg(feature = "parallel")]
use crate::capabilities::WorkerStatus;

#[link(name = "numkong")]
unsafe extern "C" {

    fn nk_dots_pack_size_f32_best(
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_dots_packed_shape_f32_best(
        packed: *const u8,
        columns: *mut nk_size_t,
        depth: *mut nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_f32_best(
        matrix: *const f32,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_workspace_f32_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_workspace_f32_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_f32_best(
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

    fn nk_dots_pack_size_f64_best(
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_dots_packed_shape_f64_best(
        packed: *const u8,
        columns: *mut nk_size_t,
        depth: *mut nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_f64_best(
        matrix: *const f64,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_workspace_f64_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_workspace_f64_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_f64_best(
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

    fn nk_dots_pack_size_f16_best(
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_dots_packed_shape_f16_best(
        packed: *const u8,
        columns: *mut nk_size_t,
        depth: *mut nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_f16_best(
        matrix: *const u16,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_workspace_f16_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_workspace_f16_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_f16_best(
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

    fn nk_dots_pack_size_bf16_best(
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_dots_packed_shape_bf16_best(
        packed: *const u8,
        columns: *mut nk_size_t,
        depth: *mut nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_bf16_best(
        matrix: *const u16,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_workspace_bf16_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_workspace_bf16_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_bf16_best(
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

    fn nk_dots_pack_size_i8_best(
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_dots_packed_shape_i8_best(
        packed: *const u8,
        columns: *mut nk_size_t,
        depth: *mut nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_i8_best(
        matrix: *const i8,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_workspace_i8_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_workspace_i8_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_i8_best(
        queries: *const i8,
        packed: *const u8,
        output: *mut i32,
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

    fn nk_dots_pack_size_u8_best(
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_dots_packed_shape_u8_best(
        packed: *const u8,
        columns: *mut nk_size_t,
        depth: *mut nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_u8_best(
        matrix: *const u8,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_workspace_u8_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_workspace_u8_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_u8_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut u32,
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

    fn nk_dots_pack_size_e4m3_best(
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_dots_packed_shape_e4m3_best(
        packed: *const u8,
        columns: *mut nk_size_t,
        depth: *mut nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_e4m3_best(
        matrix: *const u8,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_workspace_e4m3_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_workspace_e4m3_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_e4m3_best(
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

    fn nk_dots_pack_size_e5m2_best(
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_dots_packed_shape_e5m2_best(
        packed: *const u8,
        columns: *mut nk_size_t,
        depth: *mut nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_e5m2_best(
        matrix: *const u8,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_workspace_e5m2_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_workspace_e5m2_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_e5m2_best(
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

    fn nk_dots_pack_size_e2m3_best(
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_dots_packed_shape_e2m3_best(
        packed: *const u8,
        columns: *mut nk_size_t,
        depth: *mut nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_e2m3_best(
        matrix: *const u8,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_workspace_e2m3_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_workspace_e2m3_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_e2m3_best(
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

    fn nk_dots_pack_size_e2m1_best(
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_dots_packed_shape_e2m1_best(
        packed: *const u8,
        columns: *mut nk_size_t,
        depth: *mut nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_e2m1_best(
        matrix: *const u8,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_workspace_e2m1_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_workspace_e2m1_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_e2m1_best(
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

    fn nk_dots_pack_size_e3m2_best(
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_dots_packed_shape_e3m2_best(
        packed: *const u8,
        columns: *mut nk_size_t,
        depth: *mut nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_e3m2_best(
        matrix: *const u8,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_workspace_e3m2_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_workspace_e3m2_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_e3m2_best(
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

    fn nk_dots_pack_size_u4_best(
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_dots_packed_shape_u4_best(
        packed: *const u8,
        columns: *mut nk_size_t,
        depth: *mut nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_u4_best(
        matrix: *const u8,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_workspace_u4_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_workspace_u4_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_u4_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut u32,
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

    fn nk_dots_pack_size_i4_best(
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_dots_packed_shape_i4_best(
        packed: *const u8,
        columns: *mut nk_size_t,
        depth: *mut nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_i4_best(
        matrix: *const u8,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_workspace_i4_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_workspace_i4_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_i4_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut i32,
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

    // Symmetric Gram matrix (C = A × Aᵀ)
    fn nk_dots_symmetric_f32_best(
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
    fn nk_dots_symmetric_f64_best(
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
    fn nk_dots_symmetric_f16_best(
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
    fn nk_dots_symmetric_bf16_best(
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
    fn nk_dots_symmetric_i8_best(
        vectors: *const i8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut i32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_u8_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut u32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_e4m3_best(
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
    fn nk_dots_symmetric_e5m2_best(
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
    fn nk_dots_symmetric_e2m3_best(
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
    fn nk_dots_symmetric_e2m1_best(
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
    fn nk_dots_symmetric_e3m2_best(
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
    fn nk_dots_symmetric_u4_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut u32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_i4_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut i32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_dots_pack_size_u1_best(
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_dots_packed_shape_u1_best(
        packed: *const u8,
        columns: *mut nk_size_t,
        depth: *mut nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_u1_best(
        matrix: *const u8,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_workspace_u1_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_symmetric_workspace_u1_best(
        vector_count: nk_size_t,
        depth: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_u1_best(
        queries: *const u8,
        packed: *const u8,
        output: *mut u32,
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
    fn nk_dots_symmetric_u1_best(
        vectors: *const u8,
        vector_count: nk_size_t,
        depth: nk_size_t,
        stride: nk_size_t,
        result: *mut u32,
        result_stride: nk_size_t,
        rows_begin: nk_size_t,
        rows_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_transposed_bf16_best(
        matrix: *const bf16,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_transposed_f16_best(
        matrix: *const f16,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_pack_transposed_f32_best(
        matrix: *const f32,
        columns: nk_size_t,
        depth: nk_size_t,
        matrix_stride: nk_size_t,
        packed: *mut u8,
        columns_begin: nk_size_t,
        columns_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_gradients_workspace_bf16_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_gradients_workspace_f16_best(
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_gradients_bf16_best(
        c_gradient: *const f32,
        a: *const bf16,
        b_gradient: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        c_gradient_stride: nk_size_t,
        a_stride: nk_size_t,
        b_gradient_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_dots_packed_gradients_f16_best(
        c_gradient: *const f32,
        a: *const f16,
        b_gradient: *mut f32,
        rows: nk_size_t,
        columns: nk_size_t,
        depth: nk_size_t,
        c_gradient_stride: nk_size_t,
        a_stride: nk_size_t,
        b_gradient_stride: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
}

// region: Dots Trait

/// The C call sizing a packed verb's scratch from its rows, columns and depth.
pub(crate) type PackedWorkspaceKernel =
    unsafe extern "C" fn(nk_size_t, nk_size_t, nk_size_t, *mut Workspace, nk_capability_t, *mut c_void) -> nk_status_t;

/// The C call sizing a symmetric verb's scratch from its vectors, depth and row range.
pub(crate) type SymmetricWorkspaceKernel = unsafe extern "C" fn(
    nk_size_t,
    nk_size_t,
    nk_size_t,
    nk_size_t,
    *mut Workspace,
    nk_capability_t,
    *mut c_void,
) -> nk_status_t;

mod private {
    /// Sealed supertrait for the batch-operation trait family.
    ///
    /// Implementations of [`Dots`] / [`Angulars`] / [`Euclideans`] / [`Hammings`] / [`Jaccards`]
    /// call into NumKong's C kernels via unsafe FFI. External implementations are not supported —
    /// the sealed bound makes that explicit.
    pub trait Sealed {}
    impl Sealed for f32 {}
    impl Sealed for f64 {}
    impl Sealed for super::f16 {}
    impl Sealed for super::bf16 {}
    impl Sealed for super::e4m3 {}
    impl Sealed for super::e5m2 {}
    impl Sealed for super::e2m3 {}
    impl Sealed for super::e2m1x2 {}
    impl Sealed for super::e3m2 {}
    impl Sealed for i8 {}
    impl Sealed for u8 {}
    impl Sealed for super::u4x2 {}
    impl Sealed for super::i4x2 {}
    impl Sealed for super::u1x8 {}
}

/// Low-level trait for batched __dot product__ computation using pre-packed matrices.
///
/// Given A ∈ ℝᵐˣᵏ and packed B ∈ ℝⁿˣᵏ, computes C ∈ ℝᵐˣⁿ where:
/// Cᵢⱼ = aᵢ · bⱼ
///
/// B is pre-packed into a backend-specific layout for optimal access; strides are all in bytes.
///
/// # When to use
///
/// Reach for this trait, or the matching `Tensor::dots_packed*` wrappers, whenever you multiply
/// many query rows against the __same__ matrix of database rows: pre-packing B once amortises
/// layout-conversion cost across every subsequent query. The accumulator type is intentionally
/// widened to avoid precision loss — `f32 × f32 → f64`, `f16 × f16 → f32`, `i8 × i8 → i32`, `u8 ×
/// u8 → u32`, and so on; see each impl's [`Dots::Accumulator`]. On `u1x8` the multiply degenerates
/// to a bitwise AND and the accumulator counts set bits into a `u32`.
///
/// # Errors
///
/// The kernel's [`Status`] when it refuses to run, like on a buffer of another
/// shape.
pub trait Dots: PlainDType + private::Sealed {
    /// Accumulator type for the multiplication.
    type Accumulator: PlainDType;

    #[doc(hidden)]
    const DOTS_PACKED_WORKSPACE: PackedWorkspaceKernel;
    #[doc(hidden)]
    const DOTS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel;

    /// The scratch [`dots_packed`](Self::dots_packed) accepts on `stream` for `rows`, `columns`
    /// and `depth`, none on the CPU.
    fn dots_packed_workspace(
        rows: usize,
        columns: usize,
        depth: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace> {
        let mut workspace = Workspace::default();
        let capabilities = stream.capabilities().bits();
        unsafe { Self::DOTS_PACKED_WORKSPACE(rows, columns, depth, &mut workspace, capabilities, stream.as_raw()) }
            .check()?;
        Ok(workspace)
    }

    /// The scratch [`dots_symmetric`](Self::dots_symmetric) accepts on `stream` for the rows
    /// from `rows_begin` to `rows_end`, none on the CPU.
    fn dots_symmetric_workspace(
        vector_count: usize,
        depth: usize,
        rows_begin: usize,
        rows_end: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace> {
        let mut workspace = Workspace::default();
        let capabilities = stream.capabilities().bits();
        unsafe {
            Self::DOTS_SYMMETRIC_WORKSPACE(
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

    /// Returns the size in bytes needed for the packed B matrix buffer.
    fn dots_pack_size(columns: usize, depth: usize, capabilities: Capabilities) -> Result<usize>;

    /// Reads the packed B matrix's columns and depth from its header.
    /// # Safety
    /// - `packed` must point to a buffer `dots_pack` produced under the same `capabilities`
    /// - `stream` must be null or a live stream of the group `capabilities` name, null on the CPU,
    ///   and on a GPU everything above must stay alive and untouched until that stream joins
    unsafe fn dots_packed_shape(
        packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(usize, usize)>;

    /// Packs the B matrix into an optimized backend-specific layout. Packing fuses no
    /// transposition, so a transposed B is transposed in a separate pass first.
    ///
    /// # Safety
    /// - `b` must point to valid memory for `columns * depth` elements
    /// - `packed` must point to at least `dots_pack_size(columns, depth, capabilities)` bytes
    /// - `stream` must be null or a live stream of the group `capabilities` name, null on the CPU,
    ///   and on a GPU everything above must stay alive and untouched until that stream joins
    unsafe fn dots_pack(
        matrix: *const Self,
        columns: usize,
        depth: usize,
        matrix_stride: usize,
        packed: *mut u8,
        columns_begin: usize,
        columns_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()>;

    /// Computes C = A × Bᵀ using packed B.
    ///
    /// # Safety
    /// - `a` must point to valid memory for `rows * depth` elements with given stride
    /// - `packed` must be a buffer filled by `dots_pack`
    /// - `c` must point to valid memory for `rows` × `columns` elements with given stride
    /// - `workspace` must point to `workspace_bytes` writable bytes on a `DEFAULT_ALIGNMENT`
    ///   boundary, a size the [`Workspace`] of
    ///   [`dots_packed_workspace`](Self::dots_packed_workspace) accepts
    /// - `stream` must be null or a live stream of the group `capabilities` name, null on the CPU,
    ///   and on a GPU everything above must stay alive and untouched until that stream joins
    unsafe fn dots_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::Accumulator,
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

    /// Computes C = A × Aᵀ where C is symmetric.
    ///
    /// Given input matrix A of shape __\[n,k\]__, computes the symmetric matrix of all pairwise dot
    /// products. Only the upper triangle is computed, then mirrored to the lower triangle.
    ///
    /// # Safety
    /// - `vectors` must point to valid memory for `vector_count × depth` elements with given stride
    /// - `result` must point to valid memory for `vector_count×vector_count` elements, given stride
    /// - Strides are in bytes, not elements
    /// - `rows_begin <= rows_end`; `rows_end` is clamped to `vector_count`
    /// - `workspace` must point to `workspace_bytes` writable bytes on a `DEFAULT_ALIGNMENT`
    ///   boundary, a size the [`Workspace`] of
    ///   [`dots_symmetric_workspace`](Self::dots_symmetric_workspace) accepts
    /// - `stream` must be null or a live stream of the group `capabilities` name, null on the CPU,
    ///   and on a GPU everything above must stay alive and untouched until that stream joins
    unsafe fn dots_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::Accumulator,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()>;

    /// Packs B from its transpose, a __\[k,n\]__ matrix, into the bytes a pack of B itself holds,
    /// for [`DotsPackedMatrix::new_transposed_in`]. It packs a contiguous copy of B, except for
    /// `bf16`, `f16` and `f32`, whose kernels read the transpose in place.
    fn dots_pack_transposed_in<Matrix, Alloc, const MAX_RANK: usize>(
        matrix: &Matrix,
        alloc: Alloc,
    ) -> Result<DotsPackedMatrix<Self, Alloc>>
    where
        Matrix: ReadableTensor<Self, MAX_RANK> + ?Sized,
        Alloc: StreamAllocator,
    {
        if matrix.ndim() != 2 {
            return Err(fail(Status::UnexpectedDimensions, "the matrix must have 2 dimensions"));
        }
        // Transpose is a zero-copy strided view, but the pack kernel reads each B row's `depth`
        // elements contiguously (it only takes a row stride — see `nk_dots_pack_*` in
        // `numkong/dots.h`), so the transposed view's non-unit inner stride must be materialized
        // into a contiguous buffer first; sub-byte types fail transpose() with
        // `Status::Unsupported`.
        let transposed = matrix.view().transpose()?;
        // The contiguous copy is scratch, so it borrows the matrix's allocator instead of a clone.
        let matrix_alloc = matrix.allocator();
        let strides = [transposed.stride_bytes(0), transposed.stride_bytes(1)];
        let scratch = unsafe {
            TensorView::<Self, MAX_RANK, _>::from_raw_parts_in(
                transposed.as_ptr(),
                transposed.shape(),
                &strides,
                &matrix_alloc,
            )
        }?;
        DotsPackedMatrix::new_in(&scratch.to_owned()?, alloc)
    }
}

impl Dots for f32 {
    fn dots_pack_transposed_in<Matrix, Alloc, const MAX_RANK: usize>(
        matrix: &Matrix,
        alloc: Alloc,
    ) -> Result<DotsPackedMatrix<Self, Alloc>>
    where
        Matrix: ReadableTensor<Self, MAX_RANK> + ?Sized,
        Alloc: StreamAllocator,
    {
        DotsPackedMatrix::pack_transposed_in(matrix, alloc, dots_pack_transposed_f32)
    }

    type Accumulator = f64;

    const DOTS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_dots_packed_workspace_f32_best;
    const DOTS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_dots_symmetric_workspace_f32_best;

    fn dots_pack_size(columns: usize, depth: usize, capabilities: Capabilities) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe { nk_dots_pack_size_f32_best(columns, depth, &mut workspace, capabilities.bits()) }.check()?;
        Ok(workspace.device.fastest_bytes)
    }
    unsafe fn dots_packed_shape(
        packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(usize, usize)> {
        unsafe {
            let (mut columns, mut depth) = (0usize, 0usize);
            nk_dots_packed_shape_f32_best(packed, &mut columns, &mut depth, capabilities.bits(), stream).check()?;
            Ok((columns, depth))
        }
    }

    unsafe fn dots_pack(
        matrix: *const Self,
        columns: usize,
        depth: usize,
        matrix_stride: usize,
        packed: *mut u8,
        columns_begin: usize,
        columns_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_pack_f32_best(
                matrix,
                columns,
                depth,
                matrix_stride,
                packed,
                columns_begin,
                columns_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn dots_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::Accumulator,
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
            nk_dots_packed_f32_best(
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

    unsafe fn dots_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::Accumulator,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_symmetric_f32_best(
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

impl Dots for f64 {
    type Accumulator = f64;

    const DOTS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_dots_packed_workspace_f64_best;
    const DOTS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_dots_symmetric_workspace_f64_best;

    fn dots_pack_size(columns: usize, depth: usize, capabilities: Capabilities) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe { nk_dots_pack_size_f64_best(columns, depth, &mut workspace, capabilities.bits()) }.check()?;
        Ok(workspace.device.fastest_bytes)
    }
    unsafe fn dots_packed_shape(
        packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(usize, usize)> {
        unsafe {
            let (mut columns, mut depth) = (0usize, 0usize);
            nk_dots_packed_shape_f64_best(packed, &mut columns, &mut depth, capabilities.bits(), stream).check()?;
            Ok((columns, depth))
        }
    }

    unsafe fn dots_pack(
        matrix: *const Self,
        columns: usize,
        depth: usize,
        matrix_stride: usize,
        packed: *mut u8,
        columns_begin: usize,
        columns_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_pack_f64_best(
                matrix,
                columns,
                depth,
                matrix_stride,
                packed,
                columns_begin,
                columns_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn dots_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::Accumulator,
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
            nk_dots_packed_f64_best(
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

    unsafe fn dots_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::Accumulator,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_symmetric_f64_best(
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

impl Dots for f16 {
    fn dots_pack_transposed_in<Matrix, Alloc, const MAX_RANK: usize>(
        matrix: &Matrix,
        alloc: Alloc,
    ) -> Result<DotsPackedMatrix<Self, Alloc>>
    where
        Matrix: ReadableTensor<Self, MAX_RANK> + ?Sized,
        Alloc: StreamAllocator,
    {
        DotsPackedMatrix::pack_transposed_in(matrix, alloc, dots_pack_transposed_f16)
    }

    type Accumulator = f32;

    const DOTS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_dots_packed_workspace_f16_best;
    const DOTS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_dots_symmetric_workspace_f16_best;

    fn dots_pack_size(columns: usize, depth: usize, capabilities: Capabilities) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe { nk_dots_pack_size_f16_best(columns, depth, &mut workspace, capabilities.bits()) }.check()?;
        Ok(workspace.device.fastest_bytes)
    }
    unsafe fn dots_packed_shape(
        packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(usize, usize)> {
        unsafe {
            let (mut columns, mut depth) = (0usize, 0usize);
            nk_dots_packed_shape_f16_best(packed, &mut columns, &mut depth, capabilities.bits(), stream).check()?;
            Ok((columns, depth))
        }
    }

    unsafe fn dots_pack(
        matrix: *const Self,
        columns: usize,
        depth: usize,
        matrix_stride: usize,
        packed: *mut u8,
        columns_begin: usize,
        columns_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_pack_f16_best(
                matrix as *const u16,
                columns,
                depth,
                matrix_stride,
                packed,
                columns_begin,
                columns_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn dots_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::Accumulator,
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
            nk_dots_packed_f16_best(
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

    unsafe fn dots_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::Accumulator,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_symmetric_f16_best(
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

impl Dots for bf16 {
    fn dots_pack_transposed_in<Matrix, Alloc, const MAX_RANK: usize>(
        matrix: &Matrix,
        alloc: Alloc,
    ) -> Result<DotsPackedMatrix<Self, Alloc>>
    where
        Matrix: ReadableTensor<Self, MAX_RANK> + ?Sized,
        Alloc: StreamAllocator,
    {
        DotsPackedMatrix::pack_transposed_in(matrix, alloc, dots_pack_transposed_bf16)
    }

    type Accumulator = f32;

    const DOTS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_dots_packed_workspace_bf16_best;
    const DOTS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_dots_symmetric_workspace_bf16_best;

    fn dots_pack_size(columns: usize, depth: usize, capabilities: Capabilities) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe { nk_dots_pack_size_bf16_best(columns, depth, &mut workspace, capabilities.bits()) }.check()?;
        Ok(workspace.device.fastest_bytes)
    }
    unsafe fn dots_packed_shape(
        packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(usize, usize)> {
        unsafe {
            let (mut columns, mut depth) = (0usize, 0usize);
            nk_dots_packed_shape_bf16_best(packed, &mut columns, &mut depth, capabilities.bits(), stream).check()?;
            Ok((columns, depth))
        }
    }

    unsafe fn dots_pack(
        matrix: *const Self,
        columns: usize,
        depth: usize,
        matrix_stride: usize,
        packed: *mut u8,
        columns_begin: usize,
        columns_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_pack_bf16_best(
                matrix as *const u16,
                columns,
                depth,
                matrix_stride,
                packed,
                columns_begin,
                columns_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn dots_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::Accumulator,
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
            nk_dots_packed_bf16_best(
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

    unsafe fn dots_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::Accumulator,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_symmetric_bf16_best(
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

impl Dots for i8 {
    type Accumulator = i32;

    const DOTS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_dots_packed_workspace_i8_best;
    const DOTS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_dots_symmetric_workspace_i8_best;

    fn dots_pack_size(columns: usize, depth: usize, capabilities: Capabilities) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe { nk_dots_pack_size_i8_best(columns, depth, &mut workspace, capabilities.bits()) }.check()?;
        Ok(workspace.device.fastest_bytes)
    }
    unsafe fn dots_packed_shape(
        packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(usize, usize)> {
        unsafe {
            let (mut columns, mut depth) = (0usize, 0usize);
            nk_dots_packed_shape_i8_best(packed, &mut columns, &mut depth, capabilities.bits(), stream).check()?;
            Ok((columns, depth))
        }
    }

    unsafe fn dots_pack(
        matrix: *const Self,
        columns: usize,
        depth: usize,
        matrix_stride: usize,
        packed: *mut u8,
        columns_begin: usize,
        columns_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_pack_i8_best(
                matrix,
                columns,
                depth,
                matrix_stride,
                packed,
                columns_begin,
                columns_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn dots_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::Accumulator,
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
            nk_dots_packed_i8_best(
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

    unsafe fn dots_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::Accumulator,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_symmetric_i8_best(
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

impl Dots for u8 {
    type Accumulator = u32;

    const DOTS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_dots_packed_workspace_u8_best;
    const DOTS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_dots_symmetric_workspace_u8_best;

    fn dots_pack_size(columns: usize, depth: usize, capabilities: Capabilities) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe { nk_dots_pack_size_u8_best(columns, depth, &mut workspace, capabilities.bits()) }.check()?;
        Ok(workspace.device.fastest_bytes)
    }
    unsafe fn dots_packed_shape(
        packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(usize, usize)> {
        unsafe {
            let (mut columns, mut depth) = (0usize, 0usize);
            nk_dots_packed_shape_u8_best(packed, &mut columns, &mut depth, capabilities.bits(), stream).check()?;
            Ok((columns, depth))
        }
    }

    unsafe fn dots_pack(
        matrix: *const Self,
        columns: usize,
        depth: usize,
        matrix_stride: usize,
        packed: *mut u8,
        columns_begin: usize,
        columns_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_pack_u8_best(
                matrix,
                columns,
                depth,
                matrix_stride,
                packed,
                columns_begin,
                columns_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn dots_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::Accumulator,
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
            nk_dots_packed_u8_best(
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

    unsafe fn dots_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::Accumulator,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_symmetric_u8_best(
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

impl Dots for e4m3 {
    type Accumulator = f32;

    const DOTS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_dots_packed_workspace_e4m3_best;
    const DOTS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_dots_symmetric_workspace_e4m3_best;

    fn dots_pack_size(columns: usize, depth: usize, capabilities: Capabilities) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe { nk_dots_pack_size_e4m3_best(columns, depth, &mut workspace, capabilities.bits()) }.check()?;
        Ok(workspace.device.fastest_bytes)
    }
    unsafe fn dots_packed_shape(
        packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(usize, usize)> {
        unsafe {
            let (mut columns, mut depth) = (0usize, 0usize);
            nk_dots_packed_shape_e4m3_best(packed, &mut columns, &mut depth, capabilities.bits(), stream).check()?;
            Ok((columns, depth))
        }
    }

    unsafe fn dots_pack(
        matrix: *const Self,
        columns: usize,
        depth: usize,
        matrix_stride: usize,
        packed: *mut u8,
        columns_begin: usize,
        columns_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_pack_e4m3_best(
                matrix as *const u8,
                columns,
                depth,
                matrix_stride,
                packed,
                columns_begin,
                columns_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn dots_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::Accumulator,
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
            nk_dots_packed_e4m3_best(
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

    unsafe fn dots_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::Accumulator,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_symmetric_e4m3_best(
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

impl Dots for e5m2 {
    type Accumulator = f32;

    const DOTS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_dots_packed_workspace_e5m2_best;
    const DOTS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_dots_symmetric_workspace_e5m2_best;

    fn dots_pack_size(columns: usize, depth: usize, capabilities: Capabilities) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe { nk_dots_pack_size_e5m2_best(columns, depth, &mut workspace, capabilities.bits()) }.check()?;
        Ok(workspace.device.fastest_bytes)
    }
    unsafe fn dots_packed_shape(
        packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(usize, usize)> {
        unsafe {
            let (mut columns, mut depth) = (0usize, 0usize);
            nk_dots_packed_shape_e5m2_best(packed, &mut columns, &mut depth, capabilities.bits(), stream).check()?;
            Ok((columns, depth))
        }
    }

    unsafe fn dots_pack(
        matrix: *const Self,
        columns: usize,
        depth: usize,
        matrix_stride: usize,
        packed: *mut u8,
        columns_begin: usize,
        columns_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_pack_e5m2_best(
                matrix as *const u8,
                columns,
                depth,
                matrix_stride,
                packed,
                columns_begin,
                columns_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn dots_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::Accumulator,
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
            nk_dots_packed_e5m2_best(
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

    unsafe fn dots_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::Accumulator,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_symmetric_e5m2_best(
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

impl Dots for e2m3 {
    type Accumulator = f32;

    const DOTS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_dots_packed_workspace_e2m3_best;
    const DOTS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_dots_symmetric_workspace_e2m3_best;

    fn dots_pack_size(columns: usize, depth: usize, capabilities: Capabilities) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe { nk_dots_pack_size_e2m3_best(columns, depth, &mut workspace, capabilities.bits()) }.check()?;
        Ok(workspace.device.fastest_bytes)
    }
    unsafe fn dots_packed_shape(
        packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(usize, usize)> {
        unsafe {
            let (mut columns, mut depth) = (0usize, 0usize);
            nk_dots_packed_shape_e2m3_best(packed, &mut columns, &mut depth, capabilities.bits(), stream).check()?;
            Ok((columns, depth))
        }
    }

    unsafe fn dots_pack(
        matrix: *const Self,
        columns: usize,
        depth: usize,
        matrix_stride: usize,
        packed: *mut u8,
        columns_begin: usize,
        columns_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_pack_e2m3_best(
                matrix as *const u8,
                columns,
                depth,
                matrix_stride,
                packed,
                columns_begin,
                columns_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn dots_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::Accumulator,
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
            nk_dots_packed_e2m3_best(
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

    unsafe fn dots_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::Accumulator,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_symmetric_e2m3_best(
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

impl Dots for e2m1x2 {
    type Accumulator = f32;

    const DOTS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_dots_packed_workspace_e2m1_best;
    const DOTS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_dots_symmetric_workspace_e2m1_best;

    fn dots_pack_size(columns: usize, depth: usize, capabilities: Capabilities) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe { nk_dots_pack_size_e2m1_best(columns, depth, &mut workspace, capabilities.bits()) }.check()?;
        Ok(workspace.device.fastest_bytes)
    }
    unsafe fn dots_packed_shape(
        packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(usize, usize)> {
        unsafe {
            let (mut columns, mut depth) = (0usize, 0usize);
            nk_dots_packed_shape_e2m1_best(packed, &mut columns, &mut depth, capabilities.bits(), stream).check()?;
            Ok((columns, depth))
        }
    }

    unsafe fn dots_pack(
        matrix: *const Self,
        columns: usize,
        depth: usize,
        matrix_stride: usize,
        packed: *mut u8,
        columns_begin: usize,
        columns_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_pack_e2m1_best(
                matrix as *const u8,
                columns,
                depth,
                matrix_stride,
                packed,
                columns_begin,
                columns_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn dots_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::Accumulator,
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
            nk_dots_packed_e2m1_best(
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

    unsafe fn dots_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::Accumulator,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_symmetric_e2m1_best(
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

impl Dots for e3m2 {
    type Accumulator = f32;

    const DOTS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_dots_packed_workspace_e3m2_best;
    const DOTS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_dots_symmetric_workspace_e3m2_best;

    fn dots_pack_size(columns: usize, depth: usize, capabilities: Capabilities) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe { nk_dots_pack_size_e3m2_best(columns, depth, &mut workspace, capabilities.bits()) }.check()?;
        Ok(workspace.device.fastest_bytes)
    }
    unsafe fn dots_packed_shape(
        packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(usize, usize)> {
        unsafe {
            let (mut columns, mut depth) = (0usize, 0usize);
            nk_dots_packed_shape_e3m2_best(packed, &mut columns, &mut depth, capabilities.bits(), stream).check()?;
            Ok((columns, depth))
        }
    }

    unsafe fn dots_pack(
        matrix: *const Self,
        columns: usize,
        depth: usize,
        matrix_stride: usize,
        packed: *mut u8,
        columns_begin: usize,
        columns_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_pack_e3m2_best(
                matrix as *const u8,
                columns,
                depth,
                matrix_stride,
                packed,
                columns_begin,
                columns_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn dots_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::Accumulator,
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
            nk_dots_packed_e3m2_best(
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

    unsafe fn dots_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::Accumulator,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_symmetric_e3m2_best(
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

impl Dots for u4x2 {
    type Accumulator = u32;

    const DOTS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_dots_packed_workspace_u4_best;
    const DOTS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_dots_symmetric_workspace_u4_best;

    fn dots_pack_size(columns: usize, depth: usize, capabilities: Capabilities) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe { nk_dots_pack_size_u4_best(columns, depth, &mut workspace, capabilities.bits()) }.check()?;
        Ok(workspace.device.fastest_bytes)
    }
    unsafe fn dots_packed_shape(
        packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(usize, usize)> {
        unsafe {
            let (mut columns, mut depth) = (0usize, 0usize);
            nk_dots_packed_shape_u4_best(packed, &mut columns, &mut depth, capabilities.bits(), stream).check()?;
            Ok((columns, depth))
        }
    }

    unsafe fn dots_pack(
        matrix: *const Self,
        columns: usize,
        depth: usize,
        matrix_stride: usize,
        packed: *mut u8,
        columns_begin: usize,
        columns_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_pack_u4_best(
                matrix as *const u8,
                columns,
                depth,
                matrix_stride,
                packed,
                columns_begin,
                columns_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn dots_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::Accumulator,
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
            nk_dots_packed_u4_best(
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

    unsafe fn dots_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::Accumulator,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_symmetric_u4_best(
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

impl Dots for i4x2 {
    type Accumulator = i32;

    const DOTS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_dots_packed_workspace_i4_best;
    const DOTS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_dots_symmetric_workspace_i4_best;

    fn dots_pack_size(columns: usize, depth: usize, capabilities: Capabilities) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe { nk_dots_pack_size_i4_best(columns, depth, &mut workspace, capabilities.bits()) }.check()?;
        Ok(workspace.device.fastest_bytes)
    }
    unsafe fn dots_packed_shape(
        packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(usize, usize)> {
        unsafe {
            let (mut columns, mut depth) = (0usize, 0usize);
            nk_dots_packed_shape_i4_best(packed, &mut columns, &mut depth, capabilities.bits(), stream).check()?;
            Ok((columns, depth))
        }
    }

    unsafe fn dots_pack(
        matrix: *const Self,
        columns: usize,
        depth: usize,
        matrix_stride: usize,
        packed: *mut u8,
        columns_begin: usize,
        columns_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_pack_i4_best(
                matrix as *const u8,
                columns,
                depth,
                matrix_stride,
                packed,
                columns_begin,
                columns_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn dots_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::Accumulator,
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
            nk_dots_packed_i4_best(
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

    unsafe fn dots_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::Accumulator,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_symmetric_i4_best(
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

impl Dots for u1x8 {
    type Accumulator = u32;

    const DOTS_PACKED_WORKSPACE: PackedWorkspaceKernel = nk_dots_packed_workspace_u1_best;
    const DOTS_SYMMETRIC_WORKSPACE: SymmetricWorkspaceKernel = nk_dots_symmetric_workspace_u1_best;

    fn dots_pack_size(columns: usize, depth: usize, capabilities: Capabilities) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe { nk_dots_pack_size_u1_best(columns, depth, &mut workspace, capabilities.bits()) }.check()?;
        Ok(workspace.device.fastest_bytes)
    }
    unsafe fn dots_packed_shape(
        packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<(usize, usize)> {
        unsafe {
            let (mut columns, mut depth) = (0usize, 0usize);
            nk_dots_packed_shape_u1_best(packed, &mut columns, &mut depth, capabilities.bits(), stream).check()?;
            Ok((columns, depth))
        }
    }

    unsafe fn dots_pack(
        matrix: *const Self,
        columns: usize,
        depth: usize,
        matrix_stride: usize,
        packed: *mut u8,
        columns_begin: usize,
        columns_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_pack_u1_best(
                matrix as *const u8,
                columns,
                depth,
                matrix_stride,
                packed,
                columns_begin,
                columns_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn dots_packed(
        queries: *const Self,
        packed: *const u8,
        output: *mut Self::Accumulator,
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
            nk_dots_packed_u1_best(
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

    unsafe fn dots_symmetric(
        vectors: *const Self,
        vector_count: usize,
        depth: usize,
        stride: usize,
        result: *mut Self::Accumulator,
        result_stride: usize,
        rows_begin: usize,
        rows_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_symmetric_u1_best(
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

/// [`Dots::dots_pack`] of B from its transpose, read as `depth` rows of `columns` values.
unsafe fn dots_pack_transposed_bf16(
    matrix: *const bf16,
    columns: usize,
    depth: usize,
    matrix_stride: usize,
    packed: *mut u8,
    columns_begin: usize,
    columns_end: usize,
    capabilities: Capabilities,
    stream: *mut c_void,
) -> Result<()> {
    unsafe {
        nk_dots_pack_transposed_bf16_best(
            matrix,
            columns,
            depth,
            matrix_stride,
            packed,
            columns_begin,
            columns_end,
            capabilities.bits(),
            stream,
        )
        .check()
    }
}

/// [`Dots::dots_pack`] of B from its transpose, read as `depth` rows of `columns` values.
unsafe fn dots_pack_transposed_f16(
    matrix: *const f16,
    columns: usize,
    depth: usize,
    matrix_stride: usize,
    packed: *mut u8,
    columns_begin: usize,
    columns_end: usize,
    capabilities: Capabilities,
    stream: *mut c_void,
) -> Result<()> {
    unsafe {
        nk_dots_pack_transposed_f16_best(
            matrix,
            columns,
            depth,
            matrix_stride,
            packed,
            columns_begin,
            columns_end,
            capabilities.bits(),
            stream,
        )
        .check()
    }
}

/// [`Dots::dots_pack`] of B from its transpose, read as `depth` rows of `columns` values.
unsafe fn dots_pack_transposed_f32(
    matrix: *const f32,
    columns: usize,
    depth: usize,
    matrix_stride: usize,
    packed: *mut u8,
    columns_begin: usize,
    columns_end: usize,
    capabilities: Capabilities,
    stream: *mut c_void,
) -> Result<()> {
    unsafe {
        nk_dots_pack_transposed_f32_best(
            matrix,
            columns,
            depth,
            matrix_stride,
            packed,
            columns_begin,
            columns_end,
            capabilities.bits(),
            stream,
        )
        .check()
    }
}

/// Element types with the F32 gradient of B for C = A × Bᵀ: `bf16` and `f16`.
///
/// dB __\[columns,depth\]__ is the sum over rows of the F32 gradient of C times A, in row order,
/// within (rows + 2) · 2⁻²² of the sum of its terms' magnitudes. dA = dC × B is
/// [`Dots::dots_packed`] of dC, narrowed to `Self`, against
/// [`DotsPackedMatrix::new_transposed_in`] of B.
pub trait DotsGradients: Dots {
    /// The scratch [`dots_packed_gradients`](Self::dots_packed_gradients) accepts on `stream` for
    /// `rows`, `columns` and `depth`.
    fn dots_packed_gradients_workspace(
        rows: usize,
        columns: usize,
        depth: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace>;

    /// Overwrites `b_gradient` with the transposed product of `c_gradient` and `a`.
    ///
    /// # Safety
    /// - `c_gradient` must point to `rows` rows of `columns` F32 values, `a` to `rows` rows of
    ///   `depth` values, and `b_gradient` to `columns` writable rows of `depth` F32 values, each
    ///   at its byte stride
    /// - `workspace` must point to `workspace_bytes` writable bytes on a `DEFAULT_ALIGNMENT`
    ///   boundary, a size the [`Workspace`] of
    ///   [`dots_packed_gradients_workspace`](Self::dots_packed_gradients_workspace) accepts
    /// - `stream` must be null or a live stream of the group `capabilities` name, null on the CPU,
    ///   and on a GPU everything above must stay alive and untouched until that stream joins
    unsafe fn dots_packed_gradients(
        c_gradient: *const f32,
        a: *const Self,
        b_gradient: *mut f32,
        rows: usize,
        columns: usize,
        depth: usize,
        c_gradient_stride: usize,
        a_stride: usize,
        b_gradient_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()>;
}

impl DotsGradients for bf16 {
    fn dots_packed_gradients_workspace(
        rows: usize,
        columns: usize,
        depth: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_dots_packed_gradients_workspace_bf16_best(
                rows,
                columns,
                depth,
                &mut workspace,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    unsafe fn dots_packed_gradients(
        c_gradient: *const f32,
        a: *const Self,
        b_gradient: *mut f32,
        rows: usize,
        columns: usize,
        depth: usize,
        c_gradient_stride: usize,
        a_stride: usize,
        b_gradient_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_packed_gradients_bf16_best(
                c_gradient,
                a,
                b_gradient,
                rows,
                columns,
                depth,
                c_gradient_stride,
                a_stride,
                b_gradient_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl DotsGradients for f16 {
    fn dots_packed_gradients_workspace(
        rows: usize,
        columns: usize,
        depth: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_dots_packed_gradients_workspace_f16_best(
                rows,
                columns,
                depth,
                &mut workspace,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    unsafe fn dots_packed_gradients(
        c_gradient: *const f32,
        a: *const Self,
        b_gradient: *mut f32,
        rows: usize,
        columns: usize,
        depth: usize,
        c_gradient_stride: usize,
        a_stride: usize,
        b_gradient_stride: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_dots_packed_gradients_f16_best(
                c_gradient,
                a,
                b_gradient,
                rows,
                columns,
                depth,
                c_gradient_stride,
                a_stride,
                b_gradient_stride,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

// endregion: Dots Trait

// region: DotsPackedMatrix

/// Pre-packed B matrix for efficient repeated GEMM operations.
///
/// Uses raw memory allocation, not std::Vec, for maximum control.
///
/// When multiplying A × Bᵀ multiple times with the same B matrix, packing B once and reusing it is
/// much faster than packing each time.
///
/// # Usage
///
/// For C = A × Bᵀ where B is __\[n,k\]__:
/// ```rust,ignore
/// // Requires linking against libnumkong C library
/// let b_packed = DotsPackedMatrix::new(&b_array).unwrap();
/// let c = a_array.dots_packed(&b_packed).unwrap();
/// ```
///
/// For C = A × B where B is __\[k,n\]__ in standard GEMM layout:
/// ```rust,ignore
/// // Requires linking against libnumkong C library
/// let b_packed = DotsPackedMatrix::new_transposed(&b_array).unwrap();
/// let c = a_array.dots_packed(&b_packed).unwrap();
/// ```
///
/// # Devices
///
/// Every device has a layout of its own, and a pack takes that of the stream its
/// [`StreamAllocator`] allocates on. The type of the allocator names the vendor, so a pack on the
/// heap never compiles in a call on a GPU's stream:
/// ```compile_fail,E0308
/// use numkong::{DotsPackedMatrix, DotsPackedOps, GPU, Stream, Tensor};
///
/// fn multiply<V: GPU>(stream: &Stream<V>, a: &Tensor<f32>, c: &mut Tensor<f64>) {
///     let b_packed = DotsPackedMatrix::new(a).unwrap();
///     stream.scope(|scope| a.dots_packed_into_on(&b_packed, c, &mut [], scope)).unwrap();
/// }
/// ```
/// nor one a GPU laid out in a call on the CPU, even in memory both can read:
/// ```compile_fail,E0271
/// use numkong::{DotsPackedMatrix, DotsPackedOps, GPU, Tensor, capabilities::UnifiedAllocator};
///
/// fn multiply<V: GPU>(unified: UnifiedAllocator<'_, V>, a: &Tensor<f32>) {
///     let b_packed = DotsPackedMatrix::new_in(a, unified).unwrap();
///     a.dots_packed(&b_packed).unwrap();
/// }
/// ```
/// nor any pack past the end of its stream:
/// ```compile_fail,E0505
/// use numkong::{DotsPackedMatrix, GPU, Stream, Tensor, capabilities::UnifiedAllocator};
///
/// fn pack<V: GPU>(stream: Stream<V>, a: &Tensor<f32>) {
///     let b_packed = DotsPackedMatrix::new_in(a, UnifiedAllocator::new(&stream).unwrap()).unwrap();
///     drop(stream);
///     b_packed.as_bytes();
/// }
/// ```
/// Two devices of one vendor can differ too, so a verb on a stream of other capabilities than the
/// pack's returns [`Status::MissingKernel`](crate::Status).
#[derive(Debug)]
pub struct DotsPackedMatrix<Scalar: Dots, Alloc: StreamAllocator = Global> {
    buffer: PackedBuffer<Alloc>,
    _marker: PhantomData<Scalar>,
}

/// Logical dimensions of the packed right operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DotsPackedShape {
    /// Output columns.
    pub columns: usize,
    /// Values per vector.
    pub depth: usize,
}

// Safety: DotsPackedMatrix owns its data and is just bytes
unsafe impl<Scalar: Dots + Send, Alloc: StreamAllocator + Send> Send for DotsPackedMatrix<Scalar, Alloc> {}
unsafe impl<Scalar: Dots + Sync, Alloc: StreamAllocator + Sync> Sync for DotsPackedMatrix<Scalar, Alloc> {}

impl<Scalar: Dots, Alloc: StreamAllocator + Clone> DotsPackedMatrix<Scalar, Alloc> {
    /// Clone this packed matrix, returning an error on allocation failure.
    #[allow(clippy::should_implement_trait)]
    pub fn clone(&self) -> Result<Self> {
        Ok(Self { buffer: self.buffer.clone()?, _marker: PhantomData })
    }
}

// Generic allocator-aware methods
impl<Scalar: Dots, Alloc: StreamAllocator> DotsPackedMatrix<Scalar, Alloc> {
    /// An empty packed matrix owning no allocation, using a custom allocator.
    ///
    /// Fill it with [`pack_into`](Self::pack_into).
    pub fn empty_in(alloc: Alloc) -> Self {
        Self { buffer: PackedBuffer::empty_in(alloc), _marker: PhantomData }
    }

    /// Packs `matrix` into a buffer allocated by `alloc`, in the layout of the device of its
    /// stream, queued there and waited for. That device must reach `matrix`. The `_on` verbs then
    /// take the pack on any stream of the same capabilities.
    pub fn new_in<Matrix, const MAX_RANK: usize>(matrix: &Matrix, alloc: Alloc) -> Result<Self>
    where
        Matrix: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        let mut packed = Self::empty_in(alloc);
        packed.pack_into(matrix)?;
        Ok(packed)
    }

    /// Repack `b` into this matrix's existing buffer, as [`new_in`](Self::new_in) packs, reusing
    /// the allocation when the packed size fits `capacity` and reallocating through the stored
    /// allocator only when it must grow. A steady-state loop over same-shaped operands then
    /// allocates at most once. `b` must be 2D with contiguous rows.
    pub fn pack_into<Matrix, const MAX_RANK: usize>(&mut self, matrix: &Matrix) -> Result<()>
    where
        Matrix: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        // The pack kernel reads each row's `depth` elements contiguously — it only takes a row
        // stride — so a view with a non-unit inner stride, e.g. a bare transpose, would be
        // mispacked. Reject it, as the maxsim path does.
        let (columns, depth) = validate_matrix_input(matrix)?;
        self.pack_rows(matrix, columns, depth, Scalar::dots_pack)
    }

    /// Packs `matrix` of `columns` by `depth` through `pack`, which reads its rows at their stride.
    fn pack_rows<Matrix, const MAX_RANK: usize>(
        &mut self,
        matrix: &Matrix,
        columns: usize,
        depth: usize,
        pack: PackKernel<Scalar>,
    ) -> Result<()>
    where
        Matrix: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        // The packer zero-fills its header reserved words and panel padding, so it owns every
        // byte of the blob — no pre-zeroing needed here.
        let size = Self::pack_size(columns, depth, self.allocator().stream().capabilities())?;
        let destination = self.buffer.reset_for_pack(size)?;
        if size > 0 {
            let stream = self.allocator().stream();
            stream
                .scope(|_| unsafe {
                    pack(
                        matrix.as_ptr(),
                        columns,
                        depth,
                        matrix.stride_bytes(0) as usize,
                        destination,
                        0,
                        columns,
                        stream.capabilities(),
                        stream.as_raw(),
                    )
                })
                .inspect_err(|_| self.clear())?;
        }
        Ok(())
    }

    /// Pre-grow the buffer to hold a columns-by-depth B matrix, so a later `pack_into` that fits
    /// stays allocation-free with a stable pointer — hoist this out of a repeated-pack loop.
    pub fn reserve(&mut self, columns: usize, depth: usize) -> Result<()> {
        self.buffer.reserve(Self::pack_size(columns, depth, self.allocator().stream().capabilities())?)
    }

    /// Repack `b` into this matrix's buffer in parallel, splitting the columns across a ForkUnion
    /// thread pool. Column ranges partition `[0, columns)` contiguously, so every packed tile is
    /// written exactly once and the range covering column 0 writes the shared header. Like
    /// [`pack_into`](Self::pack_into), packing overwrites, so growing the buffer discards its old
    /// contents.
    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    pub fn pack_parallel_into<Matrix, const MAX_RANK: usize>(
        &mut self,
        matrix: &Matrix,
        pool: &mut fu::ThreadPool,
    ) -> Result<()>
    where
        Alloc: StreamAllocator<Vendor = CPU>,
        Matrix: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        let (columns, depth) = validate_matrix_input(matrix)?;
        let stride = matrix.stride_bytes(0) as usize;
        let capabilities = self.allocator().stream().capabilities();
        let size = Scalar::dots_pack_size(columns, depth, capabilities)?;
        let destination = self.buffer.reset_for_pack(size)?;
        if size == 0 {
            return Ok(());
        }
        // An empty B still needs its header, which only a call starting at column 0 writes.
        if columns == 0 {
            return unsafe {
                Scalar::dots_pack(matrix.as_ptr(), 0, depth, stride, destination, 0, 0, capabilities, null_mut())
            }
            .inspect_err(|_| self.clear());
        }
        // for_slices partitions [0, columns) into one contiguous column range per thread, so every
        // packed tile is written exactly once and the slice starting at column 0 writes the header.
        let matrix_ptr = fu::SyncConstPtr::new(matrix.as_ptr());
        let destination_ptr = fu::SyncMutPtr::new(destination);
        let failure = WorkerStatus::default();
        let failure = &failure;
        failure.record_dispatch(fu::for_slices(pool, columns, move |tasks, _thread| {
            // Idle threads get empty ranges, which may start at column 0 and race on the header.
            if tasks.is_empty() {
                return;
            }
            if let Err(error) = crate::capabilities::configure_cpu_thread() {
                failure.record(Err(error));
                return;
            }
            failure.record(unsafe {
                Scalar::dots_pack(
                    matrix_ptr.as_ptr(),
                    columns,
                    depth,
                    stride,
                    destination_ptr.as_ptr(),
                    tasks.first,
                    tasks.end(),
                    capabilities,
                    null_mut(),
                )
            });
        }));
        failure.check().inspect_err(|_| self.clear())
    }

    /// Pack Bᵀ where B is __\[k,n\]__ row-major, the standard GEMM layout, using a custom
    /// allocator, through [`Dots::dots_pack_transposed_in`].
    /// Result computes: C = A × B
    ///
    /// Returns `Err` if:
    /// - b is not 2D
    /// - b is a sub-byte type — transpose unsupported
    /// - allocation fails
    pub fn new_transposed_in<Matrix, const MAX_RANK: usize>(matrix: &Matrix, alloc: Alloc) -> Result<Self>
    where
        Matrix: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        Scalar::dots_pack_transposed_in(matrix, alloc)
    }

    /// Packs B from its transpose `matrix`, with contiguous rows, through `pack`, without a copy.
    fn pack_transposed_in<Matrix, const MAX_RANK: usize>(
        matrix: &Matrix,
        alloc: Alloc,
        pack: PackKernel<Scalar>,
    ) -> Result<Self>
    where
        Matrix: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        let (depth, columns) = validate_matrix_input(matrix)?;
        let mut packed = Self::empty_in(alloc);
        packed.pack_rows(matrix, columns, depth, pack)?;
        Ok(packed)
    }

    /// Returns a reference to the allocator.
    pub fn allocator(&self) -> &Alloc {
        self.buffer.allocator()
    }

    /// Read the original B matrix's shape `[columns, depth]`, waiting for the writes of the
    /// allocator's stream.
    ///
    /// Each row of B produces one output column. An empty or cleared pack has no header and
    /// returns an error. A CUDA header read cannot run during graph capture.
    pub fn shape(&self) -> Result<DotsPackedShape> {
        let (packed, stream) = (self.buffer.packed()?, self.allocator().stream());
        let (columns, depth) = unsafe { Scalar::dots_packed_shape(packed, stream.capabilities(), stream.as_raw()) }?;
        Ok(DotsPackedShape { columns, depth })
    }

    /// The bytes for a kernel of `capabilities`, refused if the pack has the layout of others.
    pub(crate) fn packed_for(&self, capabilities: Capabilities) -> Result<*const u8> {
        self.buffer.packed_for(capabilities)
    }

    /// Bytes a packed buffer occupies for a columns-by-depth B matrix of this scalar type in the
    /// layout of `capabilities`. Mirrors [`crate::attention::AttentionPackedMatrix::pack_size`] and
    /// lets a caller pre-size an external buffer without packing.
    pub fn pack_size(columns: usize, depth: usize, capabilities: Capabilities) -> Result<usize> {
        Scalar::dots_pack_size(columns, depth, capabilities)
    }

    /// Adopt an externally produced B matrix by copying `bytes` into an allocation from `alloc`.
    ///
    /// The header records the original column count and exact depth, including when the kernel
    /// pads rows or tiles.
    ///
    /// # Safety
    /// `bytes` must contain a complete matrix packed by this build for `Scalar`, on a stream of the
    /// same capabilities as that of `alloc`. A readable header cannot establish that the payload
    /// spans the reported dimensions. Truncated data can make a later packed operation read out of
    /// bounds.
    pub unsafe fn from_packed_bytes_in(bytes: &[u8], alloc: Alloc) -> Result<Self> {
        let mut packed = Self::empty_in(alloc);
        packed.buffer.fill_from_bytes(bytes)?;
        packed.shape()?;
        Ok(packed)
    }

    /// Bytes currently allocated (>= the live packed size).
    pub fn capacity(&self) -> usize {
        self.buffer.capacity()
    }

    /// Reset to logically empty, keeping the allocation so the next `pack_into` reuses it.
    pub fn clear(&mut self) {
        self.buffer.clear();
    }

    /// Returns the packed data buffer.
    pub fn as_bytes(&self) -> &[u8]
    where
        Alloc: Allocator,
    {
        self.buffer.as_bytes()
    }

    /// Returns a pointer to the packed data.
    pub fn as_ptr(&self) -> *const u8 {
        self.buffer.as_ptr()
    }
}

// Convenience methods using Global allocator
impl<Scalar: Dots> DotsPackedMatrix<Scalar, Global> {
    /// Pack B matrix where B is __\[n,k\]__ row-major using the global allocator.
    ///
    /// Result computes: C = A × Bᵀ
    pub fn new<Matrix, const MAX_RANK: usize>(matrix: &Matrix) -> Result<Self>
    where
        Matrix: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        Self::new_in(matrix, Global)
    }

    /// Pack Bᵀ where B is __\[k,n\]__ row-major, standard GEMM layout, using the global allocator.
    ///
    /// Result computes: C = A × B
    pub fn new_transposed<Matrix, const MAX_RANK: usize>(matrix: &Matrix) -> Result<Self>
    where
        Matrix: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        Self::new_transposed_in(matrix, Global)
    }

    /// Pack `b` in parallel using the global allocator. The allocating twin of
    /// [`pack_parallel_into`](Self::pack_parallel_into).
    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    pub fn new_parallel<Matrix, const MAX_RANK: usize>(matrix: &Matrix, pool: &mut fu::ThreadPool) -> Result<Self>
    where
        Matrix: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        let mut packed = Self::empty_in(Global);
        packed.pack_parallel_into(matrix, pool)?;
        Ok(packed)
    }
}

// endregion: DotsPackedMatrix

// region: Shared validators

/// A kernel packing rows of B at a byte stride, like [`Dots::dots_pack`].
type PackKernel<Scalar> =
    unsafe fn(*const Scalar, usize, usize, usize, *mut u8, usize, usize, Capabilities, *mut c_void) -> Result<()>;

/// Validate that pre-allocated output `c` has shape `[rows, columns]` and contiguous rows.
#[inline]
pub(crate) fn validate_matrix_output<R, OutputTensor, const OUTPUT_MAX_RANK: usize>(
    output: &OutputTensor,
    rows: usize,
    columns: usize,
) -> Result<()>
where
    R: PlainDType,
    OutputTensor: ReadableTensor<R, OUTPUT_MAX_RANK> + ?Sized,
{
    if output.shape() != [rows, columns] {
        return Err(fail(Status::UnexpectedDimensions, "the output has the wrong shape"));
    }
    if !output.has_contiguous_rows() {
        return Err(fail(Status::UnexpectedDimensions, "the rows must be contiguous"));
    }
    if output.stride_bytes(0) < 0 {
        return Err(fail(Status::UnexpectedDimensions, "the row stride must not be negative"));
    }
    Ok(())
}

/// Validate a two-dimensional input with contiguous rows and a non-negative row stride.
/// Returns `(vector_count, depth)` on success.
#[inline]
pub(crate) fn validate_matrix_input<Scalar, InputTensor, const MAX_RANK: usize>(
    queries: &InputTensor,
) -> Result<(usize, usize)>
where
    Scalar: PlainDType,
    InputTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
{
    // The kernels read each row as `depth` contiguous elements using only the row stride, so a
    // transposed/strided view with non-unit inner stride would read out of bounds — reject it, as
    // the packed and parallel paths already do.
    if !queries.has_contiguous_rows() {
        return Err(fail(Status::UnexpectedDimensions, "the rows must be contiguous"));
    }
    let &[rows, depth] = queries.shape() else {
        return Err(fail(Status::UnexpectedDimensions, "the matrix must have 2 dimensions"));
    };
    if queries.stride_bytes(0) < 0 {
        return Err(fail(Status::UnexpectedDimensions, "the row stride must not be negative"));
    }
    Ok((rows, depth))
}

// endregion: Shared validators

// region: Tensor GEMM

// Owners can call this without importing the extension trait.
impl<Scalar: Dots, Alloc: Allocator + Clone, const MAX_RANK: usize> Tensor<Scalar, Alloc, MAX_RANK> {
    /// Dot-product multiply: C = self × packed_rightᵀ
    ///
    /// self must be 2D __\[m,k\]__ with contiguous rows. packed_right contains B __\[n,k\]__
    /// packed. Returns C __\[m,n\]__ using the same allocator as self.
    ///
    /// Returns `Err` if:
    /// - self is not 2D
    /// - self has non-contiguous rows
    /// - inner dimensions don't match
    /// - output allocation fails
    /// - the kernel refuses `packed_right`, like one of another shape
    pub fn dots_packed<PackedAlloc: StreamAllocator<Vendor = CPU>>(
        &self,
        packed_right: &DotsPackedMatrix<Scalar, PackedAlloc>,
    ) -> Result<Tensor<Scalar::Accumulator, Alloc, MAX_RANK>> {
        DotsPackedOps::dots_packed(self, packed_right)
    }
}

/// Extension trait: packed GEMM (`C = A × Bᵀ`) for any immutable tensor reference — owned
/// [`Tensor`], borrowed [`TensorView`], or [`TensorSpan`](crate::TensorSpan).
///
/// Blanket-implemented for every [`ReadableTensor`], so an `A` operand backed by an mmap'd view can
/// multiply against a pre-packed [`DotsPackedMatrix`] without first materializing an owned copy.
/// The allocating entry point allocates its result through a clone of `self`'s allocator.
pub trait DotsPackedOps<Scalar: Dots, const MAX_RANK: usize>: ReadableTensor<Scalar, MAX_RANK> {
    /// Dot-product multiply: C = self × packed_rightᵀ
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
    fn dots_packed<PackedAlloc: StreamAllocator<Vendor = CPU>>(
        &self,
        packed_right: &DotsPackedMatrix<Scalar, PackedAlloc>,
    ) -> Result<Tensor<Scalar::Accumulator, Self::Alloc, MAX_RANK>>
    where
        Self::Alloc: Clone,
    {
        let (rows, _) = validate_matrix_input(self)?;
        let columns = packed_right.shape()?.columns;
        let mut output = Tensor::full_in(&[rows, columns], Scalar::Accumulator::default(), self.allocator().clone())?;
        self.dots_packed_into(packed_right, &mut output)?;
        Ok(output)
    }

    /// Dot-product multiply into an existing output, avoiding allocation.
    ///
    /// Any [`WritableTensor`] with contiguous rows works, including a mutable tensor or a span.
    /// Provide one row per query and one column per packed vector. The kernel overwrites
    /// every output element without reading its previous value.
    fn dots_packed_into<PackedAlloc, OutputTensor, const OUTPUT_MAX_RANK: usize>(
        &self,
        packed_right: &DotsPackedMatrix<Scalar, PackedAlloc>,
        output: &mut OutputTensor,
    ) -> Result<()>
    where
        PackedAlloc: StreamAllocator<Vendor = CPU>,
        OutputTensor: WritableTensor<Scalar::Accumulator, OUTPUT_MAX_RANK>,
    {
        CPUStream::default().scope(|scope| self.dots_packed_into_on(packed_right, output, &mut [], scope))
    }

    /// Queue [`dots_packed_into`](Self::dots_packed_into) on the scoped stream.
    ///
    /// The query rows must have the pack's depth, and `results` must have one row per query and one
    /// column per packed vector. A pack from a device of other capabilities returns
    /// [`Status::MissingKernel`](crate::Status), as this one takes another layout.
    /// The CPU kernels refuse a pack of another shape, but a GPU launch never checks the sizes
    /// against the pack and relies on the caller to match it.
    ///
    /// On a GPU the queries, `packed_right` and `results` must all lie in memory the device
    /// reaches, such as blocks from a [`CUDAUnifiedAllocator`](crate::CUDAUnifiedAllocator).
    /// Otherwise the runtime reports [`Status::DeviceMemoryMismatch`](crate::Status). The scope
    /// holds every borrow until queued work completes.
    ///
    /// A GPU may need `workspace`, memory it reaches on a `DEFAULT_ALIGNMENT` boundary of a size
    /// the [`Workspace`] of [`Dots::dots_packed_workspace`] accepts, and an empty one is enough
    /// where that asks for none, as on the CPU.
    fn dots_packed_into_on<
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
        Results: WritableTensor<Scalar::Accumulator, RESULTS_MAX_RANK>,
    {
        let (row_count, depth) = validate_matrix_input(self)?;
        let &[_, columns] = results.shape() else {
            return Err(fail(Status::UnexpectedDimensions, "the results must have 2 dimensions"));
        };
        validate_matrix_output::<Scalar::Accumulator, _, RESULTS_MAX_RANK>(results, row_count, columns)?;
        let stream = scope.stream();
        unsafe {
            Scalar::dots_packed(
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

impl<Scalar: Dots, const MAX_RANK: usize, A: ReadableTensor<Scalar, MAX_RANK>> DotsPackedOps<Scalar, MAX_RANK> for A {}

/// The rows, columns and depth of `a` __\[rows,depth\]__ and `c_gradient` __\[rows,columns\]__,
/// and of the gradient `b_gradient` __\[columns,depth\]__ they make.
fn validate_gradients<Scalar, A, C, B, const MAX_RANK: usize, const C_MAX_RANK: usize, const B_MAX_RANK: usize>(
    a: &A,
    c_gradient: &C,
    b_gradient: &B,
) -> Result<(usize, usize, usize)>
where
    Scalar: DotsGradients,
    A: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    C: ReadableTensor<f32, C_MAX_RANK> + ?Sized,
    B: ReadableTensor<f32, B_MAX_RANK> + ?Sized,
{
    let (rows, depth) = validate_matrix_input(a)?;
    let (c_rows, columns) = validate_matrix_input(c_gradient)?;
    if c_rows != rows {
        return Err(fail(Status::UnexpectedDimensions, "the gradient must have a row per input row"));
    }
    validate_matrix_output::<f32, _, B_MAX_RANK>(b_gradient, columns, depth)?;
    Ok((rows, columns, depth))
}

/// Extension trait: the gradient of B for C = A × Bᵀ, with `self` as A, for any immutable tensor
/// reference of a [`DotsGradients`] element type.
pub trait DotsPackedGradientsOps<Scalar: DotsGradients, const MAX_RANK: usize>:
    ReadableTensor<Scalar, MAX_RANK>
{
    /// dB = c_gradientᵀ × self in F32, __\[columns,depth\]__ for self __\[rows,depth\]__ and
    /// c_gradient __\[rows,columns\]__, allocated like `self`.
    fn dots_packed_gradients<C, const C_MAX_RANK: usize>(
        &self,
        c_gradient: &C,
    ) -> Result<Tensor<f32, Self::Alloc, MAX_RANK>>
    where
        C: ReadableTensor<f32, C_MAX_RANK> + ?Sized,
        Self::Alloc: Clone,
    {
        let (_, columns) = validate_matrix_input(c_gradient)?;
        let (_, depth) = validate_matrix_input(self)?;
        let mut b_gradient = Tensor::full_in(&[columns, depth], 0.0f32, self.allocator().clone())?;
        self.dots_packed_gradients_into(c_gradient, &mut b_gradient)?;
        Ok(b_gradient)
    }

    /// [`dots_packed_gradients`](Self::dots_packed_gradients) into an existing `b_gradient`,
    /// which it overwrites.
    fn dots_packed_gradients_into<C, B, const C_MAX_RANK: usize, const B_MAX_RANK: usize>(
        &self,
        c_gradient: &C,
        b_gradient: &mut B,
    ) -> Result<()>
    where
        C: ReadableTensor<f32, C_MAX_RANK> + ?Sized,
        B: WritableTensor<f32, B_MAX_RANK>,
    {
        let (rows, columns, depth) = validate_gradients(self, c_gradient, b_gradient)?;
        let workspace_bytes =
            Scalar::dots_packed_gradients_workspace(rows, columns, depth, &CPUStream::default())?.device.fastest_bytes;
        with_workspace(self.allocator(), workspace_bytes, |workspace| unsafe {
            Scalar::dots_packed_gradients(
                c_gradient.as_ptr(),
                self.as_ptr(),
                b_gradient.as_mut_ptr(),
                rows,
                columns,
                depth,
                c_gradient.stride_bytes(0) as usize,
                self.stride_bytes(0) as usize,
                b_gradient.stride_bytes(0) as usize,
                workspace,
                workspace_bytes,
                Capabilities::CPUS,
                null_mut(),
            )
        })
    }

    /// [`dots_packed_gradients_into`](Self::dots_packed_gradients_into) queued on the stream of
    /// `scope`, as [`DotsPackedOps::dots_packed_into_on`] queues, in the caller's `workspace` on a
    /// `DEFAULT_ALIGNMENT` boundary of a size the [`Workspace`] of
    /// [`DotsGradients::dots_packed_gradients_workspace`] accepts on that stream.
    fn dots_packed_gradients_into_on<'scope, C, B, const C_MAX_RANK: usize, const B_MAX_RANK: usize>(
        &'scope self,
        c_gradient: &'scope C,
        b_gradient: &'scope mut B,
        workspace: &'scope mut [u8],
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<()>
    where
        C: ReadableTensor<f32, C_MAX_RANK> + ?Sized,
        B: WritableTensor<f32, B_MAX_RANK>,
    {
        let (rows, columns, depth) = validate_gradients(self, c_gradient, b_gradient)?;
        let stream = scope.stream();
        unsafe {
            Scalar::dots_packed_gradients(
                c_gradient.as_ptr(),
                self.as_ptr(),
                b_gradient.as_mut_ptr(),
                rows,
                columns,
                depth,
                c_gradient.stride_bytes(0) as usize,
                self.stride_bytes(0) as usize,
                b_gradient.stride_bytes(0) as usize,
                workspace.as_mut_ptr(),
                workspace.len(),
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }
}

impl<Scalar: DotsGradients, const MAX_RANK: usize, A: ReadableTensor<Scalar, MAX_RANK>>
    DotsPackedGradientsOps<Scalar, MAX_RANK> for A
{
}

// Parallel dots_packed implementations, if ForkUnion is available.

/// Extension trait: parallel packed GEMM for any immutable tensor reference.
///
/// The parallel counterpart of [`DotsPackedOps`], blanket-implemented for every [`ReadableTensor`]
/// whose scalar can cross thread boundaries. The `A` operand may therefore be an owned [`Tensor`],
/// a borrowed [`TensorView`], or a [`TensorSpan`](crate::TensorSpan) without first materializing an
/// owned copy of it.
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
pub trait DotsPackedParallelOps<Scalar, const MAX_RANK: usize>: ReadableTensor<Scalar, MAX_RANK>
where
    Scalar: Dots + Clone + Send + Sync,
    Scalar::Accumulator: Send + Sync,
{
    /// Parallel dot-product multiply into pre-allocated output.
    ///
    /// Distributes rows of A across threads; each computes its portion of C.
    /// This is a non-allocating interface - you provide the output tensor.
    ///
    /// # Arguments
    /// - `packed_right` - Pre-packed B matrix from `DotsPackedMatrix::new[_transposed]`
    /// - `c` - Pre-allocated output tensor of shape [m, n]
    /// - `pool` - Pre-constructed thread pool
    ///
    /// The output may be a `&mut Tensor<...>` or a `&mut TensorSpan<...>` —
    /// any writable tensor container that implements [`WritableTensor`]. The
    /// kernel overwrites `c` and need not see initialized memory.
    ///
    /// # Example
    /// ```ignore
    /// use numkong::{Tensor, DotsPackedMatrix};
    /// use forkunion::ThreadPool;
    ///
    /// let topology = forkunion::Topology::new().unwrap();
    /// let mut pool = ThreadPool::spawn(&topology, 4).unwrap();
    /// let a = Tensor::<f32>::full(&[1024, 512], 1.0).unwrap();
    /// let b = Tensor::<f32>::full(&[256, 512], 1.0).unwrap();
    /// let b_packed = DotsPackedMatrix::new(&b).unwrap();
    ///
    /// // Writing into a full tensor:
    /// let mut output = Tensor::<f32>::full(&[1024, 256], 0.0).unwrap();
    /// a.dots_packed_parallel_into(&b_packed, &mut output, &mut pool).unwrap();
    ///
    /// // Or into a span over a sub-region of a larger buffer:
    /// let mut c_buf = Tensor::<f32>::full(&[1024, 256], 0.0).unwrap();
    /// a.dots_packed_parallel_into(&b_packed, &mut c_buf.span(), &mut pool).unwrap();
    /// ```
    fn dots_packed_parallel_into<PackedAlloc, OutputTensor, const OUTPUT_MAX_RANK: usize>(
        &self,
        packed_right: &DotsPackedMatrix<Scalar, PackedAlloc>,
        output: &mut OutputTensor,
        pool: &mut fu::ThreadPool,
    ) -> Result<()>
    where
        PackedAlloc: StreamAllocator<Vendor = CPU>,
        OutputTensor: WritableTensor<Scalar::Accumulator, OUTPUT_MAX_RANK>,
    {
        let (rows, depth) = validate_matrix_input(self)?;
        let &[_, columns] = output.shape() else {
            return Err(fail(Status::UnexpectedDimensions, "the output must have 2 dimensions"));
        };
        validate_matrix_output::<Scalar::Accumulator, _, OUTPUT_MAX_RANK>(output, rows, columns)?;

        let queries_ptr = fu::SyncConstPtr::new(self.as_ptr());
        let output_ptr = fu::SyncMutPtr::new(output.as_mut_ptr());
        let packed_ptr = fu::SyncConstPtr::new(packed_right.packed_for(Capabilities::CPUS)?);
        let query_stride = self.stride_bytes(0) as usize;
        let output_stride = output.stride_bytes(0) as usize;

        // Get actual thread count from pool
        let num_threads = pool.threads_count().max(1);
        let rows_per_thread = rows.div_ceil(num_threads);

        // Distribute rows across threads using the ForkUnion pool
        // Safety: Each thread writes to disjoint rows of C, so no data races.
        let failure = WorkerStatus::default();
        let failure = &failure;
        pool.broadcast(move |thread_index, _colocation_index| {
            // Configure each worker thread for optimal SIMD, including AMX
            // This is idempotent and safe to call multiple times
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
                // Byte arithmetic so sub-byte types such as u1x8 stride correctly.
                let a_row = (queries_ptr.as_ptr() as *const u8).add(row_start * query_stride) as *const Scalar;
                let c_row = (output_ptr.as_ptr() as *mut u8).add(row_start * output_stride) as *mut Scalar::Accumulator;
                failure.record(Scalar::dots_packed(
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

    /// Parallel dot-product multiply with allocation.
    ///
    /// Convenience wrapper that allocates the output tensor.
    /// Prefer `dots_packed_parallel_into` for performance-critical code.
    fn dots_packed_parallel<PackedAlloc: StreamAllocator<Vendor = CPU>>(
        &self,
        packed_right: &DotsPackedMatrix<Scalar, PackedAlloc>,
        pool: &mut fu::ThreadPool,
    ) -> Result<Tensor<Scalar::Accumulator, Self::Alloc, MAX_RANK>>
    where
        Self::Alloc: Clone,
    {
        let (rows, _) = validate_matrix_input(self)?;
        let columns = packed_right.shape()?.columns;
        let mut output = Tensor::full_in(&[rows, columns], Scalar::Accumulator::default(), self.allocator().clone())?;
        self.dots_packed_parallel_into(packed_right, &mut output, pool)?;
        Ok(output)
    }
}

#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
impl<Scalar, const MAX_RANK: usize, A> DotsPackedParallelOps<Scalar, MAX_RANK> for A
where
    Scalar: Dots + Clone + Send + Sync,
    Scalar::Accumulator: Send + Sync,
    A: ReadableTensor<Scalar, MAX_RANK>,
{
}

/// Compute row assignment for a thread without allocation
///
/// For a symmetric matrix, cumulative work up to row r is: r*(2n - r + 1)/2. Solving r*(2n - r +
/// 1)/2 = work using the quadratic formula gives the exact row.
#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
#[inline]
pub(crate) fn compute_thread_rows(thread_index: usize, num_threads: usize, n: usize) -> (usize, usize) {
    let total_work = n * (n + 1) / 2;
    let work_per_thread = total_work.div_ceil(num_threads);

    let work_start = thread_index * work_per_thread;
    let work_end = ((thread_index + 1) * work_per_thread).min(total_work);

    // Solve: r^2 - r(2n + 1) + 2*work = 0
    // Using quadratic formula: r = (2n + 1 - sqrt((2n + 1)^2 - 8*work)) / 2
    let rows_begin = if work_start == 0 {
        0
    } else {
        let n_f64 = n as f64;
        let work_f64 = work_start as f64;
        let discriminant = (2.0 * n_f64 + 1.0).powi(2) - 8.0 * work_f64;
        let row_f64 = (2.0 * n_f64 + 1.0 - discriminant.sqrt()) / 2.0;
        // Use ceil so thread t's rows_begin equals thread t-1's rows_end,
        // giving threads disjoint row ranges — whole-row scheduling.
        row_f64.ceil() as usize
    };

    let rows_end = if work_end >= total_work {
        n
    } else {
        let n_f64 = n as f64;
        let work_f64 = work_end as f64;
        let discriminant = (2.0 * n_f64 + 1.0).powi(2) - 8.0 * work_f64;
        let row_f64 = (2.0 * n_f64 + 1.0 - discriminant.sqrt()) / 2.0;
        row_f64.ceil() as usize
    };

    (rows_begin, rows_end)
}

#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
impl<Scalar: Dots + Clone + Send + Sync, Alloc: Allocator + Clone, const MAX_RANK: usize>
    Tensor<Scalar, Alloc, MAX_RANK>
where
    Scalar::Accumulator: Send + Sync,
{
    /// Parallel computation of symmetric Gram matrix C = A × Aᵀ.
    ///
    /// Distributes rows across threads with balanced work distribution based on the
    /// triangular structure of symmetric matrix computation.
    ///
    /// # Arguments
    /// - `pool` - Pre-constructed thread pool
    ///
    /// # Example
    /// ```ignore
    /// use numkong::Tensor;
    /// use forkunion::ThreadPool;
    ///
    /// let topology = forkunion::Topology::new().unwrap();
    /// let mut pool = ThreadPool::spawn(&topology, 4).unwrap();
    /// let vectors = Tensor::<f32>::full(&[100, 768], 1.0).unwrap();
    /// let gram = vectors.dots_symmetric_parallel(&mut pool).unwrap();
    /// assert_eq!(gram.shape(), &[100, 100]);
    /// ```
    pub fn dots_symmetric_parallel(
        &self,
        pool: &mut fu::ThreadPool,
    ) -> Result<Tensor<Scalar::Accumulator, Alloc, MAX_RANK>> {
        let (vector_count, _) = validate_matrix_input(self)?;
        let mut result =
            Tensor::full_in(&[vector_count, vector_count], Scalar::Accumulator::default(), self.allocator().clone())?;
        self.dots_symmetric_parallel_into(&mut result, pool)?;
        Ok(result)
    }

    /// Parallel symmetric dot-product matrix into pre-allocated output.
    ///
    /// Only the upper triangle of `c` is written.
    pub fn dots_symmetric_parallel_into<OutputTensor, const OUTPUT_MAX_RANK: usize>(
        &self,
        output: &mut OutputTensor,
        pool: &mut fu::ThreadPool,
    ) -> Result<()>
    where
        OutputTensor: WritableTensor<Scalar::Accumulator, OUTPUT_MAX_RANK>,
    {
        let (vector_count, depth) = validate_matrix_input(self)?;
        validate_matrix_output::<Scalar::Accumulator, _, OUTPUT_MAX_RANK>(output, vector_count, vector_count)?;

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
                failure.record(Scalar::dots_symmetric(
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

// endregion: Tensor GEMM

// region: TensorView
impl<'queries, Scalar: Dots, const MAX_RANK: usize, Alloc: Allocator> TensorView<'queries, Scalar, MAX_RANK, Alloc>
where
    Scalar::Accumulator: 'static,
{
    /// Computes the symmetric dot-product matrix C = A × Aᵀ.
    ///
    /// Given a matrix of row vectors, computes the symmetric __\[n,n\]__ matrix of all pairwise dot
    /// products, where result\[i,j\] = dot(row_i, row_j).
    ///
    /// # Example
    /// ```ignore
    /// use numkong::{Tensor, TensorView};
    ///
    /// // 100 vectors of dimension 768
    /// let vectors = Tensor::<f32>::full(&[100, 768], 0.0)?;
    ///
    /// // Compute 100×100 symmetric matrix
    /// let gram = vectors.view().dots_symmetric()?;
    /// assert_eq!(gram.shape(), &[100, 100]);
    /// ```
    pub fn dots_symmetric(&self) -> Result<Tensor<Scalar::Accumulator, Alloc, MAX_RANK>>
    where
        Alloc: Clone,
    {
        let (vector_count, _) = validate_matrix_input(self)?;
        let mut result =
            Tensor::full_in(&[vector_count, vector_count], Scalar::Accumulator::default(), self.allocator().clone())?;
        self.dots_symmetric_into(&mut result)?;
        Ok(result)
    }

    /// Computes the symmetric dot-product matrix into pre-allocated output.
    ///
    /// Only the upper triangle of `c` is written; the lower triangle is left as-is. The output
    /// may be a `&mut Tensor<...>` or `&mut TensorSpan<...>`.
    pub fn dots_symmetric_into<OutputTensor, const OUTPUT_MAX_RANK: usize>(
        &self,
        output: &mut OutputTensor,
    ) -> Result<()>
    where
        OutputTensor: WritableTensor<Scalar::Accumulator, OUTPUT_MAX_RANK>,
    {
        CPUStream::default().scope(|scope| self.dots_symmetric_into_on(output, &mut [], scope))
    }
}

// endregion: TensorView

// region: Symmetric Extension Traits

/// Extension trait: symmetric dot-product matrix for any [`ReadableTensor`] implementor.
///
/// Blanket-implemented for every `ReadableTensor<Scalar, R>`, so calling `vectors.dots_symmetric()`
/// works on both owned [`Tensor`] and borrowed [`TensorView`] / `TensorSpan`. Only the __upper
/// triangle__, including the diagonal, of the output is written by the kernel; the lower triangle
/// is left untouched — callers that need a full dense matrix must mirror it.
///
/// Prefer this extension trait when you have a generic `ReadableTensor`; use the inherent
/// [`TensorView::dots_symmetric`] form instead when you already hold a view and want to skip
/// the extra trait import.
pub trait SymmetricDotsOps<Scalar: Dots, const MAX_RANK: usize>: ReadableTensor<Scalar, MAX_RANK>
where
    Scalar::Accumulator: 'static,
{
    /// Computes the upper triangle of the symmetric dot-product matrix of the rows with themselves.
    fn dots_symmetric(&self) -> Result<Tensor<Scalar::Accumulator, Self::Alloc, MAX_RANK>>
    where
        Self::Alloc: Clone,
    {
        self.view().dots_symmetric()
    }

    /// Writes the symmetric dot-product matrix into pre-allocated output, touching only the upper
    /// triangle of it.
    fn dots_symmetric_into<Out, const OUTPUT_MAX_RANK: usize>(&self, output: &mut Out) -> Result<()>
    where
        Out: WritableTensor<Scalar::Accumulator, OUTPUT_MAX_RANK>,
    {
        self.view().dots_symmetric_into(output)
    }

    /// [`dots_symmetric_into`](Self::dots_symmetric_into) queued on the stream of `scope`, its
    /// operands in memory the device reaches, as [`crate::DotsPackedOps::dots_packed_into_on`]
    /// asks.
    /// Its `workspace` is one [`Dots::dots_symmetric_workspace`] accepts for every row.
    fn dots_symmetric_into_on<'scope, Out, const OUTPUT_MAX_RANK: usize>(
        &'scope self,
        output: &'scope mut Out,
        workspace: &'scope mut [u8],
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<()>
    where
        Out: WritableTensor<Scalar::Accumulator, OUTPUT_MAX_RANK>,
    {
        let (vector_count, depth) = validate_matrix_input(self)?;
        validate_matrix_output::<Scalar::Accumulator, _, OUTPUT_MAX_RANK>(output, vector_count, vector_count)?;
        let stream = scope.stream();
        unsafe {
            Scalar::dots_symmetric(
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

impl<Scalar: Dots, const R: usize, OutputTensor: ReadableTensor<Scalar, R>> SymmetricDotsOps<Scalar, R> for OutputTensor where
    Scalar::Accumulator: 'static
{
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        capabilities::{DeviceAllocator, GPU, Status, UnifiedAllocator, on_first_gpu},
        tensor::{DEFAULT_ALIGNMENT, SliceRange, TensorSpan},
        testing::{
            DIMS, TestableType, align_depth, assert_slices_close, assert_upper_triangle_close, init_thread, skipped,
            status_of,
        },
        types::NumberLike,
    };

    fn check_dots_packed<Scalar: TestableType + Dots>()
    where
        Scalar::Accumulator: TestableType,
    {
        init_thread();
        for &(rows, columns, depth) in DIMS {
            let depth = align_depth::<Scalar>(depth);
            let a = Tensor::<Scalar>::full(&[rows, depth], Scalar::one()).unwrap();
            let b = Tensor::<Scalar>::full(&[columns, depth], Scalar::one()).unwrap();
            let b_packed = DotsPackedMatrix::new(&b).unwrap();
            let output = a.dots_packed(&b_packed).unwrap();
            assert_eq!(output.shape(), &[rows, columns], "shape @ ({rows},{columns},{depth})");
            let expected = depth as f64;
            let tol = Scalar::atol() + Scalar::rtol() * expected.abs();
            for (i, &v) in output.as_slice().iter().enumerate() {
                assert!(
                    (v.to_f64() - expected).abs() <= tol,
                    "({rows},{columns},{depth})[{i}]: {} vs {expected} (tol={tol})",
                    v.to_f64()
                );
            }
            // _into(&mut Tensor) and _into(&mut span) land within the output type's tolerance.
            let mut into_tensor =
                Tensor::<Scalar::Accumulator>::full(&[rows, columns], Scalar::Accumulator::default()).unwrap();
            a.dots_packed_into(&b_packed, &mut into_tensor).unwrap();
            assert_slices_close(
                into_tensor.as_slice(),
                output.as_slice(),
                &format!("_into(Tensor) @ ({rows},{columns},{depth})"),
            );
            let mut into_span_buf =
                Tensor::<Scalar::Accumulator>::full(&[rows, columns], Scalar::Accumulator::default()).unwrap();
            a.dots_packed_into(&b_packed, &mut into_span_buf.span()).unwrap();
            assert_slices_close(
                into_span_buf.as_slice(),
                output.as_slice(),
                &format!("_into(span) @ ({rows},{columns},{depth})"),
            );
        }
    }

    fn check_dots_packed_transposed<Scalar: TestableType + Dots>()
    where
        Scalar::Accumulator: NumberLike,
    {
        init_thread();
        for &(rows, columns, depth) in DIMS {
            let depth = align_depth::<Scalar>(depth);
            let a = Tensor::<Scalar>::full(&[rows, depth], Scalar::one()).unwrap();
            let b_t = Tensor::<Scalar>::full(&[depth, columns], Scalar::from_f32(2.0)).unwrap();
            let b_packed = DotsPackedMatrix::new_transposed(&b_t).unwrap();
            let output = a.dots_packed(&b_packed).unwrap();
            assert_eq!(output.shape(), &[rows, columns], "shape @ ({rows},{columns},{depth})");
            let expected = depth as f64 * 2.0;
            let tol = Scalar::atol() + Scalar::rtol() * expected.abs();
            for (i, &v) in output.as_slice().iter().enumerate() {
                assert!(
                    (v.to_f64() - expected).abs() <= tol,
                    "({rows},{columns},{depth})[{i}]: {} vs {expected} (tol={tol})",
                    v.to_f64()
                );
            }
        }
    }

    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    fn check_dots_packed_parallel<Scalar: TestableType + Dots + Send + Sync>()
    where
        Scalar::Accumulator: TestableType + Send + Sync,
    {
        init_thread();
        let topology = fu::Topology::new().unwrap();
        let mut pool = fu::ThreadPool::spawn(&topology, 4).unwrap();
        for &(rows, columns, depth) in DIMS {
            let a = Tensor::<Scalar>::full(&[rows, depth], Scalar::one()).unwrap();
            let b = Tensor::<Scalar>::full(&[columns, depth], Scalar::one()).unwrap();
            let b_packed = DotsPackedMatrix::new(&b).unwrap();
            let serial = a.dots_packed(&b_packed).unwrap();
            let parallel = a.dots_packed_parallel(&b_packed, &mut pool).unwrap();
            assert_slices_close(
                parallel.as_slice(),
                serial.as_slice(),
                &format!("parallel @ ({rows},{columns},{depth})"),
            );
        }
    }

    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    fn check_dots_symmetric_parallel<Scalar: TestableType + Dots + Send + Sync>()
    where
        Scalar::Accumulator: TestableType + Send + Sync + 'static,
    {
        init_thread();
        let topology = fu::Topology::new().unwrap();
        let mut pool = fu::ThreadPool::spawn(&topology, 4).unwrap();
        for &(num_vectors, _, depth) in DIMS {
            let depth = align_depth::<Scalar>(depth);
            let vectors = Tensor::<Scalar>::full(&[num_vectors, depth], Scalar::one()).unwrap();

            // dots: compare parallel and _parallel_into(span) to serial on the upper triangle
            let serial = vectors.view().dots_symmetric().unwrap();
            let parallel = vectors.dots_symmetric_parallel(&mut pool).unwrap();
            assert_upper_triangle_close(parallel.as_slice(), serial.as_slice(), num_vectors, "dots_symmetric_parallel");
            let mut into_span =
                Tensor::<Scalar::Accumulator>::full(&[num_vectors, num_vectors], Scalar::Accumulator::default())
                    .unwrap();
            vectors.dots_symmetric_parallel_into(&mut into_span.span(), &mut pool).unwrap();
            assert_upper_triangle_close(
                into_span.as_slice(),
                serial.as_slice(),
                num_vectors,
                "dots_symmetric_parallel_into(span)",
            );
        }
    }

    fn check_dots_symmetric<Scalar: TestableType + Dots>()
    where
        Scalar::Accumulator: TestableType + 'static,
    {
        init_thread();
        for &(num_vectors, _num_targets, depth) in DIMS {
            let depth = align_depth::<Scalar>(depth);
            let vectors = Tensor::<Scalar>::full(&[num_vectors, depth], Scalar::one()).unwrap();
            let mut gram_matrix = Tensor::<Scalar::Accumulator>::zeros(&[num_vectors, num_vectors]).unwrap();
            let stream = CPUStream::default();
            stream.scope(|scope| vectors.dots_symmetric_into_on(&mut gram_matrix, &mut [], scope)).unwrap();
            assert_eq!(gram_matrix.shape(), &[num_vectors, num_vectors], "shape @ ({num_vectors},{depth})");
            let expected = depth as f64;
            let tolerance = Scalar::atol() + Scalar::rtol() * expected.abs();
            let gram_values = gram_matrix.as_slice();
            for i in 0..num_vectors {
                for j in i..num_vectors {
                    let value = gram_values[i * num_vectors + j];
                    assert!(
                        (value.to_f64() - expected).abs() <= tolerance,
                        "({num_vectors},{depth})[{i},{j}]: {} vs {expected}",
                        value.to_f64()
                    );
                }
            }
            // Verify _into on both &mut Tensor and &mut span via the extension trait.
            let mut into_tensor =
                Tensor::<Scalar::Accumulator>::full(&[num_vectors, num_vectors], Scalar::Accumulator::default())
                    .unwrap();
            vectors.dots_symmetric_into(&mut into_tensor).unwrap();
            assert_upper_triangle_close(
                into_tensor.as_slice(),
                gram_matrix.as_slice(),
                num_vectors,
                "dots_symmetric_into(Tensor)",
            );
            let mut into_span_buf =
                Tensor::<Scalar::Accumulator>::full(&[num_vectors, num_vectors], Scalar::Accumulator::default())
                    .unwrap();
            vectors.view().dots_symmetric_into(&mut into_span_buf.span()).unwrap();
            assert_upper_triangle_close(
                into_span_buf.as_slice(),
                gram_matrix.as_slice(),
                num_vectors,
                "dots_symmetric_into(span)",
            );
        }
    }

    #[test]
    fn dots_packed_of_ones_equal_the_depth_across_types() {
        check_dots_packed::<f32>();
        check_dots_packed::<f64>();
        check_dots_packed::<f16>();
        check_dots_packed::<bf16>();
        check_dots_packed::<e4m3>();
        check_dots_packed::<e5m2>();
        check_dots_packed::<e2m3>();
        check_dots_packed::<e3m2>();
        check_dots_packed::<i8>();
        check_dots_packed::<u8>();
        check_dots_packed::<i4x2>();
        check_dots_packed::<u4x2>();
        check_dots_packed::<u1x8>();
    }

    #[test]
    fn dots_packed_from_a_transposed_pack_equal_twice_the_depth() {
        check_dots_packed_transposed::<f32>();
        check_dots_packed_transposed::<f64>();
        check_dots_packed_transposed::<f16>();
        check_dots_packed_transposed::<bf16>();
        check_dots_packed_transposed::<e4m3>();
        check_dots_packed_transposed::<e5m2>();
        check_dots_packed_transposed::<e2m3>();
        check_dots_packed_transposed::<e3m2>();
        check_dots_packed_transposed::<i8>();
        check_dots_packed_transposed::<u8>();
    }

    #[test]
    fn negative_row_strides_are_refused() {
        let a = Tensor::<f32>::full(&[4, 8], 1.0).unwrap();
        let reversed = a.slice(&[SliceRange::range_step(3, 0, -1), SliceRange::full()]).unwrap();
        let packed = DotsPackedMatrix::new(&a).unwrap();
        assert_eq!(status_of(reversed.dots_packed(&packed)), Some(Status::UnexpectedDimensions));
        assert_eq!(status_of(DotsPackedMatrix::new(&reversed)), Some(Status::UnexpectedDimensions));
        assert_eq!(status_of(reversed.dots_symmetric()), Some(Status::UnexpectedDimensions));
    }

    /// Issue #6: the packed GEMM must accept borrowed operands (`TensorView` / `TensorSpan`) on
    /// both the packing input and the `A` operand, within tolerance of the owned-`Tensor` path.
    /// Non-uniform values are used so a stride bug cannot hide behind a constant fill.
    #[test]
    fn dots_packed_accepts_views_and_spans() {
        init_thread();
        let (rows, columns, depth) = (3usize, 4usize, 5usize);
        let a_data: Vec<f32> = (0..rows * depth).map(|i| i as f32 * 0.5 - 1.0).collect();
        let b_data: Vec<f32> = (0..columns * depth).map(|i| i as f32 * 0.25 + 0.3).collect();
        let mut a = Tensor::<f32>::from_slice(&a_data, &[rows, depth]).unwrap();
        let b = Tensor::<f32>::from_slice(&b_data, &[columns, depth]).unwrap();

        // Manual reference: C = A × Bᵀ, so C[i][j] = Σ_l A[i][l] · B[j][l].
        let mut expected = vec![0.0f64; rows * columns];
        for i in 0..rows {
            for j in 0..columns {
                let mut acc = 0.0f64;
                for l in 0..depth {
                    acc += a_data[i * depth + l] as f64 * b_data[j * depth + l] as f64;
                }
                expected[i * columns + j] = acc;
            }
        }
        let close = |output: &Tensor<f64>, reference: &[f64], label: &str| {
            assert_eq!(output.shape(), &[rows, columns], "{label} shape");
            for (v, e) in output.as_slice().iter().zip(reference.iter()) {
                assert!((v - e).abs() <= 1e-9 + 1e-6 * e.abs(), "{label}: {v} vs {e}");
            }
        };

        // Packing B from an owned tensor, a borrowed view, and a span must agree.
        let packed_owned = DotsPackedMatrix::new(&b).unwrap();
        let packed_view = DotsPackedMatrix::new(&b.view()).unwrap();
        let packed_span = DotsPackedMatrix::new(&b.clone().unwrap().span()).unwrap();
        assert_eq!(packed_owned.as_bytes(), packed_view.as_bytes(), "pack(view)");
        assert_eq!(packed_owned.as_bytes(), packed_span.as_bytes(), "pack(span)");

        // The A operand as an owned tensor via the inherent method, then a view and a span
        // via the DotsPackedOps blanket impl.
        close(&a.dots_packed(&packed_view).unwrap(), &expected, "owned A");
        close(&a.view().dots_packed(&packed_view).unwrap(), &expected, "view A");
        close(&a.span().dots_packed(&packed_view).unwrap(), &expected, "span A");

        // A view can also write into a caller-provided output.
        let width = packed_view.shape().unwrap().columns;
        let mut into = Tensor::<f64>::full(&[rows, width], 0.0).unwrap();
        a.view().dots_packed_into(&packed_view, &mut into).unwrap();
        close(&into, &expected, "view A into");
        let mut short = Tensor::<f64>::full(&[rows, width - 1], 7.0).unwrap();
        assert_eq!(status_of(a.view().dots_packed_into(&packed_view, &mut short)), Some(Status::UnexpectedDimensions));
        assert!(short.as_slice().iter().all(|&value| value == 7.0));

        // So can a span borrowing a plain slice.
        let mut storage = vec![0.0f64; rows * columns];
        let mut borrowed = TensorSpan::<f64>::from_slice(&mut storage, &[rows, columns]).unwrap();
        a.view().dots_packed_into(&packed_view, &mut borrowed).unwrap();
        close(&Tensor::from_slice(&storage, &[rows, columns]).unwrap(), &expected, "slice span into");

        // Transposed packing from a view with B in k×n layout: C = A × B. Non-uniform
        // values here guard the materialization inside `new_transposed_in`.
        let bt_data: Vec<f32> = (0..depth * columns).map(|i| i as f32 * 0.2 - 0.7).collect();
        let bt = Tensor::<f32>::from_slice(&bt_data, &[depth, columns]).unwrap();
        let mut expected_t = vec![0.0f64; rows * columns];
        for i in 0..rows {
            for j in 0..columns {
                let mut acc = 0.0f64;
                for l in 0..depth {
                    acc += a_data[i * depth + l] as f64 * bt_data[l * columns + j] as f64;
                }
                expected_t[i * columns + j] = acc;
            }
        }
        let packed_t = DotsPackedMatrix::new_transposed(&bt.view()).unwrap();
        close(&a.view().dots_packed(&packed_t).unwrap(), &expected_t, "transposed view");
        let copied_t = DotsPackedMatrix::new(&bt.view().transpose().unwrap().to_owned().unwrap()).unwrap();
        assert_eq!(packed_t.as_bytes(), copied_t.as_bytes(), "a transposed pack differs from a pack of the copy");
    }

    #[test]
    fn dots_packed_gradients_match_the_reference() {
        init_thread();
        let (rows, columns, depth) = (5, 3, 7);
        let a_data: Vec<f32> = (0..rows * depth).map(|i| (i % 5) as f32 - 2.0).collect();
        let c_data: Vec<f32> = (0..rows * columns).map(|i| (i % 7) as f32 * 0.5 - 1.5).collect();
        let a_values: Vec<bf16> = a_data.iter().map(|&v| bf16::from_f32(v)).collect();
        let a = Tensor::<bf16>::from_slice(&a_values, &[rows, depth]).unwrap();
        let c_gradient = Tensor::<f32>::from_slice(&c_data, &[rows, columns]).unwrap();
        let b_gradient = a.dots_packed_gradients(&c_gradient).unwrap();
        assert_eq!(b_gradient.shape(), &[columns, depth]);
        let b_values = b_gradient.as_slice();
        for column in 0..columns {
            for index in 0..depth {
                let expected: f32 =
                    (0..rows).map(|row| c_data[row * columns + column] * a_data[row * depth + index]).sum();
                assert_eq!(b_values[column * depth + index], expected, "dB[{column}][{index}]");
            }
        }
    }

    #[test]
    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    fn dots_packed_parallel_matches_serial() {
        check_dots_packed_parallel::<f32>();
        check_dots_packed_parallel::<bf16>();
    }

    #[test]
    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    fn dots_symmetric_parallel_matches_serial() {
        check_dots_symmetric_parallel::<f32>();
    }

    #[test]
    fn dots_symmetric_of_ones_equal_the_depth_across_types() {
        check_dots_symmetric::<f32>();
        check_dots_symmetric::<f64>();
        check_dots_symmetric::<f16>();
        check_dots_symmetric::<bf16>();
        check_dots_symmetric::<e4m3>();
        check_dots_symmetric::<e5m2>();
        check_dots_symmetric::<e2m3>();
        check_dots_symmetric::<e3m2>();
        check_dots_symmetric::<i8>();
        check_dots_symmetric::<u8>();
        check_dots_symmetric::<i4x2>();
        check_dots_symmetric::<u4x2>();
        check_dots_symmetric::<u1x8>();
    }

    #[test]
    fn symmetric_rejects_non_contiguous_rows() {
        // A transposed view has a non-unit inner stride; the symmetric kernels read each row as
        // contiguous, so such a view must be rejected (Err) rather than read out of bounds.
        let m = Tensor::<f32>::full(&[4, 6], 1.0f32).unwrap();
        let transposed = m.view().transpose().unwrap();
        assert!(!transposed.has_contiguous_rows());
        assert_eq!(status_of(transposed.dots_symmetric()), Some(Status::UnexpectedDimensions));
    }

    #[test]
    fn packed_size_matches_and_from_bytes_round_trips() {
        init_thread();
        let (columns, depth) = (4usize, 5usize);
        let b_data: Vec<f32> = (0..columns * depth).map(|i| i as f32 * 0.25 + 0.3).collect();
        let b = Tensor::<f32>::from_slice(&b_data, &[columns, depth]).unwrap();
        let packed = DotsPackedMatrix::new(&b).unwrap();

        // The static size query matches the live packed byte length.
        assert_eq!(
            DotsPackedMatrix::<f32>::pack_size(columns, depth, Capabilities::CPUS).unwrap(),
            packed.as_bytes().len()
        );
        assert_eq!(packed.shape().unwrap(), DotsPackedShape { columns, depth });

        // Adopted bytes keep the contents byte for byte and the multiply within tolerance.
        let adopted = unsafe { DotsPackedMatrix::<f32>::from_packed_bytes_in(packed.as_bytes(), Global).unwrap() };
        assert_eq!(adopted.as_bytes(), packed.as_bytes());
        assert_eq!(adopted.shape(), packed.shape());
        let mut cleared = adopted.clone().unwrap();
        cleared.clear();
        assert_eq!(status_of(cleared.shape()), Some(Status::UnexpectedDimensions));

        let a_data: Vec<f32> = (0..3 * depth).map(|i| i as f32 * 0.5 - 1.0).collect();
        let a = Tensor::<f32>::from_slice(&a_data, &[3, depth]).unwrap();
        let adopted_dots = a.dots_packed(&adopted).unwrap();
        assert_slices_close(adopted_dots.as_slice(), a.dots_packed(&packed).unwrap().as_slice(), "adopted pack");
    }

    #[test]
    fn reserve_then_pack_into_is_allocation_free() {
        init_thread();
        let (max_width, depth) = (48usize, 16usize);
        let mut packed = DotsPackedMatrix::<f32>::empty_in(Global);
        packed.reserve(max_width, depth).unwrap();
        let reserved_capacity = packed.capacity();
        let reserved_ptr = packed.as_ptr();
        assert!(reserved_capacity >= DotsPackedMatrix::<f32>::pack_size(max_width, depth, Capabilities::CPUS).unwrap());

        for columns in [4usize, 17, 48] {
            let b_data: Vec<f32> = (0..columns * depth).map(|i| i as f32 * 0.1).collect();
            let b = Tensor::<f32>::from_slice(&b_data, &[columns, depth]).unwrap();
            packed.pack_into(&b).unwrap();
            assert_eq!(packed.shape().unwrap(), DotsPackedShape { columns, depth });
            assert_eq!(packed.capacity(), reserved_capacity, "reserved capacity must not change");
            assert_eq!(packed.as_ptr(), reserved_ptr, "reserved pointer must stay stable");
        }
    }

    /// The `_on` verbs over unified memory, their packs there and in device memory, score as the
    /// CPU verbs do on the first GPU's stream, which refuses a pack of other capabilities.
    #[test]
    fn dots_verbs_on_a_stream_match() {
        fn check<Scalar: TestableType + Dots, V: GPU>(unified: UnifiedAllocator<'_, V>, depth: usize)
        where
            Scalar::Accumulator: TestableType + 'static,
        {
            let stream = unified.stream();
            let on_device = DeviceAllocator::new(stream).unwrap();
            let (rows, columns) = (33, 17);
            let values: Vec<Scalar> = (0..rows * depth).map(|i| Scalar::from_f32((i % 7) as f32 - 3.0)).collect();
            let queries = Tensor::<Scalar, _>::from_slice_in(&values, &[rows, depth], unified).unwrap();
            let database =
                Tensor::<Scalar, _>::from_slice_in(&values[..columns * depth], &[columns, depth], unified).unwrap();
            let mut packed = DotsPackedMatrix::new_in(&database, unified).unwrap();
            let first = packed.as_ptr();
            packed.pack_into(&database).unwrap();
            assert_eq!(packed.as_ptr(), first, "a same-shape repack keeps its buffer");
            let size = DotsPackedMatrix::<Scalar>::pack_size(columns, depth, stream.capabilities()).unwrap();
            assert_eq!(size, packed.as_bytes().len(), "pack_size sizes the stream's layout");
            let plain = DotsPackedMatrix::new(&database).unwrap();
            let zeros = |width: usize| {
                Tensor::<Scalar::Accumulator, _>::full_in(&[rows, width], Scalar::Accumulator::default(), unified)
                    .unwrap()
            };
            let packed_bytes =
                Scalar::dots_packed_workspace(rows, columns, depth, stream).unwrap().device.fastest_bytes;
            let symmetric_bytes =
                Scalar::dots_symmetric_workspace(rows, depth, 0, rows, stream).unwrap().device.fastest_bytes;
            let mut workspace = Vec::new_in(unified);
            workspace.resize(packed_bytes, 0_u8);
            let mut found = zeros(columns);
            stream.scope(|scope| queries.dots_packed_into_on(&packed, &mut found, &mut workspace, scope)).unwrap();
            assert_slices_close(
                found.as_slice(),
                queries.dots_packed(&plain).unwrap().as_slice(),
                "dots_packed_into_on",
            );
            let mut placed = unsafe { DotsPackedMatrix::from_packed_bytes_in(packed.as_bytes(), on_device) }.unwrap();
            placed.pack_into(&database).unwrap();
            placed.reserve(rows, depth).unwrap();
            let placed = placed.clone().unwrap();
            assert_eq!(placed.shape().unwrap(), DotsPackedShape { columns, depth });
            let mut again = zeros(columns);
            stream.scope(|scope| queries.dots_packed_into_on(&placed, &mut again, &mut workspace, scope)).unwrap();
            assert_slices_close(again.as_slice(), found.as_slice(), "a pack in device memory");
            let mut gram = zeros(rows);
            workspace.resize(symmetric_bytes, 0);
            stream.scope(|scope| queries.dots_symmetric_into_on(&mut gram, &mut workspace, scope)).unwrap();
            let expected = queries.dots_symmetric().unwrap();
            assert_upper_triangle_close(gram.as_slice(), expected.as_slice(), rows, "dots_symmetric_into_on");
            let other = Capabilities::from(V::CAPABILITY);
            let narrowed = unsafe { Stream::<V>::from_raw(other, stream.as_raw()) };
            let refused = narrowed.scope(|scope| queries.dots_packed_into_on(&packed, &mut found, &mut [], scope));
            assert_eq!(status_of(refused), Some(Status::MissingKernel));
        }
        init_thread();
        on_first_gpu(
            |cuda| check::<f32, _>(cuda, 64),
            |hip| check::<f32, _>(hip, 64),
            |metal| check::<f32, _>(metal, 64),
        );
        on_first_gpu(
            |cuda| check::<bf16, _>(cuda, 64),
            |hip| check::<bf16, _>(hip, 64),
            |metal| check::<bf16, _>(metal, 64),
        );
        // Rows this deep spread over more scratch than the kernel keeps to itself
        on_first_gpu(|cuda| check::<f64, _>(cuda, 1024), |_| skipped("CUDA only"), |_| skipped("CUDA only"));
    }

    #[test]
    fn packed_shape_reads_dims() {
        init_thread();
        fn check<Scalar: TestableType + Dots>(columns: usize, depth: usize) {
            let depth = align_depth::<Scalar>(depth);
            let b = Tensor::<Scalar>::full(&[columns, depth], Scalar::one()).unwrap();
            let packed = DotsPackedMatrix::new(&b).unwrap();
            let (read_width, read_depth) =
                unsafe { Scalar::dots_packed_shape(packed.as_ptr(), Capabilities::CPUS, null_mut()) }.unwrap();
            assert_eq!(
                (read_width, read_depth),
                (columns, depth),
                "packed_shape<{}> @ ({columns},{depth})",
                core::any::type_name::<Scalar>()
            );
        }
        for &(columns, depth) in &[(4usize, 5usize), (17, 33), (1, 8)] {
            check::<f32>(columns, depth);
            check::<f16>(columns, depth);
            check::<bf16>(columns, depth);
            check::<i8>(columns, depth);
            check::<u8>(columns, depth);
        }
    }

    #[test]
    fn pack_is_hermetic() {
        // Packing is a pure function of its inputs: pre-filling the destination with different
        // garbage must not change a byte of the result. Both windows are 64-aligned so the layout
        // is identical. Non-tile-multiple columns/depth exercises the panel and header padding
        // across backends (the cross panel path for f32/f16, the AMX tile path for i8/u8/bf16 on
        // Sapphire Rapids).
        fn check<Scalar: TestableType + Dots>() {
            let (columns, depth) = (5usize, align_depth::<Scalar>(20usize));
            let b = Tensor::<Scalar>::full(&[columns, depth], Scalar::one()).unwrap();
            let size = <Scalar as Dots>::dots_pack_size(columns, depth, Capabilities::CPUS).unwrap();
            let matrix_ptr = b.as_ptr();
            let matrix_stride = b.stride_bytes(0) as usize;

            let pack_with_fill = |fill: u8| -> Vec<u8> {
                let mut backing = vec![fill; size + DEFAULT_ALIGNMENT];
                let base = backing.as_mut_ptr();
                let packed = unsafe { base.add(base.align_offset(DEFAULT_ALIGNMENT)) };
                unsafe {
                    <Scalar as Dots>::dots_pack(
                        matrix_ptr,
                        columns,
                        depth,
                        matrix_stride,
                        packed,
                        0,
                        columns,
                        Capabilities::CPUS,
                        null_mut(),
                    )
                    .unwrap();
                    core::slice::from_raw_parts(packed, size).to_vec()
                }
            };
            assert_eq!(
                pack_with_fill(0x00),
                pack_with_fill(0xFF),
                "dots pack must be a pure function of its inputs: {}",
                core::any::type_name::<Scalar>()
            );
        }
        init_thread();
        check::<f32>();
        check::<f16>();
        check::<bf16>();
        check::<i8>();
        check::<u8>();
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn parallel_pack_matches_serial() {
        // The column-split parallel pack must produce a byte-identical blob to the serial pack.
        // Odd widths cross tile and remainder boundaries on the AMX backends; a skipped or
        // double-written column range leaves the blob differing from the serial reference.
        fn check<Scalar: TestableType + Dots>(columns: usize) {
            let depth = align_depth::<Scalar>(20usize);
            let b = Tensor::<Scalar>::full(&[columns, depth], Scalar::one()).unwrap();
            let serial = DotsPackedMatrix::new(&b).unwrap();
            let topology = fu::Topology::new().unwrap();
            let mut pool = fu::ThreadPool::spawn(&topology, 4).unwrap();
            let parallel = DotsPackedMatrix::new_parallel(&b, &mut pool).unwrap();
            assert_eq!(
                serial.as_bytes(),
                parallel.as_bytes(),
                "parallel pack != serial: {} columns={columns}",
                core::any::type_name::<Scalar>()
            );
        }
        init_thread();
        for &columns in &[1usize, 17, 33, 48, 65] {
            check::<f32>(columns);
            check::<f16>(columns);
            check::<bf16>(columns);
            check::<i8>(columns);
            check::<u8>(columns);
        }
    }
}
