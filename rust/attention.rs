//! Ragged scaled-dot-product attention with a pre-packed KV-cache.
//!
//! The attention family operates on ragged batches: a directory of variable-length segments shares
//! one packed KV-cache blob, and every `(query token, head)` pair is an independent task. Packing
//! rearranges K and V into a backend-opaque layout — AMX tiles on Sapphire Rapids, dtype-preserving
//! planes on the AVX capabilities — so the hot kernel streams data in its native format.
//!
//! # Typical flow
//!
//! 1. Pack the K/V token matrices once per layer with [`AttentionPackedMatrix::new`].
//! 2. Call [`AttentionPackedOps::attention_packed`] on the query tokens with the packed cache,
//!    cumulative `query_offsets` and the `keys_before, keys_after` band of visible keys.
//!    `arange` offsets turn the call into a batched single-query pool over the same packed cache.
//! 3. Pass `(usize::MAX, usize::MAX)` for bidirectional attention, `(usize::MAX, 0)` for causal
//!    and `(window - 1, 0)` for a sliding window of `window` keys.
//!
//! # Examples
//!
//! ```rust,no_run
//! use numkong::{bf16, AttentionPackedMatrix, AttentionPackedOps, Tensor};
//!
//! let tokens = 128;
//! let (heads, depth) = (8, 128);
//! let keys = Tensor::<bf16>::full(&[tokens, heads * depth], bf16::from_f32(0.1)).unwrap();
//! let values = keys.clone().unwrap();
//! let offsets = [0u32, tokens as u32];
//!
//! let kv = AttentionPackedMatrix::new(&keys.view(), &values.view(), depth, &offsets, None).unwrap();
//! let outputs = keys.view().attention_packed(&kv, heads, depth, &offsets, None, usize::MAX, usize::MAX).unwrap();
//! ```
//!
//! File: rust/attention.rs
//! Author: Ash Vardanian
//! Date: July 7, 2026

use core::{ffi::c_void, marker::PhantomData, ptr::null_mut};

#[cfg(feature = "parallel")]
use forkunion as fu;

use crate::{
    capabilities::{
        CPU, CPUStream, Capabilities, Result, Scope, Status, StatusCode, Stream, StreamAllocator, Vendor, Workspace,
        fail, nk_capability_t, nk_size_t, nk_status_t,
    },
    scalar::Roots,
    tensor::{Allocator, Global, PackedBuffer, ReadableTensor, Tensor, WritableTensor},
    types::{PlainDType, bf16, e4m3, f16},
};

#[cfg(feature = "parallel")]
use crate::capabilities::WorkerStatus;

// region: FFI

#[link(name = "numkong")]
unsafe extern "C" {
    fn nk_attention_pack_size_bf16_best(
        heads: nk_size_t,
        depth: nk_size_t,
        token_count: nk_size_t,
        segment_count: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_attention_pack_bf16_best(
        heads: nk_size_t,
        depth: nk_size_t,
        key_offsets: *const u32,
        key_lengths: *const u32,
        segment_count: nk_size_t,
        keys: *const bf16,
        key_stride: nk_size_t,
        values: *const bf16,
        value_stride: nk_size_t,
        key_value_packed: *mut u8,
        tasks_begin: nk_size_t,
        tasks_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_attention_append_bf16_best(
        heads: nk_size_t,
        depth: nk_size_t,
        append_counts: *const u32,
        segment_count: nk_size_t,
        keys: *const bf16,
        key_stride: nk_size_t,
        values: *const bf16,
        value_stride: nk_size_t,
        key_value_packed: *mut u8,
        tasks_begin: nk_size_t,
        tasks_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_attention_packed_bf16_best(
        head_count: nk_size_t,
        key_value_head_count: nk_size_t,
        depth: nk_size_t,
        query_offsets: *const u32,
        query_token_count: nk_size_t,
        scale: f32,
        keys_before: nk_size_t,
        keys_after: nk_size_t,
        queries: *const bf16,
        query_stride: nk_size_t,
        key_value_packed: *const u8,
        output: *mut f32,
        output_stride: nk_size_t,
        log_sum_exp: *mut f32,
        tasks_begin: nk_size_t,
        tasks_end: nk_size_t,
        workspace: *mut c_void,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_attention_packed_gradients_bf16_best(
        head_count: nk_size_t,
        key_value_head_count: nk_size_t,
        depth: nk_size_t,
        query_offsets: *const u32,
        query_token_count: nk_size_t,
        scale: f32,
        keys_before: nk_size_t,
        keys_after: nk_size_t,
        queries: *const bf16,
        query_stride: nk_size_t,
        key_value_packed: *const u8,
        output: *const f32,
        output_gradient: *const f32,
        output_stride: nk_size_t,
        log_sum_exp: *const f32,
        query_gradient: *mut f32,
        query_gradient_stride: nk_size_t,
        key_gradient: *mut f32,
        value_gradient: *mut f32,
        key_value_gradient_stride: nk_size_t,
        tasks_begin: nk_size_t,
        tasks_end: nk_size_t,
        workspace: *mut u8,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_attention_packed_gradients_workspace_bf16_best(
        head_count: nk_size_t,
        key_value_head_count: nk_size_t,
        depth: nk_size_t,
        query_token_count: nk_size_t,
        keys_before: nk_size_t,
        keys_after: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_attention_pack_size_f16_best(
        heads: nk_size_t,
        depth: nk_size_t,
        token_count: nk_size_t,
        segment_count: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_attention_pack_f16_best(
        heads: nk_size_t,
        depth: nk_size_t,
        key_offsets: *const u32,
        key_lengths: *const u32,
        segment_count: nk_size_t,
        keys: *const f16,
        key_stride: nk_size_t,
        values: *const f16,
        value_stride: nk_size_t,
        key_value_packed: *mut u8,
        tasks_begin: nk_size_t,
        tasks_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_attention_append_f16_best(
        heads: nk_size_t,
        depth: nk_size_t,
        append_counts: *const u32,
        segment_count: nk_size_t,
        keys: *const f16,
        key_stride: nk_size_t,
        values: *const f16,
        value_stride: nk_size_t,
        key_value_packed: *mut u8,
        tasks_begin: nk_size_t,
        tasks_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_attention_packed_f16_best(
        head_count: nk_size_t,
        key_value_head_count: nk_size_t,
        depth: nk_size_t,
        query_offsets: *const u32,
        query_token_count: nk_size_t,
        scale: f32,
        keys_before: nk_size_t,
        keys_after: nk_size_t,
        queries: *const f16,
        query_stride: nk_size_t,
        key_value_packed: *const u8,
        output: *mut f32,
        output_stride: nk_size_t,
        log_sum_exp: *mut f32,
        tasks_begin: nk_size_t,
        tasks_end: nk_size_t,
        workspace: *mut c_void,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_attention_pack_size_e4m3_best(
        heads: nk_size_t,
        depth: nk_size_t,
        token_count: nk_size_t,
        segment_count: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_attention_pack_e4m3_best(
        heads: nk_size_t,
        depth: nk_size_t,
        key_offsets: *const u32,
        key_lengths: *const u32,
        segment_count: nk_size_t,
        keys: *const e4m3,
        key_stride: nk_size_t,
        values: *const e4m3,
        value_stride: nk_size_t,
        key_value_packed: *mut u8,
        tasks_begin: nk_size_t,
        tasks_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_attention_append_e4m3_best(
        heads: nk_size_t,
        depth: nk_size_t,
        append_counts: *const u32,
        segment_count: nk_size_t,
        keys: *const e4m3,
        key_stride: nk_size_t,
        values: *const e4m3,
        value_stride: nk_size_t,
        key_value_packed: *mut u8,
        tasks_begin: nk_size_t,
        tasks_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_attention_packed_e4m3_best(
        head_count: nk_size_t,
        key_value_head_count: nk_size_t,
        depth: nk_size_t,
        query_offsets: *const u32,
        query_token_count: nk_size_t,
        scale: f32,
        keys_before: nk_size_t,
        keys_after: nk_size_t,
        queries: *const e4m3,
        query_stride: nk_size_t,
        key_value_packed: *const u8,
        output: *mut f32,
        output_stride: nk_size_t,
        log_sum_exp: *mut f32,
        tasks_begin: nk_size_t,
        tasks_end: nk_size_t,
        workspace: *mut c_void,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_attention_pack_size_i8_best(
        heads: nk_size_t,
        depth: nk_size_t,
        token_count: nk_size_t,
        segment_count: nk_size_t,
        workspace: *mut Workspace,
        capabilities: nk_capability_t,
    ) -> nk_status_t;
    fn nk_attention_pack_i8_best(
        heads: nk_size_t,
        depth: nk_size_t,
        key_offsets: *const u32,
        key_lengths: *const u32,
        segment_count: nk_size_t,
        keys: *const i8,
        key_stride: nk_size_t,
        values: *const i8,
        value_stride: nk_size_t,
        key_value_packed: *mut u8,
        tasks_begin: nk_size_t,
        tasks_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_attention_append_i8_best(
        heads: nk_size_t,
        depth: nk_size_t,
        append_counts: *const u32,
        segment_count: nk_size_t,
        keys: *const i8,
        key_stride: nk_size_t,
        values: *const i8,
        value_stride: nk_size_t,
        key_value_packed: *mut u8,
        tasks_begin: nk_size_t,
        tasks_end: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_attention_packed_i8_best(
        head_count: nk_size_t,
        key_value_head_count: nk_size_t,
        depth: nk_size_t,
        query_offsets: *const u32,
        query_token_count: nk_size_t,
        scale: f32,
        keys_before: nk_size_t,
        keys_after: nk_size_t,
        queries: *const i8,
        query_stride: nk_size_t,
        key_value_packed: *const u8,
        output: *mut f32,
        output_stride: nk_size_t,
        log_sum_exp: *mut f32,
        tasks_begin: nk_size_t,
        tasks_end: nk_size_t,
        workspace: *mut c_void,
        workspace_bytes: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;

    fn nk_attention_packed_shape_bf16_best(
        packed: *const u8,
        key_value_head_count: *mut nk_size_t,
        depth: *mut nk_size_t,
        segments: *mut nk_size_t,
        key_offsets: *mut *const u32,
        key_lengths: *mut *const u32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_attention_packed_shape_f16_best(
        packed: *const u8,
        key_value_head_count: *mut nk_size_t,
        depth: *mut nk_size_t,
        segments: *mut nk_size_t,
        key_offsets: *mut *const u32,
        key_lengths: *mut *const u32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_attention_packed_shape_e4m3_best(
        packed: *const u8,
        key_value_head_count: *mut nk_size_t,
        depth: *mut nk_size_t,
        segments: *mut nk_size_t,
        key_offsets: *mut *const u32,
        key_lengths: *mut *const u32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_attention_packed_shape_i8_best(
        packed: *const u8,
        key_value_head_count: *mut nk_size_t,
        depth: *mut nk_size_t,
        segments: *mut nk_size_t,
        key_offsets: *mut *const u32,
        key_lengths: *mut *const u32,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_attention_rope_f32_best(
        x: *const f32,
        cos: *const f32,
        sin: *const f32,
        y: *mut f32,
        rows: nk_size_t,
        head_count: nk_size_t,
        depth: nk_size_t,
        x_stride: nk_size_t,
        y_stride: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_attention_rope_bf16_best(
        x: *const bf16,
        cos: *const f32,
        sin: *const f32,
        y: *mut bf16,
        rows: nk_size_t,
        head_count: nk_size_t,
        depth: nk_size_t,
        x_stride: nk_size_t,
        y_stride: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
    fn nk_attention_rope_e4m3_best(
        x: *const e4m3,
        cos: *const f32,
        sin: *const f32,
        y: *mut e4m3,
        rows: nk_size_t,
        head_count: nk_size_t,
        depth: nk_size_t,
        x_stride: nk_size_t,
        y_stride: nk_size_t,
        capabilities: nk_capability_t,
        stream: *mut c_void,
    ) -> nk_status_t;
}

// endregion: FFI

// region: Attention trait

/// A packed KV-cache's geometry with its slot boundaries and stored key counts, borrowed from the
/// blob.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionPackedShape<'pack> {
    /// K/V heads the blob was packed with.
    pub heads: usize,
    /// Head dimension the blob was packed with.
    pub depth: usize,
    /// Segments packed together.
    pub segments: usize,
    /// The `segments + 1` slot boundaries, empty when the header is unreadable.
    pub key_offsets: &'pack [u32],
    /// The `segments` stored key counts, empty when the header is unreadable.
    pub key_lengths: &'pack [u32],
}

impl<'pack> AttentionPackedShape<'pack> {
    /// # Safety
    /// Non-null locators must point to `segments + 1` and `segments` counts living for `'pack`.
    unsafe fn from_raw(
        heads: usize,
        depth: usize,
        segments: usize,
        key_offsets: *const u32,
        key_lengths: *const u32,
    ) -> Self {
        let (key_offsets, key_lengths): (&[u32], &[u32]) = if key_offsets.is_null() || key_lengths.is_null() {
            (&[], &[])
        } else {
            unsafe {
                (
                    core::slice::from_raw_parts(key_offsets, segments + 1),
                    core::slice::from_raw_parts(key_lengths, segments),
                )
            }
        };
        Self { heads, depth, segments, key_offsets, key_lengths }
    }
}

/// Trait abstracting ragged-attention pack/compute operations per scalar type.
///
/// # Errors
///
/// The kernel's [`Status`] when it refuses to run, like on a buffer of another
/// shape.
pub trait Attention: PlainDType + Clone {
    /// Returns bytes enough to pack `segment_count` segments whose slots span `token_count` rows,
    /// spare rows included, however split.
    fn attention_pack_size(
        key_value_head_count: usize,
        depth: usize,
        token_count: usize,
        segment_count: usize,
        capabilities: Capabilities,
    ) -> Result<usize>;

    /// Reads the KV-cache geometry — heads, depth, segments — from the packed header, and borrows
    /// the slot boundaries and key counts from the blob, beside the status. The shape is written
    /// even once an append clipped rows at a full slot, and the borrowed counts are empty when the
    /// header is unreadable. On a GPU the read waits for the stream.
    /// # Safety
    /// - `key_value_packed` must point to a buffer `attention_pack` produced under the same
    ///   `capabilities`, readable by the host and alive for `'pack`
    /// - `stream` must be null or a live stream of the group `capabilities` name, null on the CPU,
    ///   and on a GPU everything above must stay alive and untouched until that stream joins
    unsafe fn attention_packed_shape<'pack>(
        key_value_packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> (AttentionPackedShape<'pack>, Result<()>);

    /// Pack a window of the `(segment, kv_head)` task grid into the KV-cache blob.
    /// # Safety
    /// - `k` / `v` must point to token matrices with `key_stride` / `value_stride` byte
    ///   rows covering every token addressed by `key_offsets` + `key_lengths`
    /// - `key_offsets` holds `segment_count + 1` non-decreasing slot boundaries, and `key_lengths`
    ///   is null or holds one count per segment, at most its slot's width
    /// - `key_value_packed` must have at least `attention_pack_size(..)` bytes
    /// - `stream` must be null or a live stream of the group `capabilities` name, null on the CPU,
    ///   and on a GPU everything above must stay alive and untouched until that stream joins
    ///
    /// Windows run in any order: the one starting at task 0 also writes the header and directory,
    /// which no window reads.
    #[allow(clippy::too_many_arguments)]
    unsafe fn attention_pack(
        key_value_head_count: usize,
        depth: usize,
        key_offsets: *const u32,
        key_lengths: *const u32,
        segment_count: usize,
        keys: *const Self,
        key_stride: usize,
        values: *const Self,
        value_stride: usize,
        key_value_packed: *mut u8,
        tasks_begin: usize,
        tasks_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()>;

    /// Append a window of the `(segment, kv_head)` task grid: `append_counts[s]` new rows after
    /// the keys segment `s` holds, within its slot, then advance its stored length.
    /// # Safety
    /// - `key_value_packed` must have been produced by `attention_pack` with matching geometry,
    ///   under the same `capabilities`
    /// - `append_counts` holds `segment_count` counts, and `keys` / `values` hold their total rows,
    ///   segment after segment, `key_stride` / `value_stride` bytes apart
    /// - `stream` must be null or a live stream of the group `capabilities` name, null on the CPU,
    ///   and on a GPU everything above must stay alive and untouched until that stream joins
    ///
    /// Windows hold whole segments, and rows past a full slot are dropped and flag the pack.
    #[allow(clippy::too_many_arguments)]
    unsafe fn attention_append(
        key_value_head_count: usize,
        depth: usize,
        append_counts: *const u32,
        segment_count: usize,
        keys: *const Self,
        key_stride: usize,
        values: *const Self,
        value_stride: usize,
        key_value_packed: *mut u8,
        tasks_begin: usize,
        tasks_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()>;

    /// Compute attention over the half-open task window `tasks_begin..tasks_end` of the
    /// `(query token, head)` grid, task `token * head_count + head`, the end clipped to the grid.
    ///
    /// Each segment's queries align to the end of its keys: row `r` of a segment with `q` queries
    /// and `k` keys sits at position `p = r + k - q` and sees key `j` when
    /// `p - keys_before <= j <= p + keys_after`. `usize::MAX` leaves a side unbounded, so causal is
    /// `(usize::MAX, 0)`, a sliding window of `w` keys is `(w - 1, 0)` and bidirectional is
    /// `(usize::MAX, usize::MAX)`. Rows that see no key are written as zeros.
    /// # Safety
    /// - `key_value_packed` must have been produced by `attention_pack` with matching geometry
    /// - `queries` rows addressed by `query_offsets` must be valid, `output` writable
    ///   with `output_stride` byte rows
    /// - `query_token_count` equals the last entry of `query_offsets`
    /// - `log_sum_exp` is null or writable for one value per query token and head
    /// - `stream` must be null or a live stream of the group `capabilities` name, null on the CPU,
    ///   and on a GPU everything above must stay alive and untouched until that stream joins
    #[allow(clippy::too_many_arguments)]
    unsafe fn attention_packed(
        head_count: usize,
        key_value_head_count: usize,
        depth: usize,
        query_offsets: *const u32,
        query_token_count: usize,
        scale: f32,
        keys_before: usize,
        keys_after: usize,
        queries: *const Self,
        query_stride: usize,
        key_value_packed: *const u8,
        output: *mut f32,
        output_stride: usize,
        log_sum_exp: *mut f32,
        tasks_begin: usize,
        tasks_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()>;
}

impl Attention for bf16 {
    fn attention_pack_size(
        key_value_head_count: usize,
        depth: usize,
        token_count: usize,
        segment_count: usize,
        capabilities: Capabilities,
    ) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_attention_pack_size_bf16_best(
                key_value_head_count,
                depth,
                token_count,
                segment_count,
                &mut workspace,
                capabilities.bits(),
            )
        }
        .check()?;
        Ok(workspace.device.fastest_bytes)
    }

    unsafe fn attention_packed_shape<'pack>(
        key_value_packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> (AttentionPackedShape<'pack>, Result<()>) {
        unsafe {
            let (mut heads, mut depth, mut segments) = (0usize, 0usize, 0usize);
            let (mut key_offsets, mut key_lengths) = (core::ptr::null(), core::ptr::null());
            let status = nk_attention_packed_shape_bf16_best(
                key_value_packed,
                &mut heads,
                &mut depth,
                &mut segments,
                &mut key_offsets,
                &mut key_lengths,
                capabilities.bits(),
                stream,
            )
            .check();
            (AttentionPackedShape::from_raw(heads, depth, segments, key_offsets, key_lengths), status)
        }
    }

    unsafe fn attention_pack(
        key_value_head_count: usize,
        depth: usize,
        key_offsets: *const u32,
        key_lengths: *const u32,
        segment_count: usize,
        keys: *const Self,
        key_stride: usize,
        values: *const Self,
        value_stride: usize,
        key_value_packed: *mut u8,
        tasks_begin: usize,
        tasks_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_attention_pack_bf16_best(
                key_value_head_count,
                depth,
                key_offsets,
                key_lengths,
                segment_count,
                keys,
                key_stride,
                values,
                value_stride,
                key_value_packed,
                tasks_begin,
                tasks_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn attention_append(
        key_value_head_count: usize,
        depth: usize,
        append_counts: *const u32,
        segment_count: usize,
        keys: *const Self,
        key_stride: usize,
        values: *const Self,
        value_stride: usize,
        key_value_packed: *mut u8,
        tasks_begin: usize,
        tasks_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_attention_append_bf16_best(
                key_value_head_count,
                depth,
                append_counts,
                segment_count,
                keys,
                key_stride,
                values,
                value_stride,
                key_value_packed,
                tasks_begin,
                tasks_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn attention_packed(
        head_count: usize,
        key_value_head_count: usize,
        depth: usize,
        query_offsets: *const u32,
        query_token_count: usize,
        scale: f32,
        keys_before: usize,
        keys_after: usize,
        queries: *const Self,
        query_stride: usize,
        key_value_packed: *const u8,
        output: *mut f32,
        output_stride: usize,
        log_sum_exp: *mut f32,
        tasks_begin: usize,
        tasks_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_attention_packed_bf16_best(
                head_count,
                key_value_head_count,
                depth,
                query_offsets,
                query_token_count,
                scale,
                keys_before,
                keys_after,
                queries,
                query_stride,
                key_value_packed,
                output,
                output_stride,
                log_sum_exp,
                tasks_begin,
                tasks_end,
                null_mut(),
                0,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl bf16 {
    /// The scratch [`attention_packed_gradients`](Self::attention_packed_gradients) accepts for
    /// these shapes on `stream`.
    pub fn attention_packed_gradients_workspace(
        head_count: usize,
        key_value_head_count: usize,
        depth: usize,
        query_token_count: usize,
        keys_before: usize,
        keys_after: usize,
        stream: &Stream<impl Vendor>,
    ) -> Result<Workspace> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_attention_packed_gradients_workspace_bf16_best(
                head_count,
                key_value_head_count,
                depth,
                query_token_count,
                keys_before,
                keys_after,
                &mut workspace,
                stream.capabilities().bits(),
                stream.as_raw(),
            )
        }
        .check()?;
        Ok(workspace)
    }

    /// Compute the gradients of [`attention_packed`](Attention::attention_packed) with respect to
    /// the queries, keys and values over the task window `tasks_begin..tasks_end` of the
    /// `(segment, kv_head)` grid, the end clipped to the grid.
    ///
    /// `output` and `log_sum_exp` are the forward's results. The query gradient holds one row of
    /// `head_count * depth` values per query token, spaced `query_gradient_stride` bytes apart. Key
    /// and value gradients hold one row of `heads * depth` values per key token at
    /// `key_offsets[segment] + token` of the offsets the cache was packed with, spaced
    /// `key_value_gradient_stride` bytes apart; rows past a segment's key count are never written,
    /// and all others are overwritten. It runs with `capabilities` on `stream`, null on the CPU.
    /// # Safety
    /// - the forward's safety contract holds for `queries`, `key_value_packed`, `query_offsets` and
    ///   `query_token_count`
    /// - every gradient buffer must be writable for its extent, and `output` and `output_gradient`
    ///   share `output_stride`
    /// - on a GPU, every buffer must lie in memory the device of `stream` reaches
    /// - `workspace` must point to `workspace_bytes` writable bytes on a `DEFAULT_ALIGNMENT`
    ///   boundary, a size that the [`Workspace`] of
    ///   [`attention_packed_gradients_workspace`](Self::attention_packed_gradients_workspace)
    ///   accepts
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn attention_packed_gradients(
        head_count: usize,
        key_value_head_count: usize,
        depth: usize,
        query_offsets: *const u32,
        query_token_count: usize,
        scale: f32,
        keys_before: usize,
        keys_after: usize,
        queries: *const Self,
        query_stride: usize,
        key_value_packed: *const u8,
        output: *const f32,
        output_gradient: *const f32,
        output_stride: usize,
        log_sum_exp: *const f32,
        query_gradient: *mut f32,
        query_gradient_stride: usize,
        key_gradient: *mut f32,
        value_gradient: *mut f32,
        key_value_gradient_stride: usize,
        tasks_begin: usize,
        tasks_end: usize,
        workspace: *mut u8,
        workspace_bytes: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_attention_packed_gradients_bf16_best(
                head_count,
                key_value_head_count,
                depth,
                query_offsets,
                query_token_count,
                scale,
                keys_before,
                keys_after,
                queries,
                query_stride,
                key_value_packed,
                output,
                output_gradient,
                output_stride,
                log_sum_exp,
                query_gradient,
                query_gradient_stride,
                key_gradient,
                value_gradient,
                key_value_gradient_stride,
                tasks_begin,
                tasks_end,
                workspace,
                workspace_bytes,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Attention for f16 {
    fn attention_pack_size(
        key_value_head_count: usize,
        depth: usize,
        token_count: usize,
        segment_count: usize,
        capabilities: Capabilities,
    ) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_attention_pack_size_f16_best(
                key_value_head_count,
                depth,
                token_count,
                segment_count,
                &mut workspace,
                capabilities.bits(),
            )
        }
        .check()?;
        Ok(workspace.device.fastest_bytes)
    }

    unsafe fn attention_packed_shape<'pack>(
        key_value_packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> (AttentionPackedShape<'pack>, Result<()>) {
        unsafe {
            let (mut heads, mut depth, mut segments) = (0usize, 0usize, 0usize);
            let (mut key_offsets, mut key_lengths) = (core::ptr::null(), core::ptr::null());
            let status = nk_attention_packed_shape_f16_best(
                key_value_packed,
                &mut heads,
                &mut depth,
                &mut segments,
                &mut key_offsets,
                &mut key_lengths,
                capabilities.bits(),
                stream,
            )
            .check();
            (AttentionPackedShape::from_raw(heads, depth, segments, key_offsets, key_lengths), status)
        }
    }

    unsafe fn attention_pack(
        key_value_head_count: usize,
        depth: usize,
        key_offsets: *const u32,
        key_lengths: *const u32,
        segment_count: usize,
        keys: *const Self,
        key_stride: usize,
        values: *const Self,
        value_stride: usize,
        key_value_packed: *mut u8,
        tasks_begin: usize,
        tasks_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_attention_pack_f16_best(
                key_value_head_count,
                depth,
                key_offsets,
                key_lengths,
                segment_count,
                keys,
                key_stride,
                values,
                value_stride,
                key_value_packed,
                tasks_begin,
                tasks_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn attention_append(
        key_value_head_count: usize,
        depth: usize,
        append_counts: *const u32,
        segment_count: usize,
        keys: *const Self,
        key_stride: usize,
        values: *const Self,
        value_stride: usize,
        key_value_packed: *mut u8,
        tasks_begin: usize,
        tasks_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_attention_append_f16_best(
                key_value_head_count,
                depth,
                append_counts,
                segment_count,
                keys,
                key_stride,
                values,
                value_stride,
                key_value_packed,
                tasks_begin,
                tasks_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn attention_packed(
        head_count: usize,
        key_value_head_count: usize,
        depth: usize,
        query_offsets: *const u32,
        query_token_count: usize,
        scale: f32,
        keys_before: usize,
        keys_after: usize,
        queries: *const Self,
        query_stride: usize,
        key_value_packed: *const u8,
        output: *mut f32,
        output_stride: usize,
        log_sum_exp: *mut f32,
        tasks_begin: usize,
        tasks_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_attention_packed_f16_best(
                head_count,
                key_value_head_count,
                depth,
                query_offsets,
                query_token_count,
                scale,
                keys_before,
                keys_after,
                queries,
                query_stride,
                key_value_packed,
                output,
                output_stride,
                log_sum_exp,
                tasks_begin,
                tasks_end,
                null_mut(),
                0,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Attention for e4m3 {
    fn attention_pack_size(
        key_value_head_count: usize,
        depth: usize,
        token_count: usize,
        segment_count: usize,
        capabilities: Capabilities,
    ) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_attention_pack_size_e4m3_best(
                key_value_head_count,
                depth,
                token_count,
                segment_count,
                &mut workspace,
                capabilities.bits(),
            )
        }
        .check()?;
        Ok(workspace.device.fastest_bytes)
    }

    unsafe fn attention_packed_shape<'pack>(
        key_value_packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> (AttentionPackedShape<'pack>, Result<()>) {
        unsafe {
            let (mut heads, mut depth, mut segments) = (0usize, 0usize, 0usize);
            let (mut key_offsets, mut key_lengths) = (core::ptr::null(), core::ptr::null());
            let status = nk_attention_packed_shape_e4m3_best(
                key_value_packed,
                &mut heads,
                &mut depth,
                &mut segments,
                &mut key_offsets,
                &mut key_lengths,
                capabilities.bits(),
                stream,
            )
            .check();
            (AttentionPackedShape::from_raw(heads, depth, segments, key_offsets, key_lengths), status)
        }
    }

    unsafe fn attention_pack(
        key_value_head_count: usize,
        depth: usize,
        key_offsets: *const u32,
        key_lengths: *const u32,
        segment_count: usize,
        keys: *const Self,
        key_stride: usize,
        values: *const Self,
        value_stride: usize,
        key_value_packed: *mut u8,
        tasks_begin: usize,
        tasks_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_attention_pack_e4m3_best(
                key_value_head_count,
                depth,
                key_offsets,
                key_lengths,
                segment_count,
                keys,
                key_stride,
                values,
                value_stride,
                key_value_packed,
                tasks_begin,
                tasks_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn attention_append(
        key_value_head_count: usize,
        depth: usize,
        append_counts: *const u32,
        segment_count: usize,
        keys: *const Self,
        key_stride: usize,
        values: *const Self,
        value_stride: usize,
        key_value_packed: *mut u8,
        tasks_begin: usize,
        tasks_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_attention_append_e4m3_best(
                key_value_head_count,
                depth,
                append_counts,
                segment_count,
                keys,
                key_stride,
                values,
                value_stride,
                key_value_packed,
                tasks_begin,
                tasks_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn attention_packed(
        head_count: usize,
        key_value_head_count: usize,
        depth: usize,
        query_offsets: *const u32,
        query_token_count: usize,
        scale: f32,
        keys_before: usize,
        keys_after: usize,
        queries: *const Self,
        query_stride: usize,
        key_value_packed: *const u8,
        output: *mut f32,
        output_stride: usize,
        log_sum_exp: *mut f32,
        tasks_begin: usize,
        tasks_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_attention_packed_e4m3_best(
                head_count,
                key_value_head_count,
                depth,
                query_offsets,
                query_token_count,
                scale,
                keys_before,
                keys_after,
                queries,
                query_stride,
                key_value_packed,
                output,
                output_stride,
                log_sum_exp,
                tasks_begin,
                tasks_end,
                null_mut(),
                0,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

impl Attention for i8 {
    fn attention_pack_size(
        key_value_head_count: usize,
        depth: usize,
        token_count: usize,
        segment_count: usize,
        capabilities: Capabilities,
    ) -> Result<usize> {
        let mut workspace = Workspace::default();
        unsafe {
            nk_attention_pack_size_i8_best(
                key_value_head_count,
                depth,
                token_count,
                segment_count,
                &mut workspace,
                capabilities.bits(),
            )
        }
        .check()?;
        Ok(workspace.device.fastest_bytes)
    }

    unsafe fn attention_packed_shape<'pack>(
        key_value_packed: *const u8,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> (AttentionPackedShape<'pack>, Result<()>) {
        unsafe {
            let (mut heads, mut depth, mut segments) = (0usize, 0usize, 0usize);
            let (mut key_offsets, mut key_lengths) = (core::ptr::null(), core::ptr::null());
            let status = nk_attention_packed_shape_i8_best(
                key_value_packed,
                &mut heads,
                &mut depth,
                &mut segments,
                &mut key_offsets,
                &mut key_lengths,
                capabilities.bits(),
                stream,
            )
            .check();
            (AttentionPackedShape::from_raw(heads, depth, segments, key_offsets, key_lengths), status)
        }
    }

    unsafe fn attention_pack(
        key_value_head_count: usize,
        depth: usize,
        key_offsets: *const u32,
        key_lengths: *const u32,
        segment_count: usize,
        keys: *const Self,
        key_stride: usize,
        values: *const Self,
        value_stride: usize,
        key_value_packed: *mut u8,
        tasks_begin: usize,
        tasks_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_attention_pack_i8_best(
                key_value_head_count,
                depth,
                key_offsets,
                key_lengths,
                segment_count,
                keys,
                key_stride,
                values,
                value_stride,
                key_value_packed,
                tasks_begin,
                tasks_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn attention_append(
        key_value_head_count: usize,
        depth: usize,
        append_counts: *const u32,
        segment_count: usize,
        keys: *const Self,
        key_stride: usize,
        values: *const Self,
        value_stride: usize,
        key_value_packed: *mut u8,
        tasks_begin: usize,
        tasks_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_attention_append_i8_best(
                key_value_head_count,
                depth,
                append_counts,
                segment_count,
                keys,
                key_stride,
                values,
                value_stride,
                key_value_packed,
                tasks_begin,
                tasks_end,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }

    unsafe fn attention_packed(
        head_count: usize,
        key_value_head_count: usize,
        depth: usize,
        query_offsets: *const u32,
        query_token_count: usize,
        scale: f32,
        keys_before: usize,
        keys_after: usize,
        queries: *const Self,
        query_stride: usize,
        key_value_packed: *const u8,
        output: *mut f32,
        output_stride: usize,
        log_sum_exp: *mut f32,
        tasks_begin: usize,
        tasks_end: usize,
        capabilities: Capabilities,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            nk_attention_packed_i8_best(
                head_count,
                key_value_head_count,
                depth,
                query_offsets,
                query_token_count,
                scale,
                keys_before,
                keys_after,
                queries,
                query_stride,
                key_value_packed,
                output,
                output_stride,
                log_sum_exp,
                tasks_begin,
                tasks_end,
                null_mut(),
                0,
                capabilities.bits(),
                stream,
            )
            .check()
        }
    }
}

// endregion: Attention trait

// region: AttentionPackedMatrix

/// Pre-packed ragged KV-cache for scaled-dot-product attention.
///
/// The packed header records the KV head count, head width and segment count, and the
/// directory tracks each segment's slot and stored length. Queries and appends read the
/// header before launch, waiting for earlier writes on the stream. A CUDA header read
/// cannot run during graph capture. Use [`tokens`](Self::tokens) for the live count.
///
/// The layouts of the devices are kept apart as in [`DotsPackedMatrix`](crate::DotsPackedMatrix).
#[derive(Debug)]
pub struct AttentionPackedMatrix<Scalar: Attention, Alloc: StreamAllocator = Global> {
    buffer: PackedBuffer<Alloc>,
    _marker: PhantomData<Scalar>,
}

// Safety: AttentionPackedMatrix owns its data and is just bytes
unsafe impl<Scalar: Attention + Send, Alloc: StreamAllocator + Send> Send for AttentionPackedMatrix<Scalar, Alloc> {}
unsafe impl<Scalar: Attention + Sync, Alloc: StreamAllocator + Sync> Sync for AttentionPackedMatrix<Scalar, Alloc> {}

impl<Scalar: Attention, Alloc: StreamAllocator + Clone> AttentionPackedMatrix<Scalar, Alloc> {
    /// Clone this packed KV-cache, returning an error on allocation failure.
    #[allow(clippy::should_implement_trait)]
    pub fn clone(&self) -> Result<Self> {
        Ok(Self { buffer: self.buffer.clone()?, _marker: PhantomData })
    }
}

/// Validates a __[tokens,heads×depth]__ token-matrix view against a head width.
fn validate_token_view<Scalar, View, const MAX_RANK: usize>(view: &View, depth: usize) -> Result<(usize, usize, usize)>
where
    Scalar: PlainDType,
    View: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
{
    let &[rows, width] = view.shape() else {
        return Err(fail(Status::UnexpectedDimensions, "the tokens must have 2 dimensions"));
    };
    if !view.has_contiguous_rows() {
        return Err(fail(Status::UnexpectedDimensions, "the rows must be contiguous"));
    }
    let row_stride = view.stride_bytes(0);
    if row_stride < 0 {
        return Err(fail(Status::UnexpectedDimensions, "the row stride must not be negative"));
    }
    // A zero head count would survive to the query path and divide by zero there, so reject the
    // zero-width view that produces it here, where the geometry is established.
    if depth == 0 || width == 0 || width % depth != 0 {
        return Err(fail(Status::UnexpectedDimensions, "the width must be a positive multiple of the depth"));
    }
    Ok((rows, width / depth, row_stride as usize))
}

/// Validates the `keys` and `values` token views together and returns their shared geometry as
/// `(tokens, heads, keys_stride, values_stride)`. Both views must be 2D
/// __[tokens,heads*depth]__ with contiguous rows and matching token and head counts.
fn validate_attention_views<Scalar, Keys, Values, const MAX_RANK: usize>(
    keys: &Keys,
    values: &Values,
    depth: usize,
) -> Result<(usize, usize, usize, usize)>
where
    Scalar: PlainDType,
    Keys: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    Values: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
{
    let (keys_tokens, keys_heads, keys_stride) = validate_token_view(keys, depth)?;
    let (values_tokens, values_heads, values_stride) = validate_token_view(values, depth)?;
    if keys_tokens != values_tokens || keys_heads != values_heads {
        return Err(fail(Status::UnexpectedDimensions, "the keys and values must have one shape"));
    }
    Ok((keys_tokens, keys_heads, keys_stride, values_stride))
}

/// Validates that `offsets` bounds at least one segment and spans at most `tokens` rows; the
/// kernels check the boundaries in between.
fn validate_offsets(offsets: &[u32], tokens: usize) -> Result<usize> {
    let [first, .., last] = offsets else {
        return Err(fail(Status::UnexpectedDimensions, "the offsets must bound at least one segment"));
    };
    // Not the kernels' ordering check: `last - first` sizes the pack and task grid before they run
    if first > last {
        return Err(fail(Status::UnexpectedDimensions, "the offsets must not decrease"));
    }
    if *last as usize > tokens {
        return Err(fail(Status::UnexpectedDimensions, "the offsets run past the tokens"));
    }
    Ok(offsets.len() - 1)
}

/// Everything a pack window needs once the geometry is validated and the buffer is sized.
struct PackPlan {
    heads: usize,
    keys_stride: usize,
    values_stride: usize,
    segment_count: usize,
    destination: *mut u8,
}

/// Everything a query window needs once the batch is validated against the packed geometry.
struct QueryPlan {
    query_head_count: usize,
    query_stride: usize,
    segment_count: usize,
    scale: f32,
}

impl<Scalar: Attention, Alloc: StreamAllocator + Clone> AttentionPackedMatrix<Scalar, Alloc> {
    /// An empty cache that owns no allocation, holding only the given allocator.
    ///
    /// [`as_bytes`](Self::as_bytes) is empty and [`shape`](Self::shape) returns an error until
    /// the first [`assign`](Self::assign), which allocates on demand. Later decode steps reuse
    /// the buffer while the new pack fits its capacity.
    pub fn empty_in(alloc: Alloc) -> Self {
        Self { buffer: PackedBuffer::empty_in(alloc), _marker: PhantomData }
    }

    /// Pack `keys`/`values` into a freshly allocated cache using the given allocator, in the layout
    /// of the device of its stream, queued there and waited for. That device must reach the token
    /// matrices, `key_offsets` and `key_lengths`.
    pub fn new_in<KeysTensor, ValuesTensor, const MAX_RANK: usize>(
        keys: &KeysTensor,
        values: &ValuesTensor,
        depth: usize,
        key_offsets: &[u32],
        key_lengths: Option<&[u32]>,
        alloc: Alloc,
    ) -> Result<Self>
    where
        KeysTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
        ValuesTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        let mut cache = Self::empty_in(alloc);
        cache.assign(keys, values, depth, key_offsets, key_lengths)?;
        Ok(cache)
    }

    /// Repack `keys`/`values` into this cache's existing blob, reusing the allocation when the
    /// packed size fits `capacity` and reallocating through the stored allocator only when it must
    /// grow. The decode-loop path: allocate the cache once at layer-init, then refresh it every
    /// forward step with no further allocation. Packing overwrites, so a grow discards the old
    /// contents rather than copying them. The device must reach what [`new_in`](Self::new_in) asks.
    ///
    /// `key_offsets` holds the `segment_count + 1` boundaries of the segments' key slots, and
    /// `key_lengths`, when given, how many keys each slot holds, at most its width; `None` fills
    /// every slot.
    pub fn assign<KeysTensor, ValuesTensor, const MAX_RANK: usize>(
        &mut self,
        keys: &KeysTensor,
        values: &ValuesTensor,
        depth: usize,
        key_offsets: &[u32],
        key_lengths: Option<&[u32]>,
    ) -> Result<()>
    where
        KeysTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
        ValuesTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        let Some(PackPlan { heads, keys_stride, values_stride, segment_count, destination }) =
            self.prepare_pack(keys, values, depth, key_offsets, key_lengths)?
        else {
            return Ok(());
        };
        let stream = self.allocator().stream();
        // The packer writes every byte it owns — the directory (header + offsets table incl. its
        // aligned tail) and every payload plane's padding are zero-filled by the kernel — so the
        // blob is a pure function of the inputs and needs no pre-zeroing here.
        stream
            .scope(|_| unsafe {
                Scalar::attention_pack(
                    heads,
                    depth,
                    key_offsets.as_ptr(),
                    key_lengths.map_or(core::ptr::null(), <[u32]>::as_ptr),
                    segment_count,
                    keys.as_ptr(),
                    keys_stride,
                    values.as_ptr(),
                    values_stride,
                    destination,
                    0,
                    segment_count * heads,
                    stream.capabilities(),
                    stream.as_raw(),
                )
            })
            .inspect_err(|_| self.clear())
    }

    /// Writes `append_counts[s]` rows of `keys`/`values`, of `depth` channels per head, after the
    /// keys segment `s` holds, segment after segment, and advances its stored length, so decoding
    /// grows the cache within its slots without repacking. The cache must have been packed with the
    /// same heads, depth and segment count, which the CPU checks against its header. Rows past a
    /// full slot are dropped, [`tokens`](Self::tokens) counts only the rows stored, and
    /// [`shape`](Self::shape) reports [`Status::UnexpectedDimensions`](crate::Status) until the
    /// next pack. It waits for the allocator's stream, on whose device
    /// [`append_on`](Self::append_on) says what the operands need.
    pub fn append<KeysTensor, ValuesTensor, const MAX_RANK: usize>(
        &mut self,
        keys: &KeysTensor,
        values: &ValuesTensor,
        depth: usize,
        append_counts: &[u32],
    ) -> Result<()>
    where
        KeysTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
        ValuesTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        let stream = self.allocator().stream();
        stream.scope(|_| self.append_with(keys, values, depth, append_counts, stream))
    }

    /// Queue [`append`](Self::append) on the stream of `scope` using the cache's packed layout.
    ///
    /// On a GPU, `keys`, `values`, `append_counts` and the cache must lie in memory the device
    /// reaches, like blocks of a [`CUDAUnifiedAllocator`](crate::CUDAUnifiedAllocator). The host
    /// reads the counts to check that the source tensors hold enough rows before queueing the
    /// append, and never reads the cache: the CPU kernels check `depth` and the segments against
    /// its header, but a GPU launch never does and relies on the caller to match the cache. After
    /// the scope completes, [`shape`](Self::shape) reports clipped appends and
    /// [`tokens`](Self::tokens) counts only the rows that fit.
    pub fn append_on<'scope, V: Vendor, KeysTensor, ValuesTensor, const MAX_RANK: usize>(
        &'scope mut self,
        keys: &'scope KeysTensor,
        values: &'scope ValuesTensor,
        depth: usize,
        append_counts: &'scope [u32],
        scope: &'scope Scope<'scope, '_, V>,
    ) -> Result<()>
    where
        Alloc: StreamAllocator<Vendor = V>,
        KeysTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
        ValuesTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        self.append_with(keys, values, depth, append_counts, scope.stream())
    }

    /// [`append`](Self::append) queued on `stream`.
    fn append_with<KeysTensor, ValuesTensor, const MAX_RANK: usize>(
        &self,
        keys: &KeysTensor,
        values: &ValuesTensor,
        depth: usize,
        append_counts: &[u32],
        stream: &Stream<impl Vendor>,
    ) -> Result<()>
    where
        KeysTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
        ValuesTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        let destination = self.packed_for(stream.capabilities())?;
        let (tokens, heads, keys_stride, values_stride) = validate_attention_views(keys, values, depth)?;
        let segment_count = append_counts.len();
        let appended = append_counts
            .iter()
            .try_fold(0usize, |total, &count| total.checked_add(count as usize))
            .ok_or(fail(Status::BadAlloc, "the size overflows"))?;
        if appended > tokens {
            return Err(fail(Status::UnexpectedDimensions, "the append counts run past the tokens"));
        }
        unsafe {
            Scalar::attention_append(
                heads,
                depth,
                append_counts.as_ptr(),
                segment_count,
                keys.as_ptr(),
                keys_stride,
                values.as_ptr(),
                values_stride,
                destination.cast_mut(),
                0,
                segment_count * heads,
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }

    /// Pre-grow the cache to hold the given ragged geometry, so a later `assign` that fits stays
    /// allocation-free with a stable pointer — allocate once at layer-init for the maximum
    /// sequence length, then refresh every decode step with no further allocation.
    /// `key_offsets` holds the `segment_count + 1` slot boundaries, whose rows every pack spans.
    pub fn reserve(&mut self, heads: usize, depth: usize, key_offsets: &[u32]) -> Result<()> {
        let capabilities = self.allocator().stream().capabilities();
        self.buffer.reserve(Self::pack_size(heads, depth, key_offsets, capabilities)?)
    }

    /// Bytes a packed cache needs for the slots `key_offsets` bounds, spare rows included, in the
    /// layout of `capabilities`, the size query mirroring
    /// [`Dots::dots_pack_size`](crate::Dots::dots_pack_size).
    /// Useful for pre-sizing an external buffer before packing, without constructing a cache.
    pub fn pack_size(heads: usize, depth: usize, key_offsets: &[u32], capabilities: Capabilities) -> Result<usize> {
        let segment_count = validate_offsets(key_offsets, usize::MAX)?;
        let slot_rows = (key_offsets[segment_count] - key_offsets[0]) as usize;
        Scalar::attention_pack_size(heads, depth, slot_rows, segment_count, capabilities)
    }

    /// Read the geometry of an externally-produced packed KV blob straight from its self-describing
    /// header, or [`Status::UnexpectedDimensions`] if the slice is too short to hold one or lacks
    /// the alignment of a `u64`. No caller-supplied dimensions are needed, and reading the header
    /// does not validate the payload.
    ///
    /// # Safety
    /// `packed` must hold a KV cache packed for `Scalar` and `capabilities` by this build, as the
    /// offsets and lengths of its segments are read where its header places them.
    pub unsafe fn peek_shape(packed: &[u8], capabilities: Capabilities) -> Result<AttentionPackedShape<'_>> {
        if packed.len() < 64 || !packed.as_ptr().cast::<u64>().is_aligned() {
            return Err(fail(Status::UnexpectedDimensions, "a packed KV header requires 64 aligned bytes"));
        }
        // Safety: the length check guarantees the header prefix the accessor reads is present.
        let (shape, status) = unsafe { Scalar::attention_packed_shape(packed.as_ptr(), capabilities, null_mut()) };
        status.map(|()| shape)
    }

    /// Adopt an externally produced KV cache by copying `bytes` into an allocation from `alloc`.
    ///
    /// The header supplies the heads, depth and segments, and the segment directory preserves the
    /// stored lengths, so [`tokens`](Self::tokens) also counts keys in an adopted cache.
    ///
    /// # Safety
    /// `bytes` must contain a complete KV cache produced by this build's packer for `Scalar`, on a
    /// stream of the same capabilities as that of `alloc`, including spare slots. A valid header
    /// alone cannot prevent an out-of-bounds read during attention or an out-of-bounds write during
    /// append.
    pub unsafe fn from_packed_bytes_in(bytes: &[u8], alloc: Alloc) -> Result<Self>
    where
        Alloc: Allocator,
    {
        let mut cache = Self::empty_in(alloc);
        cache.buffer.fill_from_bytes(bytes)?;
        cache.shape()?;
        Ok(cache)
    }
}

impl<Scalar: Attention, Alloc: StreamAllocator> AttentionPackedMatrix<Scalar, Alloc> {
    /// Reads the KV head count, depth, segment count, slot boundaries and stored key counts, after
    /// waiting for the writes of the allocator's stream. A clipped append returns
    /// [`Status::UnexpectedDimensions`](crate::Status) until the next pack, even though the keys
    /// that fit remain available for attention.
    ///
    /// The shape borrows counts from the pack, so the host must read it, unlike device memory:
    /// ```compile_fail,E0277
    /// use numkong::{AttentionPackedMatrix, GPU, bf16, capabilities::DeviceAllocator};
    ///
    /// fn read<V: GPU>(memory: DeviceAllocator<'_, V>) {
    ///     AttentionPackedMatrix::<bf16, _>::empty_in(memory).shape().unwrap();
    /// }
    /// ```
    pub fn shape(&self) -> Result<AttentionPackedShape<'_>>
    where
        Alloc: Allocator,
    {
        let (shape, status) = self.directory()?;
        status.map(|()| shape)
    }

    // Clipping leaves a valid directory beside its status.
    fn directory(&self) -> Result<(AttentionPackedShape<'_>, Result<()>)>
    where
        Alloc: Allocator,
    {
        let (packed, stream) = (self.buffer.packed()?, self.allocator().stream());
        let (shape, status) = unsafe { Scalar::attention_packed_shape(packed, stream.capabilities(), stream.as_raw()) };
        if shape.key_offsets.is_empty() {
            return Err(status.err().unwrap_or(fail(Status::UnexpectedDimensions, "the pack is not of this layout")));
        }
        Ok((shape, status))
    }

    /// The bytes for a kernel of `capabilities`, refused if the cache has the layout of others.
    fn packed_for(&self, capabilities: Capabilities) -> Result<*const u8> {
        self.buffer.packed_for(capabilities)
    }

    /// Counts the stored keys across all segments, including after a clipped append, once the
    /// writes of the allocator's stream end.
    pub fn tokens(&self) -> Result<usize>
    where
        Alloc: Allocator,
    {
        let (shape, _) = self.directory()?;
        Ok(shape.key_lengths.iter().map(|&length| length as usize).sum())
    }

    /// Bytes currently allocated for the packed blob (>= the live packed size).
    pub fn capacity(&self) -> usize {
        self.buffer.capacity()
    }

    /// Reset to logically empty, keeping the allocation so the next `assign` reuses it.
    pub fn clear(&mut self) {
        self.buffer.clear();
    }

    /// Returns a reference to the allocator.
    pub fn allocator(&self) -> &Alloc {
        self.buffer.allocator()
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

// Convenience methods using the Global allocator
impl<Scalar: Attention> AttentionPackedMatrix<Scalar, Global> {
    /// Pack ragged K/V token matrices using the global allocator.
    pub fn new<KeysTensor, ValuesTensor, const MAX_RANK: usize>(
        keys: &KeysTensor,
        values: &ValuesTensor,
        depth: usize,
        key_offsets: &[u32],
        key_lengths: Option<&[u32]>,
    ) -> Result<Self>
    where
        KeysTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
        ValuesTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        Self::new_in(keys, values, depth, key_offsets, key_lengths, Global)
    }
}

impl<Scalar: Attention, Alloc: StreamAllocator> AttentionPackedMatrix<Scalar, Alloc> {
    #[allow(clippy::too_many_arguments)]
    fn attention_with<QueriesTensor, OutTensor, const MAX_RANK: usize, const OUT_MAX_RANK: usize>(
        &self,
        queries: &QueriesTensor,
        key_value_head_count: usize,
        depth: usize,
        query_offsets: &[u32],
        scale: Option<f32>,
        keys_before: usize,
        keys_after: usize,
        output: &mut OutTensor,
        stream: &Stream<impl Vendor>,
    ) -> Result<()>
    where
        QueriesTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
        OutTensor: WritableTensor<f32, OUT_MAX_RANK> + ?Sized,
    {
        let key_value_packed = self.packed_for(stream.capabilities())?;
        let QueryPlan { query_head_count, query_stride, segment_count, scale } =
            Self::prepare_query(key_value_head_count, depth, queries, output, query_offsets, scale)?;
        let output_shape = output.shape();
        let query_token_count = output_shape[0];
        // A GPU kernel derives its rows from each offset as given, so the host checks them first
        if stream.capabilities().bits() & Capabilities::GPUS.bits() != 0 {
            if !query_offsets.is_sorted() {
                return Err(fail(Status::UnexpectedDimensions, "the offsets must not decrease"));
            }
            if query_offsets[segment_count] as usize > query_token_count {
                return Err(fail(Status::UnexpectedDimensions, "the query offsets must span every query token"));
            }
        }
        unsafe {
            Scalar::attention_packed(
                query_head_count,
                key_value_head_count,
                depth,
                query_offsets.as_ptr(),
                query_token_count,
                scale,
                keys_before,
                keys_after,
                queries.as_ptr(),
                query_stride,
                key_value_packed,
                output.as_mut_ptr(),
                output.stride_bytes(0) as usize,
                null_mut(),
                0,
                query_offsets[segment_count] as usize * query_head_count,
                stream.capabilities(),
                stream.as_raw(),
            )
        }
    }

    /// Validate the token views and offsets and size the buffer.
    ///
    /// Shared by the serial and parallel packs, which differ only in how they fan the task grid out
    /// afterwards. Returns `None` when the geometry packs to nothing, so the caller returns early
    /// rather than handing a zero-length blob to the kernel.
    fn prepare_pack<KeysTensor, ValuesTensor, const MAX_RANK: usize>(
        &mut self,
        keys: &KeysTensor,
        values: &ValuesTensor,
        depth: usize,
        key_offsets: &[u32],
        key_lengths: Option<&[u32]>,
    ) -> Result<Option<PackPlan>>
    where
        KeysTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
        ValuesTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        let (tokens, heads, keys_stride, values_stride) = validate_attention_views(keys, values, depth)?;
        let segment_count = validate_offsets(key_offsets, tokens)?;
        if let Some(lengths) = key_lengths
            && lengths.len() != segment_count
        {
            return Err(fail(Status::UnexpectedDimensions, "the key lengths must hold one entry per segment"));
        }
        let capabilities = self.allocator().stream().capabilities();
        // A GPU pack kernel consumes each offset and length as given, so the host checks every slot
        if capabilities.bits() & Capabilities::GPUS.bits() != 0 {
            for (segment, pair) in key_offsets.windows(2).enumerate() {
                if pair[1] < pair[0] {
                    return Err(fail(Status::UnexpectedDimensions, "the offsets must not decrease"));
                }
                if let Some(lengths) = key_lengths
                    && lengths[segment] > pair[1] - pair[0]
                {
                    return Err(fail(Status::UnexpectedDimensions, "the key lengths must fit between their offsets"));
                }
            }
        }
        // Every plane spans its segment's whole slot, spare rows included, for appends to fill.
        let slot_rows = (key_offsets[segment_count] - key_offsets[0]) as usize;
        let size = Scalar::attention_pack_size(heads, depth, slot_rows, segment_count, capabilities)?;
        let destination = self.buffer.reset_for_pack(size)?;
        if size == 0 {
            return Ok(None);
        }
        Ok(Some(PackPlan { heads, keys_stride, values_stride, segment_count, destination }))
    }

    /// Validate a query batch against its own geometry and resolve the softmax scale.
    ///
    /// Shared by the serial and parallel query paths, which differ only in how they fan the
    /// `(query token, head)` grid out afterwards. The pack itself is checked by the CPU kernels.
    fn prepare_query<QueriesTensor, OutTensor, const MAX_RANK: usize, const OUT_MAX_RANK: usize>(
        key_value_head_count: usize,
        depth: usize,
        queries: &QueriesTensor,
        output: &OutTensor,
        query_offsets: &[u32],
        scale: Option<f32>,
    ) -> Result<QueryPlan>
    where
        QueriesTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
        OutTensor: WritableTensor<f32, OUT_MAX_RANK> + ?Sized,
    {
        let (query_tokens, query_head_count, query_stride) = validate_token_view(queries, depth)?;
        if key_value_head_count == 0 || query_head_count % key_value_head_count != 0 {
            return Err(fail(Status::UnexpectedDimensions, "the query heads must be a multiple of the packed heads"));
        }
        let segment_count = validate_offsets(query_offsets, usize::MAX)?;
        let row_values = query_head_count * depth;
        if output.shape() != [query_tokens, row_values] {
            return Err(fail(Status::UnexpectedDimensions, "the output must be shaped as the queries"));
        }
        if !output.has_contiguous_rows() {
            return Err(fail(Status::UnexpectedDimensions, "the rows must be contiguous"));
        }
        if output.stride_bytes(0) < 0 {
            return Err(fail(Status::UnexpectedDimensions, "the row stride must not be negative"));
        }
        Ok(QueryPlan {
            query_head_count,
            query_stride,
            segment_count,
            scale: scale.unwrap_or_else(|| (depth as f32).rsqrt()),
        })
    }
}

#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
impl<Scalar: Attention, Alloc: StreamAllocator> AttentionPackedMatrix<Scalar, Alloc> {
    /// Pack ragged K/V token matrices into this cache in parallel over the `(segment, kv_head)`
    /// task grid with a ForkUnion thread pool. Sizing and any allocation or reallocation run
    /// serially up front; only the per-task packing fans out. Like [`assign`](Self::assign),
    /// packing overwrites, so a grow discards the old contents rather than copying them.
    pub fn assign_parallel<KeysTensor, ValuesTensor, const MAX_RANK: usize>(
        &mut self,
        keys: &KeysTensor,
        values: &ValuesTensor,
        depth: usize,
        key_offsets: &[u32],
        key_lengths: Option<&[u32]>,
        pool: &mut fu::ThreadPool,
    ) -> Result<()>
    where
        Alloc: StreamAllocator<Vendor = CPU>,
        KeysTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
        ValuesTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        let Some(PackPlan { heads, keys_stride, values_stride, segment_count, destination }) =
            self.prepare_pack(keys, values, depth, key_offsets, key_lengths)?
        else {
            return Ok(());
        };
        let capabilities = self.allocator().stream().capabilities();

        let keys_ptr = fu::SyncConstPtr::new(keys.as_ptr());
        let values_ptr = fu::SyncConstPtr::new(values.as_ptr());
        let offsets_ptr = fu::SyncConstPtr::new(key_offsets.as_ptr());
        let lengths_ptr = fu::SyncConstPtr::new(key_lengths.map_or(core::ptr::null(), <[u32]>::as_ptr));
        let packed_ptr = fu::SyncMutPtr::new(destination);
        let failure = WorkerStatus::default();
        let failure = &failure;
        failure.record_dispatch(fu::for_n_dynamic(pool, segment_count * heads, move |task, _thread| {
            if let Err(error) = crate::capabilities::configure_cpu_thread() {
                failure.record(Err(error));
                return;
            }
            unsafe {
                failure.record(Scalar::attention_pack(
                    heads,
                    depth,
                    offsets_ptr.as_ptr(),
                    lengths_ptr.as_ptr(),
                    segment_count,
                    keys_ptr.as_ptr(),
                    keys_stride,
                    values_ptr.as_ptr(),
                    values_stride,
                    packed_ptr.as_ptr(),
                    task,
                    task + 1,
                    capabilities,
                    null_mut(),
                ));
            }
        }));
        failure.check().inspect_err(|_| self.clear())
    }
}

#[cfg(feature = "parallel")]
#[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
impl<Scalar: Attention> AttentionPackedMatrix<Scalar, Global> {
    /// Pack ragged K/V token matrices in parallel using the global allocator. The allocating
    /// twin of [`assign_parallel`](Self::assign_parallel).
    pub fn new_parallel<KeysTensor, ValuesTensor, const MAX_RANK: usize>(
        keys: &KeysTensor,
        values: &ValuesTensor,
        depth: usize,
        key_offsets: &[u32],
        key_lengths: Option<&[u32]>,
        pool: &mut fu::ThreadPool,
    ) -> Result<Self>
    where
        KeysTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
        ValuesTensor: ReadableTensor<Scalar, MAX_RANK> + ?Sized,
    {
        let mut cache = Self::empty_in(Global);
        cache.assign_parallel(keys, values, depth, key_offsets, key_lengths, pool)?;
        Ok(cache)
    }
}

/// Ragged attention for query tensors and views against a packed key/value cache.
pub trait AttentionPackedOps<Scalar: Attention, const MAX_RANK: usize>: ReadableTensor<Scalar, MAX_RANK> {
    /// Ragged attention allocating a fresh `f32` output tensor through a clone of the query
    /// tensor's allocator. The allocating twin of
    /// [`attention_packed_into`](Self::attention_packed_into).
    fn attention_packed<PackedAlloc: StreamAllocator<Vendor = CPU>>(
        &self,
        packed: &AttentionPackedMatrix<Scalar, PackedAlloc>,
        key_value_head_count: usize,
        depth: usize,
        query_offsets: &[u32],
        scale: Option<f32>,
        keys_before: usize,
        keys_after: usize,
    ) -> Result<Tensor<f32, Self::Alloc, MAX_RANK>>
    where
        Self::Alloc: Clone,
    {
        let &[query_tokens, width] = self.shape() else {
            return Err(fail(Status::UnexpectedDimensions, "the queries must have 2 dimensions"));
        };
        let shape = [query_tokens, width];
        let mut output = Tensor::full_in(&shape, 0.0, self.allocator().clone())?;
        self.attention_packed_into(
            packed,
            key_value_head_count,
            depth,
            query_offsets,
            scale,
            keys_before,
            keys_after,
            &mut output,
        )?;
        Ok(output)
    }

    /// Write ragged attention into an `f32` output of the same shape as the query matrix.
    ///
    /// Both matrices have contiguous rows of shape [tokens, query_heads × depth]. The query head
    /// count must be a multiple of `key_value_head_count`, and that count and `depth` must be the
    /// ones `packed` was packed with. Supply one more offset than there are segments in `packed`,
    /// in nondecreasing order, the last equal to the query rows. A `None` scale is 1 / √depth.
    ///
    /// Each segment's queries align to the end of its keys, and query row `r` of a segment with
    /// `q` queries and `k` keys sees key `j` when `r + k - q - keys_before <= j <= r + k - q +
    /// keys_after`. `usize::MAX` leaves a side unbounded: causal is `(usize::MAX, 0)`, a sliding
    /// window of `w` keys is `(w - 1, 0)` and bidirectional is `(usize::MAX, usize::MAX)`. Rows
    /// that see no key are written as zeros.
    #[allow(clippy::too_many_arguments)]
    fn attention_packed_into<PackedAlloc: StreamAllocator<Vendor = CPU>, OutTensor, const OUT_MAX_RANK: usize>(
        &self,
        packed: &AttentionPackedMatrix<Scalar, PackedAlloc>,
        key_value_head_count: usize,
        depth: usize,
        query_offsets: &[u32],
        scale: Option<f32>,
        keys_before: usize,
        keys_after: usize,
        output: &mut OutTensor,
    ) -> Result<()>
    where
        OutTensor: WritableTensor<f32, OUT_MAX_RANK> + ?Sized,
    {
        let stream = CPUStream::default();
        packed.attention_with(
            self,
            key_value_head_count,
            depth,
            query_offsets,
            scale,
            keys_before,
            keys_after,
            output,
            &stream,
        )
    }

    /// Queue [`attention_packed_into`](Self::attention_packed_into) on the stream of `scope`. A
    /// cache from a device of other capabilities returns [`Status::MissingKernel`](crate::Status).
    ///
    /// The host checks `query_offsets` and the query and output dimensions before launch, and never
    /// reads the cache; the CPU kernels check the geometry against its header, but a GPU launch
    /// never does and relies on the caller to match the cache. On a GPU, the queries,
    /// `query_offsets`, `packed` and `output` must lie in memory the device reaches, like blocks of
    /// a [`CUDAUnifiedAllocator`](crate::CUDAUnifiedAllocator), or the runtime's check refuses them
    /// with [`Status::DeviceMemoryMismatch`](crate::Status).
    #[allow(clippy::too_many_arguments)]
    fn attention_packed_into_on<
        'scope,
        V: Vendor,
        PackedAlloc: StreamAllocator<Vendor = V>,
        OutTensor,
        const OUT_MAX_RANK: usize,
    >(
        &'scope self,
        packed: &'scope AttentionPackedMatrix<Scalar, PackedAlloc>,
        key_value_head_count: usize,
        depth: usize,
        query_offsets: &'scope [u32],
        scale: Option<f32>,
        keys_before: usize,
        keys_after: usize,
        output: &'scope mut OutTensor,
        scope: &'scope Scope<'scope, '_, V>,
    ) -> Result<()>
    where
        OutTensor: WritableTensor<f32, OUT_MAX_RANK> + ?Sized,
    {
        packed.attention_with(
            self,
            key_value_head_count,
            depth,
            query_offsets,
            scale,
            keys_before,
            keys_after,
            output,
            scope.stream(),
        )
    }

    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    /// Ragged attention parallelized over the task grid, allocating a fresh `f32` output tensor
    /// of shape [tokens, heads × depth]. The allocating twin of
    /// [`attention_packed_parallel_into`](Self::attention_packed_parallel_into).
    #[allow(clippy::too_many_arguments)]
    fn attention_packed_parallel<PackedAlloc: Allocator + StreamAllocator<Vendor = CPU>>(
        &self,
        packed: &AttentionPackedMatrix<Scalar, PackedAlloc>,
        key_value_head_count: usize,
        depth: usize,
        query_offsets: &[u32],
        scale: Option<f32>,
        keys_before: usize,
        keys_after: usize,
        pool: &mut fu::ThreadPool,
    ) -> Result<Tensor<f32, Self::Alloc, MAX_RANK>>
    where
        Self::Alloc: Clone,
    {
        let &[query_tokens, width] = self.shape() else {
            return Err(fail(Status::UnexpectedDimensions, "the queries must have 2 dimensions"));
        };
        let shape = [query_tokens, width];
        let mut output = Tensor::full_in(&shape, 0.0, self.allocator().clone())?;
        self.attention_packed_parallel_into(
            packed,
            key_value_head_count,
            depth,
            query_offsets,
            scale,
            keys_before,
            keys_after,
            &mut output,
            pool,
        )?;
        Ok(output)
    }

    #[cfg(feature = "parallel")]
    #[cfg_attr(docsrs, doc(cfg(feature = "parallel")))]
    /// Ragged attention parallelized over the `(query token, head)` task grid with a ForkUnion
    /// thread pool, cut into 16 windows of equal task counts per thread, which the pool hands out
    /// dynamically to balance uneven rows. The band of visible keys is the one that
    /// [`attention_packed_into`](Self::attention_packed_into) takes.
    #[allow(clippy::too_many_arguments)]
    fn attention_packed_parallel_into<
        PackedAlloc: Allocator + StreamAllocator<Vendor = CPU>,
        OutTensor,
        const OUT_MAX_RANK: usize,
    >(
        &self,
        packed: &AttentionPackedMatrix<Scalar, PackedAlloc>,
        key_value_head_count: usize,
        depth: usize,
        query_offsets: &[u32],
        scale: Option<f32>,
        keys_before: usize,
        keys_after: usize,
        output: &mut OutTensor,
        pool: &mut fu::ThreadPool,
    ) -> Result<()>
    where
        OutTensor: WritableTensor<f32, OUT_MAX_RANK> + ?Sized,
    {
        let (shape, _) = packed.directory()?;
        let QueryPlan { query_head_count, query_stride, segment_count, scale } =
            AttentionPackedMatrix::<Scalar, PackedAlloc>::prepare_query(
                key_value_head_count,
                depth,
                self,
                output,
                query_offsets,
                scale,
            )?;
        if segment_count != shape.segments {
            return Err(fail(Status::UnexpectedDimensions, "the query segments must match the packed ones"));
        }
        let output_stride = output.stride_bytes(0) as usize;

        let q_ptr = fu::SyncConstPtr::new(self.as_ptr());
        let kv_ptr = fu::SyncConstPtr::new(packed.packed_for(Capabilities::CPUS)?);
        let out_ptr = fu::SyncMutPtr::new(output.as_mut_ptr());
        let offsets_ptr = fu::SyncConstPtr::new(query_offsets.as_ptr());

        let output_shape = output.shape();
        let query_token_count = output_shape[0];
        let tasks_begin = query_offsets[0] as usize * query_head_count;
        let task_count = (query_offsets[segment_count] - query_offsets[0]) as usize * query_head_count;
        let threads = pool.threads_count();
        // An empty grid still runs one window, so the kernel validates the offsets
        let window_count = if threads > 1 { 16 * threads } else { 1 }.min(task_count.max(1));
        let tasks_per_window = task_count / window_count;
        let longer_windows = task_count % window_count;
        let failure = WorkerStatus::default();
        let failure = &failure;
        failure.record_dispatch(fu::for_n_dynamic(pool, window_count, move |window, _thread| {
            // Configure the worker for AMX and other thread-local SIMD state — idempotent.
            if let Err(error) = crate::capabilities::configure_cpu_thread() {
                failure.record(Err(error));
                return;
            }
            unsafe {
                failure.record(Scalar::attention_packed(
                    query_head_count,
                    key_value_head_count,
                    depth,
                    offsets_ptr.as_ptr(),
                    query_token_count,
                    scale,
                    keys_before,
                    keys_after,
                    q_ptr.as_ptr(),
                    query_stride,
                    kv_ptr.as_ptr(),
                    out_ptr.as_ptr(),
                    output_stride,
                    null_mut(),
                    tasks_begin + tasks_per_window * window + window.min(longer_windows),
                    tasks_begin + tasks_per_window * (window + 1) + (window + 1).min(longer_windows),
                    Capabilities::CPUS,
                    null_mut(),
                ));
            }
        }));
        failure.check()
    }
}

impl<Scalar: Attention, const MAX_RANK: usize, Queries: ReadableTensor<Scalar, MAX_RANK> + ?Sized>
    AttentionPackedOps<Scalar, MAX_RANK> for Queries
{
}

// endregion: AttentionPackedMatrix

// region: RoPE

type RopeKernel<Scalar> = unsafe extern "C" fn(
    *const Scalar,
    *const f32,
    *const f32,
    *mut Scalar,
    nk_size_t,
    nk_size_t,
    nk_size_t,
    nk_size_t,
    nk_size_t,
    nk_capability_t,
    *mut c_void,
) -> nk_status_t;

mod private {
    /// The RoPE kernel of one type.
    pub trait Rope: Sized {
        const ROPE: super::RopeKernel<Self>;
    }
}

/// In-place NeoX split-half RoPE over a row-major __[rows,head_count × depth]__ tensor.
pub trait AttentionRope: Sized + PlainDType + private::Rope {
    /// Rotates a 2D __[rows,head_count × depth]__ tensor in place using the __[rows,depth/2]__
    /// `cos`/`sin` angle grids, shared across heads, for an even `depth` of channels per head.
    ///
    /// The row stride is read from the tensor, so `x` may be a non-contiguous sub-span, for example
    /// the Q or K column-section of a fused QKV buffer. Returns `Err` on a shape mismatch.
    fn attention_rope<XMut, const RX: usize>(
        x: &mut XMut,
        cos: &[f32],
        sin: &[f32],
        head_count: usize,
        depth: usize,
    ) -> Result<()>
    where
        XMut: WritableTensor<Self, RX> + ?Sized,
    {
        rope_with(x, cos, sin, head_count, depth, &CPUStream::default())
    }

    /// [`attention_rope`](Self::attention_rope) queued on the stream of `scope`, with its
    /// capabilities.
    ///
    /// On a GPU, `x`, `cos` and `sin` must lie in memory the device reaches, like blocks of a
    /// [`CUDAUnifiedAllocator`](crate::CUDAUnifiedAllocator).
    fn attention_rope_on<'scope, XMut, const RX: usize>(
        x: &'scope mut XMut,
        cos: &'scope [f32],
        sin: &'scope [f32],
        head_count: usize,
        depth: usize,
        scope: &'scope Scope<'scope, '_, impl Vendor>,
    ) -> Result<()>
    where
        XMut: WritableTensor<Self, RX> + ?Sized,
    {
        rope_with(x, cos, sin, head_count, depth, scope.stream())
    }
}

impl AttentionRope for f32 {}
impl AttentionRope for bf16 {}
impl AttentionRope for e4m3 {}

impl private::Rope for f32 {
    const ROPE: RopeKernel<Self> = nk_attention_rope_f32_best;
}
impl private::Rope for bf16 {
    const ROPE: RopeKernel<Self> = nk_attention_rope_bf16_best;
}
impl private::Rope for e4m3 {
    const ROPE: RopeKernel<Self> = nk_attention_rope_e4m3_best;
}

/// [`AttentionRope::attention_rope`] queued on `stream`.
fn rope_with<Scalar, XMut, const RX: usize>(
    x: &mut XMut,
    cos: &[f32],
    sin: &[f32],
    head_count: usize,
    depth: usize,
    stream: &Stream<impl Vendor>,
) -> Result<()>
where
    Scalar: AttentionRope,
    XMut: WritableTensor<Scalar, RX> + ?Sized,
{
    if !depth.is_multiple_of(2) {
        return Err(fail(Status::UnexpectedDimensions, "the rotation depth must be even"));
    }
    let &[rows, width] = x.shape() else {
        return Err(fail(Status::UnexpectedDimensions, "the input must have 2 dimensions"));
    };
    if width < head_count * depth {
        return Err(fail(Status::UnexpectedDimensions, "the width must fit every head"));
    }
    if cos.len() < rows * depth / 2 || sin.len() < rows * depth / 2 {
        return Err(fail(Status::UnexpectedDimensions, "the rotations must hold half a depth per row"));
    }
    if x.stride_bytes(0) < 0 {
        return Err(fail(Status::UnexpectedDimensions, "the row stride must not be negative"));
    }
    if rows == 0 {
        return Ok(());
    }
    let stride = x.stride_bytes(0) as usize;
    let y = x.as_mut_ptr();
    let (capabilities, raw) = (stream.capabilities().bits(), stream.as_raw());
    unsafe {
        Scalar::ROPE(y, cos.as_ptr(), sin.as_ptr(), y, rows, head_count, depth, stride, stride, capabilities, raw)
    }
    .check()
}

// endregion: RoPE

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        capabilities::{DeviceAllocator, GPU, UnifiedAllocator, on_first_gpu},
        tensor::DEFAULT_ALIGNMENT,
        testing::{TestableType, assert_close, status_of},
        types::NumberLike,
    };

    #[test]
    fn shape_matches_packed_cache() {
        crate::capabilities::configure_cpu_thread().unwrap();
        let (tokens, heads, depth) = (6usize, 2usize, 8usize);
        let keys = Tensor::<bf16>::full(&[tokens, heads * depth], bf16::from_f32(0.1)).unwrap();
        let values = keys.clone().unwrap();
        let offsets = [0u32, tokens as u32]; // one ragged segment
        let cache = AttentionPackedMatrix::new(&keys.view(), &values.view(), depth, &offsets, None).unwrap();

        let read = unsafe { AttentionPackedMatrix::<bf16>::peek_shape(cache.as_bytes(), Capabilities::CPUS) }.unwrap();
        assert_eq!((read.heads, read.depth, read.segments), (heads, depth, 1));
        assert_eq!((read.key_offsets, read.key_lengths), (&offsets[..], &[tokens as u32][..]));
        assert_eq!(cache.shape().unwrap(), read);
        assert_eq!(
            status_of(unsafe { AttentionPackedMatrix::<bf16>::peek_shape(&[], Capabilities::CPUS) }),
            Some(Status::UnexpectedDimensions)
        );
    }

    #[test]
    fn reserve_then_assign_is_allocation_free() {
        crate::capabilities::configure_cpu_thread().unwrap();
        let (heads, depth) = (2usize, 8usize);
        let max_offsets = [0u32, 64];
        let mut cache = AttentionPackedMatrix::<bf16>::empty_in(Global);
        cache.reserve(heads, depth, &max_offsets).unwrap();
        let reserved_capacity = cache.capacity();
        let reserved_ptr = cache.as_ptr();
        assert!(
            reserved_capacity
                >= AttentionPackedMatrix::<bf16>::pack_size(heads, depth, &max_offsets, Capabilities::CPUS).unwrap()
        );

        for tokens in [8usize, 33, 64] {
            let keys = Tensor::<bf16>::full(&[tokens, heads * depth], bf16::from_f32(0.1)).unwrap();
            let values = keys.clone().unwrap();
            let offsets = [0u32, tokens as u32];
            cache.assign(&keys.view(), &values.view(), depth, &offsets, None).unwrap();
            let shape = cache.shape().unwrap();
            assert_eq!((shape.heads, shape.depth, shape.segments), (heads, depth, 1));
            assert_eq!(cache.capacity(), reserved_capacity, "reserved capacity must not change");
            assert_eq!(cache.as_ptr(), reserved_ptr, "reserved pointer must stay stable");
        }
    }

    #[test]
    fn from_packed_bytes_round_trips() {
        crate::capabilities::configure_cpu_thread().unwrap();
        let (tokens, heads, depth) = (6usize, 2usize, 8usize);
        let keys = Tensor::<bf16>::full(&[tokens, heads * depth], bf16::from_f32(0.1)).unwrap();
        let values = keys.clone().unwrap();
        let offsets = [0u32, tokens as u32];
        let cache = AttentionPackedMatrix::new(&keys.view(), &values.view(), depth, &offsets, None).unwrap();

        let adopted = unsafe { AttentionPackedMatrix::<bf16>::from_packed_bytes_in(cache.as_bytes(), Global) }.unwrap();
        assert_eq!(adopted.shape(), cache.shape());
        assert_eq!(adopted.as_bytes(), cache.as_bytes());
    }

    #[test]
    fn spare_slot_capacity_stays_in_the_pack() {
        crate::capabilities::configure_cpu_thread().unwrap();
        let (tokens, depth) = (10usize, 8usize);
        let keys = Tensor::<bf16>::full(&[tokens, depth], bf16::from_f32(0.1)).unwrap();
        let offsets = [0u32, tokens as u32];
        let cache = AttentionPackedMatrix::new(&keys.view(), &keys.view(), depth, &offsets, Some(&[6u32])).unwrap();
        assert_eq!(cache.tokens().unwrap(), 6);
        assert_eq!(
            cache.as_bytes().len(),
            AttentionPackedMatrix::<bf16>::pack_size(1, depth, &offsets, Capabilities::CPUS).unwrap()
        );
        assert!(AttentionPackedMatrix::new(&keys.view(), &keys.view(), depth, &offsets, Some(&[11u32])).is_err());
        assert!(AttentionPackedMatrix::new(&keys.view(), &keys.view(), depth, &[0u32, 6, 3], None).is_err());
    }

    #[test]
    fn bands_select_visible_keys() {
        crate::capabilities::configure_cpu_thread().unwrap();
        let (tokens, depth) = (8usize, 8usize);
        let keys = Tensor::<bf16>::full(&[tokens, depth], bf16::from_f32(0.1)).unwrap();
        let rows: Vec<bf16> =
            (0..tokens).flat_map(|token| core::iter::repeat(bf16::from_f32(token as f32)).take(depth)).collect();
        let values = Tensor::<bf16>::from_slice(&rows, &[tokens, depth]).unwrap();
        let cache =
            AttentionPackedMatrix::new(&keys.view(), &values.view(), depth, &[0u32, tokens as u32], None).unwrap();

        // Equal scores weight every visible key alike, so a row is the mean index of its band.
        let bands = [(usize::MAX, usize::MAX), (usize::MAX, 0), (0, 0), (1, 0), (1, 2)];
        for (keys_before, keys_after) in bands {
            let outputs = keys
                .view()
                .attention_packed(&cache, 1, depth, &[0u32, tokens as u32], None, keys_before, keys_after)
                .unwrap();
            let output_values = outputs.as_slice();
            for row in 0..tokens {
                let first = row.saturating_sub(keys_before);
                let last = row.saturating_add(keys_after).min(tokens - 1);
                let expected = (first + last) as f32 / 2.0;
                let got = output_values[row * depth];
                assert!(
                    (got - expected).abs() < 5e-2,
                    "band ({keys_before}, {keys_after}) row {row}: expected {expected}, got {got}"
                );
            }
        }
    }

    #[test]
    fn single_query_aligns_to_segment_end() {
        crate::capabilities::configure_cpu_thread().unwrap();
        let (tokens, depth) = (8usize, 8usize);
        let keys = Tensor::<bf16>::full(&[tokens, depth], bf16::from_f32(0.1)).unwrap();
        let rows: Vec<bf16> =
            (0..tokens).flat_map(|token| core::iter::repeat(bf16::from_f32(token as f32)).take(depth)).collect();
        let values = Tensor::<bf16>::from_slice(&rows, &[tokens, depth]).unwrap();
        let cache =
            AttentionPackedMatrix::new(&keys.view(), &values.view(), depth, &[0u32, tokens as u32], None).unwrap();
        let query = Tensor::<bf16>::full(&[1, depth], bf16::from_f32(0.1)).unwrap();

        let causal = query.view().attention_packed(&cache, 1, depth, &[0u32, 1], None, usize::MAX, 0).unwrap();
        assert!((causal.flat(0_usize).unwrap() - 3.5).abs() < 5e-2, "decode sees the whole cache");
        let latest = query.view().attention_packed(&cache, 1, depth, &[0u32, 1], None, 0, 0).unwrap();
        assert!((latest.flat(0_usize).unwrap() - 7.0).abs() < 5e-2, "a one-key window sees the last key");
    }

    /// Equal keys and values leave every score gradient zero and give each value gradient row the
    /// sum of its weights times the output gradient, here one, in the workspace the query sizes.
    #[test]
    fn gradients_run_in_the_queried_workspace() {
        crate::capabilities::configure_cpu_thread().unwrap();
        let (tokens, depth, all) = (8usize, 8usize, usize::MAX);
        let keys = Tensor::<bf16>::full(&[tokens, depth], bf16::from_f32(0.1)).unwrap();
        let offsets = [0u32, tokens as u32];
        let cache = AttentionPackedMatrix::new(&keys.view(), &keys.view(), depth, &offsets, None).unwrap();
        let (row_bytes, gradient_bytes) = (depth * size_of::<bf16>(), depth * size_of::<f32>());
        let (mut output, mut log_sum_exp) = (vec![0f32; tokens * depth], vec![0f32; tokens]);
        unsafe {
            bf16::attention_packed(
                1,
                1,
                depth,
                offsets.as_ptr(),
                tokens,
                1.0,
                all,
                all,
                keys.as_ptr(),
                row_bytes,
                cache.as_ptr(),
                output.as_mut_ptr(),
                gradient_bytes,
                log_sum_exp.as_mut_ptr(),
                0,
                all,
                Capabilities::CPUS,
                null_mut(),
            )
        }
        .unwrap();
        let workspace_bytes =
            bf16::attention_packed_gradients_workspace(1, 1, depth, tokens, all, all, &CPUStream::default())
                .unwrap()
                .device
                .fastest_bytes;
        let output_gradient = vec![1f32; tokens * depth];
        let mut gradients =
            [vec![f32::NAN; tokens * depth], vec![f32::NAN; tokens * depth], vec![f32::NAN; tokens * depth]];
        let [query_gradient, key_gradient, value_gradient] = &mut gradients;
        crate::shapes::with_workspace(&Global, workspace_bytes, |workspace| unsafe {
            bf16::attention_packed_gradients(
                1,
                1,
                depth,
                offsets.as_ptr(),
                tokens,
                1.0,
                all,
                all,
                keys.as_ptr(),
                row_bytes,
                cache.as_ptr(),
                output.as_ptr(),
                output_gradient.as_ptr(),
                gradient_bytes,
                log_sum_exp.as_ptr(),
                query_gradient.as_mut_ptr(),
                gradient_bytes,
                key_gradient.as_mut_ptr(),
                value_gradient.as_mut_ptr(),
                gradient_bytes,
                0,
                all,
                workspace,
                workspace_bytes,
                Capabilities::CPUS,
                null_mut(),
            )
        })
        .unwrap();
        assert!(query_gradient.iter().chain(key_gradient.iter()).all(|gradient| gradient.abs() < 1e-3));
        assert!(value_gradient.iter().all(|gradient| (gradient - 1.0).abs() < 1e-3));
    }

    /// A CPU append into spare slot rows scores as a fresh pack of the grown segments.
    #[test]
    fn append_equals_a_fresh_pack() {
        crate::capabilities::configure_cpu_thread().unwrap();
        let (slots, heads, depth) = (40usize, 2usize, 64usize);
        let width = heads * depth;
        let values: Vec<bf16> =
            (0..slots * width).map(|i| bf16::from_f32(((i * 7) % 13) as f32 / 13.0 - 0.5)).collect();
        let keys = Tensor::<bf16>::from_slice(&values, &[slots, width]).unwrap();
        let grown_rows = [&values[20 * width..22 * width], &values[34 * width..37 * width]].concat();
        let grown = Tensor::<bf16>::from_slice(&grown_rows, &[5, width]).unwrap();
        let offsets = [0, 24, 40];
        let fresh = AttentionPackedMatrix::new(&keys, &keys, depth, &offsets, Some(&[22, 13])).unwrap();
        let expected = keys.attention_packed(&fresh, heads, depth, &offsets, None, usize::MAX, 0).unwrap();
        let mut plain = AttentionPackedMatrix::new(&keys, &keys, depth, &offsets, Some(&[20, 10])).unwrap();
        assert!(plain.append(&grown, &grown, depth, &[2, 4]).is_err());
        assert!(keys.attention_packed(&plain, heads, depth, &[0, 40], None, usize::MAX, 0).is_err());
        plain.append(&grown, &grown, depth, &[2, 3]).unwrap();
        let appended = keys.attention_packed(&plain, heads, depth, &offsets, None, usize::MAX, 0).unwrap();
        assert_eq!(appended.as_slice(), expected.as_slice());
    }

    /// A cache `new_in` packs with spare slot rows and `append_on` grows scores through
    /// `attention_packed_into_on` as a fresh CPU pack of the grown segments does, within the BF16
    /// bounds, on the first GPU's stream.
    #[test]
    fn attention_on_a_stream_matches() {
        crate::capabilities::configure_cpu_thread().unwrap();
        fn check<V: GPU>(unified: UnifiedAllocator<'_, V>) {
            let stream = unified.stream();
            let on_device = DeviceAllocator::new(stream).unwrap();
            let (slots, heads, depth) = (40usize, 2usize, 64usize);
            let width = heads * depth;
            let values: Vec<bf16> =
                (0..slots * width).map(|i| bf16::from_f32(((i * 7) % 13) as f32 / 13.0 - 0.5)).collect();
            let keys = Tensor::<bf16, _>::from_slice_in(&values, &[slots, width], unified).unwrap();
            // Segment 0 holds 20 of its 24 rows and segment 1 holds 10 of its 16, then each grows.
            let unified_u32 = |items: &[u32]| {
                let mut vector = Vec::new_in(unified);
                vector.extend_from_slice(items);
                vector
            };
            let (offsets, held, counts) = (unified_u32(&[0, 24, 40]), unified_u32(&[20, 10]), unified_u32(&[2, 3]));
            let grown_rows = [&values[20 * width..22 * width], &values[34 * width..37 * width]].concat();
            let grown = Tensor::<bf16, _>::from_slice_in(&grown_rows, &[5, width], unified).unwrap();

            let mut cache = AttentionPackedMatrix::new_in(&keys, &keys, depth, &offsets, Some(&held), unified).unwrap();
            let size = AttentionPackedMatrix::<bf16>::pack_size(heads, depth, &offsets, stream.capabilities()).unwrap();
            assert_eq!(size, cache.as_bytes().len(), "pack_size sizes the stream's layout");
            let adopted =
                unsafe { AttentionPackedMatrix::<bf16, _>::from_packed_bytes_in(cache.as_bytes(), unified) }.unwrap();
            assert_eq!(adopted.shape().unwrap(), cache.shape().unwrap());
            stream.scope(|scope| cache.append_on(&grown, &grown, depth, &counts, scope)).unwrap();
            let mut found = Tensor::<f32, _>::full_in(&[slots, width], f32::NAN, unified).unwrap();
            stream
                .scope(|scope| {
                    keys.attention_packed_into_on(
                        &cache,
                        heads,
                        depth,
                        &offsets,
                        None,
                        usize::MAX,
                        0,
                        &mut found,
                        scope,
                    )
                })
                .unwrap();

            let mut placed =
                AttentionPackedMatrix::new_in(&keys, &keys, depth, &offsets, Some(&held), on_device).unwrap();
            placed.append(&grown, &grown, depth, &counts).unwrap();
            let mut again = Tensor::<f32, _>::full_in(&[slots, width], f32::NAN, unified).unwrap();
            stream
                .scope(|scope| {
                    keys.attention_packed_into_on(
                        &placed,
                        heads,
                        depth,
                        &offsets,
                        None,
                        usize::MAX,
                        0,
                        &mut again,
                        scope,
                    )
                })
                .unwrap();
            assert_eq!(again.as_slice(), found.as_slice(), "a cache in device memory attends alike");

            let fresh = AttentionPackedMatrix::new(&keys, &keys, depth, &offsets, Some(&[22, 13])).unwrap();
            let expected = keys.attention_packed(&fresh, heads, depth, &offsets, None, usize::MAX, 0).unwrap();
            let mut plain = AttentionPackedMatrix::new(&keys, &keys, depth, &offsets, Some(&held)).unwrap();
            plain.append(&grown, &grown, depth, &counts).unwrap();
            for (index, (&found, &expected)) in found.as_slice().iter().zip(expected.as_slice()).enumerate() {
                assert_close(
                    found as f64,
                    expected as f64,
                    bf16::atol(),
                    bf16::rtol(),
                    &format!("attention_packed_into_on[{index}]"),
                );
            }
            // Segment 0 has room for 2 of the 3 rows asked, and only the stored rows count.
            let clipped = unified_u32(&[3, 2]);
            stream.scope(|scope| cache.append_on(&grown, &grown, depth, &clipped, scope)).unwrap();
            plain.append(&grown, &grown, depth, &clipped).unwrap();
            assert_eq!((cache.tokens().unwrap(), plain.tokens().unwrap()), (39, 39));
            assert_eq!(status_of(cache.shape()), Some(Status::UnexpectedDimensions));
            stream
                .scope(|scope| {
                    keys.attention_packed_into_on(
                        &cache,
                        heads,
                        depth,
                        &offsets,
                        None,
                        usize::MAX,
                        0,
                        &mut found,
                        scope,
                    )
                })
                .unwrap();
            let (rows, half) = (4, depth / 2);
            let (mut cos, mut sin) = (Vec::new_in(unified), Vec::new_in(unified));
            cos.extend((0..rows * half).map(|k| (0.1 * k as f32).cos()));
            sin.extend((0..rows * half).map(|k| (0.1 * k as f32).sin()));
            let mut rotated =
                Tensor::<bf16, _>::from_slice_in(&values[..rows * width], &[rows, width], unified).unwrap();
            stream.scope(|scope| bf16::attention_rope_on(&mut rotated, &cos, &sin, heads, depth, scope)).unwrap();
            let mut reference = Tensor::<bf16>::from_slice(&values[..rows * width], &[rows, width]).unwrap();
            bf16::attention_rope(&mut reference, &cos, &sin, heads, depth).unwrap();
            for (index, (&found, &expected)) in rotated.as_slice().iter().zip(reference.as_slice()).enumerate() {
                let label = format!("attention_rope_on[{index}]");
                assert_close(found.to_f32() as f64, expected.to_f32() as f64, bf16::atol(), bf16::rtol(), &label);
            }
            let narrowed = unsafe { Stream::<V>::from_raw(V::CAPABILITY.into(), stream.as_raw()) };
            let refused = narrowed.scope(|scope| cache.append_on(&grown, &grown, depth, &counts, scope));
            assert_eq!(status_of(refused), Some(Status::MissingKernel));
            let past_slot = unified_u32(&[25, 10]);
            assert!(AttentionPackedMatrix::new_in(&keys, &keys, depth, &offsets, Some(&past_slot), unified).is_err());
            let past_rows = unified_u32(&[0, 24, 41]);
            let refused = stream.scope(|scope| {
                keys.attention_packed_into_on(&cache, heads, depth, &past_rows, None, usize::MAX, 0, &mut found, scope)
            });
            assert_eq!(status_of(refused), Some(Status::UnexpectedDimensions));
        }
        on_first_gpu(check, check, check);
    }

    #[test]
    fn pack_is_hermetic() {
        // Packing must be a pure function of its inputs: pre-filling the destination with different
        // garbage must not change a single byte of the result. This is the invariant that lets the
        // container skip pre-zeroing — the packer owns every byte, including the directory's
        // aligned tail and each plane's padding. Both windows are 64-aligned so the layout is
        // identical.
        crate::capabilities::configure_cpu_thread().unwrap();
        let (heads, depth) = (2usize, 64usize);
        let offsets = [0u32, 7, 7, 40]; // three segments, including a 0-length pad (7..7)
        let key_lengths: Vec<u32> = offsets.windows(2).map(|pair| pair[1] - pair[0]).collect();
        let segment_count = key_lengths.len();
        let tokens = *offsets.last().unwrap() as usize;
        let keys = Tensor::<bf16>::full(&[tokens, heads * depth], bf16::from_f32(0.1)).unwrap();
        let values = Tensor::<bf16>::full(&[tokens, heads * depth], bf16::from_f32(0.2)).unwrap();
        let (keys_view, values_view) = (keys.view(), values.view());
        let size =
            <bf16 as Attention>::attention_pack_size(heads, depth, tokens, segment_count, Capabilities::CPUS).unwrap();
        let keys_stride = keys_view.stride_bytes(0) as usize;
        let values_stride = values_view.stride_bytes(0) as usize;

        let pack_with_fill = |fill: u8| -> Vec<u8> {
            let mut backing = vec![fill; size + DEFAULT_ALIGNMENT];
            let base = backing.as_mut_ptr();
            let packed = unsafe { base.add(base.align_offset(DEFAULT_ALIGNMENT)) };
            unsafe {
                <bf16 as Attention>::attention_pack(
                    heads,
                    depth,
                    offsets.as_ptr(),
                    key_lengths.as_ptr(),
                    segment_count,
                    keys_view.as_ptr(),
                    keys_stride,
                    values_view.as_ptr(),
                    values_stride,
                    packed,
                    0,
                    segment_count * heads,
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
            "attention pack must be a pure function of its inputs (no allocator garbage in the blob)"
        );
    }

    fn check_attention_rope<Scalar>(values: &[f32], head_count: usize, depth: usize)
    where
        Scalar: NumberLike + TestableType + AttentionRope,
    {
        let (rows, half_depth) = (2, depth / 2);
        let width = head_count * depth;
        assert_eq!(values.len(), rows * width);
        let x: Vec<Scalar> = values.iter().map(|&v| Scalar::from_f32(v)).collect();
        // Per-token angle grids [rows, half_depth].
        let cos: Vec<f32> = (0..rows * half_depth).map(|k| (0.1 * k as f32).cos()).collect();
        let sin: Vec<f32> = (0..rows * half_depth).map(|k| (0.1 * k as f32).sin()).collect();
        let reference = x.clone();
        let mut x_t = crate::tensor::Tensor::<Scalar>::from_slice(&x, &[rows, width]).unwrap();
        Scalar::attention_rope(&mut x_t, &cos, &sin, head_count, depth).unwrap();
        let x = x_t.as_slice().to_vec();
        for r in 0..rows {
            for h in 0..head_count {
                let base = r * width + h * depth;
                for i in 0..half_depth {
                    let low = reference[base + i].to_f64();
                    let high = reference[base + i + half_depth].to_f64();
                    let cosine = cos[r * half_depth + i] as f64;
                    let sine = sin[r * half_depth + i] as f64;
                    let expected_low = Scalar::from_f32((low * cosine - high * sine) as f32).to_f64();
                    let expected_high = Scalar::from_f32((low * sine + high * cosine) as f32).to_f64();
                    assert_close(
                        x[base + i].to_f64(),
                        expected_low,
                        Scalar::atol() * 4.0,
                        Scalar::rtol() * 4.0,
                        "rope low",
                    );
                    assert_close(
                        x[base + i + half_depth].to_f64(),
                        expected_high,
                        Scalar::atol() * 4.0,
                        Scalar::rtol() * 4.0,
                        "rope high",
                    );
                }
            }
        }
    }

    #[test]
    fn rope_rotates_split_halves_as_the_reference_does() {
        let values: Vec<f32> = (0..2 * 2 * 2 * 8).map(|i| ((i % 11) as f32 - 5.0) * 0.3).collect();
        check_attention_rope::<f32>(&values, 2, 16);
        check_attention_rope::<bf16>(&values, 2, 16);
        check_attention_rope::<e4m3>(&values, 2, 16);
    }

    #[test]
    fn rope_rotates_only_its_strided_section() {
        use crate::tensor::{SliceRange, Tensor};

        // Rotate the left __[rows,width]__ column-section of a __[rows,2×width]__ buffer in place
        // with a row stride of twice the width, the Q or K section of a fused QKV buffer.
        let (rows, head_count, depth) = (3, 2, 8);
        let (width, half_depth) = (head_count * depth, depth / 2);
        let full = 2 * width;
        let section: Vec<f32> = (0..rows * width).map(|i| (i as f32 % 7.0) - 3.0).collect();
        let mut wide_vec = vec![999.0f32; rows * full]; // right half is a sentinel
        for r in 0..rows {
            for c in 0..width {
                wide_vec[r * full + c] = section[r * width + c];
            }
        }
        let cos: Vec<f32> = (0..rows * half_depth).map(|k| (0.1 * k as f32).cos()).collect();
        let sin: Vec<f32> = (0..rows * half_depth).map(|k| (0.1 * k as f32).sin()).collect();

        let mut wide = Tensor::<f32>::from_slice(&wide_vec, &[rows, full]).unwrap();
        {
            let mut span = wide.span();
            let mut sec = span.slice_mut(&[SliceRange::Full, SliceRange::range(0, width)][..]).unwrap();
            f32::attention_rope(&mut sec, &cos, &sin, head_count, depth).unwrap();
        }

        let mut contig = Tensor::<f32>::from_slice(&section, &[rows, width]).unwrap();
        f32::attention_rope(&mut contig, &cos, &sin, head_count, depth).unwrap();

        let wide_after = wide.as_slice();
        let contig_after = contig.as_slice();
        for r in 0..rows {
            for c in 0..width {
                assert!(
                    (wide_after[r * full + c] - contig_after[r * width + c]).abs() < 1e-5,
                    "strided RoPE section mismatch at [{r},{c}]"
                );
            }
            for c in width..full {
                assert_eq!(wide_after[r * full + c], 999.0, "RoPE wrote outside its strided section");
            }
        }
    }
}
