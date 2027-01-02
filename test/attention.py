"""Tests for ragged scaled-dot-product attention: `AttentionPackedMatrix`, `attention_packed` bands, and RoPE.

The reference is a float64 NumPy softmax-attention over the same dtype-rounded inputs and an
explicit visibility mask, so tolerances only cover kernel arithmetic, not input rounding.

Run: python -m pytest test/attention.py

File: test/attention.py
Author: Ash Vardanian
Date: July 7, 2026
"""

from array import array

import pytest
from base import (
    GPU,
    assert_allclose,
    make_nk,
    make_random,
    numpy_available,
    open_stream,
    requires_gpu,
    tolerances_for_dtype,
)

import numkong as nk


if numpy_available:
    import numpy as np

ATTENTION_DTYPES = [
    ("bfloat16", 5e-3),
    ("e4m3", 5e-3),
]

SCENARIOS = {
    "ragged": [40, 90, 0, 17],
    "one-segment": [96],
    "tiny": [1, 2, 3],
}

BANDS = [(None, None), (None, 0), (0, 0), (6, 0), (32, 0), (3, 5)]
"""(keys_before, keys_after) pairs; None is unbounded: bidirectional, causal, three sliding windows, two-sided."""


def visibility_mask(query_count, key_count, keys_before, keys_after):
    """Boolean `[query_count, key_count]` mask; queries align to the end of the keys.

    Row r sits at position p = r + key_count - query_count and sees key j iff
    p - keys_before <= j <= p + keys_after.
    """
    positions = np.arange(query_count).reshape(-1, 1) + key_count - query_count
    keys = np.arange(key_count).reshape(1, -1)
    visible = np.ones((query_count, key_count), dtype=bool)
    if keys_before is not None:
        visible &= keys >= positions - keys_before
    if keys_after is not None:
        visible &= keys <= positions + keys_after
    return visible


def reference_attention(
    q_f64,
    k_f64,
    v_f64,
    query_offsets,
    key_offsets,
    lengths,
    head_count,
    key_value_head_count,
    depth,
    scale,
    keys_before=None,
    keys_after=None,
):
    """Masked multi-head attention in float64 over ragged segments, the reference for `attention_packed`."""
    out = np.zeros((q_f64.shape[0], head_count * depth), dtype=np.float64)
    gqa = head_count // key_value_head_count
    for segment in range(len(lengths)):
        first, last = int(query_offsets[segment]), int(query_offsets[segment + 1])
        key_first, kv_len = int(key_offsets[segment]), int(lengths[segment])
        visible = visibility_mask(last - first, kv_len, keys_before, keys_after)
        for head in range(head_count):
            kv_head = head // gqa
            queries = q_f64[first:last, head * depth : (head + 1) * depth]
            keys = k_f64[key_first : key_first + kv_len, kv_head * depth : (kv_head + 1) * depth]
            values = v_f64[key_first : key_first + kv_len, kv_head * depth : (kv_head + 1) * depth]
            scores = np.where(visible, queries @ keys.T * scale, -np.inf)
            row_max = scores.max(axis=1, keepdims=True, initial=-np.inf)
            shifted = np.where(visible, scores - np.where(np.isfinite(row_max), row_max, 0.0), 0.0)
            probabilities = np.where(visible, np.exp(shifted), 0.0)
            sums = probabilities.sum(axis=1, keepdims=True)
            probabilities = np.divide(probabilities, sums, out=np.zeros_like(probabilities), where=sums > 0)
            out[first:last, head * depth : (head + 1) * depth] = probabilities @ values
    return out


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(("dtype", "tolerance"), ATTENTION_DTYPES)
@pytest.mark.parametrize("depth", [64, 128])
@pytest.mark.parametrize("scenario", SCENARIOS.keys())
@pytest.mark.parametrize("threads", [1, 0])
def test_attention_packed_matches_the_float64_reference(
    dtype, tolerance, scenario, depth, threads, np_rng: np.random.Generator
):
    """Packed keys and values attend within each segment as a float64 softmax does, on one thread or all."""
    lengths = SCENARIOS[scenario]
    offsets = np.array([0, *np.cumsum(lengths)], dtype=np.uint32)
    tokens, head_count, key_value_head_count = int(offsets[-1]), 4, 2
    scale = 1.0 / np.sqrt(depth)

    q_f32 = (np_rng.standard_normal((tokens, head_count * depth)) * 0.3).astype(np.float32)
    k_f32 = (np_rng.standard_normal((tokens, key_value_head_count * depth)) * 0.3).astype(np.float32)
    v_f32 = (np_rng.standard_normal((tokens, key_value_head_count * depth)) * 0.3).astype(np.float32)
    q, k, v = (nk.Tensor(x).cast(dtype) for x in (q_f32, k_f32, v_f32))

    kv = nk.AttentionPackedMatrix(k, v, key_offsets=offsets, depth=depth, stream=nk.Stream.cpu(threads))
    assert kv.shape == (key_value_head_count, depth, len(lengths))
    assert kv.tokens == tokens

    rounded = [np.from_dlpack(t.cast("f32")).astype(np.float64) for t in (q, k, v)]
    for keys_before, keys_after in BANDS:
        out = nk.attention_packed(
            q,
            kv,
            query_offsets=offsets,
            key_value_head_count=key_value_head_count,
            depth=depth,
            keys_before=keys_before,
            keys_after=keys_after,
            stream=nk.Stream.cpu(threads),
        )
        result = np.from_dlpack(out)
        expected = reference_attention(
            *rounded,
            offsets,
            offsets,
            lengths,
            head_count,
            key_value_head_count,
            depth,
            scale,
            keys_before,
            keys_after,
        )
        assert_allclose(result, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(("dtype", "tolerance"), ATTENTION_DTYPES)
def test_attention_spare_slots_stay_out_of_the_pack(dtype, tolerance, np_rng: np.random.Generator):
    """Slots wider than their keys, as a decode cache with room to grow has: the spare rows stay out of the pack."""
    lengths, spare, query_counts = [37, 0, 12], [5, 3, 0], [3, 2, 1]
    head_count, depth = 4, 64
    key_offsets = np.array([0, *np.cumsum(np.array(lengths) + np.array(spare))], dtype=np.uint32)
    query_offsets = np.array([0, *np.cumsum(query_counts)], dtype=np.uint32)
    scale = 1.0 / np.sqrt(depth)

    q_f32 = (np_rng.standard_normal((int(query_offsets[-1]), head_count * depth)) * 0.3).astype(np.float32)
    k_f32 = (np_rng.standard_normal((int(key_offsets[-1]), head_count * depth)) * 0.3).astype(np.float32)
    v_f32 = (np_rng.standard_normal((int(key_offsets[-1]), head_count * depth)) * 0.3).astype(np.float32)
    q, k, v = (nk.Tensor(x).cast(dtype) for x in (q_f32, k_f32, v_f32))

    kv = nk.AttentionPackedMatrix(
        k, v, key_offsets=key_offsets, key_lengths=np.array(lengths, dtype=np.uint32), depth=depth
    )
    assert kv.tokens == sum(lengths)
    out = nk.attention_packed(
        q, kv, query_offsets=query_offsets, key_value_head_count=head_count, depth=depth, keys_after=0
    )

    rounded = [np.from_dlpack(t.cast("f32")).astype(np.float64) for t in (q, k, v)]
    expected = reference_attention(
        *rounded, query_offsets, key_offsets, lengths, head_count, head_count, depth, scale, None, 0
    )
    assert_allclose(np.from_dlpack(out), expected, atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(("dtype", "tolerance"), ATTENTION_DTYPES)
@pytest.mark.parametrize("keys_before", [None, 4])
def test_attention_decode_queries_align_to_the_end_of_the_keys(
    dtype, tolerance, keys_before, np_rng: np.random.Generator
):
    """A few trailing queries per segment against a longer cache: queries align to the end of the keys."""
    length, query_count, segment_count, head_count, depth = 37, 3, 2, 4, 64
    key_offsets = np.arange(segment_count + 1, dtype=np.uint32) * length
    query_offsets = np.arange(segment_count + 1, dtype=np.uint32) * query_count
    lengths = [length] * segment_count
    scale = 1.0 / np.sqrt(depth)

    q_f32 = (np_rng.standard_normal((segment_count * query_count, head_count * depth)) * 0.3).astype(np.float32)
    k_f32 = (np_rng.standard_normal((segment_count * length, head_count * depth)) * 0.3).astype(np.float32)
    v_f32 = (np_rng.standard_normal((segment_count * length, head_count * depth)) * 0.3).astype(np.float32)
    q, k, v = (nk.Tensor(x).cast(dtype) for x in (q_f32, k_f32, v_f32))

    kv = nk.AttentionPackedMatrix(k, v, key_offsets=key_offsets, depth=depth)
    out = nk.attention_packed(
        q,
        kv,
        query_offsets=query_offsets,
        key_value_head_count=head_count,
        depth=depth,
        keys_before=keys_before,
        keys_after=0,
    )
    result = np.from_dlpack(out)

    rounded = [np.from_dlpack(t.cast("f32")).astype(np.float64) for t in (q, k, v)]
    expected = reference_attention(
        *rounded,
        query_offsets,
        key_offsets,
        lengths,
        head_count,
        head_count,
        depth,
        scale,
        keys_before,
        0,
    )
    assert_allclose(result, expected, atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(("dtype", "tolerance"), ATTENTION_DTYPES)
def test_attention_pools_one_query_per_segment(dtype, tolerance, np_rng: np.random.Generator):
    """One query per segment against the full segment KV — the batched pooling shape."""
    lengths = [33, 70, 5]
    kv_offsets = np.array([0, *np.cumsum(lengths)], dtype=np.uint32)
    pool_offsets = np.arange(len(lengths) + 1, dtype=np.uint32)
    tokens, head_count, depth = int(kv_offsets[-1]), 4, 128
    scale = 1.0 / np.sqrt(depth)

    q_f32 = (np_rng.standard_normal((len(lengths), head_count * depth)) * 0.3).astype(np.float32)
    k_f32 = (np_rng.standard_normal((tokens, head_count * depth)) * 0.3).astype(np.float32)
    v_f32 = (np_rng.standard_normal((tokens, head_count * depth)) * 0.3).astype(np.float32)
    q, k, v = (nk.Tensor(x).cast(dtype) for x in (q_f32, k_f32, v_f32))

    kv = nk.AttentionPackedMatrix(k, v, key_offsets=kv_offsets, depth=depth)
    out = nk.attention_packed(q, kv, query_offsets=pool_offsets, key_value_head_count=head_count, depth=depth)
    result = np.from_dlpack(out)

    q_r, k_r, v_r = (np.from_dlpack(t.cast("f32")).astype(np.float64) for t in (q, k, v))
    for segment in range(len(lengths)):
        first, kv_len = int(kv_offsets[segment]), lengths[segment]
        for head in range(head_count):
            sl = slice(head * depth, (head + 1) * depth)
            scores = q_r[segment, sl] @ k_r[first : first + kv_len, sl].T * scale
            probabilities = np.exp(scores - scores.max())
            probabilities /= probabilities.sum()
            expected = probabilities @ v_r[first : first + kv_len, sl]
            assert_allclose(result[segment, sl], expected, atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_attention_i8_scores_exactly_and_quantizes_its_weights(np_rng: np.random.Generator):
    """I8 contract: exact integer scores, softmax weights quantized to u8, f32 outputs.

    The reference uses unquantized weights, so the tolerance is the u8 quantization
    noise floor (~1/255 of the value scale), not float rounding.
    """
    lengths = [40, 90, 0, 17]
    offsets = np.array([0, *np.cumsum(lengths)], dtype=np.uint32)
    tokens, head_count, depth = int(offsets[-1]), 4, 128
    scale = 0.05 / np.sqrt(depth)

    q = nk.Tensor(np_rng.integers(-31, 32, (tokens, head_count * depth)).astype(np.int8))
    k = nk.Tensor(np_rng.integers(-31, 32, (tokens, head_count * depth)).astype(np.int8))
    v = nk.Tensor(np_rng.integers(-31, 32, (tokens, head_count * depth)).astype(np.int8))

    kv = nk.AttentionPackedMatrix(k, v, key_offsets=offsets, depth=depth, stream=nk.Stream.cpu(0))
    rounded = [np.from_dlpack(t.cast("f32")).astype(np.float64) for t in (q, k, v)]
    for keys_before, keys_after in BANDS:
        out = nk.attention_packed(
            q,
            kv,
            query_offsets=offsets,
            key_value_head_count=head_count,
            depth=depth,
            scale=scale,
            keys_before=keys_before,
            keys_after=keys_after,
            stream=nk.Stream.cpu(0),
        )
        result = np.from_dlpack(out)
        expected = reference_attention(
            *rounded, offsets, offsets, lengths, head_count, head_count, depth, scale, keys_before, keys_after
        )
        value_scale = np.abs(expected).max()
        assert_allclose(result, expected, atol=0.02 * value_scale)


def reference_attention_gradients(
    q_f64,
    k_f64,
    v_f64,
    output_gradient,
    query_offsets,
    key_offsets,
    head_count,
    key_value_head_count,
    depth,
    scale,
    band,
):
    """Float64 query, key and value gradients of banded softmax attention, straight from the definition."""
    query_gradient, key_gradient, value_gradient = np.zeros_like(q_f64), np.zeros_like(k_f64), np.zeros_like(v_f64)
    gqa = head_count // key_value_head_count
    for segment in range(len(key_offsets) - 1):
        first, last = int(query_offsets[segment]), int(query_offsets[segment + 1])
        key_first, key_last = int(key_offsets[segment]), int(key_offsets[segment + 1])
        visible = visibility_mask(last - first, key_last - key_first, *band)
        for head in range(head_count):
            query_columns = slice(head * depth, (head + 1) * depth)
            key_columns = slice(head // gqa * depth, (head // gqa + 1) * depth)
            queries = q_f64[first:last, query_columns]
            keys, values = k_f64[key_first:key_last, key_columns], v_f64[key_first:key_last, key_columns]
            scores = np.where(visible, queries @ keys.T * scale, -np.inf)
            row_max = scores.max(axis=1, keepdims=True, initial=-np.inf)
            weights = np.where(visible, np.exp(scores - np.where(np.isfinite(row_max), row_max, 0.0)), 0.0)
            sums = weights.sum(axis=1, keepdims=True)
            weights = np.divide(weights, sums, out=np.zeros_like(weights), where=sums > 0)
            gradient = output_gradient[first:last, query_columns]
            row_dots = (gradient * (weights @ values)).sum(axis=1, keepdims=True)
            score_gradient = weights * (gradient @ values.T - row_dots) * scale
            query_gradient[first:last, query_columns] = score_gradient @ keys
            key_gradient[key_first:key_last, key_columns] += score_gradient.T @ queries
            value_gradient[key_first:key_last, key_columns] += weights.T @ gradient
    return query_gradient, key_gradient, value_gradient


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize("band", BANDS)
def test_attention_gradients_match_the_float64_reference(band, np_rng: np.random.Generator):
    """BF16 gradients over ragged segments match a float64 reference, in the workspace their query reports."""
    lengths, query_counts = [40, 0, 17, 5], [40, 2, 1, 9]
    key_offsets = np.array([0, *np.cumsum(lengths)], dtype=np.uint32)
    query_offsets = np.array([0, *np.cumsum(query_counts)], dtype=np.uint32)
    query_tokens, key_tokens = int(query_offsets[-1]), int(key_offsets[-1])
    head_count, key_value_head_count, depth = 4, 2, 64
    scale = 1.0 / np.sqrt(depth)
    keys_before, keys_after = band

    q = nk.Tensor((np_rng.standard_normal((query_tokens, head_count * depth)) * 0.3).astype(np.float32)).cast("bf16")
    k, v = (
        nk.Tensor((np_rng.standard_normal((key_tokens, key_value_head_count * depth)) * 0.3).astype(np.float32)).cast(
            "bf16"
        )
        for _ in range(2)
    )
    output_gradient = (np_rng.standard_normal((query_tokens, head_count * depth)) * 0.3).astype(np.float32)
    cpu = nk.capabilities_enabled_cpu
    kv = nk.AttentionPackedMatrix(k, v, key_offsets=key_offsets, depth=depth, capabilities=cpu)

    log_sum_exp = np.empty((query_tokens, head_count), dtype=np.float32)
    band_keywords = dict(
        key_value_head_count=key_value_head_count,
        depth=depth,
        keys_before=keys_before,
        keys_after=keys_after,
        capabilities=cpu,
    )
    assert nk.attention_packed_workspace(
        q, kv, query_offsets=query_offsets, stream=nk.Stream.cpu(3), **band_keywords
    ) == (
        (0, 0, 0),
        (0, 0, 0),
    )
    gradients_workspace = nk.attention_packed_gradients_workspace(
        q, kv, query_offsets=query_offsets, stream=nk.Stream.cpu(0), **band_keywords
    )
    out = nk.attention_packed(
        q, kv, query_offsets=query_offsets, log_sum_exp=log_sum_exp, workspace=bytearray(1), **band_keywords
    )
    # The query gradient lands in a slice of a wider buffer, so its row stride exceeds the output's.
    query_gradient_buffer = nk.Tensor(np.full((query_tokens, head_count * depth + 4), np.nan, dtype=np.float32))
    gradients = nk.attention_packed_gradients(
        q,
        kv,
        query_offsets=query_offsets,
        output=out,
        output_gradient=output_gradient,
        log_sum_exp=log_sum_exp,
        query_gradient=query_gradient_buffer[:, : head_count * depth],
        workspace=bytearray(gradients_workspace.device.fastest_bytes),
        stream=nk.Stream.cpu(0),
        **band_keywords,
    )
    rounded = [np.from_dlpack(t.cast("f32")).astype(np.float64) for t in (q, k, v)]
    expected = reference_attention_gradients(
        *rounded, output_gradient, query_offsets, key_offsets, head_count, key_value_head_count, depth, scale, band
    )
    # BF16 tiers round the weights, the output gradient and the score gradient to 8 bits each
    bf16_rounding = 3 * 2.0**-8
    for result, reference in zip(gradients, expected):
        assert_allclose(np.from_dlpack(result), reference, atol=bf16_rounding * max(1.0, np.abs(reference).max()))
    query_gradients = np.from_dlpack(query_gradient_buffer)
    assert np.isnan(query_gradients[:, head_count * depth :]).all()


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_gpu
def test_attention_gradients_on_a_gpu_fill_their_outputs_as_the_cpu_returns(np_rng: np.random.Generator):
    """A GPU pack fills caller outputs as the CPU pack returns them, with and without `workspace=`."""
    key_offsets = np.array([0, 24, 24, 37], dtype=np.uint32)
    query_offsets = np.array([0, 9, 11, 15], dtype=np.uint32)
    head_count, key_value_head_count, depth = 4, 2, 64
    query_tokens, key_tokens = int(query_offsets[-1]), int(key_offsets[-1])
    q, k, v = (
        nk.Tensor((np_rng.standard_normal((rows, heads * depth)) * 0.3).astype(np.float32)).cast("bf16")
        for rows, heads in (
            (query_tokens, head_count),
            (key_tokens, key_value_head_count),
            (key_tokens, key_value_head_count),
        )
    )
    output_gradient = nk.Tensor((np_rng.standard_normal((query_tokens, head_count * depth)) * 0.3).astype(np.float32))
    cpu = nk.capabilities_enabled_cpu
    cpu_pack = nk.AttentionPackedMatrix(k, v, key_offsets=key_offsets, depth=depth, capabilities=cpu)
    log_sum_exp = np.empty((query_tokens, head_count), dtype=np.float32)
    out = nk.attention_packed(
        q,
        cpu_pack,
        query_offsets=query_offsets,
        key_value_head_count=key_value_head_count,
        depth=depth,
        log_sum_exp=log_sum_exp,
        capabilities=cpu,
    )
    expected = nk.attention_packed_gradients(
        q,
        cpu_pack,
        query_offsets=query_offsets,
        key_value_head_count=key_value_head_count,
        depth=depth,
        output=out,
        output_gradient=output_gradient,
        log_sum_exp=log_sum_exp,
        capabilities=cpu,
    )

    def zeros(*shape):
        return nk.zeros(shape, dtype="f32").copy(capabilities=GPU)

    pack_bytes = nk.AttentionPackedMatrix.pack_size(
        key_value_head_count, depth, key_tokens, len(key_offsets) - 1, dtype="bf16", capabilities=GPU
    )
    offsets = nk.Tensor(key_offsets).copy(capabilities=GPU)
    storage = nk.zeros((pack_bytes,), dtype="u8").copy(capabilities=GPU)
    kv = nk.AttentionPackedMatrix(
        k.copy(capabilities=GPU),
        v.copy(capabilities=GPU),
        key_offsets=offsets,
        depth=depth,
        out=storage,
        capabilities=GPU,
    )
    # Device memory for one operand, beside pinned ones for the rest
    stream = open_stream()
    queries = q.copy(capabilities=GPU, memory=nk.MemoryKind.DEVICE, stream=stream)
    nk.stream_synchronize(GPU, stream=stream)
    query_offsets = nk.Tensor(query_offsets).copy(capabilities=GPU)
    output, device_log_sum_exp = zeros(query_tokens, head_count * depth), zeros(query_tokens, head_count)
    nk.attention_packed(
        queries,
        kv,
        query_offsets=query_offsets,
        key_value_head_count=key_value_head_count,
        depth=depth,
        out=output,
        log_sum_exp=device_log_sum_exp,
        capabilities=GPU,
    )
    gradients = (
        zeros(query_tokens, head_count * depth),
        zeros(key_tokens, key_value_head_count * depth),
        zeros(key_tokens, key_value_head_count * depth),
    )
    with pytest.raises(ValueError, match="key_gradient and value_gradient"):
        nk.attention_packed_gradients(
            queries,
            kv,
            query_offsets=query_offsets,
            key_value_head_count=key_value_head_count,
            depth=depth,
            output=output,
            output_gradient=output_gradient.copy(capabilities=GPU),
            log_sum_exp=device_log_sum_exp,
            query_gradient=gradients[0],
            key_gradient=gradients[1][:-1],
            value_gradient=gradients[2],
            capabilities=GPU,
        )
    returned = nk.attention_packed_gradients(
        queries,
        kv,
        query_offsets=query_offsets,
        key_value_head_count=key_value_head_count,
        depth=depth,
        output=output,
        output_gradient=output_gradient.copy(capabilities=GPU),
        log_sum_exp=device_log_sum_exp,
        query_gradient=gradients[0],
        key_gradient=gradients[1],
        value_gradient=gradients[2],
        capabilities=GPU,
    )
    nk.stream_synchronize(GPU)
    assert kv.shape == (key_value_head_count, depth, len(key_offsets) - 1)
    assert returned == gradients

    # The calls score alike in caller workspaces of the queried bytes, and refuse shorter ones
    geometry = dict(key_value_head_count=key_value_head_count, depth=depth)
    forward_record = nk.attention_packed_workspace(
        queries, kv, query_offsets=query_offsets, capabilities=GPU, **geometry
    )
    backward_record = nk.attention_packed_gradients_workspace(
        queries, kv, query_offsets=query_offsets, capabilities=GPU, **geometry
    )
    forward_scratch, backward_scratch = (
        nk.zeros((max(record.device.fastest_bytes, 1),), dtype="u8").copy(capabilities=GPU)
        for record in (forward_record, backward_record)
    )
    output_again = zeros(query_tokens, head_count * depth)
    gradients_again = (
        zeros(query_tokens, head_count * depth),
        zeros(key_tokens, key_value_head_count * depth),
        zeros(key_tokens, key_value_head_count * depth),
    )
    forward_keywords = dict(query_offsets=query_offsets, out=output_again, capabilities=GPU, **geometry)
    backward_keywords = dict(
        query_offsets=query_offsets,
        output=output,
        output_gradient=output_gradient.copy(capabilities=GPU),
        log_sum_exp=device_log_sum_exp,
        query_gradient=gradients_again[0],
        key_gradient=gradients_again[1],
        value_gradient=gradients_again[2],
        capabilities=GPU,
        **geometry,
    )
    nk.attention_packed(queries, kv, workspace=forward_scratch, **forward_keywords)
    nk.attention_packed_gradients(queries, kv, workspace=backward_scratch, **backward_keywords)
    nk.stream_synchronize(GPU)
    for found, wanted in zip((output_again, *gradients_again), (output, *gradients)):
        wanted = np.asarray(wanted)
        assert_allclose(np.asarray(found), wanted, atol=1e-5 * max(1.0, np.abs(wanted).max()), rtol=1e-5)
    for record, verb, keywords in (
        (forward_record, nk.attention_packed, forward_keywords),
        (backward_record, nk.attention_packed_gradients, backward_keywords),
    ):
        if record.device.smallest_bytes:
            short = nk.zeros((record.device.smallest_bytes - 1,), dtype="u8").copy(capabilities=GPU)
            with pytest.raises(ValueError, match="workspace needs at least"):
                verb(queries, kv, workspace=short, **keywords)
    for found, wanted in zip(gradients, expected):
        wanted = np.asarray(wanted)
        assert_allclose(np.asarray(found), wanted, atol=1e-3 * max(1.0, np.abs(wanted).max()), rtol=1e-3)


def test_attention_options_of_none_read_as_omitted():
    """`None`, the default of every option, gives what leaving it out gives, in packs, passes and workspaces."""
    tokens, offsets = nk.hash((5, 2, 16), dtype="u8").cast("bf16"), array("I", [0, 2, 5])
    pack_defaults, defaults = {"key_lengths": None, "depth": None}, {"scale": None, "depth": None}
    kv = nk.AttentionPackedMatrix(tokens, tokens, key_offsets=offsets, **pack_defaults)
    geometry = {"query_offsets": offsets, "key_value_head_count": 2}
    log_sum_exp = nk.zeros((5, 2), dtype="f32")
    out = nk.attention_packed(tokens, kv, **geometry, out=None, log_sum_exp=log_sum_exp, **defaults)
    assert out == nk.attention_packed(tokens, kv, **geometry)
    geometry |= {"output": out, "output_gradient": out, "log_sum_exp": log_sum_exp}
    gradients = nk.attention_packed_gradients(tokens, kv, **geometry, **defaults)
    assert gradients == nk.attention_packed_gradients(tokens, kv, **geometry)
    for workspace in (nk.attention_packed_workspace, nk.attention_packed_gradients_workspace):
        geometry = {"query_offsets": offsets, "key_value_head_count": 2}
        assert workspace(tokens, kv, **geometry, depth=None) == workspace(tokens, kv, **geometry)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
def test_attention_refuses_malformed_offsets_and_operands():
    """Malformed operands and offsets, and the retired diagonal and window keywords, raise before any kernel runs."""
    offsets = np.array([0, 4], dtype=np.uint32)
    matrix = nk.Tensor(np.zeros((4, 128), dtype=np.float32)).cast("bf16")
    kv = nk.AttentionPackedMatrix(matrix, matrix, key_offsets=offsets, depth=128)

    with pytest.raises(TypeError):
        nk.attention_packed(matrix, "not-packed", query_offsets=offsets, key_value_head_count=1, depth=128)
    for entries in ([0], [0, 2, 4], [0, 4, 4, 4], [4, 2, 4]):  # not one more than the segments the cache holds
        with pytest.raises(ValueError, match=r"query_offsets must have segments \+ 1 entries"):
            nk.attention_packed(
                matrix, kv, query_offsets=np.array(entries, dtype=np.uint32), key_value_head_count=1, depth=128
            )
    with pytest.raises(ValueError, match="query_offsets must not decrease"):
        nk.attention_packed(
            matrix, kv, query_offsets=np.array([4, 3], dtype=np.uint32), key_value_head_count=1, depth=128
        )
    with pytest.raises(ValueError, match="unexpected dimensions"):  # offsets past the query rows
        nk.attention_packed(
            matrix, kv, query_offsets=np.array([0, 9], dtype=np.uint32), key_value_head_count=1, depth=128, keys_after=0
        )
    with pytest.raises(ValueError, match="unexpected dimensions"):  # no tasks between equal endpoints, still refused
        nk.attention_packed(
            matrix, kv, query_offsets=np.array([0, 0], dtype=np.uint32), key_value_head_count=1, depth=128
        )
    with pytest.raises(TypeError):  # the old diagonal and window keywords are gone
        nk.attention_packed(matrix, kv, query_offsets=offsets, key_value_head_count=1, depth=128, window=4)
    with pytest.raises(ValueError, match="key_offsets must not decrease"):
        nk.AttentionPackedMatrix(matrix, matrix, key_offsets=np.array([4, 0], dtype=np.uint32), depth=128)
    with pytest.raises(ValueError, match="unexpected dimensions"):  # a decrease the kernel finds
        nk.AttentionPackedMatrix(matrix, matrix, key_offsets=np.array([0, 4, 2], dtype=np.uint32), depth=128)
    with pytest.raises(ValueError, match="unexpected dimensions"):  # a length past its slot
        nk.AttentionPackedMatrix(
            matrix, matrix, key_offsets=offsets, key_lengths=np.array([5], dtype=np.uint32), depth=128
        )
    with pytest.raises(TypeError):  # missing depth for a 2-D input
        nk.AttentionPackedMatrix(matrix, matrix, key_offsets=offsets)
    if not GPU:
        return
    device_matrix, device_offsets = matrix.copy(capabilities=GPU), nk.Tensor(offsets).copy(capabilities=GPU)
    storage = nk.zeros(
        (nk.AttentionPackedMatrix.pack_size(1, 128, 4, 1, dtype="bf16", capabilities=GPU),), dtype="u8"
    ).copy(capabilities=GPU)
    with pytest.raises(ValueError, match="must fit between adjacent key_offsets"):  # a GPU length past its slot
        nk.AttentionPackedMatrix(
            device_matrix,
            device_matrix,
            key_offsets=device_offsets,
            key_lengths=nk.Tensor(np.array([5], dtype=np.uint32)).copy(capabilities=GPU),
            depth=128,
            out=storage,
            capabilities=GPU,
        )
    device_kv = nk.AttentionPackedMatrix(
        device_matrix, device_matrix, key_offsets=device_offsets, depth=128, out=storage, capabilities=GPU
    )
    with pytest.raises(ValueError, match="exceed the number of provided query tokens"):  # GPU offsets past the rows
        nk.attention_packed(
            device_matrix,
            device_kv,
            query_offsets=nk.Tensor(np.array([0, 9], dtype=np.uint32)).copy(capabilities=GPU),
            key_value_head_count=1,
            depth=128,
            out=nk.zeros((4, 128), dtype="f32").copy(capabilities=GPU),
            capabilities=GPU,
        )


def baseline_rope(x, cos, sin, head_count, depth):
    """NumPy float64 reference for NeoX split-half RoPE over the rounded input."""
    xf = np.asarray(x, dtype=np.float64)
    y = xf.copy()
    for r in range(xf.shape[0]):
        cosine, sine = cos[r].astype(np.float64), sin[r].astype(np.float64)
        for h in range(head_count):
            b, half_depth = h * depth, depth // 2
            low, high = xf[r, b : b + half_depth], xf[r, b + half_depth : b + depth]
            y[r, b : b + half_depth] = low * cosine - high * sine
            y[r, b + half_depth : b + depth] = low * sine + high * cosine
    return y


# (rows, head_count, depth)
@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param("float32", id="f32"),
        pytest.param("bfloat16", id="bf16"),
        pytest.param("e4m3", id="e4m3"),
    ],
)
@pytest.mark.parametrize("geom", [(4, 1, 8), (3, 2, 16), (5, 1, 128), (2, 3, 40)])
def test_rope_rotates_halves_out_of_place_and_in_place(capabilities, geom, dtype, np_rng: np.random.Generator):
    """Test nk.attention_rope() out-of-place and in-place (out == x) against a float64 rotate-half reference."""
    rows, head_count, depth = geom
    width = head_count * depth
    angles = np_rng.standard_normal((rows, depth // 2)).astype(np.float32) * 0.5
    cos = np.cos(angles).astype(np.float32)
    sin = np.sin(angles).astype(np.float32)
    x_raw, x_base = make_random((rows, width), dtype, np_rng)

    expected = baseline_rope(x_base, cos, sin, head_count, depth)
    if dtype != "float32":  # round the reference through the lossy output dtype
        expected = np.asarray(
            nk.Tensor(np.ascontiguousarray(expected.astype(np.float32))).cast(dtype).cast("f32")
        ).astype(np.float64)
    atol, rtol = tolerances_for_dtype(dtype)

    # Out-of-place: rotate x into a separate output buffer.
    nk_x = make_nk(x_raw, dtype)
    nk_y = make_nk(x_raw, dtype)
    nk.attention_rope(nk_x, cos, sin, head_count, depth, out=nk_y, capabilities=capabilities)
    y_out = np.asarray(nk_y if dtype == "float32" else nk_y.cast("f32"))
    assert_allclose(y_out, expected, atol=atol, rtol=rtol)

    # In-place: out defaults to x, and None reads as omitted.
    for omitted in ({}, {"out": None}):
        nk_inplace = make_nk(x_raw, dtype)
        nk.attention_rope(nk_inplace, cos, sin, head_count, depth, capabilities=capabilities, **omitted)
        y_inplace = np.asarray(nk_inplace if dtype == "float32" else nk_inplace.cast("f32"))
        assert_allclose(y_inplace, expected, atol=atol, rtol=rtol)


@pytest.mark.skipif(not numpy_available, reason="NumPy is not installed")
@requires_gpu
def test_rope_on_a_gpu_rotates_in_place_as_the_cpu(np_rng: np.random.Generator):
    """A GPU rotates `x` in place, which stands in for `out=`, as the CPU does."""
    rows, head_count, depth = 5, 2, 16
    angles = np_rng.standard_normal((rows, depth // 2)).astype(np.float32)
    cos, sin = (nk.Tensor(np.ascontiguousarray(f(angles), dtype=np.float32)) for f in (np.cos, np.sin))
    x = nk.Tensor(np_rng.standard_normal((rows, head_count * depth)).astype(np.float32))
    device = x.copy(capabilities=GPU)
    nk.attention_rope(
        device, cos.copy(capabilities=GPU), sin.copy(capabilities=GPU), head_count, depth, capabilities=GPU
    )
    nk.stream_synchronize(GPU)
    nk.attention_rope(x, cos, sin, head_count, depth)
    assert_allclose(np.asarray(device), np.asarray(x), atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    pytest.main([__file__, "-x", "-q"])
