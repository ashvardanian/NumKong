/**
 *  @file test/cross_cuda.cu
 *  @author Ash Vardanian
 *  @date September 25, 2026
 *  @brief Batch operation tests - CUDA capabilities.
 *
 *  Compiled with every capability some listed architecture runs: the CUDA baseline, Ampere, Hopper,
 *  Blackwell and Blackwell RTX.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "backend_cuda.hpp" // `expect_device_success`
#include "cross_device.hpp" // `device_pack_f16_cuda`
#include "geospatial.hpp"   // `test_geodesics_packed`, `test_terrain_packed`

#if NUMKONG_ARCH_CUDA_
#include <sys/resource.h> // `getrusage`

#include <cupti.h> // `cuptiSubscribe`, `cuptiEnableDomain`
#endif

namespace ashvardanian::numkong::test {

#if NUMKONG_ARCH_CUDA_

/** Fills the stack frames a call just returned from with noise, as any later call would. */
[[gnu::noinline]] void reuse_stack() noexcept {
    volatile unsigned char noise[1 << 16];
    for (std::size_t index = 0; index != sizeof(noise); ++index) noise[index] = 0xDB;
}

/** Counts while it lives the runtime calls that allocate, wait or copy to the host, and the page
 *  faults its thread takes, as a CPU touching managed memory the GPU holds does. */
struct execution_tracer_t {
    CUpti_SubscriberHandle subscriber {};
    CUptiResult status = CUPTI_SUCCESS;
    std::atomic<std::size_t> allocations {0}, waits {0}, readbacks {0};
    std::size_t faults_before = 0;

    /** CUPTI's unified-memory counters miss managed pages from pools, so the kernel counts them. */
    static std::size_t thread_faults() noexcept {
        rusage usage {};
        getrusage(RUSAGE_THREAD, &usage);
        return static_cast<std::size_t>(usage.ru_minflt + usage.ru_majflt);
    }
    std::size_t faults() const noexcept { return thread_faults() - faults_before; }

    static void CUPTIAPI on_call(void *self, CUpti_CallbackDomain, CUpti_CallbackId id, void const *info) {
        auto &tracer = *static_cast<execution_tracer_t *>(self);
        if (static_cast<CUpti_CallbackData const *>(info)->callbackSite != CUPTI_API_ENTER) return;
        switch (id) {
        case CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_v11020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaMallocFromPoolAsync_v11020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaMallocManaged_v6000:
        case CUPTI_RUNTIME_TRACE_CBID_cudaMallocHost_v3020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaHostAlloc_v3020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_v11020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaFreeHost_v3020: ++tracer.allocations; break;
        case CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_v3020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaDeviceSynchronize_v3020:
        case CUPTI_RUNTIME_TRACE_CBID_cudaEventSynchronize_v3020: ++tracer.waits; break;
        case CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_v3020: ++tracer.readbacks; break;
        default: break;
        }
    }

    execution_tracer_t() noexcept {
        status = cuptiSubscribe(&subscriber, on_call, this);
        if (status == CUPTI_SUCCESS) status = cuptiEnableDomain(1, subscriber, CUPTI_CB_DOMAIN_RUNTIME_API);
        faults_before = thread_faults();
    }
    execution_tracer_t(execution_tracer_t const &) = delete;
    execution_tracer_t &operator=(execution_tracer_t const &) = delete;
    ~execution_tracer_t() noexcept {
        if (subscriber) cuptiUnsubscribe(subscriber);
    }
};

/** Runs @p call once to warm it, then twice three times under an @ref execution_tracer_t ,
 *  expecting none to allocate, wait or read back, and one of the two batches to take no page
 *  fault: a CPU touching managed memory the GPU holds faults in each, the driver's own
 *  bookkeeping only at times. */
template <typename call_type_>
void expect_warmed_calls_clean(error_stats_t &stats, cuda_backend_t &backend, char const *verb, call_type_ call) {
    call();
    if (!stats.expect_status(backend.synchronize())) return;
    std::size_t allocations = 0, waits = 0, readbacks = 0, faults = NUMKONG_SIZE_MAX;
    for (int batch = 0; batch != 2; ++batch) {
        {
            execution_tracer_t tracer;
            if (!expect_true(tracer.status == CUPTI_SUCCESS, "CUPTI cannot trace {}: status {}", verb,
                             int(tracer.status)))
                return;
            for (int round = 0; round != 3; ++round) call();
            allocations += tracer.allocations, waits += tracer.waits, readbacks += tracer.readbacks;
            faults = nk::min_of(faults, tracer.faults());
        }
        if (!stats.expect_status(backend.synchronize())) return;
    }
    expect_true(allocations + waits + readbacks + faults == 0,
                "warmed {}: {} allocations, {} waits, {} readbacks, {} page faults", verb, allocations, waits,
                readbacks, faults);
}

/** Calls @p pack and @p verb for both @p operands in @p unified and in device-only memory.
 *  First queue both on one stream without a wait between them and run @p check on each result.
 *  Then capture the first in a graph of kernels and memsets alone and replay it twice into a zeroed
 *  pack after the caller's stack is reused. Only headers written in stream order pass both. */
template <typename operands_type_, typename pack_type_, typename verb_type_, typename check_type_>
void expect_packs_in_stream_order(error_stats_t &stats, cuda_backend_t &backend, std::span<nk::byte_t> unified,
                                  std::vector<operands_type_> &operands, pack_type_ pack, verb_type_ verb,
                                  check_type_ check) {
    cudaStream_t const stream = reinterpret_cast<cudaStream_t>(backend.stream);
    for (bool const device_only : {true, false}) {
        nk::byte_t *storage = unified.data();
        if (device_only && !expect_device_success(cudaMalloc(&storage, unified.size_bytes()))) return;
        std::span<nk::byte_t> packed {storage, unified.size()};
        for (operands_type_ &operand : operands) fill_canary(operand.output);
        for (operands_type_ &operand : operands) pack(operand, packed), verb(operand, packed);
        if (stats.expect_status(backend.synchronize()))
            for (operands_type_ &operand : operands)
                check(operand, &operand == &operands.back() ? packed : std::span<nk::byte_t> {});

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t replay = nullptr;
        if (expect_device_success(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal))) {
            pack(operands.front(), packed), verb(operands.front(), packed);
            if (expect_device_success(cudaStreamEndCapture(stream, &graph)))
                expect_device_success(cudaGraphInstantiate(&replay, graph, 0));
        }
        std::size_t node_count = 0;
        if (graph && expect_device_success(cudaGraphGetNodes(graph, nullptr, &node_count))) {
            std::vector<cudaGraphNode_t> nodes(node_count);
            expect_device_success(cudaGraphGetNodes(graph, nodes.data(), &node_count));
            for (cudaGraphNode_t const node : nodes) {
                cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
                expect_device_success(cudaGraphNodeGetType(node, &type));
                stats.expect_true(type == cudaGraphNodeTypeKernel || type == cudaGraphNodeTypeMemset,
                                  "a captured pack or verb holds more than kernels and memsets");
            }
        }
        for (int round = 0; replay && round != 2 && stats.expect_status(backend.synchronize()); ++round) {
            reuse_stack();
            fill_canary(operands.front().output);
            expect_device_success(cudaMemsetAsync(packed.data(), 0, packed.size_bytes(), stream));
            expect_device_success(cudaGraphLaunch(replay, stream));
            if (stats.expect_status(backend.synchronize())) check(operands.front(), packed);
        }
        if (replay) cudaGraphExecDestroy(replay);
        if (graph) cudaGraphDestroy(graph);
        if (device_only) cudaFree(packed.data());
    }
}

/** Packed dots of two shapes through @ref expect_packs_in_stream_order , each byte for byte its
 *  product on a pack of its own, the last pack reporting its shape. The first, captured, splits its
 *  depth through a workspace on tiles that split, and on two streams joined by events, each with a
 *  workspace and an output of its own, multiplies byte for byte as on one. */
template <typename scalar_type_, typename pack_size_kernel_type_, typename packed_shape_kernel_type_,
          typename pack_kernel_type_, typename dots_kernel_type_>
error_stats_t test_dots_packs_in_stream_order(pack_size_kernel_type_ packed_size_fn,
                                              packed_shape_kernel_type_ packed_shape_fn, pack_kernel_type_ pack_fn,
                                              dots_kernel_type_ dots_fn) {
    constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    using result_t = typename scalar_type_::dot_output_t;
    struct operands_t {
        std::size_t rows, columns, depth, stride;
        backend_vector<scalar_t, cuda_backend_t> a, b;
        operand_scales<scalar_type_, cuda_backend_t> a_scales, b_scales;
        backend_vector<result_t, cuda_backend_t> output, expected;
        backend_vector<nk::byte_t, cuda_backend_t> scratch;
    };
    error_stats_t stats(comparison_family_t::exact_k);
    auto backend = make_backend<cuda_backend_t>();
    split_mix_generator_t generator(case_stream_key());
    std::vector<operands_t> operands;
    std::size_t packed_bytes = 0;
    for (auto const [rows, columns, depth] : {std::array<std::size_t, 3> {8, 64, 16384}, {7, 40, 128}}) {
        std::size_t const stride = backend.row_stride(depth / nk::dimensions_per_value<scalar_t>() * sizeof(scalar_t));
        std::size_t const stride_dimensions = stride / sizeof(scalar_t) * nk::dimensions_per_value<scalar_t>();
        auto a = make_vector<scalar_t>(backend, rows * stride_dimensions),
             b = make_vector<scalar_t>(backend, columns * stride_dimensions);
        fill_random(generator, a), fill_random(generator, b);
        auto a_scales = random_scales<scalar_type_>(backend, generator, rows, depth, stride, 1.5f),
             b_scales = random_scales<scalar_type_>(backend, generator, columns, depth, stride, 0.75f);
        packed_bytes = nk::max_of(packed_bytes, pack_size_bytes(stats, packed_size_fn, columns, depth));
        nk_workspace_t const workspace = workspace_of(stats, backend, dots_fn, rows, columns, depth);
        operands.push_back({rows, columns, depth, stride, std::move(a), std::move(b), std::move(a_scales),
                            std::move(b_scales), make_vector<result_t>(backend, rows * columns),
                            make_vector<result_t>(backend, rows * columns),
                            make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes)});
    }
    auto const pack = [&](operands_t &operand, std::span<nk::byte_t> packed) {
        backend.call(pack_fn, operand.b_scales.operand(operand.b.raw_values_data()), operand.columns, operand.depth,
                     operand.stride, packed.data(), 0, operand.columns);
    };
    auto const multiply = [&](operands_t &operand, std::span<nk::byte_t const> packed) {
        backend.call(kernel_of(dots_fn), operand.a_scales.operand(operand.a.raw_values_data()), packed.data(),
                     operand.output.raw_values_data(), operand.rows, operand.columns, operand.depth, operand.stride,
                     operand.columns * sizeof(result_t), operand.scratch.raw_values_data(),
                     operand.scratch.size_bytes());
    };
    auto storage = make_vector<nk::byte_t>(backend, packed_bytes);
    for (operands_t &operand : operands) {
        pack(operand, storage), multiply(operand, storage);
        if (!stats.expect_status(backend.synchronize())) return stats;
        std::memcpy(operand.expected.raw_values_data(), operand.output.raw_values_data(), operand.output.size_bytes());
    }
    expect_packs_in_stream_order(
        stats, backend, storage, operands, pack, multiply, [&](operands_t &operand, std::span<nk::byte_t> packed) {
            stats.expect_true(std::memcmp(operand.output.raw_values_data(), operand.expected.raw_values_data(),
                                          operand.output.size_bytes()) == 0,
                              "packed dots read another pack's header");
            if (packed.empty()) return;
            nk_size_t columns = 0, depth = 0;
            stats.expect_true(packed_shape_fn(packed.data(), &columns, &depth, backend.stream) == nk_success_k &&
                                  columns == operand.columns && depth == operand.depth,
                              "a pack reports another shape");
        });

    operands_t &deep = operands.front();
    auto second = make_backend<cuda_backend_t>();
    auto second_output = make_vector<result_t>(second, deep.rows * deep.columns);
    auto second_scratch = make_vector<nk::byte_t>(second, deep.scratch.size_bytes());
    cudaStream_t const first_stream = reinterpret_cast<cudaStream_t>(backend.stream),
                       second_stream = reinterpret_cast<cudaStream_t>(second.stream);
    cudaEvent_t packed = nullptr, multiplied = nullptr;
    if (expect_device_success(cudaEventCreateWithFlags(&packed, cudaEventDisableTiming)) &&
        expect_device_success(cudaEventCreateWithFlags(&multiplied, cudaEventDisableTiming))) {
        fill_canary(deep.output), fill_canary(second_output);
        pack(deep, storage);
        expect_device_success(cudaEventRecord(packed, first_stream));
        expect_device_success(cudaStreamWaitEvent(second_stream, packed));
        multiply(deep, storage);
        second.call(kernel_of(dots_fn), deep.a_scales.operand(deep.a.raw_values_data()), storage.data(),
                    second_output.raw_values_data(), deep.rows, deep.columns, deep.depth, deep.stride,
                    deep.columns * sizeof(result_t), second_scratch.raw_values_data(), second_scratch.size_bytes());
        expect_device_success(cudaEventRecord(multiplied, second_stream));
        expect_device_success(cudaStreamWaitEvent(first_stream, multiplied));
        if (stats.expect_status(backend.synchronize()) && stats.expect_status(second.synchronize()))
            stats.expect_true(std::memcmp(deep.output.raw_values_data(), deep.expected.raw_values_data(),
                                          deep.output.size_bytes()) == 0 &&
                                  std::memcmp(second_output.raw_values_data(), deep.expected.raw_values_data(),
                                              deep.output.size_bytes()) == 0,
                              "a split product on two streams differs from one on one stream");
    }
    if (packed) cudaEventDestroy(packed);
    if (multiplied) cudaEventDestroy(multiplied);
    return stats;
}

/** Packed attention of two depths and batches through @ref expect_packs_in_stream_order , each
 *  byte for byte its output on a pack of its own. */
template <typename scalar_type_, typename pack_size_kernel_type_, typename pack_kernel_type_,
          typename attention_kernel_type_>
error_stats_t test_attention_packs_in_stream_order(pack_size_kernel_type_ packed_size_fn, pack_kernel_type_ pack_fn,
                                                   attention_kernel_type_ attention_fn) {
    constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    using result_t = typename scalar_type_::attention_output_t;
    struct operands_t {
        attention_layout_t layout;
        attention_segments<cuda_backend_t> segments;
        backend_vector<scalar_t, cuda_backend_t> queries, keys, values;
        operand_scales<scalar_type_, cuda_backend_t> query_scales, key_scales, value_scales;
        backend_vector<result_t, cuda_backend_t> output, expected;
    };
    error_stats_t stats(comparison_family_t::exact_k);
    auto backend = make_backend<cuda_backend_t>();
    split_mix_generator_t generator(case_stream_key());
    std::vector<operands_t> operands;
    std::size_t packed_bytes = 0;
    for (std::size_t const depth : {64, 128}) {
        attention_layout_t const layout {4, 2, depth, 0.05f};
        auto segments = depth == 64 ? make_attention_segments(backend, {1000, 7}, {9, 3})
                                    : make_attention_segments(backend, {60}, {12});
        std::size_t const query_tokens = segments.query_tokens(), key_tokens = segments.key_tokens();
        std::size_t const query_stride = attention_row_bytes<scalar_t>(layout.query_width()),
                          key_value_stride = attention_row_bytes<scalar_t>(layout.key_value_width());
        auto queries = make_vector<scalar_t>(backend, query_tokens * layout.query_width()),
             keys = make_vector<scalar_t>(backend, key_tokens * layout.key_value_width()),
             values = make_vector<scalar_t>(backend, key_tokens * layout.key_value_width());
        fill_random(generator, queries), fill_random(generator, keys), fill_random(generator, values);
        auto query_scales = random_scales<scalar_type_>(backend, generator, query_tokens, layout.query_width(),
                                                        query_stride, 0x1.8p-8f),
             key_scales = random_scales<scalar_type_>(backend, generator, key_tokens, layout.key_value_width(),
                                                      key_value_stride, 0x1.8p-9f),
             value_scales = random_scales<scalar_type_>(backend, generator, key_tokens, layout.key_value_width(),
                                                        key_value_stride, 1.25f);
        packed_bytes = nk::max_of(packed_bytes, pack_size_bytes(stats, packed_size_fn, layout.key_value_head_count,
                                                                depth, key_tokens, segments.count()));
        operands.push_back({layout, std::move(segments), std::move(queries), std::move(keys), std::move(values),
                            std::move(query_scales), std::move(key_scales), std::move(value_scales),
                            make_vector<result_t>(backend, query_tokens * layout.query_width()),
                            make_vector<result_t>(backend, query_tokens * layout.query_width())});
    }
    auto const pack = [&](operands_t &operand, std::span<nk::byte_t> packed) {
        attention_layout_t const &layout = operand.layout;
        std::size_t const stride = attention_row_bytes<scalar_t>(layout.key_value_width());
        backend.call(pack_fn, layout.key_value_head_count, layout.depth, operand.segments.key_offsets.values_data(),
                     nullptr, operand.segments.count(), operand.key_scales.operand(operand.keys.raw_values_data()),
                     stride, operand.value_scales.operand(operand.values.raw_values_data()), stride, packed.data(), 0,
                     operand.segments.count() * layout.key_value_head_count);
    };
    auto const attend = [&](operands_t &operand, std::span<nk::byte_t const> packed) {
        attention_layout_t const &layout = operand.layout;
        backend.call(
            attention_fn, layout.head_count, layout.key_value_head_count, layout.depth,
            operand.segments.query_offsets.values_data(), operand.segments.query_tokens(), layout.scale,
            attention_all_keys_k, attention_all_keys_k, operand.query_scales.operand(operand.queries.raw_values_data()),
            attention_row_bytes<scalar_t>(layout.query_width()), packed.data(), operand.output.raw_values_data(),
            layout.query_width() * sizeof(result_t), nullptr, 0, NUMKONG_SIZE_MAX, nullptr, 0);
    };
    auto storage = make_vector<nk::byte_t>(backend, packed_bytes);
    for (operands_t &operand : operands) {
        pack(operand, storage), attend(operand, storage);
        if (!stats.expect_status(backend.synchronize())) return stats;
        std::memcpy(operand.expected.raw_values_data(), operand.output.raw_values_data(), operand.output.size_bytes());
    }
    expect_packs_in_stream_order(
        stats, backend, storage, operands, pack, attend, [&](operands_t &operand, std::span<nk::byte_t const>) {
            stats.expect_true(std::memcmp(operand.output.raw_values_data(), operand.expected.raw_values_data(),
                                          operand.output.size_bytes()) == 0,
                              "packed attention read another pack's header");
        });
    return stats;
}

/** A deep packed product, split on tiles that split, a symmetric product, packed angulars and the
 *  pack under them, each through @ref expect_warmed_calls_clean on managed memory. */
template <typename scalar_type_, typename pack_size_kernel_type_, typename pack_kernel_type_,
          typename dots_kernel_type_, typename symmetric_kernel_type_, typename angulars_kernel_type_>
error_stats_t test_dots_warmed_calls(pack_size_kernel_type_ packed_size_fn, pack_kernel_type_ pack_fn,
                                     dots_kernel_type_ dots_fn, symmetric_kernel_type_ symmetric_fn,
                                     angulars_kernel_type_ angulars_fn) {
    constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    using result_t = typename scalar_type_::dot_output_t;
    using angular_output_t = typename scalar_type_::angular_output_t;
    error_stats_t stats(comparison_family_t::exact_k);
    auto backend = make_backend<cuda_backend_t>();
    split_mix_generator_t generator(case_stream_key());
    std::size_t const rows = 8, columns = 64, depth = 16384;
    std::size_t const stride = depth / nk::dimensions_per_value<scalar_t>() * sizeof(scalar_t);
    auto a = make_vector<scalar_t>(backend, rows * depth), b = make_vector<scalar_t>(backend, columns * depth);
    fill_random(generator, a), fill_random(generator, b);
    auto a_scales = random_scales<scalar_type_>(backend, generator, rows, depth, stride, 1.5f),
         b_scales = random_scales<scalar_type_>(backend, generator, columns, depth, stride, 0.75f);
    auto packed = make_vector<nk::byte_t>(backend, pack_size_bytes(stats, packed_size_fn, columns, depth));
    auto products = make_vector<result_t>(backend, rows * columns),
         gram = make_vector<result_t>(backend, columns * columns);
    auto angulars = make_vector<angular_output_t>(backend, rows * columns);
    nk_workspace_t const dots_workspace = workspace_of(stats, backend, dots_fn, rows, columns, depth),
                         symmetric_workspace = workspace_of(stats, backend, symmetric_fn, columns, depth, 0, columns),
                         angulars_workspace = workspace_of(stats, backend, angulars_fn, rows, columns, depth);
    auto dots_scratch = make_vector<nk::byte_t>(backend, dots_workspace.device.fastest_bytes),
         symmetric_scratch = make_vector<nk::byte_t>(backend, symmetric_workspace.device.fastest_bytes),
         angulars_scratch = make_vector<nk::byte_t>(backend, angulars_workspace.device.fastest_bytes);

    expect_warmed_calls_clean(stats, backend, "pack", [&] {
        backend.call(pack_fn, b_scales.operand(b.raw_values_data()), columns, depth, stride, packed.raw_values_data(),
                     0, columns);
    });
    expect_warmed_calls_clean(stats, backend, "packed", [&] {
        backend.call(kernel_of(dots_fn), a_scales.operand(a.raw_values_data()), packed.raw_values_data(),
                     products.raw_values_data(), rows, columns, depth, stride, columns * sizeof(result_t),
                     dots_scratch.raw_values_data(), dots_workspace.device.fastest_bytes);
    });
    expect_warmed_calls_clean(stats, backend, "symmetric", [&] {
        backend.call(kernel_of(symmetric_fn), b_scales.operand(b.raw_values_data()), columns, depth, stride,
                     gram.raw_values_data(), columns * sizeof(result_t), 0, columns,
                     symmetric_scratch.raw_values_data(), symmetric_workspace.device.fastest_bytes);
    });
    expect_warmed_calls_clean(stats, backend, "angulars", [&] {
        backend.call(kernel_of(angulars_fn), a_scales.operand(a.raw_values_data()), packed.raw_values_data(),
                     angulars.raw_values_data(), rows, columns, depth, stride, columns * sizeof(angular_output_t),
                     angulars_scratch.raw_values_data(), angulars_workspace.device.fastest_bytes);
    });
    return stats;
}

/** The attention pack, forward pass, an optional backward pass, and an append into spare slots,
 *  each through @ref expect_warmed_calls_clean on managed operands, packs and workspaces. */
template <typename scalar_type_, typename pack_size_kernel_type_, typename pack_kernel_type_,
          typename attention_kernel_type_, typename append_kernel_type_, typename... gradients_kernel_types_>
error_stats_t test_attention_warmed_calls(pack_size_kernel_type_ packed_size_fn, pack_kernel_type_ pack_fn,
                                          attention_kernel_type_ attention_fn, append_kernel_type_ append_fn,
                                          gradients_kernel_types_... gradients_fns) {
    constexpr nk_block_scaled_format_t format = nk_block_scaled_format_of_dtype(scalar_type_::dtype());
    using scalar_t = typename nk::type_for<format.element_dtype>::type;
    using result_t = typename scalar_type_::attention_output_t;
    error_stats_t stats(comparison_family_t::exact_k);
    auto backend = make_backend<cuda_backend_t>();
    split_mix_generator_t generator(case_stream_key());
    attention_layout_t const layout {4, 2, 128, 0.05f};
    auto const segments = make_attention_segments(backend, {1000, 7}, {9, 3}, {8, 8});
    std::size_t const query_tokens = segments.query_tokens(), key_tokens = segments.key_tokens();
    std::size_t const query_stride = attention_row_bytes<scalar_t>(layout.query_width()),
                      key_value_stride = attention_row_bytes<scalar_t>(layout.key_value_width()),
                      output_stride = layout.query_width() * sizeof(result_t),
                      gradient_stride = layout.key_value_width() * sizeof(f32_t);
    auto queries = make_vector<scalar_t>(backend, query_tokens * layout.query_width()),
         keys = make_vector<scalar_t>(backend, key_tokens * layout.key_value_width()),
         values = make_vector<scalar_t>(backend, key_tokens * layout.key_value_width());
    fill_random(generator, queries), fill_random(generator, keys), fill_random(generator, values);
    auto query_scales = random_scales<scalar_type_>(backend, generator, query_tokens, layout.query_width(),
                                                    query_stride, 0x1.8p-8f),
         key_scales = random_scales<scalar_type_>(backend, generator, key_tokens, layout.key_value_width(),
                                                  key_value_stride, 0x1.8p-9f),
         value_scales = random_scales<scalar_type_>(backend, generator, key_tokens, layout.key_value_width(),
                                                    key_value_stride, 1.25f);
    auto packed = make_vector<nk::byte_t>(backend, pack_size_bytes(stats, packed_size_fn, layout.key_value_head_count,
                                                                   layout.depth, key_tokens, segments.count()));
    auto output = make_vector<result_t>(backend, query_tokens * layout.query_width()),
         output_gradient = make_vector<f32_t>(backend, query_tokens * layout.query_width()),
         query_gradient = make_vector<f32_t>(backend, query_tokens * layout.query_width());
    auto log_sum_exp = make_vector<f32_t>(backend, query_tokens * layout.head_count);
    auto key_gradient = make_vector<f32_t>(backend, key_tokens * layout.key_value_width()),
         value_gradient = make_vector<f32_t>(backend, key_tokens * layout.key_value_width());
    auto append_counts = make_vector<nk_u32_t>(backend, segments.count());
    std::fill_n(append_counts.values_data(), segments.count(), nk_u32_t(1));
    fill_random(generator, output_gradient);
    nk_workspace_t const workspace = workspace_of(stats, backend, attention_fn, layout.head_count,
                                                  layout.key_value_head_count, layout.depth, query_tokens,
                                                  attention_all_keys_k, attention_all_keys_k);
    auto scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);

    expect_warmed_calls_clean(stats, backend, "attention pack", [&] {
        backend.call(pack_fn, layout.key_value_head_count, layout.depth, segments.key_offsets.values_data(),
                     segments.lengths.values_data(), segments.count(), key_scales.operand(keys.raw_values_data()),
                     key_value_stride, value_scales.operand(values.raw_values_data()), key_value_stride,
                     packed.raw_values_data(), std::size_t(0), NUMKONG_SIZE_MAX);
    });
    expect_warmed_calls_clean(stats, backend, "attention", [&] {
        backend.call(kernel_of(attention_fn), layout.head_count, layout.key_value_head_count, layout.depth,
                     segments.query_offsets.values_data(), query_tokens, layout.scale, attention_all_keys_k,
                     attention_all_keys_k, query_scales.operand(queries.raw_values_data()), query_stride,
                     packed.raw_values_data(), output.raw_values_data(), output_stride, log_sum_exp.raw_values_data(),
                     std::size_t(0), NUMKONG_SIZE_MAX, scratch.raw_values_data(), workspace.device.fastest_bytes);
    });
    auto const expect_gradients_clean = [&](auto gradients_fn) {
        nk_workspace_t const gradients_workspace = workspace_of(stats, backend, gradients_fn, layout.head_count,
                                                                layout.key_value_head_count, layout.depth, query_tokens,
                                                                attention_all_keys_k, attention_all_keys_k);
        auto gradients_scratch = make_vector<nk::byte_t>(backend, gradients_workspace.device.fastest_bytes);
        expect_warmed_calls_clean(stats, backend, "attention gradients", [&] {
            backend.call(kernel_of(gradients_fn), layout.head_count, layout.key_value_head_count, layout.depth,
                         segments.query_offsets.values_data(), query_tokens, layout.scale, attention_all_keys_k,
                         attention_all_keys_k, query_scales.operand(queries.raw_values_data()), query_stride,
                         packed.raw_values_data(), output.raw_values_data(), output_gradient.raw_values_data(),
                         output_stride, log_sum_exp.raw_values_data(), query_gradient.raw_values_data(), output_stride,
                         key_gradient.raw_values_data(), value_gradient.raw_values_data(), gradient_stride,
                         std::size_t(0), NUMKONG_SIZE_MAX, gradients_scratch.raw_values_data(),
                         gradients_workspace.device.fastest_bytes);
        });
    };
    (expect_gradients_clean(gradients_fns), ...);
    expect_warmed_calls_clean(stats, backend, "attention append", [&] {
        backend.call(append_fn, layout.key_value_head_count, layout.depth, append_counts.values_data(),
                     segments.count(), key_scales.operand(keys.raw_values_data()), key_value_stride,
                     value_scales.operand(values.raw_values_data()), key_value_stride, packed.raw_values_data(),
                     std::size_t(0), NUMKONG_SIZE_MAX);
    });
    return stats;
}

/** The device pack, and the RMSD, Hausdorff and Wasserstein-Procrustes verbs over its blocks,
 *  each through @ref expect_warmed_calls_clean on managed points, device blocks and outputs, and
 *  on a managed workspace sized for their clouds. */
error_stats_t test_shapes_warmed_calls() {
    error_stats_t stats(comparison_family_t::exact_k);
    auto backend = make_backend<cuda_backend_t>();
    split_mix_generator_t generator(case_stream_key());
    std::size_t const points = test_run.settings.shape_points, clouds = 16;
    auto coordinates = make_vector<f32_t>(backend, clouds * points * 3);
    fill_random(generator, coordinates);
    std::vector<std::uint32_t> const offsets = back_to_back_offsets(clouds, points);
    nk_workspace_t pack_workspace {}, workspace {};
    if (!stats.expect_status(nk_shapes_pack_size_f32_cuda(offsets.data(), clouds, &pack_workspace))) return stats;
    backend.call(nk_wassersteinprocrustes_packed_workspace_f32_cuda, nk_size_t(points), nk_size_t(points), &workspace);
    if (!stats.expect_status(backend.synchronize())) return stats;
    // The verbs read the host block on the host, so it is pinned rather than managed
    nk::byte_t *pinned = nullptr;
    if (!stats.expect_true(cudaMallocHost(&pinned, pack_workspace.host.fastest_bytes) == cudaSuccess,
                           "cudaMallocHost failed"))
        return stats;
    std::unique_ptr<nk::byte_t, cudaError_t (*)(void *)> const host(pinned, cudaFreeHost);
    auto device = make_vector<nk::byte_t>(backend, pack_workspace.device.fastest_bytes),
         scratch = make_vector<nk::byte_t>(backend, workspace.device.fastest_bytes);
    auto distances = make_vector<f64_t>(backend, clouds * clouds);
    auto rotations = make_vector<f32_t>(backend, clouds * clouds * 9);
    nk_f64_t const limit = std::numeric_limits<nk_f64_t>::infinity();
    std::size_t const stride = clouds * sizeof(nk_f64_t);
    expect_warmed_calls_clean(stats, backend, "pack", [&] {
        backend.call(nk_shapes_pack_f32_cuda, coordinates.raw_values_data(), offsets.data(), clouds, host.get(),
                     device.data(), std::size_t(0), clouds);
    });
    expect_warmed_calls_clean(stats, backend, "rmsds", [&] {
        backend.call(nk_rmsds_packed_f32_cuda, host.get(), device.data(), host.get(), device.data(),
                     distances.raw_values_data(), stride, std::size_t(0), clouds);
    });
    expect_warmed_calls_clean(stats, backend, "hausdorffs", [&] {
        backend.call(nk_hausdorffs_packed_f32_cuda, host.get(), device.data(), host.get(), device.data(),
                     distances.raw_values_data(), stride, std::size_t(0), clouds, rotations.raw_values_data(), &limit);
    });
    expect_warmed_calls_clean(stats, backend, "wassersteinprocrustes", [&] {
        backend.call(nk_wassersteinprocrustes_packed_f32_cuda, host.get(), device.data(), host.get(), device.data(),
                     distances.raw_values_data(), stride, std::size_t(0), clouds, rotations.raw_values_data(),
                     static_cast<void *>(scratch.data()), workspace.device.fastest_bytes);
    });
    return stats;
}

void run_cross_cuda_cases() {
    auto const cuda = nk_cap_cuda_k;
    run_kernel_case("test_dots_warmed_calls<bf16_t>(nk_dots_packed_bf16_cuda)", test_dots_warmed_calls<bf16_t>, cuda,
                    nk_dots_pack_size_bf16_cuda, nk_dots_pack_bf16_cuda,
                    with_workspace(nk_dots_packed_bf16_cuda, nk_dots_packed_workspace_bf16_cuda),
                    with_workspace(nk_dots_symmetric_bf16_cuda, nk_dots_symmetric_workspace_bf16_cuda),
                    with_workspace(nk_angulars_packed_bf16_cuda, nk_angulars_packed_workspace_bf16_cuda));
    run_kernel_case(
        "test_attention_warmed_calls<bf16_t>(nk_attention_packed_bf16_cuda)", test_attention_warmed_calls<bf16_t>, cuda,
        nk_attention_pack_size_bf16_cuda, nk_attention_pack_bf16_cuda,
        with_workspace(nk_attention_packed_bf16_cuda, nk_attention_packed_workspace_bf16_cuda),
        nk_attention_append_bf16_cuda,
        with_workspace(nk_attention_packed_gradients_bf16_cuda, nk_attention_packed_gradients_workspace_bf16_cuda));
    run_kernel_case("nk_dots_packed_f64_cuda", test_dots_packed<f64_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_f64_cuda, nk_dots_packed_shape_f64_cuda, nk_dots_pack_f64_cuda,
                    with_workspace(nk_dots_packed_f64_cuda, nk_dots_packed_workspace_f64_cuda));
    run_kernel_case("test_dots_launch_contract<f64_t, cuda_backend_t>(nk_dots_packed_f64_cuda)",
                    test_dots_launch_contract<f64_t, cuda_backend_t>, cuda, nk_dots_pack_size_f64_cuda,
                    nk_dots_pack_f64_cuda, nk_dots_packed_f64_cuda, nk_dots_symmetric_f64_cuda);
    run_kernel_case("nk_dots_symmetric_f64_cuda", test_dots_symmetric<f64_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_f64_cuda, nk_dots_symmetric_workspace_f64_cuda));
    run_kernel_case("nk_dots_packed_f32_cuda", test_dots_packed<f32_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_f32_cuda, nk_dots_packed_shape_f32_cuda, nk_dots_pack_f32_cuda,
                    with_workspace(nk_dots_packed_f32_cuda, nk_dots_packed_workspace_f32_cuda),
                    nk_dots_pack_transposed_f32_cuda, nk_angulars_packed_f32_cuda);
    run_kernel_case("test_dots_launch_contract<f32_t, cuda_backend_t>(nk_dots_packed_f32_cuda)",
                    test_dots_launch_contract<f32_t, cuda_backend_t>, cuda, nk_dots_pack_size_f32_cuda,
                    nk_dots_pack_f32_cuda, nk_dots_packed_f32_cuda, nk_dots_symmetric_f32_cuda);
    run_kernel_case("nk_dots_symmetric_f32_cuda", test_dots_symmetric<f32_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_f32_cuda, nk_dots_symmetric_workspace_f32_cuda));
    run_kernel_case("nk_dots_packed_bf16_cuda", test_dots_packed<bf16_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_bf16_cuda, nk_dots_packed_shape_bf16_cuda, nk_dots_pack_bf16_cuda,
                    with_workspace(nk_dots_packed_bf16_cuda, nk_dots_packed_workspace_bf16_cuda),
                    nk_dots_pack_transposed_bf16_cuda, nk_angulars_packed_bf16_cuda);
    run_kernel_case("nk_dots_packed_gradients_bf16_cuda", test_dots_packed_gradients<bf16_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_packed_gradients_bf16_cuda, nk_dots_packed_gradients_workspace_bf16_cuda));
    run_kernel_case("test_dots_launch_contract<bf16_t, cuda_backend_t>(nk_dots_packed_bf16_cuda)",
                    test_dots_launch_contract<bf16_t, cuda_backend_t>, cuda, nk_dots_pack_size_bf16_cuda,
                    nk_dots_pack_bf16_cuda, nk_dots_packed_bf16_cuda, nk_dots_symmetric_bf16_cuda);
    run_kernel_case("nk_dots_symmetric_bf16_cuda", test_dots_symmetric<bf16_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_bf16_cuda, nk_dots_symmetric_workspace_bf16_cuda));
    run_kernel_case("nk_dots_packed_f16_cuda", test_dots_packed<f16_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_f16_cuda, nk_dots_packed_shape_f16_cuda, nk_dots_pack_f16_cuda,
                    with_workspace(nk_dots_packed_f16_cuda, nk_dots_packed_workspace_f16_cuda),
                    nk_dots_pack_transposed_f16_cuda, nk_angulars_packed_f16_cuda);
    run_kernel_case("nk_dots_packed_gradients_f16_cuda", test_dots_packed_gradients<f16_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_packed_gradients_f16_cuda, nk_dots_packed_gradients_workspace_f16_cuda));
    run_kernel_case("test_dots_launch_contract<f16_t, cuda_backend_t>(nk_dots_packed_f16_cuda)",
                    test_dots_launch_contract<f16_t, cuda_backend_t>, cuda, nk_dots_pack_size_f16_cuda,
                    nk_dots_pack_f16_cuda, nk_dots_packed_f16_cuda, nk_dots_symmetric_f16_cuda);
    run_kernel_case("nk_dots_symmetric_f16_cuda", test_dots_symmetric<f16_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_f16_cuda, nk_dots_symmetric_workspace_f16_cuda));
    run_kernel_case("nk_dots_packed_e5m2_cuda", test_dots_packed<e5m2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_e5m2_cuda, nk_dots_packed_shape_e5m2_cuda, nk_dots_pack_e5m2_cuda,
                    with_workspace(nk_dots_packed_e5m2_cuda, nk_dots_packed_workspace_e5m2_cuda));
    run_kernel_case("test_dots_launch_contract<e5m2_t, cuda_backend_t>(nk_dots_packed_e5m2_cuda)",
                    test_dots_launch_contract<e5m2_t, cuda_backend_t>, cuda, nk_dots_pack_size_e5m2_cuda,
                    nk_dots_pack_e5m2_cuda, nk_dots_packed_e5m2_cuda, nk_dots_symmetric_e5m2_cuda);
    run_kernel_case("nk_dots_symmetric_e5m2_cuda", test_dots_symmetric<e5m2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_e5m2_cuda, nk_dots_symmetric_workspace_e5m2_cuda));
    run_kernel_case("nk_dots_packed_e4m3_cuda", test_dots_packed<e4m3_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_e4m3_cuda, nk_dots_packed_shape_e4m3_cuda, nk_dots_pack_e4m3_cuda,
                    with_workspace(nk_dots_packed_e4m3_cuda, nk_dots_packed_workspace_e4m3_cuda));
    run_kernel_case("test_dots_launch_contract<e4m3_t, cuda_backend_t>(nk_dots_packed_e4m3_cuda)",
                    test_dots_launch_contract<e4m3_t, cuda_backend_t>, cuda, nk_dots_pack_size_e4m3_cuda,
                    nk_dots_pack_e4m3_cuda, nk_dots_packed_e4m3_cuda, nk_dots_symmetric_e4m3_cuda);
    run_kernel_case("nk_dots_symmetric_e4m3_cuda", test_dots_symmetric<e4m3_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_e4m3_cuda, nk_dots_symmetric_workspace_e4m3_cuda));
    run_kernel_case("nk_dots_packed_e3m2_cuda", test_dots_packed<e3m2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_e3m2_cuda, nk_dots_packed_shape_e3m2_cuda, nk_dots_pack_e3m2_cuda,
                    with_workspace(nk_dots_packed_e3m2_cuda, nk_dots_packed_workspace_e3m2_cuda));
    run_kernel_case("test_dots_launch_contract<e3m2_t, cuda_backend_t>(nk_dots_packed_e3m2_cuda)",
                    test_dots_launch_contract<e3m2_t, cuda_backend_t>, cuda, nk_dots_pack_size_e3m2_cuda,
                    nk_dots_pack_e3m2_cuda, nk_dots_packed_e3m2_cuda, nk_dots_symmetric_e3m2_cuda);
    run_kernel_case("nk_dots_symmetric_e3m2_cuda", test_dots_symmetric<e3m2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_e3m2_cuda, nk_dots_symmetric_workspace_e3m2_cuda));
    run_kernel_case("nk_dots_packed_e2m3_cuda", test_dots_packed<e2m3_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_e2m3_cuda, nk_dots_packed_shape_e2m3_cuda, nk_dots_pack_e2m3_cuda,
                    with_workspace(nk_dots_packed_e2m3_cuda, nk_dots_packed_workspace_e2m3_cuda));
    run_kernel_case("test_dots_launch_contract<e2m3_t, cuda_backend_t>(nk_dots_packed_e2m3_cuda)",
                    test_dots_launch_contract<e2m3_t, cuda_backend_t>, cuda, nk_dots_pack_size_e2m3_cuda,
                    nk_dots_pack_e2m3_cuda, nk_dots_packed_e2m3_cuda, nk_dots_symmetric_e2m3_cuda);
    run_kernel_case("nk_dots_symmetric_e2m3_cuda", test_dots_symmetric<e2m3_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_e2m3_cuda, nk_dots_symmetric_workspace_e2m3_cuda));
    run_kernel_case("nk_dots_packed_e2m1_cuda", test_dots_packed<e2m1x2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_e2m1_cuda, nk_dots_packed_shape_e2m1_cuda, nk_dots_pack_e2m1_cuda,
                    with_workspace(nk_dots_packed_e2m1_cuda, nk_dots_packed_workspace_e2m1_cuda));
    run_kernel_case("test_dots_launch_contract<e2m1x2_t, cuda_backend_t>(nk_dots_packed_e2m1_cuda)",
                    test_dots_launch_contract<e2m1x2_t, cuda_backend_t>, cuda, nk_dots_pack_size_e2m1_cuda,
                    nk_dots_pack_e2m1_cuda, nk_dots_packed_e2m1_cuda, nk_dots_symmetric_e2m1_cuda);
    run_kernel_case("nk_dots_symmetric_e2m1_cuda", test_dots_symmetric<e2m1x2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_e2m1_cuda, nk_dots_symmetric_workspace_e2m1_cuda));
    run_kernel_case("nk_dots_packed_nvfp4_cuda", test_dots_packed<nvfp4_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_nvfp4_cuda, nk_dots_packed_shape_nvfp4_cuda, nk_dots_pack_nvfp4_cuda,
                    with_workspace(nk_dots_packed_nvfp4_cuda, nk_dots_packed_workspace_nvfp4_cuda));
    run_kernel_case("test_dots_packs_in_stream_order<nvfp4_t>(nk_dots_packed_nvfp4_cuda)",
                    test_dots_packs_in_stream_order<nvfp4_t>, cuda, nk_dots_pack_size_nvfp4_cuda,
                    nk_dots_packed_shape_nvfp4_cuda, nk_dots_pack_nvfp4_cuda,
                    with_workspace(nk_dots_packed_nvfp4_cuda, nk_dots_packed_workspace_nvfp4_cuda));
    run_kernel_case("test_dots_launch_contract<nvfp4_t, cuda_backend_t>(nk_dots_packed_nvfp4_cuda)",
                    test_dots_launch_contract<nvfp4_t, cuda_backend_t>, cuda, nk_dots_pack_size_nvfp4_cuda,
                    nk_dots_pack_nvfp4_cuda, nk_dots_packed_nvfp4_cuda, nk_dots_symmetric_nvfp4_cuda);
    run_kernel_case("nk_dots_symmetric_nvfp4_cuda", test_dots_symmetric<nvfp4_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_nvfp4_cuda, nk_dots_symmetric_workspace_nvfp4_cuda));
    run_kernel_case("nk_dots_packed_mxfp4_cuda", test_dots_packed<mxfp4_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_mxfp4_cuda, nk_dots_packed_shape_mxfp4_cuda, nk_dots_pack_mxfp4_cuda,
                    with_workspace(nk_dots_packed_mxfp4_cuda, nk_dots_packed_workspace_mxfp4_cuda));
    run_kernel_case("test_dots_launch_contract<mxfp4_t, cuda_backend_t>(nk_dots_packed_mxfp4_cuda)",
                    test_dots_launch_contract<mxfp4_t, cuda_backend_t>, cuda, nk_dots_pack_size_mxfp4_cuda,
                    nk_dots_pack_mxfp4_cuda, nk_dots_packed_mxfp4_cuda, nk_dots_symmetric_mxfp4_cuda);
    run_kernel_case("nk_dots_symmetric_mxfp4_cuda", test_dots_symmetric<mxfp4_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_mxfp4_cuda, nk_dots_symmetric_workspace_mxfp4_cuda));
    run_kernel_case("nk_dots_packed_mxfp8e4m3_cuda", test_dots_packed<mxfp8e4m3_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_mxfp8e4m3_cuda, nk_dots_packed_shape_mxfp8e4m3_cuda, nk_dots_pack_mxfp8e4m3_cuda,
                    with_workspace(nk_dots_packed_mxfp8e4m3_cuda, nk_dots_packed_workspace_mxfp8e4m3_cuda));
    run_kernel_case("nk_dots_packed_mxfp6e2m3_cuda", test_dots_packed<mxfp6e2m3_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_mxfp6e2m3_cuda, nk_dots_packed_shape_mxfp6e2m3_cuda, nk_dots_pack_mxfp6e2m3_cuda,
                    with_workspace(nk_dots_packed_mxfp6e2m3_cuda, nk_dots_packed_workspace_mxfp6e2m3_cuda));
    run_kernel_case("nk_dots_packed_mxfp6e3m2_cuda", test_dots_packed<mxfp6e3m2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_mxfp6e3m2_cuda, nk_dots_packed_shape_mxfp6e3m2_cuda, nk_dots_pack_mxfp6e3m2_cuda,
                    with_workspace(nk_dots_packed_mxfp6e3m2_cuda, nk_dots_packed_workspace_mxfp6e3m2_cuda));
    run_kernel_case("test_dots_launch_contract<mxfp8e4m3_t, cuda_backend_t>(nk_dots_packed_mxfp8e4m3_cuda)",
                    test_dots_launch_contract<mxfp8e4m3_t, cuda_backend_t>, cuda, nk_dots_pack_size_mxfp8e4m3_cuda,
                    nk_dots_pack_mxfp8e4m3_cuda, nk_dots_packed_mxfp8e4m3_cuda, nk_dots_symmetric_mxfp8e4m3_cuda);
    run_kernel_case("test_dots_launch_contract<mxfp6e2m3_t, cuda_backend_t>(nk_dots_packed_mxfp6e2m3_cuda)",
                    test_dots_launch_contract<mxfp6e2m3_t, cuda_backend_t>, cuda, nk_dots_pack_size_mxfp6e2m3_cuda,
                    nk_dots_pack_mxfp6e2m3_cuda, nk_dots_packed_mxfp6e2m3_cuda, nk_dots_symmetric_mxfp6e2m3_cuda);
    run_kernel_case("test_dots_launch_contract<mxfp6e3m2_t, cuda_backend_t>(nk_dots_packed_mxfp6e3m2_cuda)",
                    test_dots_launch_contract<mxfp6e3m2_t, cuda_backend_t>, cuda, nk_dots_pack_size_mxfp6e3m2_cuda,
                    nk_dots_pack_mxfp6e3m2_cuda, nk_dots_packed_mxfp6e3m2_cuda, nk_dots_symmetric_mxfp6e3m2_cuda);
    run_kernel_case("nk_dots_symmetric_mxfp8e4m3_cuda", test_dots_symmetric<mxfp8e4m3_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_mxfp8e4m3_cuda, nk_dots_symmetric_workspace_mxfp8e4m3_cuda));
    run_kernel_case("nk_dots_symmetric_mxfp6e2m3_cuda", test_dots_symmetric<mxfp6e2m3_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_mxfp6e2m3_cuda, nk_dots_symmetric_workspace_mxfp6e2m3_cuda));
    run_kernel_case("nk_dots_symmetric_mxfp6e3m2_cuda", test_dots_symmetric<mxfp6e3m2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_mxfp6e3m2_cuda, nk_dots_symmetric_workspace_mxfp6e3m2_cuda));
    run_kernel_case("nk_dots_packed_mxfp8e5m2_cuda", test_dots_packed<mxfp8e5m2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_mxfp8e5m2_cuda, nk_dots_packed_shape_mxfp8e5m2_cuda, nk_dots_pack_mxfp8e5m2_cuda,
                    with_workspace(nk_dots_packed_mxfp8e5m2_cuda, nk_dots_packed_workspace_mxfp8e5m2_cuda));
    run_kernel_case("test_dots_launch_contract<mxfp8e5m2_t, cuda_backend_t>(nk_dots_packed_mxfp8e5m2_cuda)",
                    test_dots_launch_contract<mxfp8e5m2_t, cuda_backend_t>, cuda, nk_dots_pack_size_mxfp8e5m2_cuda,
                    nk_dots_pack_mxfp8e5m2_cuda, nk_dots_packed_mxfp8e5m2_cuda, nk_dots_symmetric_mxfp8e5m2_cuda);
    run_kernel_case("nk_dots_symmetric_mxfp8e5m2_cuda", test_dots_symmetric<mxfp8e5m2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_mxfp8e5m2_cuda, nk_dots_symmetric_workspace_mxfp8e5m2_cuda));
    run_kernel_case("nk_dots_packed_i8_cuda", test_dots_packed<i8_t, cuda_backend_t>, cuda, nk_dots_pack_size_i8_cuda,
                    nk_dots_packed_shape_i8_cuda, nk_dots_pack_i8_cuda,
                    with_workspace(nk_dots_packed_i8_cuda, nk_dots_packed_workspace_i8_cuda));
    run_kernel_case("test_dots_launch_contract<i8_t, cuda_backend_t>(nk_dots_packed_i8_cuda)",
                    test_dots_launch_contract<i8_t, cuda_backend_t>, cuda, nk_dots_pack_size_i8_cuda,
                    nk_dots_pack_i8_cuda, nk_dots_packed_i8_cuda, nk_dots_symmetric_i8_cuda);
    run_kernel_case("nk_dots_symmetric_i8_cuda", test_dots_symmetric<i8_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_i8_cuda, nk_dots_symmetric_workspace_i8_cuda));
    run_kernel_case("nk_dots_packed_u8_cuda", test_dots_packed<u8_t, cuda_backend_t>, cuda, nk_dots_pack_size_u8_cuda,
                    nk_dots_packed_shape_u8_cuda, nk_dots_pack_u8_cuda,
                    with_workspace(nk_dots_packed_u8_cuda, nk_dots_packed_workspace_u8_cuda));
    run_kernel_case("test_dots_launch_contract<u8_t, cuda_backend_t>(nk_dots_packed_u8_cuda)",
                    test_dots_launch_contract<u8_t, cuda_backend_t>, cuda, nk_dots_pack_size_u8_cuda,
                    nk_dots_pack_u8_cuda, nk_dots_packed_u8_cuda, nk_dots_symmetric_u8_cuda);
    run_kernel_case("nk_dots_symmetric_u8_cuda", test_dots_symmetric<u8_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_u8_cuda, nk_dots_symmetric_workspace_u8_cuda));
    run_kernel_case("nk_dots_packed_i4_cuda", test_dots_packed<i4x2_t, cuda_backend_t>, cuda, nk_dots_pack_size_i4_cuda,
                    nk_dots_packed_shape_i4_cuda, nk_dots_pack_i4_cuda,
                    with_workspace(nk_dots_packed_i4_cuda, nk_dots_packed_workspace_i4_cuda));
    run_kernel_case("test_dots_launch_contract<i4x2_t, cuda_backend_t>(nk_dots_packed_i4_cuda)",
                    test_dots_launch_contract<i4x2_t, cuda_backend_t>, cuda, nk_dots_pack_size_i4_cuda,
                    nk_dots_pack_i4_cuda, nk_dots_packed_i4_cuda, nk_dots_symmetric_i4_cuda);
    run_kernel_case("nk_dots_symmetric_i4_cuda", test_dots_symmetric<i4x2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_i4_cuda, nk_dots_symmetric_workspace_i4_cuda));
    run_kernel_case("nk_dots_packed_u4_cuda", test_dots_packed<u4x2_t, cuda_backend_t>, cuda, nk_dots_pack_size_u4_cuda,
                    nk_dots_packed_shape_u4_cuda, nk_dots_pack_u4_cuda,
                    with_workspace(nk_dots_packed_u4_cuda, nk_dots_packed_workspace_u4_cuda));
    run_kernel_case("test_dots_launch_contract<u4x2_t, cuda_backend_t>(nk_dots_packed_u4_cuda)",
                    test_dots_launch_contract<u4x2_t, cuda_backend_t>, cuda, nk_dots_pack_size_u4_cuda,
                    nk_dots_pack_u4_cuda, nk_dots_packed_u4_cuda, nk_dots_symmetric_u4_cuda);
    run_kernel_case("nk_dots_symmetric_u4_cuda", test_dots_symmetric<u4x2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_dots_symmetric_u4_cuda, nk_dots_symmetric_workspace_u4_cuda));
    run_kernel_case("nk_angulars_packed_f64_cuda", test_angulars_packed<f64_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_f64_cuda, nk_dots_pack_f64_cuda,
                    with_workspace(nk_angulars_packed_f64_cuda, nk_angulars_packed_workspace_f64_cuda));
    run_kernel_case("nk_angulars_symmetric_f64_cuda", test_angulars_symmetric<f64_t, cuda_backend_t>, cuda,
                    with_workspace(nk_angulars_symmetric_f64_cuda, nk_angulars_symmetric_workspace_f64_cuda));
    run_kernel_case("nk_euclideans_packed_f64_cuda", test_euclideans_packed<f64_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_f64_cuda, nk_dots_pack_f64_cuda,
                    with_workspace(nk_euclideans_packed_f64_cuda, nk_euclideans_packed_workspace_f64_cuda));
    run_kernel_case("nk_euclideans_symmetric_f64_cuda", test_euclideans_symmetric<f64_t, cuda_backend_t>, cuda,
                    with_workspace(nk_euclideans_symmetric_f64_cuda, nk_euclideans_symmetric_workspace_f64_cuda));
    run_kernel_case("nk_angulars_packed_f32_cuda", test_angulars_packed<f32_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_f32_cuda, nk_dots_pack_f32_cuda,
                    with_workspace(nk_angulars_packed_f32_cuda, nk_angulars_packed_workspace_f32_cuda));
    run_kernel_case("nk_angulars_symmetric_f32_cuda", test_angulars_symmetric<f32_t, cuda_backend_t>, cuda,
                    with_workspace(nk_angulars_symmetric_f32_cuda, nk_angulars_symmetric_workspace_f32_cuda));
    run_kernel_case("nk_euclideans_packed_f32_cuda", test_euclideans_packed<f32_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_f32_cuda, nk_dots_pack_f32_cuda,
                    with_workspace(nk_euclideans_packed_f32_cuda, nk_euclideans_packed_workspace_f32_cuda));
    run_kernel_case("nk_euclideans_symmetric_f32_cuda", test_euclideans_symmetric<f32_t, cuda_backend_t>, cuda,
                    with_workspace(nk_euclideans_symmetric_f32_cuda, nk_euclideans_symmetric_workspace_f32_cuda));
    run_kernel_case("nk_angulars_packed_bf16_cuda", test_angulars_packed<bf16_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_bf16_cuda, nk_dots_pack_bf16_cuda,
                    with_workspace(nk_angulars_packed_bf16_cuda, nk_angulars_packed_workspace_bf16_cuda));
    run_kernel_case("nk_angulars_symmetric_bf16_cuda", test_angulars_symmetric<bf16_t, cuda_backend_t>, cuda,
                    with_workspace(nk_angulars_symmetric_bf16_cuda, nk_angulars_symmetric_workspace_bf16_cuda));
    run_kernel_case("nk_euclideans_packed_bf16_cuda", test_euclideans_packed<bf16_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_bf16_cuda, nk_dots_pack_bf16_cuda,
                    with_workspace(nk_euclideans_packed_bf16_cuda, nk_euclideans_packed_workspace_bf16_cuda));
    run_kernel_case("nk_euclideans_symmetric_bf16_cuda", test_euclideans_symmetric<bf16_t, cuda_backend_t>, cuda,
                    with_workspace(nk_euclideans_symmetric_bf16_cuda, nk_euclideans_symmetric_workspace_bf16_cuda));
    run_kernel_case("nk_angulars_packed_f16_cuda", test_angulars_packed<f16_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_f16_cuda, nk_dots_pack_f16_cuda,
                    with_workspace(nk_angulars_packed_f16_cuda, nk_angulars_packed_workspace_f16_cuda));
    run_kernel_case("nk_angulars_symmetric_f16_cuda", test_angulars_symmetric<f16_t, cuda_backend_t>, cuda,
                    with_workspace(nk_angulars_symmetric_f16_cuda, nk_angulars_symmetric_workspace_f16_cuda));
    run_kernel_case("nk_euclideans_packed_f16_cuda", test_euclideans_packed<f16_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_f16_cuda, nk_dots_pack_f16_cuda,
                    with_workspace(nk_euclideans_packed_f16_cuda, nk_euclideans_packed_workspace_f16_cuda));
    run_kernel_case("nk_euclideans_symmetric_f16_cuda", test_euclideans_symmetric<f16_t, cuda_backend_t>, cuda,
                    with_workspace(nk_euclideans_symmetric_f16_cuda, nk_euclideans_symmetric_workspace_f16_cuda));
    run_kernel_case("nk_angulars_packed_e5m2_cuda", test_angulars_packed<e5m2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_e5m2_cuda, nk_dots_pack_e5m2_cuda,
                    with_workspace(nk_angulars_packed_e5m2_cuda, nk_angulars_packed_workspace_e5m2_cuda));
    run_kernel_case("nk_angulars_symmetric_e5m2_cuda", test_angulars_symmetric<e5m2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_angulars_symmetric_e5m2_cuda, nk_angulars_symmetric_workspace_e5m2_cuda));
    run_kernel_case("nk_euclideans_packed_e5m2_cuda", test_euclideans_packed<e5m2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_e5m2_cuda, nk_dots_pack_e5m2_cuda,
                    with_workspace(nk_euclideans_packed_e5m2_cuda, nk_euclideans_packed_workspace_e5m2_cuda));
    run_kernel_case("nk_euclideans_symmetric_e5m2_cuda", test_euclideans_symmetric<e5m2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_euclideans_symmetric_e5m2_cuda, nk_euclideans_symmetric_workspace_e5m2_cuda));
    run_kernel_case("nk_angulars_packed_e4m3_cuda", test_angulars_packed<e4m3_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_e4m3_cuda, nk_dots_pack_e4m3_cuda,
                    with_workspace(nk_angulars_packed_e4m3_cuda, nk_angulars_packed_workspace_e4m3_cuda));
    run_kernel_case("nk_angulars_symmetric_e4m3_cuda", test_angulars_symmetric<e4m3_t, cuda_backend_t>, cuda,
                    with_workspace(nk_angulars_symmetric_e4m3_cuda, nk_angulars_symmetric_workspace_e4m3_cuda));
    run_kernel_case("nk_euclideans_packed_e4m3_cuda", test_euclideans_packed<e4m3_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_e4m3_cuda, nk_dots_pack_e4m3_cuda,
                    with_workspace(nk_euclideans_packed_e4m3_cuda, nk_euclideans_packed_workspace_e4m3_cuda));
    run_kernel_case("nk_euclideans_symmetric_e4m3_cuda", test_euclideans_symmetric<e4m3_t, cuda_backend_t>, cuda,
                    with_workspace(nk_euclideans_symmetric_e4m3_cuda, nk_euclideans_symmetric_workspace_e4m3_cuda));
    run_kernel_case("nk_angulars_packed_e3m2_cuda", test_angulars_packed<e3m2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_e3m2_cuda, nk_dots_pack_e3m2_cuda,
                    with_workspace(nk_angulars_packed_e3m2_cuda, nk_angulars_packed_workspace_e3m2_cuda));
    run_kernel_case("nk_angulars_symmetric_e3m2_cuda", test_angulars_symmetric<e3m2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_angulars_symmetric_e3m2_cuda, nk_angulars_symmetric_workspace_e3m2_cuda));
    run_kernel_case("nk_euclideans_packed_e3m2_cuda", test_euclideans_packed<e3m2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_e3m2_cuda, nk_dots_pack_e3m2_cuda,
                    with_workspace(nk_euclideans_packed_e3m2_cuda, nk_euclideans_packed_workspace_e3m2_cuda));
    run_kernel_case("nk_euclideans_symmetric_e3m2_cuda", test_euclideans_symmetric<e3m2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_euclideans_symmetric_e3m2_cuda, nk_euclideans_symmetric_workspace_e3m2_cuda));
    run_kernel_case("nk_angulars_packed_e2m3_cuda", test_angulars_packed<e2m3_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_e2m3_cuda, nk_dots_pack_e2m3_cuda,
                    with_workspace(nk_angulars_packed_e2m3_cuda, nk_angulars_packed_workspace_e2m3_cuda));
    run_kernel_case("nk_angulars_symmetric_e2m3_cuda", test_angulars_symmetric<e2m3_t, cuda_backend_t>, cuda,
                    with_workspace(nk_angulars_symmetric_e2m3_cuda, nk_angulars_symmetric_workspace_e2m3_cuda));
    run_kernel_case("nk_euclideans_packed_e2m3_cuda", test_euclideans_packed<e2m3_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_e2m3_cuda, nk_dots_pack_e2m3_cuda,
                    with_workspace(nk_euclideans_packed_e2m3_cuda, nk_euclideans_packed_workspace_e2m3_cuda));
    run_kernel_case("nk_euclideans_symmetric_e2m3_cuda", test_euclideans_symmetric<e2m3_t, cuda_backend_t>, cuda,
                    with_workspace(nk_euclideans_symmetric_e2m3_cuda, nk_euclideans_symmetric_workspace_e2m3_cuda));
    run_kernel_case("nk_angulars_packed_e2m1_cuda", test_angulars_packed<e2m1x2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_e2m1_cuda, nk_dots_pack_e2m1_cuda,
                    with_workspace(nk_angulars_packed_e2m1_cuda, nk_angulars_packed_workspace_e2m1_cuda));
    run_kernel_case("nk_angulars_symmetric_e2m1_cuda", test_angulars_symmetric<e2m1x2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_angulars_symmetric_e2m1_cuda, nk_angulars_symmetric_workspace_e2m1_cuda));
    run_kernel_case("nk_euclideans_packed_e2m1_cuda", test_euclideans_packed<e2m1x2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_e2m1_cuda, nk_dots_pack_e2m1_cuda,
                    with_workspace(nk_euclideans_packed_e2m1_cuda, nk_euclideans_packed_workspace_e2m1_cuda));
    run_kernel_case("nk_euclideans_symmetric_e2m1_cuda", test_euclideans_symmetric<e2m1x2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_euclideans_symmetric_e2m1_cuda, nk_euclideans_symmetric_workspace_e2m1_cuda));
    run_kernel_case("nk_angulars_packed_nvfp4_cuda", test_angulars_packed<nvfp4_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_nvfp4_cuda, nk_dots_pack_nvfp4_cuda,
                    with_workspace(nk_angulars_packed_nvfp4_cuda, nk_angulars_packed_workspace_nvfp4_cuda));
    run_kernel_case("nk_angulars_symmetric_nvfp4_cuda", test_angulars_symmetric<nvfp4_t, cuda_backend_t>, cuda,
                    with_workspace(nk_angulars_symmetric_nvfp4_cuda, nk_angulars_symmetric_workspace_nvfp4_cuda));
    run_kernel_case("nk_euclideans_packed_nvfp4_cuda", test_euclideans_packed<nvfp4_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_nvfp4_cuda, nk_dots_pack_nvfp4_cuda,
                    with_workspace(nk_euclideans_packed_nvfp4_cuda, nk_euclideans_packed_workspace_nvfp4_cuda));
    run_kernel_case("nk_euclideans_symmetric_nvfp4_cuda", test_euclideans_symmetric<nvfp4_t, cuda_backend_t>, cuda,
                    with_workspace(nk_euclideans_symmetric_nvfp4_cuda, nk_euclideans_symmetric_workspace_nvfp4_cuda));
    run_kernel_case("nk_angulars_packed_mxfp4_cuda", test_angulars_packed<mxfp4_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_mxfp4_cuda, nk_dots_pack_mxfp4_cuda,
                    with_workspace(nk_angulars_packed_mxfp4_cuda, nk_angulars_packed_workspace_mxfp4_cuda));
    run_kernel_case("nk_angulars_symmetric_mxfp4_cuda", test_angulars_symmetric<mxfp4_t, cuda_backend_t>, cuda,
                    with_workspace(nk_angulars_symmetric_mxfp4_cuda, nk_angulars_symmetric_workspace_mxfp4_cuda));
    run_kernel_case("nk_euclideans_packed_mxfp4_cuda", test_euclideans_packed<mxfp4_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_mxfp4_cuda, nk_dots_pack_mxfp4_cuda,
                    with_workspace(nk_euclideans_packed_mxfp4_cuda, nk_euclideans_packed_workspace_mxfp4_cuda));
    run_kernel_case("nk_euclideans_symmetric_mxfp4_cuda", test_euclideans_symmetric<mxfp4_t, cuda_backend_t>, cuda,
                    with_workspace(nk_euclideans_symmetric_mxfp4_cuda, nk_euclideans_symmetric_workspace_mxfp4_cuda));
    run_kernel_case("nk_angulars_packed_mxfp8e4m3_cuda", test_angulars_packed<mxfp8e4m3_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_mxfp8e4m3_cuda, nk_dots_pack_mxfp8e4m3_cuda,
                    with_workspace(nk_angulars_packed_mxfp8e4m3_cuda, nk_angulars_packed_workspace_mxfp8e4m3_cuda));
    run_kernel_case("nk_angulars_packed_mxfp6e2m3_cuda", test_angulars_packed<mxfp6e2m3_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_mxfp6e2m3_cuda, nk_dots_pack_mxfp6e2m3_cuda,
                    with_workspace(nk_angulars_packed_mxfp6e2m3_cuda, nk_angulars_packed_workspace_mxfp6e2m3_cuda));
    run_kernel_case("nk_angulars_packed_mxfp6e3m2_cuda", test_angulars_packed<mxfp6e3m2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_mxfp6e3m2_cuda, nk_dots_pack_mxfp6e3m2_cuda,
                    with_workspace(nk_angulars_packed_mxfp6e3m2_cuda, nk_angulars_packed_workspace_mxfp6e3m2_cuda));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp8e4m3_cuda", test_angulars_symmetric<mxfp8e4m3_t, cuda_backend_t>, cuda,
        with_workspace(nk_angulars_symmetric_mxfp8e4m3_cuda, nk_angulars_symmetric_workspace_mxfp8e4m3_cuda));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp6e2m3_cuda", test_angulars_symmetric<mxfp6e2m3_t, cuda_backend_t>, cuda,
        with_workspace(nk_angulars_symmetric_mxfp6e2m3_cuda, nk_angulars_symmetric_workspace_mxfp6e2m3_cuda));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp6e3m2_cuda", test_angulars_symmetric<mxfp6e3m2_t, cuda_backend_t>, cuda,
        with_workspace(nk_angulars_symmetric_mxfp6e3m2_cuda, nk_angulars_symmetric_workspace_mxfp6e3m2_cuda));
    run_kernel_case("nk_euclideans_packed_mxfp8e4m3_cuda", test_euclideans_packed<mxfp8e4m3_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_mxfp8e4m3_cuda, nk_dots_pack_mxfp8e4m3_cuda,
                    with_workspace(nk_euclideans_packed_mxfp8e4m3_cuda, nk_euclideans_packed_workspace_mxfp8e4m3_cuda));
    run_kernel_case("nk_euclideans_packed_mxfp6e2m3_cuda", test_euclideans_packed<mxfp6e2m3_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_mxfp6e2m3_cuda, nk_dots_pack_mxfp6e2m3_cuda,
                    with_workspace(nk_euclideans_packed_mxfp6e2m3_cuda, nk_euclideans_packed_workspace_mxfp6e2m3_cuda));
    run_kernel_case("nk_euclideans_packed_mxfp6e3m2_cuda", test_euclideans_packed<mxfp6e3m2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_mxfp6e3m2_cuda, nk_dots_pack_mxfp6e3m2_cuda,
                    with_workspace(nk_euclideans_packed_mxfp6e3m2_cuda, nk_euclideans_packed_workspace_mxfp6e3m2_cuda));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp8e4m3_cuda", test_euclideans_symmetric<mxfp8e4m3_t, cuda_backend_t>, cuda,
        with_workspace(nk_euclideans_symmetric_mxfp8e4m3_cuda, nk_euclideans_symmetric_workspace_mxfp8e4m3_cuda));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp6e2m3_cuda", test_euclideans_symmetric<mxfp6e2m3_t, cuda_backend_t>, cuda,
        with_workspace(nk_euclideans_symmetric_mxfp6e2m3_cuda, nk_euclideans_symmetric_workspace_mxfp6e2m3_cuda));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp6e3m2_cuda", test_euclideans_symmetric<mxfp6e3m2_t, cuda_backend_t>, cuda,
        with_workspace(nk_euclideans_symmetric_mxfp6e3m2_cuda, nk_euclideans_symmetric_workspace_mxfp6e3m2_cuda));
    run_kernel_case("nk_angulars_packed_mxfp8e5m2_cuda", test_angulars_packed<mxfp8e5m2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_mxfp8e5m2_cuda, nk_dots_pack_mxfp8e5m2_cuda,
                    with_workspace(nk_angulars_packed_mxfp8e5m2_cuda, nk_angulars_packed_workspace_mxfp8e5m2_cuda));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp8e5m2_cuda", test_angulars_symmetric<mxfp8e5m2_t, cuda_backend_t>, cuda,
        with_workspace(nk_angulars_symmetric_mxfp8e5m2_cuda, nk_angulars_symmetric_workspace_mxfp8e5m2_cuda));
    run_kernel_case("nk_euclideans_packed_mxfp8e5m2_cuda", test_euclideans_packed<mxfp8e5m2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_mxfp8e5m2_cuda, nk_dots_pack_mxfp8e5m2_cuda,
                    with_workspace(nk_euclideans_packed_mxfp8e5m2_cuda, nk_euclideans_packed_workspace_mxfp8e5m2_cuda));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp8e5m2_cuda", test_euclideans_symmetric<mxfp8e5m2_t, cuda_backend_t>, cuda,
        with_workspace(nk_euclideans_symmetric_mxfp8e5m2_cuda, nk_euclideans_symmetric_workspace_mxfp8e5m2_cuda));
    run_kernel_case("nk_angulars_packed_i8_cuda", test_angulars_packed<i8_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_i8_cuda, nk_dots_pack_i8_cuda,
                    with_workspace(nk_angulars_packed_i8_cuda, nk_angulars_packed_workspace_i8_cuda));
    run_kernel_case("nk_angulars_symmetric_i8_cuda", test_angulars_symmetric<i8_t, cuda_backend_t>, cuda,
                    with_workspace(nk_angulars_symmetric_i8_cuda, nk_angulars_symmetric_workspace_i8_cuda));
    run_kernel_case("nk_euclideans_packed_i8_cuda", test_euclideans_packed<i8_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_i8_cuda, nk_dots_pack_i8_cuda,
                    with_workspace(nk_euclideans_packed_i8_cuda, nk_euclideans_packed_workspace_i8_cuda));
    run_kernel_case("nk_euclideans_symmetric_i8_cuda", test_euclideans_symmetric<i8_t, cuda_backend_t>, cuda,
                    with_workspace(nk_euclideans_symmetric_i8_cuda, nk_euclideans_symmetric_workspace_i8_cuda));
    run_kernel_case("nk_angulars_packed_u8_cuda", test_angulars_packed<u8_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_u8_cuda, nk_dots_pack_u8_cuda,
                    with_workspace(nk_angulars_packed_u8_cuda, nk_angulars_packed_workspace_u8_cuda));
    run_kernel_case("nk_angulars_symmetric_u8_cuda", test_angulars_symmetric<u8_t, cuda_backend_t>, cuda,
                    with_workspace(nk_angulars_symmetric_u8_cuda, nk_angulars_symmetric_workspace_u8_cuda));
    run_kernel_case("nk_euclideans_packed_u8_cuda", test_euclideans_packed<u8_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_u8_cuda, nk_dots_pack_u8_cuda,
                    with_workspace(nk_euclideans_packed_u8_cuda, nk_euclideans_packed_workspace_u8_cuda));
    run_kernel_case("nk_euclideans_symmetric_u8_cuda", test_euclideans_symmetric<u8_t, cuda_backend_t>, cuda,
                    with_workspace(nk_euclideans_symmetric_u8_cuda, nk_euclideans_symmetric_workspace_u8_cuda));
    run_kernel_case("nk_angulars_packed_i4_cuda", test_angulars_packed<i4x2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_i4_cuda, nk_dots_pack_i4_cuda,
                    with_workspace(nk_angulars_packed_i4_cuda, nk_angulars_packed_workspace_i4_cuda));
    run_kernel_case("nk_angulars_symmetric_i4_cuda", test_angulars_symmetric<i4x2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_angulars_symmetric_i4_cuda, nk_angulars_symmetric_workspace_i4_cuda));
    run_kernel_case("nk_euclideans_packed_i4_cuda", test_euclideans_packed<i4x2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_i4_cuda, nk_dots_pack_i4_cuda,
                    with_workspace(nk_euclideans_packed_i4_cuda, nk_euclideans_packed_workspace_i4_cuda));
    run_kernel_case("nk_euclideans_symmetric_i4_cuda", test_euclideans_symmetric<i4x2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_euclideans_symmetric_i4_cuda, nk_euclideans_symmetric_workspace_i4_cuda));
    run_kernel_case("nk_angulars_packed_u4_cuda", test_angulars_packed<u4x2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_u4_cuda, nk_dots_pack_u4_cuda,
                    with_workspace(nk_angulars_packed_u4_cuda, nk_angulars_packed_workspace_u4_cuda));
    run_kernel_case("nk_angulars_symmetric_u4_cuda", test_angulars_symmetric<u4x2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_angulars_symmetric_u4_cuda, nk_angulars_symmetric_workspace_u4_cuda));
    run_kernel_case("nk_euclideans_packed_u4_cuda", test_euclideans_packed<u4x2_t, cuda_backend_t>, cuda,
                    nk_dots_pack_size_u4_cuda, nk_dots_pack_u4_cuda,
                    with_workspace(nk_euclideans_packed_u4_cuda, nk_euclideans_packed_workspace_u4_cuda));
    run_kernel_case("nk_euclideans_symmetric_u4_cuda", test_euclideans_symmetric<u4x2_t, cuda_backend_t>, cuda,
                    with_workspace(nk_euclideans_symmetric_u4_cuda, nk_euclideans_symmetric_workspace_u4_cuda));
    run_kernel_case("nk_attention_append_bf16_cuda", test_attention_append<bf16_t, cuda_backend_t>, cuda,
                    nk_attention_pack_size_bf16_cuda, nk_attention_packed_shape_bf16_cuda, nk_attention_pack_bf16_cuda,
                    nk_attention_append_bf16_cuda);
    run_kernel_case("nk_attention_append_e4m3_cuda", test_attention_append<e4m3_t, cuda_backend_t>, cuda,
                    nk_attention_pack_size_e4m3_cuda, nk_attention_packed_shape_e4m3_cuda, nk_attention_pack_e4m3_cuda,
                    nk_attention_append_e4m3_cuda);
    run_kernel_case("nk_attention_append_nvfp4_cuda", test_attention_append<nvfp4_t, cuda_backend_t>, cuda,
                    nk_attention_pack_size_nvfp4_cuda, nk_attention_packed_shape_nvfp4_cuda,
                    nk_attention_pack_nvfp4_cuda, nk_attention_append_nvfp4_cuda);
    run_kernel_case("nk_attention_append_mxfp4_cuda", test_attention_append<mxfp4_t, cuda_backend_t>, cuda,
                    nk_attention_pack_size_mxfp4_cuda, nk_attention_packed_shape_mxfp4_cuda,
                    nk_attention_pack_mxfp4_cuda, nk_attention_append_mxfp4_cuda);
    run_kernel_case("nk_attention_append_mxfp6e2m3_cuda", test_attention_append<mxfp6e2m3_t, cuda_backend_t>, cuda,
                    nk_attention_pack_size_mxfp6e2m3_cuda, nk_attention_packed_shape_mxfp6e2m3_cuda,
                    nk_attention_pack_mxfp6e2m3_cuda, nk_attention_append_mxfp6e2m3_cuda);
    run_kernel_case("nk_attention_append_mxfp6e3m2_cuda", test_attention_append<mxfp6e3m2_t, cuda_backend_t>, cuda,
                    nk_attention_pack_size_mxfp6e3m2_cuda, nk_attention_packed_shape_mxfp6e3m2_cuda,
                    nk_attention_pack_mxfp6e3m2_cuda, nk_attention_append_mxfp6e3m2_cuda);
    run_kernel_case("nk_attention_append_mxfp8e4m3_cuda", test_attention_append<mxfp8e4m3_t, cuda_backend_t>, cuda,
                    nk_attention_pack_size_mxfp8e4m3_cuda, nk_attention_packed_shape_mxfp8e4m3_cuda,
                    nk_attention_pack_mxfp8e4m3_cuda, nk_attention_append_mxfp8e4m3_cuda);
    run_kernel_case("nk_attention_append_mxfp8e5m2_cuda", test_attention_append<mxfp8e5m2_t, cuda_backend_t>, cuda,
                    nk_attention_pack_size_mxfp8e5m2_cuda, nk_attention_packed_shape_mxfp8e5m2_cuda,
                    nk_attention_pack_mxfp8e5m2_cuda, nk_attention_append_mxfp8e5m2_cuda);
    run_kernel_case("nk_attention_append_f16_cuda", test_attention_append<f16_t, cuda_backend_t>, cuda,
                    nk_attention_pack_size_f16_cuda, nk_attention_packed_shape_f16_cuda, nk_attention_pack_f16_cuda,
                    nk_attention_append_f16_cuda);
    run_kernel_case("nk_attention_append_i8_cuda", test_attention_append<i8_t, cuda_backend_t>, cuda,
                    nk_attention_pack_size_i8_cuda, nk_attention_packed_shape_i8_cuda, nk_attention_pack_i8_cuda,
                    nk_attention_append_i8_cuda);
    run_kernel_case("nk_attention_packed_bf16_cuda",
                    test_attention_packed<bf16_t, cuda_backend_t, attention_weights_t::bits_8_k>, cuda,
                    nk_attention_pack_size_bf16_cuda, nk_attention_pack_bf16_cuda,
                    with_workspace(nk_attention_packed_bf16_cuda, nk_attention_packed_workspace_bf16_cuda));
    run_kernel_case("test_attention_packs_in_stream_order<bf16_t>(nk_attention_packed_bf16_cuda)",
                    test_attention_packs_in_stream_order<bf16_t>, cuda, nk_attention_pack_size_bf16_cuda,
                    nk_attention_pack_bf16_cuda, nk_attention_packed_bf16_cuda);
    run_kernel_case("nk_attention_packed_f16_cuda",
                    test_attention_packed<f16_t, cuda_backend_t, attention_weights_t::bits_11_k>, cuda,
                    nk_attention_pack_size_f16_cuda, nk_attention_pack_f16_cuda,
                    with_workspace(nk_attention_packed_f16_cuda, nk_attention_packed_workspace_f16_cuda));
    run_kernel_case("nk_attention_packed_e4m3_cuda",
                    test_attention_packed<e4m3_t, cuda_backend_t, attention_weights_t::bits_11_k>, cuda,
                    nk_attention_pack_size_e4m3_cuda, nk_attention_pack_e4m3_cuda,
                    with_workspace(nk_attention_packed_e4m3_cuda, nk_attention_packed_workspace_e4m3_cuda));
    run_kernel_case("nk_attention_packed_nvfp4_cuda", test_attention_packed<nvfp4_t, cuda_backend_t>, cuda,
                    nk_attention_pack_size_nvfp4_cuda, nk_attention_pack_nvfp4_cuda,
                    with_workspace(nk_attention_packed_nvfp4_cuda, nk_attention_packed_workspace_nvfp4_cuda));
    run_kernel_case("nk_attention_packed_mxfp4_cuda", test_attention_packed<mxfp4_t, cuda_backend_t>, cuda,
                    nk_attention_pack_size_mxfp4_cuda, nk_attention_pack_mxfp4_cuda,
                    with_workspace(nk_attention_packed_mxfp4_cuda, nk_attention_packed_workspace_mxfp4_cuda));
    run_kernel_case("nk_attention_packed_mxfp6e2m3_cuda", test_attention_packed<mxfp6e2m3_t, cuda_backend_t>, cuda,
                    nk_attention_pack_size_mxfp6e2m3_cuda, nk_attention_pack_mxfp6e2m3_cuda,
                    with_workspace(nk_attention_packed_mxfp6e2m3_cuda, nk_attention_packed_workspace_mxfp6e2m3_cuda));
    run_kernel_case("nk_attention_packed_mxfp6e3m2_cuda", test_attention_packed<mxfp6e3m2_t, cuda_backend_t>, cuda,
                    nk_attention_pack_size_mxfp6e3m2_cuda, nk_attention_pack_mxfp6e3m2_cuda,
                    with_workspace(nk_attention_packed_mxfp6e3m2_cuda, nk_attention_packed_workspace_mxfp6e3m2_cuda));
    run_kernel_case("nk_attention_packed_mxfp8e4m3_cuda", test_attention_packed<mxfp8e4m3_t, cuda_backend_t>, cuda,
                    nk_attention_pack_size_mxfp8e4m3_cuda, nk_attention_pack_mxfp8e4m3_cuda,
                    with_workspace(nk_attention_packed_mxfp8e4m3_cuda, nk_attention_packed_workspace_mxfp8e4m3_cuda));
    run_kernel_case("nk_attention_packed_mxfp8e5m2_cuda", test_attention_packed<mxfp8e5m2_t, cuda_backend_t>, cuda,
                    nk_attention_pack_size_mxfp8e5m2_cuda, nk_attention_pack_mxfp8e5m2_cuda,
                    with_workspace(nk_attention_packed_mxfp8e5m2_cuda, nk_attention_packed_workspace_mxfp8e5m2_cuda));
    run_kernel_case("nk_attention_packed_i8_cuda",
                    test_attention_packed<i8_t, cuda_backend_t, attention_weights_t::bits_8_k>, cuda,
                    nk_attention_pack_size_i8_cuda, nk_attention_pack_i8_cuda,
                    with_workspace(nk_attention_packed_i8_cuda, nk_attention_packed_workspace_i8_cuda));
    run_kernel_case(
        "nk_attention_packed_gradients_bf16_cuda", test_attention_packed_gradients<bf16_t, cuda_backend_t>, cuda,
        nk_attention_pack_size_bf16_cuda, nk_attention_pack_bf16_cuda,
        with_workspace(nk_attention_packed_gradients_bf16_cuda, nk_attention_packed_gradients_workspace_bf16_cuda));
    run_kernel_case("nk_attention_rope_f32_cuda", test_attention_rope<f32_t, cuda_backend_t>, cuda,
                    nk_attention_rope_f32_cuda);
    run_kernel_case("nk_attention_rope_bf16_cuda", test_attention_rope<bf16_t, cuda_backend_t>, cuda,
                    nk_attention_rope_bf16_cuda);
    run_kernel_case("nk_attention_rope_e4m3_cuda", test_attention_rope<e4m3_t, cuda_backend_t>, cuda,
                    nk_attention_rope_e4m3_cuda);
    run_kernel_case(
        "nk_wassersteinprocrustes_packed_f32_cuda",
        test_transport_packed<f32_t, nk_kernel_wassersteinprocrustes_packed_k, cuda_backend_t, device_pack_f32_cuda>,
        cuda, nk_wassersteinprocrustes_packed_workspace_f32_cuda, nk_wassersteinprocrustes_packed_f32_cuda);
    run_kernel_case(
        "nk_wassersteinprocrustes_packed_f16_cuda",
        test_transport_packed<f16_t, nk_kernel_wassersteinprocrustes_packed_k, cuda_backend_t, device_pack_f16_cuda>,
        cuda, nk_wassersteinprocrustes_packed_workspace_f16_cuda, nk_wassersteinprocrustes_packed_f16_cuda);
    run_kernel_case("test_transport_concurrent<f32_t, cuda_backend_t>(nk_wassersteinprocrustes_packed_f32_cuda)",
                    test_transport_concurrent<f32_t, cuda_backend_t>, cuda,
                    nk_wassersteinprocrustes_packed_workspace_f32_cuda, nk_wassersteinprocrustes_packed_f32_cuda);
    run_kernel_case(
        "nk_gromovwassersteins_packed_f32_cuda",
        test_transport_packed<f32_t, nk_kernel_gromovwassersteins_packed_k, cuda_backend_t, device_pack_f32_cuda>, cuda,
        nk_gromovwassersteins_packed_workspace_f32_cuda, nk_gromovwassersteins_packed_f32_cuda);
    run_kernel_case(
        "nk_gromovwassersteins_packed_f16_cuda",
        test_transport_packed<f16_t, nk_kernel_gromovwassersteins_packed_k, cuda_backend_t, device_pack_f16_cuda>, cuda,
        nk_gromovwassersteins_packed_workspace_f16_cuda, nk_gromovwassersteins_packed_f16_cuda);
    run_kernel_case("nk_rmsds_packed_f16_cuda", test_rmsds_packed<f16_t, cuda_backend_t, device_pack_f16_cuda>, cuda,
                    nk_rmsds_packed_f16_cuda);
    run_kernel_case("nk_hausdorffs_packed_f16_cuda",
                    test_shapes_flips<f16_t, nk_kernel_hausdorffs_packed_k, cuda_backend_t, device_pack_f16_cuda>, cuda,
                    nk_hausdorffs_packed_f16_cuda);
    run_kernel_case("nk_chamfers_packed_f16_cuda",
                    test_shapes_flips<f16_t, nk_kernel_chamfers_packed_k, cuda_backend_t, device_pack_f16_cuda>, cuda,
                    nk_chamfers_packed_f16_cuda);
    run_kernel_case("nk_rmsds_packed_f32_cuda", test_rmsds_packed<f32_t, cuda_backend_t, device_pack_f32_cuda>, cuda,
                    nk_rmsds_packed_f32_cuda);
    run_kernel_case("nk_hausdorffs_packed_f32_cuda",
                    test_shapes_flips<f32_t, nk_kernel_hausdorffs_packed_k, cuda_backend_t, device_pack_f32_cuda>, cuda,
                    nk_hausdorffs_packed_f32_cuda);
    run_kernel_case("nk_chamfers_packed_f32_cuda",
                    test_shapes_flips<f32_t, nk_kernel_chamfers_packed_k, cuda_backend_t, device_pack_f32_cuda>, cuda,
                    nk_chamfers_packed_f32_cuda);
    run_kernel_case("nk_rmsds_packed_f64_cuda", test_rmsds_packed<f64_t, cuda_backend_t>, cuda,
                    nk_rmsds_packed_f64_cuda);
    run_kernel_case("test_shapes_warmed_calls(nk_wassersteinprocrustes_packed_f32_cuda)", test_shapes_warmed_calls,
                    cuda);
    run_kernel_case("nk_shapes_pack_f64_cuda", test_shapes_pack_device<f64_t, cuda_backend_t>, cuda,
                    nk_shapes_pack_size_f64_cuda, nk_shapes_pack_f64_cuda, nk_shapes_pack_normalized_f64_cuda);
    run_kernel_case("nk_shapes_pack_f32_cuda", test_shapes_pack_device<f32_t, cuda_backend_t>, cuda,
                    nk_shapes_pack_size_f32_cuda, nk_shapes_pack_f32_cuda, nk_shapes_pack_normalized_f32_cuda);
    run_kernel_case("nk_shapes_pack_f16_cuda", test_shapes_pack_device<f16_t, cuda_backend_t>, cuda,
                    nk_shapes_pack_size_f16_cuda, nk_shapes_pack_f16_cuda, nk_shapes_pack_normalized_f16_cuda);
    run_kernel_case("test_shapes_rows<f32_t, cuda_backend_t>(nk_hausdorffs_packed_f32_cuda)",
                    test_shapes_rows<f32_t, nk_kernel_hausdorffs_packed_k, cuda_backend_t>, cuda, nullptr,
                    nk_hausdorffs_packed_f32_cuda);
    run_kernel_case("test_shapes_rows<f32_t, cuda_backend_t>(nk_wassersteinprocrustes_packed_f32_cuda)",
                    test_shapes_rows<f32_t, nk_kernel_wassersteinprocrustes_packed_k, cuda_backend_t>, cuda,
                    nk_wassersteinprocrustes_packed_workspace_f32_cuda, nk_wassersteinprocrustes_packed_f32_cuda);
    run_kernel_case("nk_alignment_f64_cuda", test_alignments_device<f64_t, cuda_backend_t>, cuda,
                    nk_alignment_workspace_f64_cuda, nk_alignment_f64_cuda, nk_warping_f64_cuda);
    run_kernel_case("nk_alignment_f32_cuda", test_alignments_device<f32_t, cuda_backend_t>, cuda,
                    nk_alignment_workspace_f32_cuda, nk_alignment_f32_cuda, nk_warping_f32_cuda);
    run_kernel_case("nk_superposition_f64_cuda", test_superposition_device<f64_t, cuda_backend_t>, cuda,
                    nk_superposition_f64_cuda);
    run_kernel_case("nk_superposition_f32_cuda", test_superposition_device<f32_t, cuda_backend_t>, cuda,
                    nk_superposition_f32_cuda);
    run_kernel_case("nk_warpingprocrustes_packed_f32_cuda", test_warpingprocrustes_device<f32_t, cuda_backend_t>, cuda,
                    warpingprocrustes_batched<nk_warpingprocrustes_packed_workspace_f32_cuda,
                                              nk_warpingprocrustes_packed_f32_cuda>);
    run_kernel_case("nk_warpingprocrustes_packed_f16_cuda", test_warpingprocrustes_device<f16_t, cuda_backend_t>, cuda,
                    warpingprocrustes_batched<nk_warpingprocrustes_packed_workspace_f16_cuda,
                                              nk_warpingprocrustes_packed_f16_cuda>);
    run_kernel_case("nk_haversines_packed_f64_cuda",
                    test_geodesics_packed<f64_t, nk_kernel_haversines_packed_k, cuda_backend_t>, cuda,
                    nk_haversines_pack_size_f64_cuda, nk_haversines_pack_f64_cuda, nk_haversines_packed_f64_cuda);
    run_kernel_case("nk_vincentys_packed_f64_cuda",
                    test_geodesics_packed<f64_t, nk_kernel_vincentys_packed_k, cuda_backend_t>, cuda,
                    nk_vincentys_pack_size_f64_cuda, nk_vincentys_pack_f64_cuda, nk_vincentys_packed_f64_cuda);
    run_kernel_case("nk_clearances_packed_f32_cuda", test_terrain_packed<f32_t, cuda_backend_t>, cuda,
                    nk_terrain_pack_size_f32_cuda, nk_terrain_pack_f32_cuda, nk_terrain_heights_packed_f32_cuda,
                    nk_clearances_packed_f32_cuda);

#if NUMKONG_TARGET_AMPERE
    auto const ampere = nk_cap_ampere_k;
    run_kernel_case("test_dots_warmed_calls<bf16_t>(nk_dots_packed_bf16_ampere)", test_dots_warmed_calls<bf16_t>,
                    ampere, nk_dots_pack_size_bf16_ampere, nk_dots_pack_bf16_ampere,
                    with_workspace(nk_dots_packed_bf16_ampere, nk_dots_packed_workspace_bf16_ampere),
                    with_workspace(nk_dots_symmetric_bf16_ampere, nk_dots_symmetric_workspace_bf16_ampere),
                    with_workspace(nk_angulars_packed_bf16_ampere, nk_angulars_packed_workspace_bf16_ampere));
    run_kernel_case(
        "test_attention_warmed_calls<bf16_t>(nk_attention_packed_bf16_ampere)", test_attention_warmed_calls<bf16_t>,
        ampere, nk_attention_pack_size_bf16_ampere, nk_attention_pack_bf16_ampere,
        with_workspace(nk_attention_packed_bf16_ampere, nk_attention_packed_workspace_bf16_ampere),
        nk_attention_append_bf16_ampere,
        with_workspace(nk_attention_packed_gradients_bf16_ampere, nk_attention_packed_gradients_workspace_bf16_ampere));
    run_kernel_case("nk_dots_packed_f64_ampere", test_dots_packed<f64_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_f64_ampere, nk_dots_packed_shape_f64_ampere, nk_dots_pack_f64_ampere,
                    with_workspace(nk_dots_packed_f64_ampere, nk_dots_packed_workspace_f64_ampere));
    run_kernel_case("test_dots_launch_contract<f64_t, cuda_backend_t>(nk_dots_packed_f64_ampere)",
                    test_dots_launch_contract<f64_t, cuda_backend_t>, ampere, nk_dots_pack_size_f64_ampere,
                    nk_dots_pack_f64_ampere, nk_dots_packed_f64_ampere, nk_dots_symmetric_f64_ampere);
    run_kernel_case("nk_dots_symmetric_f64_ampere", test_dots_symmetric<f64_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_f64_ampere, nk_dots_symmetric_workspace_f64_ampere));
    run_kernel_case("test_dots_packed<f64_t, cuda_backend_t>(with_workspace(nk_dots_packed_f64_ampere))",
                    test_dots_packed<f64_t, cuda_backend_t>, ampere, nk_dots_pack_size_f64_ampere,
                    nk_dots_packed_shape_f64_ampere, nk_dots_pack_f64_ampere,
                    with_workspace(nk_dots_packed_f64_ampere, nk_dots_packed_workspace_f64_ampere));
    run_kernel_case("test_dots_symmetric<f64_t, cuda_backend_t>(with_workspace(nk_dots_symmetric_f64_ampere))",
                    test_dots_symmetric<f64_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_f64_ampere, nk_dots_symmetric_workspace_f64_ampere));
    run_kernel_case("nk_dots_packed_f32_ampere", test_dots_packed<f32_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_f32_ampere, nk_dots_packed_shape_f32_ampere, nk_dots_pack_f32_ampere,
                    with_workspace(nk_dots_packed_f32_ampere, nk_dots_packed_workspace_f32_ampere),
                    nk_dots_pack_transposed_f32_ampere, nk_angulars_packed_f32_ampere);
    run_kernel_case("test_dots_launch_contract<f32_t, cuda_backend_t>(nk_dots_packed_f32_ampere)",
                    test_dots_launch_contract<f32_t, cuda_backend_t>, ampere, nk_dots_pack_size_f32_ampere,
                    nk_dots_pack_f32_ampere, nk_dots_packed_f32_ampere, nk_dots_symmetric_f32_ampere);
    run_kernel_case("nk_dots_symmetric_f32_ampere", test_dots_symmetric<f32_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_f32_ampere, nk_dots_symmetric_workspace_f32_ampere));
    run_kernel_case("nk_dots_packed_bf16_ampere", test_dots_packed<bf16_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_bf16_ampere, nk_dots_packed_shape_bf16_ampere, nk_dots_pack_bf16_ampere,
                    with_workspace(nk_dots_packed_bf16_ampere, nk_dots_packed_workspace_bf16_ampere),
                    nk_dots_pack_transposed_bf16_ampere, nk_angulars_packed_bf16_ampere);
    run_kernel_case("test_dots_launch_contract<bf16_t, cuda_backend_t>(nk_dots_packed_bf16_ampere)",
                    test_dots_launch_contract<bf16_t, cuda_backend_t>, ampere, nk_dots_pack_size_bf16_ampere,
                    nk_dots_pack_bf16_ampere, nk_dots_packed_bf16_ampere, nk_dots_symmetric_bf16_ampere);
    run_kernel_case("nk_dots_symmetric_bf16_ampere", test_dots_symmetric<bf16_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_bf16_ampere, nk_dots_symmetric_workspace_bf16_ampere));
    run_kernel_case("nk_dots_packed_f16_ampere", test_dots_packed<f16_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_f16_ampere, nk_dots_packed_shape_f16_ampere, nk_dots_pack_f16_ampere,
                    with_workspace(nk_dots_packed_f16_ampere, nk_dots_packed_workspace_f16_ampere),
                    nk_dots_pack_transposed_f16_ampere, nk_angulars_packed_f16_ampere);
    run_kernel_case("test_dots_launch_contract<f16_t, cuda_backend_t>(nk_dots_packed_f16_ampere)",
                    test_dots_launch_contract<f16_t, cuda_backend_t>, ampere, nk_dots_pack_size_f16_ampere,
                    nk_dots_pack_f16_ampere, nk_dots_packed_f16_ampere, nk_dots_symmetric_f16_ampere);
    run_kernel_case("nk_dots_symmetric_f16_ampere", test_dots_symmetric<f16_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_f16_ampere, nk_dots_symmetric_workspace_f16_ampere));
    run_kernel_case("nk_dots_packed_e5m2_ampere", test_dots_packed<e5m2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_e5m2_ampere, nk_dots_packed_shape_e5m2_ampere, nk_dots_pack_e5m2_ampere,
                    with_workspace(nk_dots_packed_e5m2_ampere, nk_dots_packed_workspace_e5m2_ampere));
    run_kernel_case("test_dots_launch_contract<e5m2_t, cuda_backend_t>(nk_dots_packed_e5m2_ampere)",
                    test_dots_launch_contract<e5m2_t, cuda_backend_t>, ampere, nk_dots_pack_size_e5m2_ampere,
                    nk_dots_pack_e5m2_ampere, nk_dots_packed_e5m2_ampere, nk_dots_symmetric_e5m2_ampere);
    run_kernel_case("nk_dots_symmetric_e5m2_ampere", test_dots_symmetric<e5m2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_e5m2_ampere, nk_dots_symmetric_workspace_e5m2_ampere));
    run_kernel_case("nk_dots_packed_e4m3_ampere", test_dots_packed<e4m3_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_e4m3_ampere, nk_dots_packed_shape_e4m3_ampere, nk_dots_pack_e4m3_ampere,
                    with_workspace(nk_dots_packed_e4m3_ampere, nk_dots_packed_workspace_e4m3_ampere));
    run_kernel_case("test_dots_launch_contract<e4m3_t, cuda_backend_t>(nk_dots_packed_e4m3_ampere)",
                    test_dots_launch_contract<e4m3_t, cuda_backend_t>, ampere, nk_dots_pack_size_e4m3_ampere,
                    nk_dots_pack_e4m3_ampere, nk_dots_packed_e4m3_ampere, nk_dots_symmetric_e4m3_ampere);
    run_kernel_case("nk_dots_symmetric_e4m3_ampere", test_dots_symmetric<e4m3_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_e4m3_ampere, nk_dots_symmetric_workspace_e4m3_ampere));
    run_kernel_case("nk_dots_packed_e3m2_ampere", test_dots_packed<e3m2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_e3m2_ampere, nk_dots_packed_shape_e3m2_ampere, nk_dots_pack_e3m2_ampere,
                    with_workspace(nk_dots_packed_e3m2_ampere, nk_dots_packed_workspace_e3m2_ampere));
    run_kernel_case("test_dots_launch_contract<e3m2_t, cuda_backend_t>(nk_dots_packed_e3m2_ampere)",
                    test_dots_launch_contract<e3m2_t, cuda_backend_t>, ampere, nk_dots_pack_size_e3m2_ampere,
                    nk_dots_pack_e3m2_ampere, nk_dots_packed_e3m2_ampere, nk_dots_symmetric_e3m2_ampere);
    run_kernel_case("nk_dots_symmetric_e3m2_ampere", test_dots_symmetric<e3m2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_e3m2_ampere, nk_dots_symmetric_workspace_e3m2_ampere));
    run_kernel_case("nk_dots_packed_e2m3_ampere", test_dots_packed<e2m3_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_e2m3_ampere, nk_dots_packed_shape_e2m3_ampere, nk_dots_pack_e2m3_ampere,
                    with_workspace(nk_dots_packed_e2m3_ampere, nk_dots_packed_workspace_e2m3_ampere));
    run_kernel_case("test_dots_launch_contract<e2m3_t, cuda_backend_t>(nk_dots_packed_e2m3_ampere)",
                    test_dots_launch_contract<e2m3_t, cuda_backend_t>, ampere, nk_dots_pack_size_e2m3_ampere,
                    nk_dots_pack_e2m3_ampere, nk_dots_packed_e2m3_ampere, nk_dots_symmetric_e2m3_ampere);
    run_kernel_case("nk_dots_symmetric_e2m3_ampere", test_dots_symmetric<e2m3_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_e2m3_ampere, nk_dots_symmetric_workspace_e2m3_ampere));
    run_kernel_case("nk_dots_packed_e2m1_ampere", test_dots_packed<e2m1x2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_e2m1_ampere, nk_dots_packed_shape_e2m1_ampere, nk_dots_pack_e2m1_ampere,
                    with_workspace(nk_dots_packed_e2m1_ampere, nk_dots_packed_workspace_e2m1_ampere));
    run_kernel_case("test_dots_launch_contract<e2m1x2_t, cuda_backend_t>(nk_dots_packed_e2m1_ampere)",
                    test_dots_launch_contract<e2m1x2_t, cuda_backend_t>, ampere, nk_dots_pack_size_e2m1_ampere,
                    nk_dots_pack_e2m1_ampere, nk_dots_packed_e2m1_ampere, nk_dots_symmetric_e2m1_ampere);
    run_kernel_case("nk_dots_symmetric_e2m1_ampere", test_dots_symmetric<e2m1x2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_e2m1_ampere, nk_dots_symmetric_workspace_e2m1_ampere));
    run_kernel_case("nk_dots_packed_nvfp4_ampere", test_dots_packed<nvfp4_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_nvfp4_ampere, nk_dots_packed_shape_nvfp4_ampere, nk_dots_pack_nvfp4_ampere,
                    with_workspace(nk_dots_packed_nvfp4_ampere, nk_dots_packed_workspace_nvfp4_ampere));
    run_kernel_case("test_dots_launch_contract<nvfp4_t, cuda_backend_t>(nk_dots_packed_nvfp4_ampere)",
                    test_dots_launch_contract<nvfp4_t, cuda_backend_t>, ampere, nk_dots_pack_size_nvfp4_ampere,
                    nk_dots_pack_nvfp4_ampere, nk_dots_packed_nvfp4_ampere, nk_dots_symmetric_nvfp4_ampere);
    run_kernel_case("nk_dots_symmetric_nvfp4_ampere", test_dots_symmetric<nvfp4_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_nvfp4_ampere, nk_dots_symmetric_workspace_nvfp4_ampere));
    run_kernel_case("nk_dots_packed_mxfp4_ampere", test_dots_packed<mxfp4_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_mxfp4_ampere, nk_dots_packed_shape_mxfp4_ampere, nk_dots_pack_mxfp4_ampere,
                    with_workspace(nk_dots_packed_mxfp4_ampere, nk_dots_packed_workspace_mxfp4_ampere));
    run_kernel_case("test_dots_launch_contract<mxfp4_t, cuda_backend_t>(nk_dots_packed_mxfp4_ampere)",
                    test_dots_launch_contract<mxfp4_t, cuda_backend_t>, ampere, nk_dots_pack_size_mxfp4_ampere,
                    nk_dots_pack_mxfp4_ampere, nk_dots_packed_mxfp4_ampere, nk_dots_symmetric_mxfp4_ampere);
    run_kernel_case("nk_dots_symmetric_mxfp4_ampere", test_dots_symmetric<mxfp4_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_mxfp4_ampere, nk_dots_symmetric_workspace_mxfp4_ampere));
    run_kernel_case("nk_dots_packed_mxfp8e4m3_ampere", test_dots_packed<mxfp8e4m3_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_mxfp8e4m3_ampere, nk_dots_packed_shape_mxfp8e4m3_ampere,
                    nk_dots_pack_mxfp8e4m3_ampere,
                    with_workspace(nk_dots_packed_mxfp8e4m3_ampere, nk_dots_packed_workspace_mxfp8e4m3_ampere));
    run_kernel_case("nk_dots_packed_mxfp6e2m3_ampere", test_dots_packed<mxfp6e2m3_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_mxfp6e2m3_ampere, nk_dots_packed_shape_mxfp6e2m3_ampere,
                    nk_dots_pack_mxfp6e2m3_ampere,
                    with_workspace(nk_dots_packed_mxfp6e2m3_ampere, nk_dots_packed_workspace_mxfp6e2m3_ampere));
    run_kernel_case("nk_dots_packed_mxfp6e3m2_ampere", test_dots_packed<mxfp6e3m2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_mxfp6e3m2_ampere, nk_dots_packed_shape_mxfp6e3m2_ampere,
                    nk_dots_pack_mxfp6e3m2_ampere,
                    with_workspace(nk_dots_packed_mxfp6e3m2_ampere, nk_dots_packed_workspace_mxfp6e3m2_ampere));
    run_kernel_case("test_dots_launch_contract<mxfp8e4m3_t, cuda_backend_t>(nk_dots_packed_mxfp8e4m3_ampere)",
                    test_dots_launch_contract<mxfp8e4m3_t, cuda_backend_t>, ampere, nk_dots_pack_size_mxfp8e4m3_ampere,
                    nk_dots_pack_mxfp8e4m3_ampere, nk_dots_packed_mxfp8e4m3_ampere, nk_dots_symmetric_mxfp8e4m3_ampere);
    run_kernel_case("test_dots_launch_contract<mxfp6e2m3_t, cuda_backend_t>(nk_dots_packed_mxfp6e2m3_ampere)",
                    test_dots_launch_contract<mxfp6e2m3_t, cuda_backend_t>, ampere, nk_dots_pack_size_mxfp6e2m3_ampere,
                    nk_dots_pack_mxfp6e2m3_ampere, nk_dots_packed_mxfp6e2m3_ampere, nk_dots_symmetric_mxfp6e2m3_ampere);
    run_kernel_case("test_dots_launch_contract<mxfp6e3m2_t, cuda_backend_t>(nk_dots_packed_mxfp6e3m2_ampere)",
                    test_dots_launch_contract<mxfp6e3m2_t, cuda_backend_t>, ampere, nk_dots_pack_size_mxfp6e3m2_ampere,
                    nk_dots_pack_mxfp6e3m2_ampere, nk_dots_packed_mxfp6e3m2_ampere, nk_dots_symmetric_mxfp6e3m2_ampere);
    run_kernel_case("nk_dots_symmetric_mxfp8e4m3_ampere", test_dots_symmetric<mxfp8e4m3_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_mxfp8e4m3_ampere, nk_dots_symmetric_workspace_mxfp8e4m3_ampere));
    run_kernel_case("nk_dots_symmetric_mxfp6e2m3_ampere", test_dots_symmetric<mxfp6e2m3_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_mxfp6e2m3_ampere, nk_dots_symmetric_workspace_mxfp6e2m3_ampere));
    run_kernel_case("nk_dots_symmetric_mxfp6e3m2_ampere", test_dots_symmetric<mxfp6e3m2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_mxfp6e3m2_ampere, nk_dots_symmetric_workspace_mxfp6e3m2_ampere));
    run_kernel_case("nk_dots_packed_mxfp8e5m2_ampere", test_dots_packed<mxfp8e5m2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_mxfp8e5m2_ampere, nk_dots_packed_shape_mxfp8e5m2_ampere,
                    nk_dots_pack_mxfp8e5m2_ampere,
                    with_workspace(nk_dots_packed_mxfp8e5m2_ampere, nk_dots_packed_workspace_mxfp8e5m2_ampere));
    run_kernel_case("test_dots_launch_contract<mxfp8e5m2_t, cuda_backend_t>(nk_dots_packed_mxfp8e5m2_ampere)",
                    test_dots_launch_contract<mxfp8e5m2_t, cuda_backend_t>, ampere, nk_dots_pack_size_mxfp8e5m2_ampere,
                    nk_dots_pack_mxfp8e5m2_ampere, nk_dots_packed_mxfp8e5m2_ampere, nk_dots_symmetric_mxfp8e5m2_ampere);
    run_kernel_case("nk_dots_symmetric_mxfp8e5m2_ampere", test_dots_symmetric<mxfp8e5m2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_mxfp8e5m2_ampere, nk_dots_symmetric_workspace_mxfp8e5m2_ampere));
    run_kernel_case("nk_dots_packed_i8_ampere", test_dots_packed<i8_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_i8_ampere, nk_dots_packed_shape_i8_ampere, nk_dots_pack_i8_ampere,
                    with_workspace(nk_dots_packed_i8_ampere, nk_dots_packed_workspace_i8_ampere));
    run_kernel_case("test_dots_launch_contract<i8_t, cuda_backend_t>(nk_dots_packed_i8_ampere)",
                    test_dots_launch_contract<i8_t, cuda_backend_t>, ampere, nk_dots_pack_size_i8_ampere,
                    nk_dots_pack_i8_ampere, nk_dots_packed_i8_ampere, nk_dots_symmetric_i8_ampere);
    run_kernel_case("nk_dots_symmetric_i8_ampere", test_dots_symmetric<i8_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_i8_ampere, nk_dots_symmetric_workspace_i8_ampere));
    run_kernel_case("nk_dots_packed_u8_ampere", test_dots_packed<u8_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_u8_ampere, nk_dots_packed_shape_u8_ampere, nk_dots_pack_u8_ampere,
                    with_workspace(nk_dots_packed_u8_ampere, nk_dots_packed_workspace_u8_ampere));
    run_kernel_case("test_dots_launch_contract<u8_t, cuda_backend_t>(nk_dots_packed_u8_ampere)",
                    test_dots_launch_contract<u8_t, cuda_backend_t>, ampere, nk_dots_pack_size_u8_ampere,
                    nk_dots_pack_u8_ampere, nk_dots_packed_u8_ampere, nk_dots_symmetric_u8_ampere);
    run_kernel_case("nk_dots_symmetric_u8_ampere", test_dots_symmetric<u8_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_u8_ampere, nk_dots_symmetric_workspace_u8_ampere));
    run_kernel_case("nk_dots_packed_i4_ampere", test_dots_packed<i4x2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_i4_ampere, nk_dots_packed_shape_i4_ampere, nk_dots_pack_i4_ampere,
                    with_workspace(nk_dots_packed_i4_ampere, nk_dots_packed_workspace_i4_ampere));
    run_kernel_case("test_dots_launch_contract<i4x2_t, cuda_backend_t>(nk_dots_packed_i4_ampere)",
                    test_dots_launch_contract<i4x2_t, cuda_backend_t>, ampere, nk_dots_pack_size_i4_ampere,
                    nk_dots_pack_i4_ampere, nk_dots_packed_i4_ampere, nk_dots_symmetric_i4_ampere);
    run_kernel_case("nk_dots_symmetric_i4_ampere", test_dots_symmetric<i4x2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_i4_ampere, nk_dots_symmetric_workspace_i4_ampere));
    run_kernel_case("nk_dots_packed_u4_ampere", test_dots_packed<u4x2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_u4_ampere, nk_dots_packed_shape_u4_ampere, nk_dots_pack_u4_ampere,
                    with_workspace(nk_dots_packed_u4_ampere, nk_dots_packed_workspace_u4_ampere));
    run_kernel_case("test_dots_launch_contract<u4x2_t, cuda_backend_t>(nk_dots_packed_u4_ampere)",
                    test_dots_launch_contract<u4x2_t, cuda_backend_t>, ampere, nk_dots_pack_size_u4_ampere,
                    nk_dots_pack_u4_ampere, nk_dots_packed_u4_ampere, nk_dots_symmetric_u4_ampere);
    run_kernel_case("nk_dots_symmetric_u4_ampere", test_dots_symmetric<u4x2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_dots_symmetric_u4_ampere, nk_dots_symmetric_workspace_u4_ampere));
    run_kernel_case("nk_angulars_packed_f64_ampere", test_angulars_packed<f64_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_f64_ampere, nk_dots_pack_f64_ampere,
                    with_workspace(nk_angulars_packed_f64_ampere, nk_angulars_packed_workspace_f64_ampere));
    run_kernel_case("nk_angulars_symmetric_f64_ampere", test_angulars_symmetric<f64_t, cuda_backend_t>, ampere,
                    with_workspace(nk_angulars_symmetric_f64_ampere, nk_angulars_symmetric_workspace_f64_ampere));
    run_kernel_case("nk_euclideans_packed_f64_ampere", test_euclideans_packed<f64_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_f64_ampere, nk_dots_pack_f64_ampere,
                    with_workspace(nk_euclideans_packed_f64_ampere, nk_euclideans_packed_workspace_f64_ampere));
    run_kernel_case("nk_euclideans_symmetric_f64_ampere", test_euclideans_symmetric<f64_t, cuda_backend_t>, ampere,
                    with_workspace(nk_euclideans_symmetric_f64_ampere, nk_euclideans_symmetric_workspace_f64_ampere));
    run_kernel_case("test_angulars_packed<f64_t, cuda_backend_t>(with_workspace(nk_angulars_packed_f64_ampere))",
                    test_angulars_packed<f64_t, cuda_backend_t>, ampere, nk_dots_pack_size_f64_ampere,
                    nk_dots_pack_f64_ampere,
                    with_workspace(nk_angulars_packed_f64_ampere, nk_angulars_packed_workspace_f64_ampere));
    run_kernel_case("test_angulars_symmetric<f64_t, cuda_backend_t>(with_workspace(nk_angulars_symmetric_f64_ampere))",
                    test_angulars_symmetric<f64_t, cuda_backend_t>, ampere,
                    with_workspace(nk_angulars_symmetric_f64_ampere, nk_angulars_symmetric_workspace_f64_ampere));
    run_kernel_case("test_euclideans_packed<f64_t, cuda_backend_t>(with_workspace(nk_euclideans_packed_f64_ampere))",
                    test_euclideans_packed<f64_t, cuda_backend_t>, ampere, nk_dots_pack_size_f64_ampere,
                    nk_dots_pack_f64_ampere,
                    with_workspace(nk_euclideans_packed_f64_ampere, nk_euclideans_packed_workspace_f64_ampere));
    run_kernel_case(
        "test_euclideans_symmetric<f64_t, cuda_backend_t>(with_workspace(nk_euclideans_symmetric_f64_ampere))",
        test_euclideans_symmetric<f64_t, cuda_backend_t>, ampere,
        with_workspace(nk_euclideans_symmetric_f64_ampere, nk_euclideans_symmetric_workspace_f64_ampere));
    run_kernel_case("nk_angulars_packed_f32_ampere", test_angulars_packed<f32_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_f32_ampere, nk_dots_pack_f32_ampere,
                    with_workspace(nk_angulars_packed_f32_ampere, nk_angulars_packed_workspace_f32_ampere));
    run_kernel_case("nk_angulars_symmetric_f32_ampere", test_angulars_symmetric<f32_t, cuda_backend_t>, ampere,
                    with_workspace(nk_angulars_symmetric_f32_ampere, nk_angulars_symmetric_workspace_f32_ampere));
    run_kernel_case("nk_euclideans_packed_f32_ampere", test_euclideans_packed<f32_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_f32_ampere, nk_dots_pack_f32_ampere,
                    with_workspace(nk_euclideans_packed_f32_ampere, nk_euclideans_packed_workspace_f32_ampere));
    run_kernel_case("nk_euclideans_symmetric_f32_ampere", test_euclideans_symmetric<f32_t, cuda_backend_t>, ampere,
                    with_workspace(nk_euclideans_symmetric_f32_ampere, nk_euclideans_symmetric_workspace_f32_ampere));
    run_kernel_case("nk_angulars_packed_bf16_ampere", test_angulars_packed<bf16_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_bf16_ampere, nk_dots_pack_bf16_ampere,
                    with_workspace(nk_angulars_packed_bf16_ampere, nk_angulars_packed_workspace_bf16_ampere));
    run_kernel_case("nk_angulars_symmetric_bf16_ampere", test_angulars_symmetric<bf16_t, cuda_backend_t>, ampere,
                    with_workspace(nk_angulars_symmetric_bf16_ampere, nk_angulars_symmetric_workspace_bf16_ampere));
    run_kernel_case("nk_euclideans_packed_bf16_ampere", test_euclideans_packed<bf16_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_bf16_ampere, nk_dots_pack_bf16_ampere,
                    with_workspace(nk_euclideans_packed_bf16_ampere, nk_euclideans_packed_workspace_bf16_ampere));
    run_kernel_case("nk_euclideans_symmetric_bf16_ampere", test_euclideans_symmetric<bf16_t, cuda_backend_t>, ampere,
                    with_workspace(nk_euclideans_symmetric_bf16_ampere, nk_euclideans_symmetric_workspace_bf16_ampere));
    run_kernel_case("nk_angulars_packed_f16_ampere", test_angulars_packed<f16_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_f16_ampere, nk_dots_pack_f16_ampere,
                    with_workspace(nk_angulars_packed_f16_ampere, nk_angulars_packed_workspace_f16_ampere));
    run_kernel_case("nk_angulars_symmetric_f16_ampere", test_angulars_symmetric<f16_t, cuda_backend_t>, ampere,
                    with_workspace(nk_angulars_symmetric_f16_ampere, nk_angulars_symmetric_workspace_f16_ampere));
    run_kernel_case("nk_euclideans_packed_f16_ampere", test_euclideans_packed<f16_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_f16_ampere, nk_dots_pack_f16_ampere,
                    with_workspace(nk_euclideans_packed_f16_ampere, nk_euclideans_packed_workspace_f16_ampere));
    run_kernel_case("nk_euclideans_symmetric_f16_ampere", test_euclideans_symmetric<f16_t, cuda_backend_t>, ampere,
                    with_workspace(nk_euclideans_symmetric_f16_ampere, nk_euclideans_symmetric_workspace_f16_ampere));
    run_kernel_case("nk_angulars_packed_e5m2_ampere", test_angulars_packed<e5m2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_e5m2_ampere, nk_dots_pack_e5m2_ampere,
                    with_workspace(nk_angulars_packed_e5m2_ampere, nk_angulars_packed_workspace_e5m2_ampere));
    run_kernel_case("nk_angulars_symmetric_e5m2_ampere", test_angulars_symmetric<e5m2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_angulars_symmetric_e5m2_ampere, nk_angulars_symmetric_workspace_e5m2_ampere));
    run_kernel_case("nk_euclideans_packed_e5m2_ampere", test_euclideans_packed<e5m2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_e5m2_ampere, nk_dots_pack_e5m2_ampere,
                    with_workspace(nk_euclideans_packed_e5m2_ampere, nk_euclideans_packed_workspace_e5m2_ampere));
    run_kernel_case("nk_euclideans_symmetric_e5m2_ampere", test_euclideans_symmetric<e5m2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_euclideans_symmetric_e5m2_ampere, nk_euclideans_symmetric_workspace_e5m2_ampere));
    run_kernel_case("nk_angulars_packed_e4m3_ampere", test_angulars_packed<e4m3_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_e4m3_ampere, nk_dots_pack_e4m3_ampere,
                    with_workspace(nk_angulars_packed_e4m3_ampere, nk_angulars_packed_workspace_e4m3_ampere));
    run_kernel_case("nk_angulars_symmetric_e4m3_ampere", test_angulars_symmetric<e4m3_t, cuda_backend_t>, ampere,
                    with_workspace(nk_angulars_symmetric_e4m3_ampere, nk_angulars_symmetric_workspace_e4m3_ampere));
    run_kernel_case("nk_euclideans_packed_e4m3_ampere", test_euclideans_packed<e4m3_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_e4m3_ampere, nk_dots_pack_e4m3_ampere,
                    with_workspace(nk_euclideans_packed_e4m3_ampere, nk_euclideans_packed_workspace_e4m3_ampere));
    run_kernel_case("nk_euclideans_symmetric_e4m3_ampere", test_euclideans_symmetric<e4m3_t, cuda_backend_t>, ampere,
                    with_workspace(nk_euclideans_symmetric_e4m3_ampere, nk_euclideans_symmetric_workspace_e4m3_ampere));
    run_kernel_case("nk_angulars_packed_e3m2_ampere", test_angulars_packed<e3m2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_e3m2_ampere, nk_dots_pack_e3m2_ampere,
                    with_workspace(nk_angulars_packed_e3m2_ampere, nk_angulars_packed_workspace_e3m2_ampere));
    run_kernel_case("nk_angulars_symmetric_e3m2_ampere", test_angulars_symmetric<e3m2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_angulars_symmetric_e3m2_ampere, nk_angulars_symmetric_workspace_e3m2_ampere));
    run_kernel_case("nk_euclideans_packed_e3m2_ampere", test_euclideans_packed<e3m2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_e3m2_ampere, nk_dots_pack_e3m2_ampere,
                    with_workspace(nk_euclideans_packed_e3m2_ampere, nk_euclideans_packed_workspace_e3m2_ampere));
    run_kernel_case("nk_euclideans_symmetric_e3m2_ampere", test_euclideans_symmetric<e3m2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_euclideans_symmetric_e3m2_ampere, nk_euclideans_symmetric_workspace_e3m2_ampere));
    run_kernel_case("nk_angulars_packed_e2m3_ampere", test_angulars_packed<e2m3_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_e2m3_ampere, nk_dots_pack_e2m3_ampere,
                    with_workspace(nk_angulars_packed_e2m3_ampere, nk_angulars_packed_workspace_e2m3_ampere));
    run_kernel_case("nk_angulars_symmetric_e2m3_ampere", test_angulars_symmetric<e2m3_t, cuda_backend_t>, ampere,
                    with_workspace(nk_angulars_symmetric_e2m3_ampere, nk_angulars_symmetric_workspace_e2m3_ampere));
    run_kernel_case("nk_euclideans_packed_e2m3_ampere", test_euclideans_packed<e2m3_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_e2m3_ampere, nk_dots_pack_e2m3_ampere,
                    with_workspace(nk_euclideans_packed_e2m3_ampere, nk_euclideans_packed_workspace_e2m3_ampere));
    run_kernel_case("nk_euclideans_symmetric_e2m3_ampere", test_euclideans_symmetric<e2m3_t, cuda_backend_t>, ampere,
                    with_workspace(nk_euclideans_symmetric_e2m3_ampere, nk_euclideans_symmetric_workspace_e2m3_ampere));
    run_kernel_case("nk_angulars_packed_e2m1_ampere", test_angulars_packed<e2m1x2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_e2m1_ampere, nk_dots_pack_e2m1_ampere,
                    with_workspace(nk_angulars_packed_e2m1_ampere, nk_angulars_packed_workspace_e2m1_ampere));
    run_kernel_case("nk_angulars_symmetric_e2m1_ampere", test_angulars_symmetric<e2m1x2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_angulars_symmetric_e2m1_ampere, nk_angulars_symmetric_workspace_e2m1_ampere));
    run_kernel_case("nk_euclideans_packed_e2m1_ampere", test_euclideans_packed<e2m1x2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_e2m1_ampere, nk_dots_pack_e2m1_ampere,
                    with_workspace(nk_euclideans_packed_e2m1_ampere, nk_euclideans_packed_workspace_e2m1_ampere));
    run_kernel_case("nk_euclideans_symmetric_e2m1_ampere", test_euclideans_symmetric<e2m1x2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_euclideans_symmetric_e2m1_ampere, nk_euclideans_symmetric_workspace_e2m1_ampere));
    run_kernel_case("nk_angulars_packed_nvfp4_ampere", test_angulars_packed<nvfp4_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_nvfp4_ampere, nk_dots_pack_nvfp4_ampere,
                    with_workspace(nk_angulars_packed_nvfp4_ampere, nk_angulars_packed_workspace_nvfp4_ampere));
    run_kernel_case("nk_angulars_symmetric_nvfp4_ampere", test_angulars_symmetric<nvfp4_t, cuda_backend_t>, ampere,
                    with_workspace(nk_angulars_symmetric_nvfp4_ampere, nk_angulars_symmetric_workspace_nvfp4_ampere));
    run_kernel_case("nk_euclideans_packed_nvfp4_ampere", test_euclideans_packed<nvfp4_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_nvfp4_ampere, nk_dots_pack_nvfp4_ampere,
                    with_workspace(nk_euclideans_packed_nvfp4_ampere, nk_euclideans_packed_workspace_nvfp4_ampere));
    run_kernel_case(
        "nk_euclideans_symmetric_nvfp4_ampere", test_euclideans_symmetric<nvfp4_t, cuda_backend_t>, ampere,
        with_workspace(nk_euclideans_symmetric_nvfp4_ampere, nk_euclideans_symmetric_workspace_nvfp4_ampere));
    run_kernel_case("nk_angulars_packed_i8_ampere", test_angulars_packed<i8_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_i8_ampere, nk_dots_pack_i8_ampere,
                    with_workspace(nk_angulars_packed_i8_ampere, nk_angulars_packed_workspace_i8_ampere));
    run_kernel_case("nk_angulars_symmetric_i8_ampere", test_angulars_symmetric<i8_t, cuda_backend_t>, ampere,
                    with_workspace(nk_angulars_symmetric_i8_ampere, nk_angulars_symmetric_workspace_i8_ampere));
    run_kernel_case("nk_euclideans_packed_i8_ampere", test_euclideans_packed<i8_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_i8_ampere, nk_dots_pack_i8_ampere,
                    with_workspace(nk_euclideans_packed_i8_ampere, nk_euclideans_packed_workspace_i8_ampere));
    run_kernel_case("nk_euclideans_symmetric_i8_ampere", test_euclideans_symmetric<i8_t, cuda_backend_t>, ampere,
                    with_workspace(nk_euclideans_symmetric_i8_ampere, nk_euclideans_symmetric_workspace_i8_ampere));
    run_kernel_case("nk_angulars_packed_u8_ampere", test_angulars_packed<u8_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_u8_ampere, nk_dots_pack_u8_ampere,
                    with_workspace(nk_angulars_packed_u8_ampere, nk_angulars_packed_workspace_u8_ampere));
    run_kernel_case("nk_angulars_symmetric_u8_ampere", test_angulars_symmetric<u8_t, cuda_backend_t>, ampere,
                    with_workspace(nk_angulars_symmetric_u8_ampere, nk_angulars_symmetric_workspace_u8_ampere));
    run_kernel_case("nk_euclideans_packed_u8_ampere", test_euclideans_packed<u8_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_u8_ampere, nk_dots_pack_u8_ampere,
                    with_workspace(nk_euclideans_packed_u8_ampere, nk_euclideans_packed_workspace_u8_ampere));
    run_kernel_case("nk_euclideans_symmetric_u8_ampere", test_euclideans_symmetric<u8_t, cuda_backend_t>, ampere,
                    with_workspace(nk_euclideans_symmetric_u8_ampere, nk_euclideans_symmetric_workspace_u8_ampere));
    run_kernel_case("nk_angulars_packed_i4_ampere", test_angulars_packed<i4x2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_i4_ampere, nk_dots_pack_i4_ampere,
                    with_workspace(nk_angulars_packed_i4_ampere, nk_angulars_packed_workspace_i4_ampere));
    run_kernel_case("nk_angulars_symmetric_i4_ampere", test_angulars_symmetric<i4x2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_angulars_symmetric_i4_ampere, nk_angulars_symmetric_workspace_i4_ampere));
    run_kernel_case("nk_euclideans_packed_i4_ampere", test_euclideans_packed<i4x2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_i4_ampere, nk_dots_pack_i4_ampere,
                    with_workspace(nk_euclideans_packed_i4_ampere, nk_euclideans_packed_workspace_i4_ampere));
    run_kernel_case("nk_euclideans_symmetric_i4_ampere", test_euclideans_symmetric<i4x2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_euclideans_symmetric_i4_ampere, nk_euclideans_symmetric_workspace_i4_ampere));
    run_kernel_case("nk_angulars_packed_u4_ampere", test_angulars_packed<u4x2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_u4_ampere, nk_dots_pack_u4_ampere,
                    with_workspace(nk_angulars_packed_u4_ampere, nk_angulars_packed_workspace_u4_ampere));
    run_kernel_case("nk_angulars_symmetric_u4_ampere", test_angulars_symmetric<u4x2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_angulars_symmetric_u4_ampere, nk_angulars_symmetric_workspace_u4_ampere));
    run_kernel_case("nk_euclideans_packed_u4_ampere", test_euclideans_packed<u4x2_t, cuda_backend_t>, ampere,
                    nk_dots_pack_size_u4_ampere, nk_dots_pack_u4_ampere,
                    with_workspace(nk_euclideans_packed_u4_ampere, nk_euclideans_packed_workspace_u4_ampere));
    run_kernel_case("nk_euclideans_symmetric_u4_ampere", test_euclideans_symmetric<u4x2_t, cuda_backend_t>, ampere,
                    with_workspace(nk_euclideans_symmetric_u4_ampere, nk_euclideans_symmetric_workspace_u4_ampere));
    run_kernel_case("nk_attention_append_bf16_ampere", test_attention_append<bf16_t, cuda_backend_t>, ampere,
                    nk_attention_pack_size_bf16_ampere, nk_attention_packed_shape_bf16_ampere,
                    nk_attention_pack_bf16_ampere, nk_attention_append_bf16_ampere);
    run_kernel_case("nk_attention_append_f16_ampere", test_attention_append<f16_t, cuda_backend_t>, ampere,
                    nk_attention_pack_size_f16_ampere, nk_attention_packed_shape_f16_ampere,
                    nk_attention_pack_f16_ampere, nk_attention_append_f16_ampere);
    run_kernel_case("nk_attention_append_e4m3_ampere", test_attention_append<e4m3_t, cuda_backend_t>, ampere,
                    nk_attention_pack_size_e4m3_ampere, nk_attention_packed_shape_e4m3_ampere,
                    nk_attention_pack_e4m3_ampere, nk_attention_append_e4m3_ampere);
    run_kernel_case("nk_attention_append_nvfp4_ampere", test_attention_append<nvfp4_t, cuda_backend_t>, ampere,
                    nk_attention_pack_size_nvfp4_ampere, nk_attention_packed_shape_nvfp4_ampere,
                    nk_attention_pack_nvfp4_ampere, nk_attention_append_nvfp4_ampere);
    run_kernel_case("nk_attention_append_i8_ampere", test_attention_append<i8_t, cuda_backend_t>, ampere,
                    nk_attention_pack_size_i8_ampere, nk_attention_packed_shape_i8_ampere, nk_attention_pack_i8_ampere,
                    nk_attention_append_i8_ampere);
    run_kernel_case("nk_attention_packed_bf16_ampere",
                    test_attention_packed<bf16_t, cuda_backend_t, attention_weights_t::bits_8_k>, ampere,
                    nk_attention_pack_size_bf16_ampere, nk_attention_pack_bf16_ampere,
                    with_workspace(nk_attention_packed_bf16_ampere, nk_attention_packed_workspace_bf16_ampere));
    run_kernel_case("nk_attention_packed_f16_ampere",
                    test_attention_packed<f16_t, cuda_backend_t, attention_weights_t::bits_11_k>, ampere,
                    nk_attention_pack_size_f16_ampere, nk_attention_pack_f16_ampere,
                    with_workspace(nk_attention_packed_f16_ampere, nk_attention_packed_workspace_f16_ampere));
    run_kernel_case("nk_attention_packed_e4m3_ampere",
                    test_attention_packed<e4m3_t, cuda_backend_t, attention_weights_t::bits_11_k>, ampere,
                    nk_attention_pack_size_e4m3_ampere, nk_attention_pack_e4m3_ampere,
                    with_workspace(nk_attention_packed_e4m3_ampere, nk_attention_packed_workspace_e4m3_ampere));
    run_kernel_case("nk_attention_packed_nvfp4_ampere", test_attention_packed<nvfp4_t, cuda_backend_t>, ampere,
                    nk_attention_pack_size_nvfp4_ampere, nk_attention_pack_nvfp4_ampere,
                    with_workspace(nk_attention_packed_nvfp4_ampere, nk_attention_packed_workspace_nvfp4_ampere));
    run_kernel_case("nk_attention_packed_i8_ampere",
                    test_attention_packed<i8_t, cuda_backend_t, attention_weights_t::bits_8_k>, ampere,
                    nk_attention_pack_size_i8_ampere, nk_attention_pack_i8_ampere,
                    with_workspace(nk_attention_packed_i8_ampere, nk_attention_packed_workspace_i8_ampere));
    run_kernel_case(
        "nk_attention_packed_gradients_bf16_ampere", test_attention_packed_gradients<bf16_t, cuda_backend_t>, ampere,
        nk_attention_pack_size_bf16_ampere, nk_attention_pack_bf16_ampere,
        with_workspace(nk_attention_packed_gradients_bf16_ampere, nk_attention_packed_gradients_workspace_bf16_ampere));
#endif // NUMKONG_TARGET_AMPERE

#if NUMKONG_TARGET_HOPPER
    auto const hopper = nk_cap_hopper_k;
    run_kernel_case("nk_dots_packed_bf16_hopper", test_dots_packed<bf16_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_bf16_hopper, nk_dots_packed_shape_bf16_hopper, nk_dots_pack_bf16_hopper,
                    with_workspace(nk_dots_packed_bf16_hopper, nk_dots_packed_workspace_bf16_hopper),
                    nk_dots_pack_transposed_bf16_hopper, nk_angulars_packed_bf16_hopper);
    run_kernel_case("test_dots_launch_contract<bf16_t, cuda_backend_t>(nk_dots_packed_bf16_hopper)",
                    test_dots_launch_contract<bf16_t, cuda_backend_t>, hopper, nk_dots_pack_size_bf16_hopper,
                    nk_dots_pack_bf16_hopper, nk_dots_packed_bf16_hopper, nk_dots_symmetric_bf16_hopper);
    run_kernel_case("nk_dots_symmetric_bf16_hopper", test_dots_symmetric<bf16_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_bf16_hopper, nk_dots_symmetric_workspace_bf16_hopper));
    run_kernel_case("nk_dots_packed_f16_hopper", test_dots_packed<f16_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_f16_hopper, nk_dots_packed_shape_f16_hopper, nk_dots_pack_f16_hopper,
                    with_workspace(nk_dots_packed_f16_hopper, nk_dots_packed_workspace_f16_hopper),
                    nk_dots_pack_transposed_f16_hopper, nk_angulars_packed_f16_hopper);
    run_kernel_case("test_dots_launch_contract<f16_t, cuda_backend_t>(nk_dots_packed_f16_hopper)",
                    test_dots_launch_contract<f16_t, cuda_backend_t>, hopper, nk_dots_pack_size_f16_hopper,
                    nk_dots_pack_f16_hopper, nk_dots_packed_f16_hopper, nk_dots_symmetric_f16_hopper);
    run_kernel_case("nk_dots_symmetric_f16_hopper", test_dots_symmetric<f16_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_f16_hopper, nk_dots_symmetric_workspace_f16_hopper));
    run_kernel_case("nk_dots_packed_e5m2_hopper", test_dots_packed<e5m2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_e5m2_hopper, nk_dots_packed_shape_e5m2_hopper, nk_dots_pack_e5m2_hopper,
                    with_workspace(nk_dots_packed_e5m2_hopper, nk_dots_packed_workspace_e5m2_hopper));
    run_kernel_case("test_dots_launch_contract<e5m2_t, cuda_backend_t>(nk_dots_packed_e5m2_hopper)",
                    test_dots_launch_contract<e5m2_t, cuda_backend_t>, hopper, nk_dots_pack_size_e5m2_hopper,
                    nk_dots_pack_e5m2_hopper, nk_dots_packed_e5m2_hopper, nk_dots_symmetric_e5m2_hopper);
    run_kernel_case("nk_dots_symmetric_e5m2_hopper", test_dots_symmetric<e5m2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_e5m2_hopper, nk_dots_symmetric_workspace_e5m2_hopper));
    run_kernel_case("nk_dots_packed_e4m3_hopper", test_dots_packed<e4m3_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_e4m3_hopper, nk_dots_packed_shape_e4m3_hopper, nk_dots_pack_e4m3_hopper,
                    with_workspace(nk_dots_packed_e4m3_hopper, nk_dots_packed_workspace_e4m3_hopper));
    run_kernel_case("test_dots_launch_contract<e4m3_t, cuda_backend_t>(nk_dots_packed_e4m3_hopper)",
                    test_dots_launch_contract<e4m3_t, cuda_backend_t>, hopper, nk_dots_pack_size_e4m3_hopper,
                    nk_dots_pack_e4m3_hopper, nk_dots_packed_e4m3_hopper, nk_dots_symmetric_e4m3_hopper);
    run_kernel_case("nk_dots_symmetric_e4m3_hopper", test_dots_symmetric<e4m3_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_e4m3_hopper, nk_dots_symmetric_workspace_e4m3_hopper));
    run_kernel_case("nk_dots_packed_e3m2_hopper", test_dots_packed<e3m2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_e3m2_hopper, nk_dots_packed_shape_e3m2_hopper, nk_dots_pack_e3m2_hopper,
                    with_workspace(nk_dots_packed_e3m2_hopper, nk_dots_packed_workspace_e3m2_hopper));
    run_kernel_case("test_dots_launch_contract<e3m2_t, cuda_backend_t>(nk_dots_packed_e3m2_hopper)",
                    test_dots_launch_contract<e3m2_t, cuda_backend_t>, hopper, nk_dots_pack_size_e3m2_hopper,
                    nk_dots_pack_e3m2_hopper, nk_dots_packed_e3m2_hopper, nk_dots_symmetric_e3m2_hopper);
    run_kernel_case("nk_dots_symmetric_e3m2_hopper", test_dots_symmetric<e3m2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_e3m2_hopper, nk_dots_symmetric_workspace_e3m2_hopper));
    run_kernel_case("nk_dots_packed_e2m3_hopper", test_dots_packed<e2m3_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_e2m3_hopper, nk_dots_packed_shape_e2m3_hopper, nk_dots_pack_e2m3_hopper,
                    with_workspace(nk_dots_packed_e2m3_hopper, nk_dots_packed_workspace_e2m3_hopper));
    run_kernel_case("test_dots_launch_contract<e2m3_t, cuda_backend_t>(nk_dots_packed_e2m3_hopper)",
                    test_dots_launch_contract<e2m3_t, cuda_backend_t>, hopper, nk_dots_pack_size_e2m3_hopper,
                    nk_dots_pack_e2m3_hopper, nk_dots_packed_e2m3_hopper, nk_dots_symmetric_e2m3_hopper);
    run_kernel_case("nk_dots_symmetric_e2m3_hopper", test_dots_symmetric<e2m3_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_e2m3_hopper, nk_dots_symmetric_workspace_e2m3_hopper));
    run_kernel_case("nk_dots_packed_e2m1_hopper", test_dots_packed<e2m1x2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_e2m1_hopper, nk_dots_packed_shape_e2m1_hopper, nk_dots_pack_e2m1_hopper,
                    with_workspace(nk_dots_packed_e2m1_hopper, nk_dots_packed_workspace_e2m1_hopper));
    run_kernel_case("test_dots_launch_contract<e2m1x2_t, cuda_backend_t>(nk_dots_packed_e2m1_hopper)",
                    test_dots_launch_contract<e2m1x2_t, cuda_backend_t>, hopper, nk_dots_pack_size_e2m1_hopper,
                    nk_dots_pack_e2m1_hopper, nk_dots_packed_e2m1_hopper, nk_dots_symmetric_e2m1_hopper);
    run_kernel_case("nk_dots_symmetric_e2m1_hopper", test_dots_symmetric<e2m1x2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_e2m1_hopper, nk_dots_symmetric_workspace_e2m1_hopper));
    run_kernel_case("nk_dots_packed_nvfp4_hopper", test_dots_packed<nvfp4_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_nvfp4_hopper, nk_dots_packed_shape_nvfp4_hopper, nk_dots_pack_nvfp4_hopper,
                    with_workspace(nk_dots_packed_nvfp4_hopper, nk_dots_packed_workspace_nvfp4_hopper));
    run_kernel_case("test_dots_launch_contract<nvfp4_t, cuda_backend_t>(nk_dots_packed_nvfp4_hopper)",
                    test_dots_launch_contract<nvfp4_t, cuda_backend_t>, hopper, nk_dots_pack_size_nvfp4_hopper,
                    nk_dots_pack_nvfp4_hopper, nk_dots_packed_nvfp4_hopper, nk_dots_symmetric_nvfp4_hopper);
    run_kernel_case("nk_dots_symmetric_nvfp4_hopper", test_dots_symmetric<nvfp4_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_nvfp4_hopper, nk_dots_symmetric_workspace_nvfp4_hopper));
    run_kernel_case("nk_dots_packed_mxfp4_hopper", test_dots_packed<mxfp4_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_mxfp4_hopper, nk_dots_packed_shape_mxfp4_hopper, nk_dots_pack_mxfp4_hopper,
                    with_workspace(nk_dots_packed_mxfp4_hopper, nk_dots_packed_workspace_mxfp4_hopper));
    run_kernel_case("test_dots_launch_contract<mxfp4_t, cuda_backend_t>(nk_dots_packed_mxfp4_hopper)",
                    test_dots_launch_contract<mxfp4_t, cuda_backend_t>, hopper, nk_dots_pack_size_mxfp4_hopper,
                    nk_dots_pack_mxfp4_hopper, nk_dots_packed_mxfp4_hopper, nk_dots_symmetric_mxfp4_hopper);
    run_kernel_case("nk_dots_symmetric_mxfp4_hopper", test_dots_symmetric<mxfp4_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_mxfp4_hopper, nk_dots_symmetric_workspace_mxfp4_hopper));
    run_kernel_case("nk_dots_packed_mxfp8e4m3_hopper", test_dots_packed<mxfp8e4m3_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_mxfp8e4m3_hopper, nk_dots_packed_shape_mxfp8e4m3_hopper,
                    nk_dots_pack_mxfp8e4m3_hopper,
                    with_workspace(nk_dots_packed_mxfp8e4m3_hopper, nk_dots_packed_workspace_mxfp8e4m3_hopper));
    run_kernel_case("nk_dots_packed_mxfp6e2m3_hopper", test_dots_packed<mxfp6e2m3_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_mxfp6e2m3_hopper, nk_dots_packed_shape_mxfp6e2m3_hopper,
                    nk_dots_pack_mxfp6e2m3_hopper,
                    with_workspace(nk_dots_packed_mxfp6e2m3_hopper, nk_dots_packed_workspace_mxfp6e2m3_hopper));
    run_kernel_case("nk_dots_packed_mxfp6e3m2_hopper", test_dots_packed<mxfp6e3m2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_mxfp6e3m2_hopper, nk_dots_packed_shape_mxfp6e3m2_hopper,
                    nk_dots_pack_mxfp6e3m2_hopper,
                    with_workspace(nk_dots_packed_mxfp6e3m2_hopper, nk_dots_packed_workspace_mxfp6e3m2_hopper));
    run_kernel_case("test_dots_launch_contract<mxfp8e4m3_t, cuda_backend_t>(nk_dots_packed_mxfp8e4m3_hopper)",
                    test_dots_launch_contract<mxfp8e4m3_t, cuda_backend_t>, hopper, nk_dots_pack_size_mxfp8e4m3_hopper,
                    nk_dots_pack_mxfp8e4m3_hopper, nk_dots_packed_mxfp8e4m3_hopper, nk_dots_symmetric_mxfp8e4m3_hopper);
    run_kernel_case("test_dots_launch_contract<mxfp6e2m3_t, cuda_backend_t>(nk_dots_packed_mxfp6e2m3_hopper)",
                    test_dots_launch_contract<mxfp6e2m3_t, cuda_backend_t>, hopper, nk_dots_pack_size_mxfp6e2m3_hopper,
                    nk_dots_pack_mxfp6e2m3_hopper, nk_dots_packed_mxfp6e2m3_hopper, nk_dots_symmetric_mxfp6e2m3_hopper);
    run_kernel_case("test_dots_launch_contract<mxfp6e3m2_t, cuda_backend_t>(nk_dots_packed_mxfp6e3m2_hopper)",
                    test_dots_launch_contract<mxfp6e3m2_t, cuda_backend_t>, hopper, nk_dots_pack_size_mxfp6e3m2_hopper,
                    nk_dots_pack_mxfp6e3m2_hopper, nk_dots_packed_mxfp6e3m2_hopper, nk_dots_symmetric_mxfp6e3m2_hopper);
    run_kernel_case("nk_dots_symmetric_mxfp8e4m3_hopper", test_dots_symmetric<mxfp8e4m3_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_mxfp8e4m3_hopper, nk_dots_symmetric_workspace_mxfp8e4m3_hopper));
    run_kernel_case("nk_dots_symmetric_mxfp6e2m3_hopper", test_dots_symmetric<mxfp6e2m3_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_mxfp6e2m3_hopper, nk_dots_symmetric_workspace_mxfp6e2m3_hopper));
    run_kernel_case("nk_dots_symmetric_mxfp6e3m2_hopper", test_dots_symmetric<mxfp6e3m2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_mxfp6e3m2_hopper, nk_dots_symmetric_workspace_mxfp6e3m2_hopper));
    run_kernel_case("nk_dots_packed_mxfp8e5m2_hopper", test_dots_packed<mxfp8e5m2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_mxfp8e5m2_hopper, nk_dots_packed_shape_mxfp8e5m2_hopper,
                    nk_dots_pack_mxfp8e5m2_hopper,
                    with_workspace(nk_dots_packed_mxfp8e5m2_hopper, nk_dots_packed_workspace_mxfp8e5m2_hopper));
    run_kernel_case("test_dots_launch_contract<mxfp8e5m2_t, cuda_backend_t>(nk_dots_packed_mxfp8e5m2_hopper)",
                    test_dots_launch_contract<mxfp8e5m2_t, cuda_backend_t>, hopper, nk_dots_pack_size_mxfp8e5m2_hopper,
                    nk_dots_pack_mxfp8e5m2_hopper, nk_dots_packed_mxfp8e5m2_hopper, nk_dots_symmetric_mxfp8e5m2_hopper);
    run_kernel_case("nk_dots_symmetric_mxfp8e5m2_hopper", test_dots_symmetric<mxfp8e5m2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_mxfp8e5m2_hopper, nk_dots_symmetric_workspace_mxfp8e5m2_hopper));
    run_kernel_case("nk_dots_packed_i8_hopper", test_dots_packed<i8_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_i8_hopper, nk_dots_packed_shape_i8_hopper, nk_dots_pack_i8_hopper,
                    with_workspace(nk_dots_packed_i8_hopper, nk_dots_packed_workspace_i8_hopper));
    run_kernel_case("test_dots_launch_contract<i8_t, cuda_backend_t>(nk_dots_packed_i8_hopper)",
                    test_dots_launch_contract<i8_t, cuda_backend_t>, hopper, nk_dots_pack_size_i8_hopper,
                    nk_dots_pack_i8_hopper, nk_dots_packed_i8_hopper, nk_dots_symmetric_i8_hopper);
    run_kernel_case("nk_dots_symmetric_i8_hopper", test_dots_symmetric<i8_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_i8_hopper, nk_dots_symmetric_workspace_i8_hopper));
    run_kernel_case("nk_dots_packed_u8_hopper", test_dots_packed<u8_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_u8_hopper, nk_dots_packed_shape_u8_hopper, nk_dots_pack_u8_hopper,
                    with_workspace(nk_dots_packed_u8_hopper, nk_dots_packed_workspace_u8_hopper));
    run_kernel_case("test_dots_launch_contract<u8_t, cuda_backend_t>(nk_dots_packed_u8_hopper)",
                    test_dots_launch_contract<u8_t, cuda_backend_t>, hopper, nk_dots_pack_size_u8_hopper,
                    nk_dots_pack_u8_hopper, nk_dots_packed_u8_hopper, nk_dots_symmetric_u8_hopper);
    run_kernel_case("nk_dots_symmetric_u8_hopper", test_dots_symmetric<u8_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_u8_hopper, nk_dots_symmetric_workspace_u8_hopper));
    run_kernel_case("nk_dots_packed_i4_hopper", test_dots_packed<i4x2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_i4_hopper, nk_dots_packed_shape_i4_hopper, nk_dots_pack_i4_hopper,
                    with_workspace(nk_dots_packed_i4_hopper, nk_dots_packed_workspace_i4_hopper));
    run_kernel_case("test_dots_launch_contract<i4x2_t, cuda_backend_t>(nk_dots_packed_i4_hopper)",
                    test_dots_launch_contract<i4x2_t, cuda_backend_t>, hopper, nk_dots_pack_size_i4_hopper,
                    nk_dots_pack_i4_hopper, nk_dots_packed_i4_hopper, nk_dots_symmetric_i4_hopper);
    run_kernel_case("nk_dots_symmetric_i4_hopper", test_dots_symmetric<i4x2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_i4_hopper, nk_dots_symmetric_workspace_i4_hopper));
    run_kernel_case("nk_dots_packed_u4_hopper", test_dots_packed<u4x2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_u4_hopper, nk_dots_packed_shape_u4_hopper, nk_dots_pack_u4_hopper,
                    with_workspace(nk_dots_packed_u4_hopper, nk_dots_packed_workspace_u4_hopper));
    run_kernel_case("test_dots_launch_contract<u4x2_t, cuda_backend_t>(nk_dots_packed_u4_hopper)",
                    test_dots_launch_contract<u4x2_t, cuda_backend_t>, hopper, nk_dots_pack_size_u4_hopper,
                    nk_dots_pack_u4_hopper, nk_dots_packed_u4_hopper, nk_dots_symmetric_u4_hopper);
    run_kernel_case("nk_dots_symmetric_u4_hopper", test_dots_symmetric<u4x2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_dots_symmetric_u4_hopper, nk_dots_symmetric_workspace_u4_hopper));
    run_kernel_case("nk_angulars_packed_bf16_hopper", test_angulars_packed<bf16_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_bf16_hopper, nk_dots_pack_bf16_hopper,
                    with_workspace(nk_angulars_packed_bf16_hopper, nk_angulars_packed_workspace_bf16_hopper));
    run_kernel_case("nk_angulars_symmetric_bf16_hopper", test_angulars_symmetric<bf16_t, cuda_backend_t>, hopper,
                    with_workspace(nk_angulars_symmetric_bf16_hopper, nk_angulars_symmetric_workspace_bf16_hopper));
    run_kernel_case("nk_euclideans_packed_bf16_hopper", test_euclideans_packed<bf16_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_bf16_hopper, nk_dots_pack_bf16_hopper,
                    with_workspace(nk_euclideans_packed_bf16_hopper, nk_euclideans_packed_workspace_bf16_hopper));
    run_kernel_case("nk_euclideans_symmetric_bf16_hopper", test_euclideans_symmetric<bf16_t, cuda_backend_t>, hopper,
                    with_workspace(nk_euclideans_symmetric_bf16_hopper, nk_euclideans_symmetric_workspace_bf16_hopper));
    run_kernel_case("nk_angulars_packed_f16_hopper", test_angulars_packed<f16_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_f16_hopper, nk_dots_pack_f16_hopper,
                    with_workspace(nk_angulars_packed_f16_hopper, nk_angulars_packed_workspace_f16_hopper));
    run_kernel_case("nk_angulars_symmetric_f16_hopper", test_angulars_symmetric<f16_t, cuda_backend_t>, hopper,
                    with_workspace(nk_angulars_symmetric_f16_hopper, nk_angulars_symmetric_workspace_f16_hopper));
    run_kernel_case("nk_euclideans_packed_f16_hopper", test_euclideans_packed<f16_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_f16_hopper, nk_dots_pack_f16_hopper,
                    with_workspace(nk_euclideans_packed_f16_hopper, nk_euclideans_packed_workspace_f16_hopper));
    run_kernel_case("nk_euclideans_symmetric_f16_hopper", test_euclideans_symmetric<f16_t, cuda_backend_t>, hopper,
                    with_workspace(nk_euclideans_symmetric_f16_hopper, nk_euclideans_symmetric_workspace_f16_hopper));
    run_kernel_case("nk_angulars_packed_e5m2_hopper", test_angulars_packed<e5m2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_e5m2_hopper, nk_dots_pack_e5m2_hopper,
                    with_workspace(nk_angulars_packed_e5m2_hopper, nk_angulars_packed_workspace_e5m2_hopper));
    run_kernel_case("nk_angulars_symmetric_e5m2_hopper", test_angulars_symmetric<e5m2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_angulars_symmetric_e5m2_hopper, nk_angulars_symmetric_workspace_e5m2_hopper));
    run_kernel_case("nk_euclideans_packed_e5m2_hopper", test_euclideans_packed<e5m2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_e5m2_hopper, nk_dots_pack_e5m2_hopper,
                    with_workspace(nk_euclideans_packed_e5m2_hopper, nk_euclideans_packed_workspace_e5m2_hopper));
    run_kernel_case("nk_euclideans_symmetric_e5m2_hopper", test_euclideans_symmetric<e5m2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_euclideans_symmetric_e5m2_hopper, nk_euclideans_symmetric_workspace_e5m2_hopper));
    run_kernel_case("nk_angulars_packed_e4m3_hopper", test_angulars_packed<e4m3_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_e4m3_hopper, nk_dots_pack_e4m3_hopper,
                    with_workspace(nk_angulars_packed_e4m3_hopper, nk_angulars_packed_workspace_e4m3_hopper));
    run_kernel_case("nk_angulars_symmetric_e4m3_hopper", test_angulars_symmetric<e4m3_t, cuda_backend_t>, hopper,
                    with_workspace(nk_angulars_symmetric_e4m3_hopper, nk_angulars_symmetric_workspace_e4m3_hopper));
    run_kernel_case("nk_euclideans_packed_e4m3_hopper", test_euclideans_packed<e4m3_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_e4m3_hopper, nk_dots_pack_e4m3_hopper,
                    with_workspace(nk_euclideans_packed_e4m3_hopper, nk_euclideans_packed_workspace_e4m3_hopper));
    run_kernel_case("nk_euclideans_symmetric_e4m3_hopper", test_euclideans_symmetric<e4m3_t, cuda_backend_t>, hopper,
                    with_workspace(nk_euclideans_symmetric_e4m3_hopper, nk_euclideans_symmetric_workspace_e4m3_hopper));
    run_kernel_case("nk_angulars_packed_e3m2_hopper", test_angulars_packed<e3m2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_e3m2_hopper, nk_dots_pack_e3m2_hopper,
                    with_workspace(nk_angulars_packed_e3m2_hopper, nk_angulars_packed_workspace_e3m2_hopper));
    run_kernel_case("nk_angulars_symmetric_e3m2_hopper", test_angulars_symmetric<e3m2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_angulars_symmetric_e3m2_hopper, nk_angulars_symmetric_workspace_e3m2_hopper));
    run_kernel_case("nk_euclideans_packed_e3m2_hopper", test_euclideans_packed<e3m2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_e3m2_hopper, nk_dots_pack_e3m2_hopper,
                    with_workspace(nk_euclideans_packed_e3m2_hopper, nk_euclideans_packed_workspace_e3m2_hopper));
    run_kernel_case("nk_euclideans_symmetric_e3m2_hopper", test_euclideans_symmetric<e3m2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_euclideans_symmetric_e3m2_hopper, nk_euclideans_symmetric_workspace_e3m2_hopper));
    run_kernel_case("nk_angulars_packed_e2m3_hopper", test_angulars_packed<e2m3_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_e2m3_hopper, nk_dots_pack_e2m3_hopper,
                    with_workspace(nk_angulars_packed_e2m3_hopper, nk_angulars_packed_workspace_e2m3_hopper));
    run_kernel_case("nk_angulars_symmetric_e2m3_hopper", test_angulars_symmetric<e2m3_t, cuda_backend_t>, hopper,
                    with_workspace(nk_angulars_symmetric_e2m3_hopper, nk_angulars_symmetric_workspace_e2m3_hopper));
    run_kernel_case("nk_euclideans_packed_e2m3_hopper", test_euclideans_packed<e2m3_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_e2m3_hopper, nk_dots_pack_e2m3_hopper,
                    with_workspace(nk_euclideans_packed_e2m3_hopper, nk_euclideans_packed_workspace_e2m3_hopper));
    run_kernel_case("nk_euclideans_symmetric_e2m3_hopper", test_euclideans_symmetric<e2m3_t, cuda_backend_t>, hopper,
                    with_workspace(nk_euclideans_symmetric_e2m3_hopper, nk_euclideans_symmetric_workspace_e2m3_hopper));
    run_kernel_case("nk_angulars_packed_e2m1_hopper", test_angulars_packed<e2m1x2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_e2m1_hopper, nk_dots_pack_e2m1_hopper,
                    with_workspace(nk_angulars_packed_e2m1_hopper, nk_angulars_packed_workspace_e2m1_hopper));
    run_kernel_case("nk_angulars_symmetric_e2m1_hopper", test_angulars_symmetric<e2m1x2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_angulars_symmetric_e2m1_hopper, nk_angulars_symmetric_workspace_e2m1_hopper));
    run_kernel_case("nk_euclideans_packed_e2m1_hopper", test_euclideans_packed<e2m1x2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_e2m1_hopper, nk_dots_pack_e2m1_hopper,
                    with_workspace(nk_euclideans_packed_e2m1_hopper, nk_euclideans_packed_workspace_e2m1_hopper));
    run_kernel_case("nk_euclideans_symmetric_e2m1_hopper", test_euclideans_symmetric<e2m1x2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_euclideans_symmetric_e2m1_hopper, nk_euclideans_symmetric_workspace_e2m1_hopper));
    run_kernel_case("nk_angulars_packed_nvfp4_hopper", test_angulars_packed<nvfp4_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_nvfp4_hopper, nk_dots_pack_nvfp4_hopper,
                    with_workspace(nk_angulars_packed_nvfp4_hopper, nk_angulars_packed_workspace_nvfp4_hopper));
    run_kernel_case("nk_angulars_symmetric_nvfp4_hopper", test_angulars_symmetric<nvfp4_t, cuda_backend_t>, hopper,
                    with_workspace(nk_angulars_symmetric_nvfp4_hopper, nk_angulars_symmetric_workspace_nvfp4_hopper));
    run_kernel_case("nk_euclideans_packed_nvfp4_hopper", test_euclideans_packed<nvfp4_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_nvfp4_hopper, nk_dots_pack_nvfp4_hopper,
                    with_workspace(nk_euclideans_packed_nvfp4_hopper, nk_euclideans_packed_workspace_nvfp4_hopper));
    run_kernel_case(
        "nk_euclideans_symmetric_nvfp4_hopper", test_euclideans_symmetric<nvfp4_t, cuda_backend_t>, hopper,
        with_workspace(nk_euclideans_symmetric_nvfp4_hopper, nk_euclideans_symmetric_workspace_nvfp4_hopper));
    run_kernel_case("nk_angulars_packed_i8_hopper", test_angulars_packed<i8_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_i8_hopper, nk_dots_pack_i8_hopper,
                    with_workspace(nk_angulars_packed_i8_hopper, nk_angulars_packed_workspace_i8_hopper));
    run_kernel_case("nk_angulars_symmetric_i8_hopper", test_angulars_symmetric<i8_t, cuda_backend_t>, hopper,
                    with_workspace(nk_angulars_symmetric_i8_hopper, nk_angulars_symmetric_workspace_i8_hopper));
    run_kernel_case("nk_euclideans_packed_i8_hopper", test_euclideans_packed<i8_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_i8_hopper, nk_dots_pack_i8_hopper,
                    with_workspace(nk_euclideans_packed_i8_hopper, nk_euclideans_packed_workspace_i8_hopper));
    run_kernel_case("nk_euclideans_symmetric_i8_hopper", test_euclideans_symmetric<i8_t, cuda_backend_t>, hopper,
                    with_workspace(nk_euclideans_symmetric_i8_hopper, nk_euclideans_symmetric_workspace_i8_hopper));
    run_kernel_case("nk_angulars_packed_u8_hopper", test_angulars_packed<u8_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_u8_hopper, nk_dots_pack_u8_hopper,
                    with_workspace(nk_angulars_packed_u8_hopper, nk_angulars_packed_workspace_u8_hopper));
    run_kernel_case("nk_angulars_symmetric_u8_hopper", test_angulars_symmetric<u8_t, cuda_backend_t>, hopper,
                    with_workspace(nk_angulars_symmetric_u8_hopper, nk_angulars_symmetric_workspace_u8_hopper));
    run_kernel_case("nk_euclideans_packed_u8_hopper", test_euclideans_packed<u8_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_u8_hopper, nk_dots_pack_u8_hopper,
                    with_workspace(nk_euclideans_packed_u8_hopper, nk_euclideans_packed_workspace_u8_hopper));
    run_kernel_case("nk_euclideans_symmetric_u8_hopper", test_euclideans_symmetric<u8_t, cuda_backend_t>, hopper,
                    with_workspace(nk_euclideans_symmetric_u8_hopper, nk_euclideans_symmetric_workspace_u8_hopper));
    run_kernel_case("nk_angulars_packed_i4_hopper", test_angulars_packed<i4x2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_i4_hopper, nk_dots_pack_i4_hopper,
                    with_workspace(nk_angulars_packed_i4_hopper, nk_angulars_packed_workspace_i4_hopper));
    run_kernel_case("nk_angulars_symmetric_i4_hopper", test_angulars_symmetric<i4x2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_angulars_symmetric_i4_hopper, nk_angulars_symmetric_workspace_i4_hopper));
    run_kernel_case("nk_euclideans_packed_i4_hopper", test_euclideans_packed<i4x2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_i4_hopper, nk_dots_pack_i4_hopper,
                    with_workspace(nk_euclideans_packed_i4_hopper, nk_euclideans_packed_workspace_i4_hopper));
    run_kernel_case("nk_euclideans_symmetric_i4_hopper", test_euclideans_symmetric<i4x2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_euclideans_symmetric_i4_hopper, nk_euclideans_symmetric_workspace_i4_hopper));
    run_kernel_case("nk_angulars_packed_u4_hopper", test_angulars_packed<u4x2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_u4_hopper, nk_dots_pack_u4_hopper,
                    with_workspace(nk_angulars_packed_u4_hopper, nk_angulars_packed_workspace_u4_hopper));
    run_kernel_case("nk_angulars_symmetric_u4_hopper", test_angulars_symmetric<u4x2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_angulars_symmetric_u4_hopper, nk_angulars_symmetric_workspace_u4_hopper));
    run_kernel_case("nk_euclideans_packed_u4_hopper", test_euclideans_packed<u4x2_t, cuda_backend_t>, hopper,
                    nk_dots_pack_size_u4_hopper, nk_dots_pack_u4_hopper,
                    with_workspace(nk_euclideans_packed_u4_hopper, nk_euclideans_packed_workspace_u4_hopper));
    run_kernel_case("nk_euclideans_symmetric_u4_hopper", test_euclideans_symmetric<u4x2_t, cuda_backend_t>, hopper,
                    with_workspace(nk_euclideans_symmetric_u4_hopper, nk_euclideans_symmetric_workspace_u4_hopper));
    run_kernel_case("nk_attention_packed_bf16_hopper",
                    test_attention_packed<bf16_t, cuda_backend_t, attention_weights_t::bits_8_k>, hopper,
                    nk_attention_pack_size_bf16_hopper, nk_attention_pack_bf16_hopper,
                    with_workspace(nk_attention_packed_bf16_hopper, nk_attention_packed_workspace_bf16_hopper));
    run_kernel_case("nk_attention_packed_e4m3_hopper",
                    test_attention_packed<e4m3_t, cuda_backend_t, attention_weights_t::bits_4_k>, hopper,
                    nk_attention_pack_size_e4m3_hopper, nk_attention_pack_e4m3_hopper,
                    with_workspace(nk_attention_packed_e4m3_hopper, nk_attention_packed_workspace_e4m3_hopper));
    run_kernel_case("nk_attention_packed_nvfp4_hopper", test_attention_packed<nvfp4_t, cuda_backend_t>, hopper,
                    nk_attention_pack_size_nvfp4_hopper, nk_attention_pack_nvfp4_hopper,
                    with_workspace(nk_attention_packed_nvfp4_hopper, nk_attention_packed_workspace_nvfp4_hopper));
    run_kernel_case("nk_attention_append_bf16_hopper", test_attention_append<bf16_t, cuda_backend_t>, hopper,
                    nk_attention_pack_size_bf16_hopper, nk_attention_packed_shape_bf16_hopper,
                    nk_attention_pack_bf16_hopper, nk_attention_append_bf16_hopper);
    run_kernel_case("nk_attention_append_e4m3_hopper", test_attention_append<e4m3_t, cuda_backend_t>, hopper,
                    nk_attention_pack_size_e4m3_hopper, nk_attention_packed_shape_e4m3_hopper,
                    nk_attention_pack_e4m3_hopper, nk_attention_append_e4m3_hopper);
    run_kernel_case("nk_attention_append_i8_hopper", test_attention_append<i8_t, cuda_backend_t>, hopper,
                    nk_attention_pack_size_i8_hopper, nk_attention_packed_shape_i8_hopper, nk_attention_pack_i8_hopper,
                    nk_attention_append_i8_hopper);
    run_kernel_case("nk_attention_append_nvfp4_hopper", test_attention_append<nvfp4_t, cuda_backend_t>, hopper,
                    nk_attention_pack_size_nvfp4_hopper, nk_attention_packed_shape_nvfp4_hopper,
                    nk_attention_pack_nvfp4_hopper, nk_attention_append_nvfp4_hopper);
    run_kernel_case("nk_attention_packed_i8_hopper",
                    test_attention_packed<i8_t, cuda_backend_t, attention_weights_t::bits_8_k>, hopper,
                    nk_attention_pack_size_i8_hopper, nk_attention_pack_i8_hopper,
                    with_workspace(nk_attention_packed_i8_hopper, nk_attention_packed_workspace_i8_hopper));
    run_kernel_case(
        "nk_attention_packed_gradients_bf16_hopper", test_attention_packed_gradients<bf16_t, cuda_backend_t>, hopper,
        nk_attention_pack_size_bf16_hopper, nk_attention_pack_bf16_hopper,
        with_workspace(nk_attention_packed_gradients_bf16_hopper, nk_attention_packed_gradients_workspace_bf16_hopper));
#endif // NUMKONG_TARGET_HOPPER

#if NUMKONG_TARGET_BLACKWELL
    auto const blackwell = nk_cap_blackwell_k;
    run_kernel_case("nk_dots_packed_bf16_blackwell", test_dots_packed<bf16_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_bf16_blackwell, nk_dots_packed_shape_bf16_blackwell, nk_dots_pack_bf16_blackwell,
                    with_workspace(nk_dots_packed_bf16_blackwell, nk_dots_packed_workspace_bf16_blackwell),
                    nk_dots_pack_transposed_bf16_blackwell, nk_angulars_packed_bf16_blackwell);
    run_kernel_case("test_dots_launch_contract<bf16_t, cuda_backend_t>(nk_dots_packed_bf16_blackwell)",
                    test_dots_launch_contract<bf16_t, cuda_backend_t>, blackwell, nk_dots_pack_size_bf16_blackwell,
                    nk_dots_pack_bf16_blackwell, nk_dots_packed_bf16_blackwell, nk_dots_symmetric_bf16_blackwell);
    run_kernel_case("nk_dots_symmetric_bf16_blackwell", test_dots_symmetric<bf16_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_dots_symmetric_bf16_blackwell, nk_dots_symmetric_workspace_bf16_blackwell));
    run_kernel_case("nk_dots_packed_f16_blackwell", test_dots_packed<f16_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_f16_blackwell, nk_dots_packed_shape_f16_blackwell, nk_dots_pack_f16_blackwell,
                    with_workspace(nk_dots_packed_f16_blackwell, nk_dots_packed_workspace_f16_blackwell),
                    nk_dots_pack_transposed_f16_blackwell, nk_angulars_packed_f16_blackwell);
    run_kernel_case("test_dots_launch_contract<f16_t, cuda_backend_t>(nk_dots_packed_f16_blackwell)",
                    test_dots_launch_contract<f16_t, cuda_backend_t>, blackwell, nk_dots_pack_size_f16_blackwell,
                    nk_dots_pack_f16_blackwell, nk_dots_packed_f16_blackwell, nk_dots_symmetric_f16_blackwell);
    run_kernel_case("nk_dots_symmetric_f16_blackwell", test_dots_symmetric<f16_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_dots_symmetric_f16_blackwell, nk_dots_symmetric_workspace_f16_blackwell));
    run_kernel_case("nk_dots_packed_e5m2_blackwell", test_dots_packed<e5m2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_e5m2_blackwell, nk_dots_packed_shape_e5m2_blackwell, nk_dots_pack_e5m2_blackwell,
                    with_workspace(nk_dots_packed_e5m2_blackwell, nk_dots_packed_workspace_e5m2_blackwell));
    run_kernel_case("test_dots_launch_contract<e5m2_t, cuda_backend_t>(nk_dots_packed_e5m2_blackwell)",
                    test_dots_launch_contract<e5m2_t, cuda_backend_t>, blackwell, nk_dots_pack_size_e5m2_blackwell,
                    nk_dots_pack_e5m2_blackwell, nk_dots_packed_e5m2_blackwell, nk_dots_symmetric_e5m2_blackwell);
    run_kernel_case("nk_dots_symmetric_e5m2_blackwell", test_dots_symmetric<e5m2_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_dots_symmetric_e5m2_blackwell, nk_dots_symmetric_workspace_e5m2_blackwell));
    run_kernel_case("nk_dots_packed_e4m3_blackwell", test_dots_packed<e4m3_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_e4m3_blackwell, nk_dots_packed_shape_e4m3_blackwell, nk_dots_pack_e4m3_blackwell,
                    with_workspace(nk_dots_packed_e4m3_blackwell, nk_dots_packed_workspace_e4m3_blackwell));
    run_kernel_case("test_dots_launch_contract<e4m3_t, cuda_backend_t>(nk_dots_packed_e4m3_blackwell)",
                    test_dots_launch_contract<e4m3_t, cuda_backend_t>, blackwell, nk_dots_pack_size_e4m3_blackwell,
                    nk_dots_pack_e4m3_blackwell, nk_dots_packed_e4m3_blackwell, nk_dots_symmetric_e4m3_blackwell);
    run_kernel_case("nk_dots_symmetric_e4m3_blackwell", test_dots_symmetric<e4m3_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_dots_symmetric_e4m3_blackwell, nk_dots_symmetric_workspace_e4m3_blackwell));
    run_kernel_case("nk_dots_packed_e3m2_blackwell", test_dots_packed<e3m2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_e3m2_blackwell, nk_dots_packed_shape_e3m2_blackwell, nk_dots_pack_e3m2_blackwell,
                    with_workspace(nk_dots_packed_e3m2_blackwell, nk_dots_packed_workspace_e3m2_blackwell));
    run_kernel_case("test_dots_launch_contract<e3m2_t, cuda_backend_t>(nk_dots_packed_e3m2_blackwell)",
                    test_dots_launch_contract<e3m2_t, cuda_backend_t>, blackwell, nk_dots_pack_size_e3m2_blackwell,
                    nk_dots_pack_e3m2_blackwell, nk_dots_packed_e3m2_blackwell, nk_dots_symmetric_e3m2_blackwell);
    run_kernel_case("nk_dots_symmetric_e3m2_blackwell", test_dots_symmetric<e3m2_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_dots_symmetric_e3m2_blackwell, nk_dots_symmetric_workspace_e3m2_blackwell));
    run_kernel_case("nk_dots_packed_e2m3_blackwell", test_dots_packed<e2m3_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_e2m3_blackwell, nk_dots_packed_shape_e2m3_blackwell, nk_dots_pack_e2m3_blackwell,
                    with_workspace(nk_dots_packed_e2m3_blackwell, nk_dots_packed_workspace_e2m3_blackwell));
    run_kernel_case("test_dots_launch_contract<e2m3_t, cuda_backend_t>(nk_dots_packed_e2m3_blackwell)",
                    test_dots_launch_contract<e2m3_t, cuda_backend_t>, blackwell, nk_dots_pack_size_e2m3_blackwell,
                    nk_dots_pack_e2m3_blackwell, nk_dots_packed_e2m3_blackwell, nk_dots_symmetric_e2m3_blackwell);
    run_kernel_case("nk_dots_symmetric_e2m3_blackwell", test_dots_symmetric<e2m3_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_dots_symmetric_e2m3_blackwell, nk_dots_symmetric_workspace_e2m3_blackwell));
    run_kernel_case("nk_dots_packed_e2m1_blackwell", test_dots_packed<e2m1x2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_e2m1_blackwell, nk_dots_packed_shape_e2m1_blackwell, nk_dots_pack_e2m1_blackwell,
                    with_workspace(nk_dots_packed_e2m1_blackwell, nk_dots_packed_workspace_e2m1_blackwell));
    run_kernel_case("test_dots_launch_contract<e2m1x2_t, cuda_backend_t>(nk_dots_packed_e2m1_blackwell)",
                    test_dots_launch_contract<e2m1x2_t, cuda_backend_t>, blackwell, nk_dots_pack_size_e2m1_blackwell,
                    nk_dots_pack_e2m1_blackwell, nk_dots_packed_e2m1_blackwell, nk_dots_symmetric_e2m1_blackwell);
    run_kernel_case("nk_dots_symmetric_e2m1_blackwell", test_dots_symmetric<e2m1x2_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_dots_symmetric_e2m1_blackwell, nk_dots_symmetric_workspace_e2m1_blackwell));
    run_kernel_case("nk_dots_packed_nvfp4_blackwell", test_dots_packed<nvfp4_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_nvfp4_blackwell, nk_dots_packed_shape_nvfp4_blackwell,
                    nk_dots_pack_nvfp4_blackwell,
                    with_workspace(nk_dots_packed_nvfp4_blackwell, nk_dots_packed_workspace_nvfp4_blackwell));
    run_kernel_case("test_dots_launch_contract<nvfp4_t, cuda_backend_t>(nk_dots_packed_nvfp4_blackwell)",
                    test_dots_launch_contract<nvfp4_t, cuda_backend_t>, blackwell, nk_dots_pack_size_nvfp4_blackwell,
                    nk_dots_pack_nvfp4_blackwell, nk_dots_packed_nvfp4_blackwell, nk_dots_symmetric_nvfp4_blackwell);
    run_kernel_case("nk_dots_symmetric_nvfp4_blackwell", test_dots_symmetric<nvfp4_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_dots_symmetric_nvfp4_blackwell, nk_dots_symmetric_workspace_nvfp4_blackwell));
    run_kernel_case("nk_dots_packed_mxfp4_blackwell", test_dots_packed<mxfp4_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_mxfp4_blackwell, nk_dots_packed_shape_mxfp4_blackwell,
                    nk_dots_pack_mxfp4_blackwell,
                    with_workspace(nk_dots_packed_mxfp4_blackwell, nk_dots_packed_workspace_mxfp4_blackwell));
    run_kernel_case("test_dots_launch_contract<mxfp4_t, cuda_backend_t>(nk_dots_packed_mxfp4_blackwell)",
                    test_dots_launch_contract<mxfp4_t, cuda_backend_t>, blackwell, nk_dots_pack_size_mxfp4_blackwell,
                    nk_dots_pack_mxfp4_blackwell, nk_dots_packed_mxfp4_blackwell, nk_dots_symmetric_mxfp4_blackwell);
    run_kernel_case("nk_dots_symmetric_mxfp4_blackwell", test_dots_symmetric<mxfp4_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_dots_symmetric_mxfp4_blackwell, nk_dots_symmetric_workspace_mxfp4_blackwell));
    run_kernel_case("nk_dots_packed_mxfp8e4m3_blackwell", test_dots_packed<mxfp8e4m3_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_mxfp8e4m3_blackwell, nk_dots_packed_shape_mxfp8e4m3_blackwell,
                    nk_dots_pack_mxfp8e4m3_blackwell,
                    with_workspace(nk_dots_packed_mxfp8e4m3_blackwell, nk_dots_packed_workspace_mxfp8e4m3_blackwell));
    run_kernel_case("nk_dots_packed_mxfp6e2m3_blackwell", test_dots_packed<mxfp6e2m3_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_mxfp6e2m3_blackwell, nk_dots_packed_shape_mxfp6e2m3_blackwell,
                    nk_dots_pack_mxfp6e2m3_blackwell,
                    with_workspace(nk_dots_packed_mxfp6e2m3_blackwell, nk_dots_packed_workspace_mxfp6e2m3_blackwell));
    run_kernel_case("nk_dots_packed_mxfp6e3m2_blackwell", test_dots_packed<mxfp6e3m2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_mxfp6e3m2_blackwell, nk_dots_packed_shape_mxfp6e3m2_blackwell,
                    nk_dots_pack_mxfp6e3m2_blackwell,
                    with_workspace(nk_dots_packed_mxfp6e3m2_blackwell, nk_dots_packed_workspace_mxfp6e3m2_blackwell));
    run_kernel_case("test_dots_launch_contract<mxfp8e4m3_t, cuda_backend_t>(nk_dots_packed_mxfp8e4m3_blackwell)",
                    test_dots_launch_contract<mxfp8e4m3_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_mxfp8e4m3_blackwell, nk_dots_pack_mxfp8e4m3_blackwell,
                    nk_dots_packed_mxfp8e4m3_blackwell, nk_dots_symmetric_mxfp8e4m3_blackwell);
    run_kernel_case("test_dots_launch_contract<mxfp6e2m3_t, cuda_backend_t>(nk_dots_packed_mxfp6e2m3_blackwell)",
                    test_dots_launch_contract<mxfp6e2m3_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_mxfp6e2m3_blackwell, nk_dots_pack_mxfp6e2m3_blackwell,
                    nk_dots_packed_mxfp6e2m3_blackwell, nk_dots_symmetric_mxfp6e2m3_blackwell);
    run_kernel_case("test_dots_launch_contract<mxfp6e3m2_t, cuda_backend_t>(nk_dots_packed_mxfp6e3m2_blackwell)",
                    test_dots_launch_contract<mxfp6e3m2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_mxfp6e3m2_blackwell, nk_dots_pack_mxfp6e3m2_blackwell,
                    nk_dots_packed_mxfp6e3m2_blackwell, nk_dots_symmetric_mxfp6e3m2_blackwell);
    run_kernel_case(
        "nk_dots_symmetric_mxfp8e4m3_blackwell", test_dots_symmetric<mxfp8e4m3_t, cuda_backend_t>, blackwell,
        with_workspace(nk_dots_symmetric_mxfp8e4m3_blackwell, nk_dots_symmetric_workspace_mxfp8e4m3_blackwell));
    run_kernel_case(
        "nk_dots_symmetric_mxfp6e2m3_blackwell", test_dots_symmetric<mxfp6e2m3_t, cuda_backend_t>, blackwell,
        with_workspace(nk_dots_symmetric_mxfp6e2m3_blackwell, nk_dots_symmetric_workspace_mxfp6e2m3_blackwell));
    run_kernel_case(
        "nk_dots_symmetric_mxfp6e3m2_blackwell", test_dots_symmetric<mxfp6e3m2_t, cuda_backend_t>, blackwell,
        with_workspace(nk_dots_symmetric_mxfp6e3m2_blackwell, nk_dots_symmetric_workspace_mxfp6e3m2_blackwell));
    run_kernel_case("nk_dots_packed_mxfp8e5m2_blackwell", test_dots_packed<mxfp8e5m2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_mxfp8e5m2_blackwell, nk_dots_packed_shape_mxfp8e5m2_blackwell,
                    nk_dots_pack_mxfp8e5m2_blackwell,
                    with_workspace(nk_dots_packed_mxfp8e5m2_blackwell, nk_dots_packed_workspace_mxfp8e5m2_blackwell));
    run_kernel_case("test_dots_launch_contract<mxfp8e5m2_t, cuda_backend_t>(nk_dots_packed_mxfp8e5m2_blackwell)",
                    test_dots_launch_contract<mxfp8e5m2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_mxfp8e5m2_blackwell, nk_dots_pack_mxfp8e5m2_blackwell,
                    nk_dots_packed_mxfp8e5m2_blackwell, nk_dots_symmetric_mxfp8e5m2_blackwell);
    run_kernel_case(
        "nk_dots_symmetric_mxfp8e5m2_blackwell", test_dots_symmetric<mxfp8e5m2_t, cuda_backend_t>, blackwell,
        with_workspace(nk_dots_symmetric_mxfp8e5m2_blackwell, nk_dots_symmetric_workspace_mxfp8e5m2_blackwell));
    run_kernel_case("nk_angulars_packed_bf16_blackwell", test_angulars_packed<bf16_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_bf16_blackwell, nk_dots_pack_bf16_blackwell,
                    with_workspace(nk_angulars_packed_bf16_blackwell, nk_angulars_packed_workspace_bf16_blackwell));
    run_kernel_case(
        "nk_angulars_symmetric_bf16_blackwell", test_angulars_symmetric<bf16_t, cuda_backend_t>, blackwell,
        with_workspace(nk_angulars_symmetric_bf16_blackwell, nk_angulars_symmetric_workspace_bf16_blackwell));
    run_kernel_case("nk_euclideans_packed_bf16_blackwell", test_euclideans_packed<bf16_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_bf16_blackwell, nk_dots_pack_bf16_blackwell,
                    with_workspace(nk_euclideans_packed_bf16_blackwell, nk_euclideans_packed_workspace_bf16_blackwell));
    run_kernel_case(
        "nk_euclideans_symmetric_bf16_blackwell", test_euclideans_symmetric<bf16_t, cuda_backend_t>, blackwell,
        with_workspace(nk_euclideans_symmetric_bf16_blackwell, nk_euclideans_symmetric_workspace_bf16_blackwell));
    run_kernel_case("nk_angulars_packed_f16_blackwell", test_angulars_packed<f16_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_f16_blackwell, nk_dots_pack_f16_blackwell,
                    with_workspace(nk_angulars_packed_f16_blackwell, nk_angulars_packed_workspace_f16_blackwell));
    run_kernel_case("nk_angulars_symmetric_f16_blackwell", test_angulars_symmetric<f16_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_angulars_symmetric_f16_blackwell, nk_angulars_symmetric_workspace_f16_blackwell));
    run_kernel_case("nk_euclideans_packed_f16_blackwell", test_euclideans_packed<f16_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_f16_blackwell, nk_dots_pack_f16_blackwell,
                    with_workspace(nk_euclideans_packed_f16_blackwell, nk_euclideans_packed_workspace_f16_blackwell));
    run_kernel_case(
        "nk_euclideans_symmetric_f16_blackwell", test_euclideans_symmetric<f16_t, cuda_backend_t>, blackwell,
        with_workspace(nk_euclideans_symmetric_f16_blackwell, nk_euclideans_symmetric_workspace_f16_blackwell));
    run_kernel_case("nk_angulars_packed_e5m2_blackwell", test_angulars_packed<e5m2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_e5m2_blackwell, nk_dots_pack_e5m2_blackwell,
                    with_workspace(nk_angulars_packed_e5m2_blackwell, nk_angulars_packed_workspace_e5m2_blackwell));
    run_kernel_case(
        "nk_angulars_symmetric_e5m2_blackwell", test_angulars_symmetric<e5m2_t, cuda_backend_t>, blackwell,
        with_workspace(nk_angulars_symmetric_e5m2_blackwell, nk_angulars_symmetric_workspace_e5m2_blackwell));
    run_kernel_case("nk_euclideans_packed_e5m2_blackwell", test_euclideans_packed<e5m2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_e5m2_blackwell, nk_dots_pack_e5m2_blackwell,
                    with_workspace(nk_euclideans_packed_e5m2_blackwell, nk_euclideans_packed_workspace_e5m2_blackwell));
    run_kernel_case(
        "nk_euclideans_symmetric_e5m2_blackwell", test_euclideans_symmetric<e5m2_t, cuda_backend_t>, blackwell,
        with_workspace(nk_euclideans_symmetric_e5m2_blackwell, nk_euclideans_symmetric_workspace_e5m2_blackwell));
    run_kernel_case("nk_angulars_packed_e4m3_blackwell", test_angulars_packed<e4m3_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_e4m3_blackwell, nk_dots_pack_e4m3_blackwell,
                    with_workspace(nk_angulars_packed_e4m3_blackwell, nk_angulars_packed_workspace_e4m3_blackwell));
    run_kernel_case(
        "nk_angulars_symmetric_e4m3_blackwell", test_angulars_symmetric<e4m3_t, cuda_backend_t>, blackwell,
        with_workspace(nk_angulars_symmetric_e4m3_blackwell, nk_angulars_symmetric_workspace_e4m3_blackwell));
    run_kernel_case("nk_euclideans_packed_e4m3_blackwell", test_euclideans_packed<e4m3_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_e4m3_blackwell, nk_dots_pack_e4m3_blackwell,
                    with_workspace(nk_euclideans_packed_e4m3_blackwell, nk_euclideans_packed_workspace_e4m3_blackwell));
    run_kernel_case(
        "nk_euclideans_symmetric_e4m3_blackwell", test_euclideans_symmetric<e4m3_t, cuda_backend_t>, blackwell,
        with_workspace(nk_euclideans_symmetric_e4m3_blackwell, nk_euclideans_symmetric_workspace_e4m3_blackwell));
    run_kernel_case("nk_angulars_packed_e3m2_blackwell", test_angulars_packed<e3m2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_e3m2_blackwell, nk_dots_pack_e3m2_blackwell,
                    with_workspace(nk_angulars_packed_e3m2_blackwell, nk_angulars_packed_workspace_e3m2_blackwell));
    run_kernel_case(
        "nk_angulars_symmetric_e3m2_blackwell", test_angulars_symmetric<e3m2_t, cuda_backend_t>, blackwell,
        with_workspace(nk_angulars_symmetric_e3m2_blackwell, nk_angulars_symmetric_workspace_e3m2_blackwell));
    run_kernel_case("nk_euclideans_packed_e3m2_blackwell", test_euclideans_packed<e3m2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_e3m2_blackwell, nk_dots_pack_e3m2_blackwell,
                    with_workspace(nk_euclideans_packed_e3m2_blackwell, nk_euclideans_packed_workspace_e3m2_blackwell));
    run_kernel_case(
        "nk_euclideans_symmetric_e3m2_blackwell", test_euclideans_symmetric<e3m2_t, cuda_backend_t>, blackwell,
        with_workspace(nk_euclideans_symmetric_e3m2_blackwell, nk_euclideans_symmetric_workspace_e3m2_blackwell));
    run_kernel_case("nk_angulars_packed_e2m3_blackwell", test_angulars_packed<e2m3_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_e2m3_blackwell, nk_dots_pack_e2m3_blackwell,
                    with_workspace(nk_angulars_packed_e2m3_blackwell, nk_angulars_packed_workspace_e2m3_blackwell));
    run_kernel_case(
        "nk_angulars_symmetric_e2m3_blackwell", test_angulars_symmetric<e2m3_t, cuda_backend_t>, blackwell,
        with_workspace(nk_angulars_symmetric_e2m3_blackwell, nk_angulars_symmetric_workspace_e2m3_blackwell));
    run_kernel_case("nk_euclideans_packed_e2m3_blackwell", test_euclideans_packed<e2m3_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_e2m3_blackwell, nk_dots_pack_e2m3_blackwell,
                    with_workspace(nk_euclideans_packed_e2m3_blackwell, nk_euclideans_packed_workspace_e2m3_blackwell));
    run_kernel_case(
        "nk_euclideans_symmetric_e2m3_blackwell", test_euclideans_symmetric<e2m3_t, cuda_backend_t>, blackwell,
        with_workspace(nk_euclideans_symmetric_e2m3_blackwell, nk_euclideans_symmetric_workspace_e2m3_blackwell));
    run_kernel_case("nk_angulars_packed_e2m1_blackwell", test_angulars_packed<e2m1x2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_e2m1_blackwell, nk_dots_pack_e2m1_blackwell,
                    with_workspace(nk_angulars_packed_e2m1_blackwell, nk_angulars_packed_workspace_e2m1_blackwell));
    run_kernel_case(
        "nk_angulars_symmetric_e2m1_blackwell", test_angulars_symmetric<e2m1x2_t, cuda_backend_t>, blackwell,
        with_workspace(nk_angulars_symmetric_e2m1_blackwell, nk_angulars_symmetric_workspace_e2m1_blackwell));
    run_kernel_case("nk_euclideans_packed_e2m1_blackwell", test_euclideans_packed<e2m1x2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_e2m1_blackwell, nk_dots_pack_e2m1_blackwell,
                    with_workspace(nk_euclideans_packed_e2m1_blackwell, nk_euclideans_packed_workspace_e2m1_blackwell));
    run_kernel_case(
        "nk_euclideans_symmetric_e2m1_blackwell", test_euclideans_symmetric<e2m1x2_t, cuda_backend_t>, blackwell,
        with_workspace(nk_euclideans_symmetric_e2m1_blackwell, nk_euclideans_symmetric_workspace_e2m1_blackwell));
    run_kernel_case("nk_angulars_packed_nvfp4_blackwell", test_angulars_packed<nvfp4_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_nvfp4_blackwell, nk_dots_pack_nvfp4_blackwell,
                    with_workspace(nk_angulars_packed_nvfp4_blackwell, nk_angulars_packed_workspace_nvfp4_blackwell));
    run_kernel_case(
        "nk_angulars_symmetric_nvfp4_blackwell", test_angulars_symmetric<nvfp4_t, cuda_backend_t>, blackwell,
        with_workspace(nk_angulars_symmetric_nvfp4_blackwell, nk_angulars_symmetric_workspace_nvfp4_blackwell));
    run_kernel_case(
        "nk_euclideans_packed_nvfp4_blackwell", test_euclideans_packed<nvfp4_t, cuda_backend_t>, blackwell,
        nk_dots_pack_size_nvfp4_blackwell, nk_dots_pack_nvfp4_blackwell,
        with_workspace(nk_euclideans_packed_nvfp4_blackwell, nk_euclideans_packed_workspace_nvfp4_blackwell));
    run_kernel_case(
        "nk_euclideans_symmetric_nvfp4_blackwell", test_euclideans_symmetric<nvfp4_t, cuda_backend_t>, blackwell,
        with_workspace(nk_euclideans_symmetric_nvfp4_blackwell, nk_euclideans_symmetric_workspace_nvfp4_blackwell));
    run_kernel_case("nk_angulars_packed_mxfp4_blackwell", test_angulars_packed<mxfp4_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_mxfp4_blackwell, nk_dots_pack_mxfp4_blackwell,
                    with_workspace(nk_angulars_packed_mxfp4_blackwell, nk_angulars_packed_workspace_mxfp4_blackwell));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp4_blackwell", test_angulars_symmetric<mxfp4_t, cuda_backend_t>, blackwell,
        with_workspace(nk_angulars_symmetric_mxfp4_blackwell, nk_angulars_symmetric_workspace_mxfp4_blackwell));
    run_kernel_case(
        "nk_euclideans_packed_mxfp4_blackwell", test_euclideans_packed<mxfp4_t, cuda_backend_t>, blackwell,
        nk_dots_pack_size_mxfp4_blackwell, nk_dots_pack_mxfp4_blackwell,
        with_workspace(nk_euclideans_packed_mxfp4_blackwell, nk_euclideans_packed_workspace_mxfp4_blackwell));
    run_kernel_case(
        "nk_euclideans_symmetric_mxfp4_blackwell", test_euclideans_symmetric<mxfp4_t, cuda_backend_t>, blackwell,
        with_workspace(nk_euclideans_symmetric_mxfp4_blackwell, nk_euclideans_symmetric_workspace_mxfp4_blackwell));
    run_kernel_case(
        "nk_angulars_packed_mxfp8e4m3_blackwell", test_angulars_packed<mxfp8e4m3_t, cuda_backend_t>, blackwell,
        nk_dots_pack_size_mxfp8e4m3_blackwell, nk_dots_pack_mxfp8e4m3_blackwell,
        with_workspace(nk_angulars_packed_mxfp8e4m3_blackwell, nk_angulars_packed_workspace_mxfp8e4m3_blackwell));
    run_kernel_case(
        "nk_angulars_packed_mxfp6e2m3_blackwell", test_angulars_packed<mxfp6e2m3_t, cuda_backend_t>, blackwell,
        nk_dots_pack_size_mxfp6e2m3_blackwell, nk_dots_pack_mxfp6e2m3_blackwell,
        with_workspace(nk_angulars_packed_mxfp6e2m3_blackwell, nk_angulars_packed_workspace_mxfp6e2m3_blackwell));
    run_kernel_case(
        "nk_angulars_packed_mxfp6e3m2_blackwell", test_angulars_packed<mxfp6e3m2_t, cuda_backend_t>, blackwell,
        nk_dots_pack_size_mxfp6e3m2_blackwell, nk_dots_pack_mxfp6e3m2_blackwell,
        with_workspace(nk_angulars_packed_mxfp6e3m2_blackwell, nk_angulars_packed_workspace_mxfp6e3m2_blackwell));
    run_kernel_case(
        "nk_angulars_packed_mxfp6e2m3_blackwell", test_angulars_packed<mxfp6e2m3_t, cuda_backend_t>, blackwell,
        nk_dots_pack_size_mxfp6e2m3_blackwell, nk_dots_pack_mxfp6e2m3_blackwell,
        with_workspace(nk_angulars_packed_mxfp6e2m3_blackwell, nk_angulars_packed_workspace_mxfp6e2m3_blackwell));
    run_kernel_case(
        "nk_angulars_packed_mxfp6e3m2_blackwell", test_angulars_packed<mxfp6e3m2_t, cuda_backend_t>, blackwell,
        nk_dots_pack_size_mxfp6e3m2_blackwell, nk_dots_pack_mxfp6e3m2_blackwell,
        with_workspace(nk_angulars_packed_mxfp6e3m2_blackwell, nk_angulars_packed_workspace_mxfp6e3m2_blackwell));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp8e4m3_blackwell", test_angulars_symmetric<mxfp8e4m3_t, cuda_backend_t>, blackwell,
        with_workspace(nk_angulars_symmetric_mxfp8e4m3_blackwell, nk_angulars_symmetric_workspace_mxfp8e4m3_blackwell));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp6e2m3_blackwell", test_angulars_symmetric<mxfp6e2m3_t, cuda_backend_t>, blackwell,
        with_workspace(nk_angulars_symmetric_mxfp6e2m3_blackwell, nk_angulars_symmetric_workspace_mxfp6e2m3_blackwell));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp6e3m2_blackwell", test_angulars_symmetric<mxfp6e3m2_t, cuda_backend_t>, blackwell,
        with_workspace(nk_angulars_symmetric_mxfp6e3m2_blackwell, nk_angulars_symmetric_workspace_mxfp6e3m2_blackwell));
    run_kernel_case(
        "nk_euclideans_packed_mxfp8e4m3_blackwell", test_euclideans_packed<mxfp8e4m3_t, cuda_backend_t>, blackwell,
        nk_dots_pack_size_mxfp8e4m3_blackwell, nk_dots_pack_mxfp8e4m3_blackwell,
        with_workspace(nk_euclideans_packed_mxfp8e4m3_blackwell, nk_euclideans_packed_workspace_mxfp8e4m3_blackwell));
    run_kernel_case(
        "nk_euclideans_packed_mxfp6e2m3_blackwell", test_euclideans_packed<mxfp6e2m3_t, cuda_backend_t>, blackwell,
        nk_dots_pack_size_mxfp6e2m3_blackwell, nk_dots_pack_mxfp6e2m3_blackwell,
        with_workspace(nk_euclideans_packed_mxfp6e2m3_blackwell, nk_euclideans_packed_workspace_mxfp6e2m3_blackwell));
    run_kernel_case(
        "nk_euclideans_packed_mxfp6e3m2_blackwell", test_euclideans_packed<mxfp6e3m2_t, cuda_backend_t>, blackwell,
        nk_dots_pack_size_mxfp6e3m2_blackwell, nk_dots_pack_mxfp6e3m2_blackwell,
        with_workspace(nk_euclideans_packed_mxfp6e3m2_blackwell, nk_euclideans_packed_workspace_mxfp6e3m2_blackwell));
    run_kernel_case(
        "nk_euclideans_packed_mxfp6e2m3_blackwell", test_euclideans_packed<mxfp6e2m3_t, cuda_backend_t>, blackwell,
        nk_dots_pack_size_mxfp6e2m3_blackwell, nk_dots_pack_mxfp6e2m3_blackwell,
        with_workspace(nk_euclideans_packed_mxfp6e2m3_blackwell, nk_euclideans_packed_workspace_mxfp6e2m3_blackwell));
    run_kernel_case(
        "nk_euclideans_packed_mxfp6e3m2_blackwell", test_euclideans_packed<mxfp6e3m2_t, cuda_backend_t>, blackwell,
        nk_dots_pack_size_mxfp6e3m2_blackwell, nk_dots_pack_mxfp6e3m2_blackwell,
        with_workspace(nk_euclideans_packed_mxfp6e3m2_blackwell, nk_euclideans_packed_workspace_mxfp6e3m2_blackwell));
    run_kernel_case("nk_euclideans_symmetric_mxfp8e4m3_blackwell",
                    test_euclideans_symmetric<mxfp8e4m3_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_euclideans_symmetric_mxfp8e4m3_blackwell,
                                   nk_euclideans_symmetric_workspace_mxfp8e4m3_blackwell));
    run_kernel_case("nk_euclideans_symmetric_mxfp6e2m3_blackwell",
                    test_euclideans_symmetric<mxfp6e2m3_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_euclideans_symmetric_mxfp6e2m3_blackwell,
                                   nk_euclideans_symmetric_workspace_mxfp6e2m3_blackwell));
    run_kernel_case("nk_euclideans_symmetric_mxfp6e3m2_blackwell",
                    test_euclideans_symmetric<mxfp6e3m2_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_euclideans_symmetric_mxfp6e3m2_blackwell,
                                   nk_euclideans_symmetric_workspace_mxfp6e3m2_blackwell));
    run_kernel_case(
        "nk_angulars_packed_mxfp8e5m2_blackwell", test_angulars_packed<mxfp8e5m2_t, cuda_backend_t>, blackwell,
        nk_dots_pack_size_mxfp8e5m2_blackwell, nk_dots_pack_mxfp8e5m2_blackwell,
        with_workspace(nk_angulars_packed_mxfp8e5m2_blackwell, nk_angulars_packed_workspace_mxfp8e5m2_blackwell));
    run_kernel_case(
        "nk_angulars_symmetric_mxfp8e5m2_blackwell", test_angulars_symmetric<mxfp8e5m2_t, cuda_backend_t>, blackwell,
        with_workspace(nk_angulars_symmetric_mxfp8e5m2_blackwell, nk_angulars_symmetric_workspace_mxfp8e5m2_blackwell));
    run_kernel_case(
        "nk_euclideans_packed_mxfp8e5m2_blackwell", test_euclideans_packed<mxfp8e5m2_t, cuda_backend_t>, blackwell,
        nk_dots_pack_size_mxfp8e5m2_blackwell, nk_dots_pack_mxfp8e5m2_blackwell,
        with_workspace(nk_euclideans_packed_mxfp8e5m2_blackwell, nk_euclideans_packed_workspace_mxfp8e5m2_blackwell));
    run_kernel_case("nk_euclideans_symmetric_mxfp8e5m2_blackwell",
                    test_euclideans_symmetric<mxfp8e5m2_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_euclideans_symmetric_mxfp8e5m2_blackwell,
                                   nk_euclideans_symmetric_workspace_mxfp8e5m2_blackwell));
    run_kernel_case("nk_dots_packed_i8_blackwell", test_dots_packed<i8_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_i8_blackwell, nk_dots_packed_shape_i8_blackwell, nk_dots_pack_i8_blackwell,
                    with_workspace(nk_dots_packed_i8_blackwell, nk_dots_packed_workspace_i8_blackwell));
    run_kernel_case("test_dots_launch_contract<i8_t, cuda_backend_t>(nk_dots_packed_i8_blackwell)",
                    test_dots_launch_contract<i8_t, cuda_backend_t>, blackwell, nk_dots_pack_size_i8_blackwell,
                    nk_dots_pack_i8_blackwell, nk_dots_packed_i8_blackwell, nk_dots_symmetric_i8_blackwell);
    run_kernel_case("nk_dots_symmetric_i8_blackwell", test_dots_symmetric<i8_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_dots_symmetric_i8_blackwell, nk_dots_symmetric_workspace_i8_blackwell));
    run_kernel_case("nk_dots_packed_u8_blackwell", test_dots_packed<u8_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_u8_blackwell, nk_dots_packed_shape_u8_blackwell, nk_dots_pack_u8_blackwell,
                    with_workspace(nk_dots_packed_u8_blackwell, nk_dots_packed_workspace_u8_blackwell));
    run_kernel_case("test_dots_launch_contract<u8_t, cuda_backend_t>(nk_dots_packed_u8_blackwell)",
                    test_dots_launch_contract<u8_t, cuda_backend_t>, blackwell, nk_dots_pack_size_u8_blackwell,
                    nk_dots_pack_u8_blackwell, nk_dots_packed_u8_blackwell, nk_dots_symmetric_u8_blackwell);
    run_kernel_case("nk_dots_symmetric_u8_blackwell", test_dots_symmetric<u8_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_dots_symmetric_u8_blackwell, nk_dots_symmetric_workspace_u8_blackwell));
    run_kernel_case("nk_dots_packed_i4_blackwell", test_dots_packed<i4x2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_i4_blackwell, nk_dots_packed_shape_i4_blackwell, nk_dots_pack_i4_blackwell,
                    with_workspace(nk_dots_packed_i4_blackwell, nk_dots_packed_workspace_i4_blackwell));
    run_kernel_case("test_dots_launch_contract<i4x2_t, cuda_backend_t>(nk_dots_packed_i4_blackwell)",
                    test_dots_launch_contract<i4x2_t, cuda_backend_t>, blackwell, nk_dots_pack_size_i4_blackwell,
                    nk_dots_pack_i4_blackwell, nk_dots_packed_i4_blackwell, nk_dots_symmetric_i4_blackwell);
    run_kernel_case("nk_dots_symmetric_i4_blackwell", test_dots_symmetric<i4x2_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_dots_symmetric_i4_blackwell, nk_dots_symmetric_workspace_i4_blackwell));
    run_kernel_case("nk_dots_packed_u4_blackwell", test_dots_packed<u4x2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_u4_blackwell, nk_dots_packed_shape_u4_blackwell, nk_dots_pack_u4_blackwell,
                    with_workspace(nk_dots_packed_u4_blackwell, nk_dots_packed_workspace_u4_blackwell));
    run_kernel_case("test_dots_launch_contract<u4x2_t, cuda_backend_t>(nk_dots_packed_u4_blackwell)",
                    test_dots_launch_contract<u4x2_t, cuda_backend_t>, blackwell, nk_dots_pack_size_u4_blackwell,
                    nk_dots_pack_u4_blackwell, nk_dots_packed_u4_blackwell, nk_dots_symmetric_u4_blackwell);
    run_kernel_case("nk_dots_symmetric_u4_blackwell", test_dots_symmetric<u4x2_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_dots_symmetric_u4_blackwell, nk_dots_symmetric_workspace_u4_blackwell));
    run_kernel_case("nk_angulars_packed_i8_blackwell", test_angulars_packed<i8_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_i8_blackwell, nk_dots_pack_i8_blackwell,
                    with_workspace(nk_angulars_packed_i8_blackwell, nk_angulars_packed_workspace_i8_blackwell));
    run_kernel_case("nk_angulars_symmetric_i8_blackwell", test_angulars_symmetric<i8_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_angulars_symmetric_i8_blackwell, nk_angulars_symmetric_workspace_i8_blackwell));
    run_kernel_case("nk_euclideans_packed_i8_blackwell", test_euclideans_packed<i8_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_i8_blackwell, nk_dots_pack_i8_blackwell,
                    with_workspace(nk_euclideans_packed_i8_blackwell, nk_euclideans_packed_workspace_i8_blackwell));
    run_kernel_case(
        "nk_euclideans_symmetric_i8_blackwell", test_euclideans_symmetric<i8_t, cuda_backend_t>, blackwell,
        with_workspace(nk_euclideans_symmetric_i8_blackwell, nk_euclideans_symmetric_workspace_i8_blackwell));
    run_kernel_case("nk_angulars_packed_u8_blackwell", test_angulars_packed<u8_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_u8_blackwell, nk_dots_pack_u8_blackwell,
                    with_workspace(nk_angulars_packed_u8_blackwell, nk_angulars_packed_workspace_u8_blackwell));
    run_kernel_case("nk_angulars_symmetric_u8_blackwell", test_angulars_symmetric<u8_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_angulars_symmetric_u8_blackwell, nk_angulars_symmetric_workspace_u8_blackwell));
    run_kernel_case("nk_euclideans_packed_u8_blackwell", test_euclideans_packed<u8_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_u8_blackwell, nk_dots_pack_u8_blackwell,
                    with_workspace(nk_euclideans_packed_u8_blackwell, nk_euclideans_packed_workspace_u8_blackwell));
    run_kernel_case(
        "nk_euclideans_symmetric_u8_blackwell", test_euclideans_symmetric<u8_t, cuda_backend_t>, blackwell,
        with_workspace(nk_euclideans_symmetric_u8_blackwell, nk_euclideans_symmetric_workspace_u8_blackwell));
    run_kernel_case("nk_angulars_packed_i4_blackwell", test_angulars_packed<i4x2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_i4_blackwell, nk_dots_pack_i4_blackwell,
                    with_workspace(nk_angulars_packed_i4_blackwell, nk_angulars_packed_workspace_i4_blackwell));
    run_kernel_case("nk_angulars_symmetric_i4_blackwell", test_angulars_symmetric<i4x2_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_angulars_symmetric_i4_blackwell, nk_angulars_symmetric_workspace_i4_blackwell));
    run_kernel_case("nk_euclideans_packed_i4_blackwell", test_euclideans_packed<i4x2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_i4_blackwell, nk_dots_pack_i4_blackwell,
                    with_workspace(nk_euclideans_packed_i4_blackwell, nk_euclideans_packed_workspace_i4_blackwell));
    run_kernel_case(
        "nk_euclideans_symmetric_i4_blackwell", test_euclideans_symmetric<i4x2_t, cuda_backend_t>, blackwell,
        with_workspace(nk_euclideans_symmetric_i4_blackwell, nk_euclideans_symmetric_workspace_i4_blackwell));
    run_kernel_case("nk_angulars_packed_u4_blackwell", test_angulars_packed<u4x2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_u4_blackwell, nk_dots_pack_u4_blackwell,
                    with_workspace(nk_angulars_packed_u4_blackwell, nk_angulars_packed_workspace_u4_blackwell));
    run_kernel_case("nk_angulars_symmetric_u4_blackwell", test_angulars_symmetric<u4x2_t, cuda_backend_t>, blackwell,
                    with_workspace(nk_angulars_symmetric_u4_blackwell, nk_angulars_symmetric_workspace_u4_blackwell));
    run_kernel_case("nk_euclideans_packed_u4_blackwell", test_euclideans_packed<u4x2_t, cuda_backend_t>, blackwell,
                    nk_dots_pack_size_u4_blackwell, nk_dots_pack_u4_blackwell,
                    with_workspace(nk_euclideans_packed_u4_blackwell, nk_euclideans_packed_workspace_u4_blackwell));
    run_kernel_case(
        "nk_euclideans_symmetric_u4_blackwell", test_euclideans_symmetric<u4x2_t, cuda_backend_t>, blackwell,
        with_workspace(nk_euclideans_symmetric_u4_blackwell, nk_euclideans_symmetric_workspace_u4_blackwell));
    run_kernel_case("nk_attention_packed_bf16_blackwell",
                    test_attention_packed<bf16_t, cuda_backend_t, attention_weights_t::bits_8_k>, blackwell,
                    nk_attention_pack_size_bf16_blackwell, nk_attention_pack_bf16_blackwell,
                    with_workspace(nk_attention_packed_bf16_blackwell, nk_attention_packed_workspace_bf16_blackwell));
    run_kernel_case("nk_attention_packed_f16_blackwell",
                    test_attention_packed<f16_t, cuda_backend_t, attention_weights_t::bits_11_k>, blackwell,
                    nk_attention_pack_size_f16_blackwell, nk_attention_pack_f16_blackwell,
                    with_workspace(nk_attention_packed_f16_blackwell, nk_attention_packed_workspace_f16_blackwell));
    run_kernel_case("nk_attention_packed_e4m3_blackwell",
                    test_attention_packed<e4m3_t, cuda_backend_t, attention_weights_t::bits_4_k>, blackwell,
                    nk_attention_pack_size_e4m3_blackwell, nk_attention_pack_e4m3_blackwell,
                    with_workspace(nk_attention_packed_e4m3_blackwell, nk_attention_packed_workspace_e4m3_blackwell));
    run_kernel_case("nk_attention_packed_nvfp4_blackwell", test_attention_packed<nvfp4_t, cuda_backend_t>, blackwell,
                    nk_attention_pack_size_nvfp4_blackwell, nk_attention_pack_nvfp4_blackwell,
                    with_workspace(nk_attention_packed_nvfp4_blackwell, nk_attention_packed_workspace_nvfp4_blackwell));
    run_kernel_case("nk_attention_append_bf16_blackwell", test_attention_append<bf16_t, cuda_backend_t>, blackwell,
                    nk_attention_pack_size_bf16_blackwell, nk_attention_packed_shape_bf16_blackwell,
                    nk_attention_pack_bf16_blackwell, nk_attention_append_bf16_blackwell);
    run_kernel_case("nk_attention_append_f16_blackwell", test_attention_append<f16_t, cuda_backend_t>, blackwell,
                    nk_attention_pack_size_f16_blackwell, nk_attention_packed_shape_f16_blackwell,
                    nk_attention_pack_f16_blackwell, nk_attention_append_f16_blackwell);
    run_kernel_case("nk_attention_append_e4m3_blackwell", test_attention_append<e4m3_t, cuda_backend_t>, blackwell,
                    nk_attention_pack_size_e4m3_blackwell, nk_attention_packed_shape_e4m3_blackwell,
                    nk_attention_pack_e4m3_blackwell, nk_attention_append_e4m3_blackwell);
    run_kernel_case("nk_attention_append_i8_blackwell", test_attention_append<i8_t, cuda_backend_t>, blackwell,
                    nk_attention_pack_size_i8_blackwell, nk_attention_packed_shape_i8_blackwell,
                    nk_attention_pack_i8_blackwell, nk_attention_append_i8_blackwell);
    run_kernel_case("nk_attention_append_nvfp4_blackwell", test_attention_append<nvfp4_t, cuda_backend_t>, blackwell,
                    nk_attention_pack_size_nvfp4_blackwell, nk_attention_packed_shape_nvfp4_blackwell,
                    nk_attention_pack_nvfp4_blackwell, nk_attention_append_nvfp4_blackwell);
    run_kernel_case("nk_attention_packed_i8_blackwell",
                    test_attention_packed<i8_t, cuda_backend_t, attention_weights_t::bits_8_k>, blackwell,
                    nk_attention_pack_size_i8_blackwell, nk_attention_pack_i8_blackwell,
                    with_workspace(nk_attention_packed_i8_blackwell, nk_attention_packed_workspace_i8_blackwell));
    run_kernel_case("nk_attention_packed_gradients_bf16_blackwell",
                    test_attention_packed_gradients<bf16_t, cuda_backend_t>, blackwell,
                    nk_attention_pack_size_bf16_blackwell, nk_attention_pack_bf16_blackwell,
                    with_workspace(nk_attention_packed_gradients_bf16_blackwell,
                                   nk_attention_packed_gradients_workspace_bf16_blackwell));
    run_kernel_case("nk_rmsds_packed_f16_blackwell", test_rmsds_packed<f16_t, cuda_backend_t, device_pack_f16_cuda>,
                    blackwell, nk_rmsds_packed_f16_blackwell);
    run_kernel_case("nk_chamfers_packed_f16_blackwell",
                    test_shapes_flips<f16_t, nk_kernel_chamfers_packed_k, cuda_backend_t, device_pack_f16_cuda>,
                    blackwell, nk_chamfers_packed_f16_blackwell);
    run_kernel_case("nk_hausdorffs_packed_f16_blackwell",
                    test_shapes_flips<f16_t, nk_kernel_hausdorffs_packed_k, cuda_backend_t, device_pack_f16_cuda>,
                    blackwell, nk_hausdorffs_packed_f16_blackwell);
#endif // NUMKONG_TARGET_BLACKWELL

#if NUMKONG_TARGET_BLACKWELLRTX
    auto const blackwellrtx = nk_cap_blackwellrtx_k;
    run_kernel_case("test_dots_packs_in_stream_order<e4m3_t>(nk_dots_packed_e4m3_blackwellrtx)",
                    test_dots_packs_in_stream_order<e4m3_t>, blackwellrtx, nk_dots_pack_size_e4m3_blackwellrtx,
                    nk_dots_packed_shape_e4m3_blackwellrtx, nk_dots_pack_e4m3_blackwellrtx,
                    with_workspace(nk_dots_packed_e4m3_blackwellrtx, nk_dots_packed_workspace_e4m3_blackwellrtx));
    run_kernel_case(
        "test_dots_warmed_calls<e4m3_t>(nk_dots_packed_e4m3_blackwellrtx)", test_dots_warmed_calls<e4m3_t>,
        blackwellrtx, nk_dots_pack_size_e4m3_blackwellrtx, nk_dots_pack_e4m3_blackwellrtx,
        with_workspace(nk_dots_packed_e4m3_blackwellrtx, nk_dots_packed_workspace_e4m3_blackwellrtx),
        with_workspace(nk_dots_symmetric_e4m3_blackwellrtx, nk_dots_symmetric_workspace_e4m3_blackwellrtx),
        with_workspace(nk_angulars_packed_e4m3_blackwellrtx, nk_angulars_packed_workspace_e4m3_blackwellrtx));
    run_kernel_case(
        "test_attention_warmed_calls<e4m3_t>(nk_attention_packed_e4m3_blackwellrtx)",
        test_attention_warmed_calls<e4m3_t>, blackwellrtx, nk_attention_pack_size_e4m3_blackwellrtx,
        nk_attention_pack_e4m3_blackwellrtx,
        with_workspace(nk_attention_packed_e4m3_blackwellrtx, nk_attention_packed_workspace_e4m3_blackwellrtx),
        nk_attention_append_e4m3_blackwellrtx);
    run_kernel_case("nk_dots_packed_e5m2_blackwellrtx", test_dots_packed<e5m2_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_e5m2_blackwellrtx, nk_dots_packed_shape_e5m2_blackwellrtx,
                    nk_dots_pack_e5m2_blackwellrtx,
                    with_workspace(nk_dots_packed_e5m2_blackwellrtx, nk_dots_packed_workspace_e5m2_blackwellrtx));
    run_kernel_case("test_dots_launch_contract<e5m2_t, cuda_backend_t>(nk_dots_packed_e5m2_blackwellrtx)",
                    test_dots_launch_contract<e5m2_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_e5m2_blackwellrtx, nk_dots_pack_e5m2_blackwellrtx,
                    nk_dots_packed_e5m2_blackwellrtx, nk_dots_symmetric_e5m2_blackwellrtx);
    run_kernel_case("nk_dots_symmetric_e5m2_blackwellrtx", test_dots_symmetric<e5m2_t, cuda_backend_t>, blackwellrtx,
                    with_workspace(nk_dots_symmetric_e5m2_blackwellrtx, nk_dots_symmetric_workspace_e5m2_blackwellrtx));
    run_kernel_case("nk_dots_packed_e4m3_blackwellrtx", test_dots_packed<e4m3_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_e4m3_blackwellrtx, nk_dots_packed_shape_e4m3_blackwellrtx,
                    nk_dots_pack_e4m3_blackwellrtx,
                    with_workspace(nk_dots_packed_e4m3_blackwellrtx, nk_dots_packed_workspace_e4m3_blackwellrtx));
    run_kernel_case("test_dots_launch_contract<e4m3_t, cuda_backend_t>(nk_dots_packed_e4m3_blackwellrtx)",
                    test_dots_launch_contract<e4m3_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_e4m3_blackwellrtx, nk_dots_pack_e4m3_blackwellrtx,
                    nk_dots_packed_e4m3_blackwellrtx, nk_dots_symmetric_e4m3_blackwellrtx);
    run_kernel_case("nk_dots_symmetric_e4m3_blackwellrtx", test_dots_symmetric<e4m3_t, cuda_backend_t>, blackwellrtx,
                    with_workspace(nk_dots_symmetric_e4m3_blackwellrtx, nk_dots_symmetric_workspace_e4m3_blackwellrtx));
    run_kernel_case("nk_dots_packed_e3m2_blackwellrtx", test_dots_packed<e3m2_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_e3m2_blackwellrtx, nk_dots_packed_shape_e3m2_blackwellrtx,
                    nk_dots_pack_e3m2_blackwellrtx,
                    with_workspace(nk_dots_packed_e3m2_blackwellrtx, nk_dots_packed_workspace_e3m2_blackwellrtx));
    run_kernel_case("test_dots_launch_contract<e3m2_t, cuda_backend_t>(nk_dots_packed_e3m2_blackwellrtx)",
                    test_dots_launch_contract<e3m2_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_e3m2_blackwellrtx, nk_dots_pack_e3m2_blackwellrtx,
                    nk_dots_packed_e3m2_blackwellrtx, nk_dots_symmetric_e3m2_blackwellrtx);
    run_kernel_case("nk_dots_symmetric_e3m2_blackwellrtx", test_dots_symmetric<e3m2_t, cuda_backend_t>, blackwellrtx,
                    with_workspace(nk_dots_symmetric_e3m2_blackwellrtx, nk_dots_symmetric_workspace_e3m2_blackwellrtx));
    run_kernel_case("nk_dots_packed_e2m3_blackwellrtx", test_dots_packed<e2m3_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_e2m3_blackwellrtx, nk_dots_packed_shape_e2m3_blackwellrtx,
                    nk_dots_pack_e2m3_blackwellrtx,
                    with_workspace(nk_dots_packed_e2m3_blackwellrtx, nk_dots_packed_workspace_e2m3_blackwellrtx));
    run_kernel_case("test_dots_launch_contract<e2m3_t, cuda_backend_t>(nk_dots_packed_e2m3_blackwellrtx)",
                    test_dots_launch_contract<e2m3_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_e2m3_blackwellrtx, nk_dots_pack_e2m3_blackwellrtx,
                    nk_dots_packed_e2m3_blackwellrtx, nk_dots_symmetric_e2m3_blackwellrtx);
    run_kernel_case("nk_dots_symmetric_e2m3_blackwellrtx", test_dots_symmetric<e2m3_t, cuda_backend_t>, blackwellrtx,
                    with_workspace(nk_dots_symmetric_e2m3_blackwellrtx, nk_dots_symmetric_workspace_e2m3_blackwellrtx));
    run_kernel_case("nk_dots_packed_e2m1_blackwellrtx", test_dots_packed<e2m1x2_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_e2m1_blackwellrtx, nk_dots_packed_shape_e2m1_blackwellrtx,
                    nk_dots_pack_e2m1_blackwellrtx,
                    with_workspace(nk_dots_packed_e2m1_blackwellrtx, nk_dots_packed_workspace_e2m1_blackwellrtx));
    run_kernel_case("test_dots_launch_contract<e2m1x2_t, cuda_backend_t>(nk_dots_packed_e2m1_blackwellrtx)",
                    test_dots_launch_contract<e2m1x2_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_e2m1_blackwellrtx, nk_dots_pack_e2m1_blackwellrtx,
                    nk_dots_packed_e2m1_blackwellrtx, nk_dots_symmetric_e2m1_blackwellrtx);
    run_kernel_case("nk_dots_symmetric_e2m1_blackwellrtx", test_dots_symmetric<e2m1x2_t, cuda_backend_t>, blackwellrtx,
                    with_workspace(nk_dots_symmetric_e2m1_blackwellrtx, nk_dots_symmetric_workspace_e2m1_blackwellrtx));
    run_kernel_case("nk_dots_packed_nvfp4_blackwellrtx", test_dots_packed<nvfp4_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_nvfp4_blackwellrtx, nk_dots_packed_shape_nvfp4_blackwellrtx,
                    nk_dots_pack_nvfp4_blackwellrtx,
                    with_workspace(nk_dots_packed_nvfp4_blackwellrtx, nk_dots_packed_workspace_nvfp4_blackwellrtx));
    run_kernel_case("nk_dots_packed_mxfp4_blackwellrtx", test_dots_packed<mxfp4_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_mxfp4_blackwellrtx, nk_dots_packed_shape_mxfp4_blackwellrtx,
                    nk_dots_pack_mxfp4_blackwellrtx,
                    with_workspace(nk_dots_packed_mxfp4_blackwellrtx, nk_dots_packed_workspace_mxfp4_blackwellrtx));
    run_kernel_case(
        "nk_dots_packed_mxfp6e2m3_blackwellrtx", test_dots_packed<mxfp6e2m3_t, cuda_backend_t>, blackwellrtx,
        nk_dots_pack_size_mxfp6e2m3_blackwellrtx, nk_dots_packed_shape_mxfp6e2m3_blackwellrtx,
        nk_dots_pack_mxfp6e2m3_blackwellrtx,
        with_workspace(nk_dots_packed_mxfp6e2m3_blackwellrtx, nk_dots_packed_workspace_mxfp6e2m3_blackwellrtx));
    run_kernel_case(
        "nk_dots_packed_mxfp6e3m2_blackwellrtx", test_dots_packed<mxfp6e3m2_t, cuda_backend_t>, blackwellrtx,
        nk_dots_pack_size_mxfp6e3m2_blackwellrtx, nk_dots_packed_shape_mxfp6e3m2_blackwellrtx,
        nk_dots_pack_mxfp6e3m2_blackwellrtx,
        with_workspace(nk_dots_packed_mxfp6e3m2_blackwellrtx, nk_dots_packed_workspace_mxfp6e3m2_blackwellrtx));
    run_kernel_case(
        "nk_dots_packed_mxfp8e4m3_blackwellrtx", test_dots_packed<mxfp8e4m3_t, cuda_backend_t>, blackwellrtx,
        nk_dots_pack_size_mxfp8e4m3_blackwellrtx, nk_dots_packed_shape_mxfp8e4m3_blackwellrtx,
        nk_dots_pack_mxfp8e4m3_blackwellrtx,
        with_workspace(nk_dots_packed_mxfp8e4m3_blackwellrtx, nk_dots_packed_workspace_mxfp8e4m3_blackwellrtx));
    run_kernel_case(
        "nk_dots_packed_mxfp8e5m2_blackwellrtx", test_dots_packed<mxfp8e5m2_t, cuda_backend_t>, blackwellrtx,
        nk_dots_pack_size_mxfp8e5m2_blackwellrtx, nk_dots_packed_shape_mxfp8e5m2_blackwellrtx,
        nk_dots_pack_mxfp8e5m2_blackwellrtx,
        with_workspace(nk_dots_packed_mxfp8e5m2_blackwellrtx, nk_dots_packed_workspace_mxfp8e5m2_blackwellrtx));
    run_kernel_case("test_dots_launch_contract<nvfp4_t, cuda_backend_t>(nk_dots_packed_nvfp4_blackwellrtx)",
                    test_dots_launch_contract<nvfp4_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_nvfp4_blackwellrtx, nk_dots_pack_nvfp4_blackwellrtx,
                    nk_dots_packed_nvfp4_blackwellrtx, nk_dots_symmetric_nvfp4_blackwellrtx);
    run_kernel_case("test_dots_launch_contract<mxfp4_t, cuda_backend_t>(nk_dots_packed_mxfp4_blackwellrtx)",
                    test_dots_launch_contract<mxfp4_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_mxfp4_blackwellrtx, nk_dots_pack_mxfp4_blackwellrtx,
                    nk_dots_packed_mxfp4_blackwellrtx, nk_dots_symmetric_mxfp4_blackwellrtx);
    run_kernel_case("test_dots_launch_contract<mxfp6e2m3_t, cuda_backend_t>(nk_dots_packed_mxfp6e2m3_blackwellrtx)",
                    test_dots_launch_contract<mxfp6e2m3_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_mxfp6e2m3_blackwellrtx, nk_dots_pack_mxfp6e2m3_blackwellrtx,
                    nk_dots_packed_mxfp6e2m3_blackwellrtx, nk_dots_symmetric_mxfp6e2m3_blackwellrtx);
    run_kernel_case("test_dots_launch_contract<mxfp6e3m2_t, cuda_backend_t>(nk_dots_packed_mxfp6e3m2_blackwellrtx)",
                    test_dots_launch_contract<mxfp6e3m2_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_mxfp6e3m2_blackwellrtx, nk_dots_pack_mxfp6e3m2_blackwellrtx,
                    nk_dots_packed_mxfp6e3m2_blackwellrtx, nk_dots_symmetric_mxfp6e3m2_blackwellrtx);
    run_kernel_case("test_dots_launch_contract<mxfp8e4m3_t, cuda_backend_t>(nk_dots_packed_mxfp8e4m3_blackwellrtx)",
                    test_dots_launch_contract<mxfp8e4m3_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_mxfp8e4m3_blackwellrtx, nk_dots_pack_mxfp8e4m3_blackwellrtx,
                    nk_dots_packed_mxfp8e4m3_blackwellrtx, nk_dots_symmetric_mxfp8e4m3_blackwellrtx);
    run_kernel_case("test_dots_launch_contract<mxfp8e5m2_t, cuda_backend_t>(nk_dots_packed_mxfp8e5m2_blackwellrtx)",
                    test_dots_launch_contract<mxfp8e5m2_t, cuda_backend_t>, blackwellrtx,
                    nk_dots_pack_size_mxfp8e5m2_blackwellrtx, nk_dots_pack_mxfp8e5m2_blackwellrtx,
                    nk_dots_packed_mxfp8e5m2_blackwellrtx, nk_dots_symmetric_mxfp8e5m2_blackwellrtx);
    run_kernel_case(
        "nk_dots_symmetric_nvfp4_blackwellrtx", test_dots_symmetric<nvfp4_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_dots_symmetric_nvfp4_blackwellrtx, nk_dots_symmetric_workspace_nvfp4_blackwellrtx));
    run_kernel_case(
        "nk_dots_symmetric_mxfp4_blackwellrtx", test_dots_symmetric<mxfp4_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_dots_symmetric_mxfp4_blackwellrtx, nk_dots_symmetric_workspace_mxfp4_blackwellrtx));
    run_kernel_case(
        "nk_dots_symmetric_mxfp6e2m3_blackwellrtx", test_dots_symmetric<mxfp6e2m3_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_dots_symmetric_mxfp6e2m3_blackwellrtx, nk_dots_symmetric_workspace_mxfp6e2m3_blackwellrtx));
    run_kernel_case(
        "nk_dots_symmetric_mxfp6e3m2_blackwellrtx", test_dots_symmetric<mxfp6e3m2_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_dots_symmetric_mxfp6e3m2_blackwellrtx, nk_dots_symmetric_workspace_mxfp6e3m2_blackwellrtx));
    run_kernel_case(
        "nk_dots_symmetric_mxfp8e4m3_blackwellrtx", test_dots_symmetric<mxfp8e4m3_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_dots_symmetric_mxfp8e4m3_blackwellrtx, nk_dots_symmetric_workspace_mxfp8e4m3_blackwellrtx));
    run_kernel_case(
        "nk_dots_symmetric_mxfp8e5m2_blackwellrtx", test_dots_symmetric<mxfp8e5m2_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_dots_symmetric_mxfp8e5m2_blackwellrtx, nk_dots_symmetric_workspace_mxfp8e5m2_blackwellrtx));
    run_kernel_case(
        "nk_angulars_packed_e5m2_blackwellrtx", test_angulars_packed<e5m2_t, cuda_backend_t>, blackwellrtx,
        nk_dots_pack_size_e5m2_blackwellrtx, nk_dots_pack_e5m2_blackwellrtx,
        with_workspace(nk_angulars_packed_e5m2_blackwellrtx, nk_angulars_packed_workspace_e5m2_blackwellrtx));
    run_kernel_case(
        "nk_angulars_symmetric_e5m2_blackwellrtx", test_angulars_symmetric<e5m2_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_angulars_symmetric_e5m2_blackwellrtx, nk_angulars_symmetric_workspace_e5m2_blackwellrtx));
    run_kernel_case(
        "nk_euclideans_packed_e5m2_blackwellrtx", test_euclideans_packed<e5m2_t, cuda_backend_t>, blackwellrtx,
        nk_dots_pack_size_e5m2_blackwellrtx, nk_dots_pack_e5m2_blackwellrtx,
        with_workspace(nk_euclideans_packed_e5m2_blackwellrtx, nk_euclideans_packed_workspace_e5m2_blackwellrtx));
    run_kernel_case(
        "nk_euclideans_symmetric_e5m2_blackwellrtx", test_euclideans_symmetric<e5m2_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_euclideans_symmetric_e5m2_blackwellrtx, nk_euclideans_symmetric_workspace_e5m2_blackwellrtx));
    run_kernel_case(
        "nk_angulars_packed_e4m3_blackwellrtx", test_angulars_packed<e4m3_t, cuda_backend_t>, blackwellrtx,
        nk_dots_pack_size_e4m3_blackwellrtx, nk_dots_pack_e4m3_blackwellrtx,
        with_workspace(nk_angulars_packed_e4m3_blackwellrtx, nk_angulars_packed_workspace_e4m3_blackwellrtx));
    run_kernel_case(
        "nk_angulars_symmetric_e4m3_blackwellrtx", test_angulars_symmetric<e4m3_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_angulars_symmetric_e4m3_blackwellrtx, nk_angulars_symmetric_workspace_e4m3_blackwellrtx));
    run_kernel_case(
        "nk_euclideans_packed_e4m3_blackwellrtx", test_euclideans_packed<e4m3_t, cuda_backend_t>, blackwellrtx,
        nk_dots_pack_size_e4m3_blackwellrtx, nk_dots_pack_e4m3_blackwellrtx,
        with_workspace(nk_euclideans_packed_e4m3_blackwellrtx, nk_euclideans_packed_workspace_e4m3_blackwellrtx));
    run_kernel_case(
        "nk_euclideans_symmetric_e4m3_blackwellrtx", test_euclideans_symmetric<e4m3_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_euclideans_symmetric_e4m3_blackwellrtx, nk_euclideans_symmetric_workspace_e4m3_blackwellrtx));
    run_kernel_case(
        "nk_angulars_packed_e3m2_blackwellrtx", test_angulars_packed<e3m2_t, cuda_backend_t>, blackwellrtx,
        nk_dots_pack_size_e3m2_blackwellrtx, nk_dots_pack_e3m2_blackwellrtx,
        with_workspace(nk_angulars_packed_e3m2_blackwellrtx, nk_angulars_packed_workspace_e3m2_blackwellrtx));
    run_kernel_case(
        "nk_angulars_symmetric_e3m2_blackwellrtx", test_angulars_symmetric<e3m2_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_angulars_symmetric_e3m2_blackwellrtx, nk_angulars_symmetric_workspace_e3m2_blackwellrtx));
    run_kernel_case(
        "nk_euclideans_packed_e3m2_blackwellrtx", test_euclideans_packed<e3m2_t, cuda_backend_t>, blackwellrtx,
        nk_dots_pack_size_e3m2_blackwellrtx, nk_dots_pack_e3m2_blackwellrtx,
        with_workspace(nk_euclideans_packed_e3m2_blackwellrtx, nk_euclideans_packed_workspace_e3m2_blackwellrtx));
    run_kernel_case(
        "nk_euclideans_symmetric_e3m2_blackwellrtx", test_euclideans_symmetric<e3m2_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_euclideans_symmetric_e3m2_blackwellrtx, nk_euclideans_symmetric_workspace_e3m2_blackwellrtx));
    run_kernel_case(
        "nk_angulars_packed_e2m3_blackwellrtx", test_angulars_packed<e2m3_t, cuda_backend_t>, blackwellrtx,
        nk_dots_pack_size_e2m3_blackwellrtx, nk_dots_pack_e2m3_blackwellrtx,
        with_workspace(nk_angulars_packed_e2m3_blackwellrtx, nk_angulars_packed_workspace_e2m3_blackwellrtx));
    run_kernel_case(
        "nk_angulars_symmetric_e2m3_blackwellrtx", test_angulars_symmetric<e2m3_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_angulars_symmetric_e2m3_blackwellrtx, nk_angulars_symmetric_workspace_e2m3_blackwellrtx));
    run_kernel_case(
        "nk_euclideans_packed_e2m3_blackwellrtx", test_euclideans_packed<e2m3_t, cuda_backend_t>, blackwellrtx,
        nk_dots_pack_size_e2m3_blackwellrtx, nk_dots_pack_e2m3_blackwellrtx,
        with_workspace(nk_euclideans_packed_e2m3_blackwellrtx, nk_euclideans_packed_workspace_e2m3_blackwellrtx));
    run_kernel_case(
        "nk_euclideans_symmetric_e2m3_blackwellrtx", test_euclideans_symmetric<e2m3_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_euclideans_symmetric_e2m3_blackwellrtx, nk_euclideans_symmetric_workspace_e2m3_blackwellrtx));
    run_kernel_case(
        "nk_angulars_packed_e2m1_blackwellrtx", test_angulars_packed<e2m1x2_t, cuda_backend_t>, blackwellrtx,
        nk_dots_pack_size_e2m1_blackwellrtx, nk_dots_pack_e2m1_blackwellrtx,
        with_workspace(nk_angulars_packed_e2m1_blackwellrtx, nk_angulars_packed_workspace_e2m1_blackwellrtx));
    run_kernel_case(
        "nk_angulars_symmetric_e2m1_blackwellrtx", test_angulars_symmetric<e2m1x2_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_angulars_symmetric_e2m1_blackwellrtx, nk_angulars_symmetric_workspace_e2m1_blackwellrtx));
    run_kernel_case(
        "nk_euclideans_packed_e2m1_blackwellrtx", test_euclideans_packed<e2m1x2_t, cuda_backend_t>, blackwellrtx,
        nk_dots_pack_size_e2m1_blackwellrtx, nk_dots_pack_e2m1_blackwellrtx,
        with_workspace(nk_euclideans_packed_e2m1_blackwellrtx, nk_euclideans_packed_workspace_e2m1_blackwellrtx));
    run_kernel_case(
        "nk_euclideans_symmetric_e2m1_blackwellrtx", test_euclideans_symmetric<e2m1x2_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_euclideans_symmetric_e2m1_blackwellrtx, nk_euclideans_symmetric_workspace_e2m1_blackwellrtx));
    run_kernel_case(
        "nk_angulars_packed_nvfp4_blackwellrtx", test_angulars_packed<nvfp4_t, cuda_backend_t>, blackwellrtx,
        nk_dots_pack_size_nvfp4_blackwellrtx, nk_dots_pack_nvfp4_blackwellrtx,
        with_workspace(nk_angulars_packed_nvfp4_blackwellrtx, nk_angulars_packed_workspace_nvfp4_blackwellrtx));
    run_kernel_case(
        "nk_angulars_symmetric_nvfp4_blackwellrtx", test_angulars_symmetric<nvfp4_t, cuda_backend_t>, blackwellrtx,
        with_workspace(nk_angulars_symmetric_nvfp4_blackwellrtx, nk_angulars_symmetric_workspace_nvfp4_blackwellrtx));
    run_kernel_case(
        "nk_euclideans_packed_nvfp4_blackwellrtx", test_euclideans_packed<nvfp4_t, cuda_backend_t>, blackwellrtx,
        nk_dots_pack_size_nvfp4_blackwellrtx, nk_dots_pack_nvfp4_blackwellrtx,
        with_workspace(nk_euclideans_packed_nvfp4_blackwellrtx, nk_euclideans_packed_workspace_nvfp4_blackwellrtx));
    run_kernel_case("nk_euclideans_symmetric_nvfp4_blackwellrtx", test_euclideans_symmetric<nvfp4_t, cuda_backend_t>,
                    blackwellrtx,
                    with_workspace(nk_euclideans_symmetric_nvfp4_blackwellrtx,
                                   nk_euclideans_symmetric_workspace_nvfp4_blackwellrtx));
    run_kernel_case(
        "nk_attention_packed_e4m3_blackwellrtx",
        test_attention_packed<e4m3_t, cuda_backend_t, attention_weights_t::bits_4_k>, blackwellrtx,
        nk_attention_pack_size_e4m3_blackwellrtx, nk_attention_pack_e4m3_blackwellrtx,
        with_workspace(nk_attention_packed_e4m3_blackwellrtx, nk_attention_packed_workspace_e4m3_blackwellrtx));
    run_kernel_case(
        "nk_attention_packed_nvfp4_blackwellrtx",
        test_attention_packed<nvfp4_t, cuda_backend_t, attention_weights_t::bits_2_k>, blackwellrtx,
        nk_attention_pack_size_nvfp4_blackwellrtx, nk_attention_pack_nvfp4_blackwellrtx,
        with_workspace(nk_attention_packed_nvfp4_blackwellrtx, nk_attention_packed_workspace_nvfp4_blackwellrtx));
    run_kernel_case("nk_attention_append_e4m3_blackwellrtx", test_attention_append<e4m3_t, cuda_backend_t>,
                    blackwellrtx, nk_attention_pack_size_e4m3_blackwellrtx, nk_attention_packed_shape_e4m3_blackwellrtx,
                    nk_attention_pack_e4m3_blackwellrtx, nk_attention_append_e4m3_blackwellrtx);
    run_kernel_case("nk_attention_append_nvfp4_blackwellrtx", test_attention_append<nvfp4_t, cuda_backend_t>,
                    blackwellrtx, nk_attention_pack_size_nvfp4_blackwellrtx,
                    nk_attention_packed_shape_nvfp4_blackwellrtx, nk_attention_pack_nvfp4_blackwellrtx,
                    nk_attention_append_nvfp4_blackwellrtx);
#endif // NUMKONG_TARGET_BLACKWELLRTX

#if NUMKONG_TARGET_BLACKWELLULTRA
    auto const blackwellultra = nk_cap_blackwellultra_k;
    run_kernel_case(
        "nk_attention_packed_bf16_blackwellultra",
        test_attention_packed<bf16_t, cuda_backend_t, attention_weights_t::bits_8_k>, blackwellultra,
        nk_attention_pack_size_bf16_blackwellultra, nk_attention_pack_bf16_blackwellultra,
        with_workspace(nk_attention_packed_bf16_blackwellultra, nk_attention_packed_workspace_bf16_blackwellultra));
    run_kernel_case(
        "nk_attention_packed_f16_blackwellultra",
        test_attention_packed<f16_t, cuda_backend_t, attention_weights_t::bits_11_k>, blackwellultra,
        nk_attention_pack_size_f16_blackwellultra, nk_attention_pack_f16_blackwellultra,
        with_workspace(nk_attention_packed_f16_blackwellultra, nk_attention_packed_workspace_f16_blackwellultra));
    run_kernel_case(
        "nk_attention_packed_e4m3_blackwellultra",
        test_attention_packed<e4m3_t, cuda_backend_t, attention_weights_t::bits_4_k>, blackwellultra,
        nk_attention_pack_size_e4m3_blackwellultra, nk_attention_pack_e4m3_blackwellultra,
        with_workspace(nk_attention_packed_e4m3_blackwellultra, nk_attention_packed_workspace_e4m3_blackwellultra));
    run_kernel_case(
        "nk_attention_packed_nvfp4_blackwellultra", test_attention_packed<nvfp4_t, cuda_backend_t>, blackwellultra,
        nk_attention_pack_size_nvfp4_blackwellultra, nk_attention_pack_nvfp4_blackwellultra,
        with_workspace(nk_attention_packed_nvfp4_blackwellultra, nk_attention_packed_workspace_nvfp4_blackwellultra));
    run_kernel_case("nk_attention_append_bf16_blackwellultra", test_attention_append<bf16_t, cuda_backend_t>,
                    blackwellultra, nk_attention_pack_size_bf16_blackwellultra,
                    nk_attention_packed_shape_bf16_blackwellultra, nk_attention_pack_bf16_blackwellultra,
                    nk_attention_append_bf16_blackwellultra);
    run_kernel_case("nk_attention_append_f16_blackwellultra", test_attention_append<f16_t, cuda_backend_t>,
                    blackwellultra, nk_attention_pack_size_f16_blackwellultra,
                    nk_attention_packed_shape_f16_blackwellultra, nk_attention_pack_f16_blackwellultra,
                    nk_attention_append_f16_blackwellultra);
    run_kernel_case("nk_attention_append_e4m3_blackwellultra", test_attention_append<e4m3_t, cuda_backend_t>,
                    blackwellultra, nk_attention_pack_size_e4m3_blackwellultra,
                    nk_attention_packed_shape_e4m3_blackwellultra, nk_attention_pack_e4m3_blackwellultra,
                    nk_attention_append_e4m3_blackwellultra);
    run_kernel_case("nk_attention_append_i8_blackwellultra", test_attention_append<i8_t, cuda_backend_t>,
                    blackwellultra, nk_attention_pack_size_i8_blackwellultra,
                    nk_attention_packed_shape_i8_blackwellultra, nk_attention_pack_i8_blackwellultra,
                    nk_attention_append_i8_blackwellultra);
    run_kernel_case("nk_attention_append_nvfp4_blackwellultra", test_attention_append<nvfp4_t, cuda_backend_t>,
                    blackwellultra, nk_attention_pack_size_nvfp4_blackwellultra,
                    nk_attention_packed_shape_nvfp4_blackwellultra, nk_attention_pack_nvfp4_blackwellultra,
                    nk_attention_append_nvfp4_blackwellultra);
    run_kernel_case(
        "nk_attention_packed_i8_blackwellultra",
        test_attention_packed<i8_t, cuda_backend_t, attention_weights_t::bits_8_k>, blackwellultra,
        nk_attention_pack_size_i8_blackwellultra, nk_attention_pack_i8_blackwellultra,
        with_workspace(nk_attention_packed_i8_blackwellultra, nk_attention_packed_workspace_i8_blackwellultra));
    run_kernel_case("nk_attention_packed_gradients_bf16_blackwellultra",
                    test_attention_packed_gradients<bf16_t, cuda_backend_t>, blackwellultra,
                    nk_attention_pack_size_bf16_blackwellultra, nk_attention_pack_bf16_blackwellultra,
                    with_workspace(nk_attention_packed_gradients_bf16_blackwellultra,
                                   nk_attention_packed_gradients_workspace_bf16_blackwellultra));
#endif // NUMKONG_TARGET_BLACKWELLULTRA

    run_cross_dispatch_cases<cuda_backend_t>();
}

#else  // !NUMKONG_ARCH_CUDA_
void run_cross_cuda_cases() {}
#endif // NUMKONG_ARCH_CUDA_

} // namespace ashvardanian::numkong::test
