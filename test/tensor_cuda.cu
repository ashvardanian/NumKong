/**
 *  @file test/tensor_cuda.cu
 *  @author Ash Vardanian
 *  @date April 15, 2026
 *  @brief CUDA tensor transfers and device-side views.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "numkong/devices.hpp" // `nk::cuda_unified_allocator`

#include "backend_cuda.hpp" // `expect_device_success`

namespace ashvardanian::numkong::test {

#if NUMKONG_ARCH_CUDA_

/** 2D round-trip with padded rows: logical @c columns elements per row, but rows pad to
 *  `stride_bytes(0) > columns * sizeof(T)`, which is the host pitch @c cudaMemcpy2D expects. */
static bool check_memcpy_2d_padded_rows() {
    constexpr std::size_t rows = 32;
    constexpr std::size_t columns = 80;
    constexpr std::size_t row_elements_padded = 128;

    auto [host_source, source_status] = nk::tensor<float>::zeros({rows, row_elements_padded});
    auto [host_destination, destination_status] = nk::tensor<float>::zeros({rows, row_elements_padded});
    if (nk::failed(source_status) || nk::failed(destination_status)) return false;

    split_mix_generator_t generator(case_stream_key());
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t column = 0; column < columns; ++column)
            host_source.operator[](row, column) = distribution(generator);

    std::size_t const host_pitch = static_cast<std::size_t>(host_source.stride_bytes(0));

    float *device_pointer = nullptr;
    std::size_t device_pitch = 0;
    if (!expect_device_success(cudaMallocPitch(&device_pointer, &device_pitch, columns * sizeof(float), rows)))
        return false;
    if (!expect_device_success(cudaMemcpy2D(device_pointer, device_pitch, host_source.data(), host_pitch,
                                            columns * sizeof(float), rows, cudaMemcpyHostToDevice)))
        return false;
    if (!expect_device_success(cudaMemcpy2D(host_destination.data(), host_pitch, device_pointer, device_pitch,
                                            columns * sizeof(float), rows, cudaMemcpyDeviceToHost)))
        return false;
    if (!expect_device_success(cudaFree(device_pointer))) return false;

    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t column = 0; column < columns; ++column)
            if (host_source.operator[](row, column) != host_destination.operator[](row, column)) return false;
    // Slicing and looking up through owning tensors instantiates their forwarding subscripts
    nk::tensor<float> const &destination = host_destination;
    nk::vector_span<float> const source_row = host_source.operator[](rows - 1, nk::slice).as_vector();
    nk::vector_view<float> const destination_row = destination.operator[](rows - 1, nk::slice).as_vector();
    for (std::size_t column = 0; column < columns; ++column)
        if (source_row[column] != destination.operator[](rows - 1, column) ||
            destination_row[column] != host_source.operator[](rows - 1, column))
            return false;
    return true;
}

/** 3D batched round-trip via cudaMemcpy3D + cudaPitchedPtr. */
static bool check_memcpy_3d_batched() {
    constexpr std::size_t batches = 4, rows = 8, columns = 16;
    auto [host_source, source_status] = nk::tensor<float>::zeros({batches, rows, columns});
    auto [host_destination, destination_status] = nk::tensor<float>::zeros({batches, rows, columns});
    if (nk::failed(source_status) || nk::failed(destination_status)) return false;

    split_mix_generator_t generator(case_stream_key());
    std::uniform_real_distribution<float> distribution(-5.0f, 5.0f);
    for (std::size_t batch = 0; batch < batches; ++batch)
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t column = 0; column < columns; ++column)
                host_source.operator[](batch, row, column) = distribution(generator);

    cudaPitchedPtr device_pitched;
    cudaExtent const extent = make_cudaExtent(columns * sizeof(float), rows, batches);
    if (!expect_device_success(cudaMalloc3D(&device_pitched, extent))) return false;

    // Tightly-packed host: stride_bytes(1) = row pitch, stride_bytes(0) = slice pitch.
    cudaMemcpy3DParms host_to_device {};
    host_to_device.srcPtr = make_cudaPitchedPtr(host_source.data(), columns * sizeof(float), columns, rows);
    host_to_device.dstPtr = device_pitched;
    host_to_device.extent = extent;
    host_to_device.kind = cudaMemcpyHostToDevice;
    if (!expect_device_success(cudaMemcpy3D(&host_to_device))) return false;

    cudaMemcpy3DParms device_to_host {};
    device_to_host.srcPtr = device_pitched;
    device_to_host.dstPtr = make_cudaPitchedPtr(host_destination.data(), columns * sizeof(float), columns, rows);
    device_to_host.extent = extent;
    device_to_host.kind = cudaMemcpyDeviceToHost;
    if (!expect_device_success(cudaMemcpy3D(&device_to_host))) return false;
    if (!expect_device_success(cudaFree(device_pitched.ptr))) return false;

    for (std::size_t batch = 0; batch < batches; ++batch)
        for (std::size_t row = 0; row < rows; ++row)
            for (std::size_t column = 0; column < columns; ++column)
                if (host_source.operator[](batch, row, column) != host_destination.operator[](batch, row, column))
                    return false;
    nk::tensor<float> const &destination = host_destination;
    nk::vector_view<float> const destination_row = destination.operator[](batches - 1, rows - 1, nk::slice).as_vector();
    for (std::size_t column = 0; column < columns; ++column)
        if (destination_row[column] != host_source.operator[](batches - 1, rows - 1, column)) return false;
    return true;
}

/** 2D sub-rectangle extraction from a parent tensor via cudaMemcpy2D. The sub-view keeps the parent
 *  row pitch; only extents shrink. */
static bool check_memcpy_2d_subview() {
    constexpr std::size_t parent_rows = 16, parent_columns = 32;
    constexpr std::size_t row_start = 4, column_start = 8;
    constexpr std::size_t sub_rows = 8, sub_columns = 16;

    auto [parent, parent_status] = nk::tensor<float>::zeros({parent_rows, parent_columns});
    if (nk::failed(parent_status)) return false;
    for (std::size_t row = 0; row < parent_rows; ++row)
        for (std::size_t column = 0; column < parent_columns; ++column)
            parent.operator[](row, column) = static_cast<float>(row * parent_columns + column);

    float const *sub_source_pointer = &parent.operator[](row_start, column_start);
    std::size_t const parent_row_pitch = static_cast<std::size_t>(parent.stride_bytes(0));

    auto [host_back, host_back_status] = nk::tensor<float>::zeros({sub_rows, sub_columns});
    if (nk::failed(host_back_status)) return false;

    float *device_pointer = nullptr;
    std::size_t device_pitch = 0;
    if (!expect_device_success(cudaMallocPitch(&device_pointer, &device_pitch, sub_columns * sizeof(float), sub_rows)))
        return false;
    if (!expect_device_success(cudaMemcpy2D(device_pointer, device_pitch, sub_source_pointer, parent_row_pitch,
                                            sub_columns * sizeof(float), sub_rows, cudaMemcpyHostToDevice)))
        return false;
    if (!expect_device_success(cudaMemcpy2D(host_back.data(), host_back.stride_bytes(0), device_pointer, device_pitch,
                                            sub_columns * sizeof(float), sub_rows, cudaMemcpyDeviceToHost)))
        return false;
    if (!expect_device_success(cudaFree(device_pointer))) return false;

    for (std::size_t row = 0; row < sub_rows; ++row)
        for (std::size_t column = 0; column < sub_columns; ++column)
            if (host_back.operator[](row, column) != parent.operator[](row_start + row, column_start + column))
                return false;
    return true;
}

/** Trivial add-1.0 kernel used to prove device-side data is readable/writable. */
__global__ void add_one_kernel_(float *data, std::size_t rows, std::size_t columns, std::size_t pitch_bytes) {
    std::size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    std::size_t column = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows || column >= columns) return;
    float *row_pointer = static_cast<float *>(nk_advance_bytes_(data, row * pitch_bytes));
    row_pointer[column] += 1.0f;
}

/** Upload, add-one on device, download, verify every element incremented by 1. */
static bool check_device_kernel_usability() {
    constexpr std::size_t rows = 24, columns = 48;
    auto [host_source, source_status] = nk::tensor<float>::zeros({rows, columns});
    auto [host_destination, destination_status] = nk::tensor<float>::zeros({rows, columns});
    if (nk::failed(source_status) || nk::failed(destination_status)) return false;
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t column = 0; column < columns; ++column)
            host_source.operator[](row, column) = static_cast<float>((row * columns + column) % 17) * 0.25f;

    float *device_pointer = nullptr;
    std::size_t device_pitch = 0;
    if (!expect_device_success(cudaMallocPitch(&device_pointer, &device_pitch, columns * sizeof(float), rows)))
        return false;
    if (!expect_device_success(cudaMemcpy2D(device_pointer, device_pitch, host_source.data(),
                                            host_source.stride_bytes(0), columns * sizeof(float), rows,
                                            cudaMemcpyHostToDevice)))
        return false;

    dim3 block(16, 8);
    dim3 grid(nk::divide_round_up(columns, block.x), nk::divide_round_up(rows, block.y));
    add_one_kernel_<<<grid, block>>>(device_pointer, rows, columns, device_pitch);
    if (!expect_device_success(cudaGetLastError())) return false;
    if (!expect_device_success(cudaDeviceSynchronize())) return false;

    if (!expect_device_success(cudaMemcpy2D(host_destination.data(), host_destination.stride_bytes(0), device_pointer,
                                            device_pitch, columns * sizeof(float), rows, cudaMemcpyDeviceToHost)))
        return false;
    if (!expect_device_success(cudaFree(device_pointer))) return false;

    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t column = 0; column < columns; ++column)
            if (host_destination.operator[](row, column) != host_source.operator[](row, column) + 1.0f) return false;
    return true;
}

/** Device kernel exercising the @c constexpr @c nk::tensor_view and @c nk::vector_view surface on
 *  the GPU — this is what proves the abstractions are @c __device__-callable under
 *  `--expt-relaxed-constexpr`. Covers: typed-pointer construction, `operator bool`, 2D
 *  <tt>operator[]</tt>, @c slice_leading, <tt>operator[]</tt> on the reduced-rank row, <tt>flatten<1>()</tt>, and
 *  iteration. Writes a checksum so nothing is optimized away. */
__global__ void tensor_view_ops_kernel_(float const *data, std::size_t rows, std::size_t columns, float *out) {
    if (threadIdx.x != 0 || threadIdx.y != 0 || blockIdx.x != 0 || blockIdx.y != 0) return;
    nk::tensor_view<float> view(data, rows, columns); // typed-pointer rank-2 ctor
    float accumulator = 0.0f;
    if (view) { // operator bool
        for (std::size_t row = 0; row < view.extent(0); ++row) {
            auto row_view = view.slice_leading(row); // rank-reducing slice
            for (std::size_t column = 0; column < row_view.extent(0); ++column)
                accumulator += static_cast<float>(row_view[column]); // operator[] on the rank-1 view
        }
        accumulator += static_cast<float>(view.operator[](1, 2)); // 2D operator[]
        auto flat = view.flatten<1>();                 // flatten<out_rank_>
        accumulator += static_cast<float>(flat.numel());
    }
    nk::vector_view<float> vector(data, rows * columns); // (ptr, count) ctor
    if (vector)
        for (std::size_t i = 0; i < vector.size(); ++i) accumulator += static_cast<float>(vector[i]);
    out[0] = accumulator;
}

/** Run the tensor-abstraction kernel on device, checking its checksum against the identical host
 *  computation, confirming the @c constexpr surface compiles and runs on the GPU. */
static bool check_device_tensor_view_ops() {
    constexpr std::size_t rows = 8, columns = 16, count = rows * columns;
    auto [host, host_status] = nk::tensor<float>::zeros({rows, columns});
    if (nk::failed(host_status)) return false;
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t column = 0; column < columns; ++column)
            host.operator[](row, column) = static_cast<float>((row * columns + column) % 13) * 0.5f;

    auto flat = host.view().flatten<1>();
    float sum_all = 0.0f;
    for (std::size_t i = 0; i < count; ++i) sum_all += static_cast<float>(flat[i]);
    float const host_checksum = 2.0f * sum_all + host.operator[](1, 2) + static_cast<float>(count);

    auto const [allocator, allocator_status] = nk::cuda_unified_allocator<std::byte>::make(
        nk::cuda_stream_t::from_raw(nk_cap_cuda_k, nullptr));
    if (nk::failed(allocator_status)) return false;
    using bytes_t = nk::vector<std::byte, nk::cuda_unified_allocator<std::byte>>;
    auto [device_data, data_status] = bytes_t::uninitialized(count * sizeof(float), allocator);
    auto [device_out, out_status] = bytes_t::uninitialized(sizeof(float), allocator);
    if (nk::failed(data_status) || nk::failed(out_status)) return false;
    std::memcpy(device_data.raw_values_data(), host.data(), count * sizeof(float));
    auto *const out = reinterpret_cast<float *>(device_out.raw_values_data());
    tensor_view_ops_kernel_<<<1, 1>>>(reinterpret_cast<float const *>(device_data.raw_values_data()), rows, columns,
                                      out);
    if (!expect_device_success(cudaGetLastError())) return false;
    if (nk_stream_synchronize_cuda(nullptr) != nk_success_k) return false;
    float const device_checksum = *out;
    float const diff = device_checksum > host_checksum ? device_checksum - host_checksum //
                                                       : host_checksum - device_checksum;
    return diff < 1e-3f * (1.0f + host_checksum);
}

/** A block freed without a stream goes to nobody else while a destroyed stream, which the default
 *  one doesn't wait for, still has to copy from it. */
static bool check_free_without_stream() {
    constexpr std::size_t bytes = 1 << 20;
    auto const hold = [](void *) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); };
    void *received = nullptr;
    if (!expect_device_success(cudaMalloc(&received, bytes))) return false;
    bool intact = true;
    for (auto const initialize :
         {nk_allocator_init_device_cuda, nk_allocator_init_pinned_cuda, nk_allocator_init_unified_cuda}) {
        nk_allocator_t policy;
        cudaStream_t reader = nullptr;
        if (initialize(&policy) != nk_success_k ||
            !expect_device_success(cudaStreamCreateWithFlags(&reader, cudaStreamNonBlocking)))
            return false;
        void *const block = policy.allocate(bytes, policy.handle, (nk_stream_t)reader);
        if (!block || !expect_device_success(cudaMemsetAsync(block, 7, bytes, reader)) ||
            !expect_device_success(cudaLaunchHostFunc(reader, hold, nullptr)) ||
            !expect_device_success(cudaMemcpyAsync(received, block, bytes, cudaMemcpyDefault, reader)) ||
            !expect_device_success(cudaStreamDestroy(reader)))
            return false;
        policy.free(block, bytes, policy.handle, nullptr);

        void *const next = policy.allocate(bytes, policy.handle, nullptr);
        nk_u8_t seen = 0;
        if (!next || !expect_device_success(cudaMemsetAsync(next, 9, bytes, nullptr)) ||
            !expect_device_success(cudaDeviceSynchronize()) ||
            !expect_device_success(cudaMemcpy(&seen, received, 1, cudaMemcpyDeviceToHost)))
            return false;
        policy.free(next, bytes, policy.handle, nullptr);
        intact = intact && seen == 7;
    }
    return expect_device_success(cudaFree(received)) && intact;
}

/** A device block freed on the handle of the legacy stream, which Python's scratch names, goes
 *  behind it without waiting for another stream. */
static bool check_free_on_legacy_stream() {
    constexpr std::size_t bytes = 1 << 20;
    auto const hold = [](void *) { std::this_thread::sleep_for(std::chrono::milliseconds(100)); };
    nk_allocator_t policy;
    cudaStream_t busy = nullptr;
    if (nk_allocator_init_device_cuda(&policy) != nk_success_k ||
        !expect_device_success(cudaStreamCreateWithFlags(&busy, cudaStreamNonBlocking)))
        return false;
    void *const block = policy.allocate(bytes, policy.handle, nullptr);
    if (!block || !expect_device_success(cudaLaunchHostFunc(busy, hold, nullptr))) return false;
    policy.free(block, bytes, policy.handle, (nk_stream_t)cudaStreamLegacy);
    bool const waited = cudaStreamQuery(busy) != cudaErrorNotReady;
    return expect_device_success(cudaStreamSynchronize(busy)) && expect_device_success(cudaStreamDestroy(busy)) &&
           !waited;
}

void run_tensor_cuda_cases() {
    cuda_device_scope_t device(test_run.settings.device_ordinal);
    if (!expect_device_success(device.status)) return;

    run_kernel_case(
        "check_memcpy_2d_padded_rows",
        [] {
            error_stats_t stats(comparison_family_t::exact_k);
            stats.expect_true(check_memcpy_2d_padded_rows(), "2D round-trip, padded rows (cudaMemcpy2D)");
            stats.expect_true(check_memcpy_2d_subview(), "2D sub-view extraction (cudaMemcpy2D)");
            stats.expect_true(check_memcpy_3d_batched(), "3D batched round-trip (cudaMemcpy3D)");
            stats.expect_true(check_device_kernel_usability(), "device kernel usability (add-one)");
            stats.expect_true(check_device_tensor_view_ops(), "device tensor_view/vector_view ops");
            stats.expect_true(check_free_without_stream(), "a block freed without a stream, still being copied");
            stats.expect_true(check_free_on_legacy_stream(), "a device block freed on the legacy stream waited");

            return stats;
        },
        nk_cap_cuda_k);
}

#else // !NUMKONG_ARCH_CUDA_
void run_tensor_cuda_cases() {}

#endif // NUMKONG_ARCH_CUDA_

} // namespace ashvardanian::numkong::test
