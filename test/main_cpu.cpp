/**
 *  @file test/main_cpu.cpp
 *  @author Ash Vardanian
 *  @date December 28, 2025
 *  @brief Test suite entry point and configuration.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#if defined(_MSC_VER)
#define _CRT_SECURE_NO_WARNINGS
#endif

#include <algorithm> // `std::find_if`
#include <span>      // `std::span`

#include "numkong/capabilities.h" // `nk_capabilities_detected_cpu`, `nk_configure_thread_cpu`
#include "numkong/devices.hpp"    // `nk::stream`, `nk::cuda_device_allocator`
#include "numkong/dots.hpp"       // `nk::dots_packed_matrix`
#include "numkong/random.hpp"     // `nk::fill_uniform`

#include "harness.hpp" // `error_stats_t`, `expect_true`

using namespace ashvardanian::numkong::test;

/*  Explicit instantiations verify that `random.hpp` compiles for every code path: f64_t for the
 *  scalar float path, i16_t for the scalar signed integer path, bf16c_t for the complex path, and
 *  i4x2_t for the packed sub-byte path. */

/** Compiles the bounded @c fill_uniform overload for f64, i16, bf16c and i4x2 through implicit
 *  instantiation. */
inline void compile_bounded_fill_uniform_paths(split_mix_generator_t &generator) noexcept {
    nk::fill_uniform(generator, std::span<nk::f64_t> {}, nk::f64_t::component_t {}, nk::f64_t::component_t {});
    nk::fill_uniform(generator, std::span<nk::i16_t> {}, nk::i16_t::component_t {}, nk::i16_t::component_t {});
    nk::fill_uniform(generator, std::span<nk::bf16c_t> {}, nk::bf16c_t::component_t {}, nk::bf16c_t::component_t {});
    nk::fill_uniform(generator, std::span<nk::i4x2_t> {}, nk::i4x2_t::component_t {}, nk::i4x2_t::component_t {});
}
template class nk::vector<int>;
template class nk::vector<nk::i32_t>;
template class nk::vector<nk::u1x8_t>;
template class nk::vector<nk::i4x2_t>;
template class nk::vector<nk::f64c_t>;
template class nk::vector<std::complex<float>>;
template void nk::fill_uniform(split_mix_generator_t &, std::span<nk::f64_t> &&);
template void nk::fill_uniform(split_mix_generator_t &, std::span<nk::i16_t> &&);
template void nk::fill_uniform(split_mix_generator_t &, std::span<nk::bf16c_t> &&);
template void nk::fill_uniform(split_mix_generator_t &, std::span<nk::i4x2_t> &&);
template void nk::fill_lognormal(split_mix_generator_t &, std::span<nk::f64_t>, double, double);
template void nk::fill_lognormal(split_mix_generator_t &, std::span<nk::i16_t>, double, double);
template void nk::fill_lognormal(split_mix_generator_t &, std::span<nk::bf16c_t>, double, double);
template void nk::fill_lognormal(split_mix_generator_t &, std::span<nk::i4x2_t>, double, double);
template void nk::fill_cauchy(split_mix_generator_t &, std::span<nk::f64_t>, double, double);
template void nk::fill_cauchy(split_mix_generator_t &, std::span<nk::i16_t>, double, double);
template void nk::fill_cauchy(split_mix_generator_t &, std::span<nk::bf16c_t>, double, double);
template void nk::fill_cauchy(split_mix_generator_t &, std::span<nk::i4x2_t>, double, double);

#pragma region Dispatch Points

/** The CPU capabilities this machine runs and this binary holds. */
static nk_capability_t runnable_capabilities() noexcept {
    return capabilities_detected_cpu() & capabilities_compiled_cpu();
}

/** Checks square roots and reciprocals on each runnable backend and their dispatch points. */
template <typename scalar_type_>
static error_stats_t test_best_sqrt() {
    auto select = [](auto f32, auto f64) {
        if constexpr (std::is_same_v<scalar_type_, nk_f32_t>) return f32;
        else return f64;
    };
    struct {
        nk_capability_t capability;
        scalar_type_ (*sqrt)(scalar_type_), (*rsqrt)(scalar_type_);
    } const capabilities[] = {
        {nk_cap_serial_k, select(nk_f32_sqrt_serial, nk_f64_sqrt_serial),
         select(nk_f32_rsqrt_serial, nk_f64_rsqrt_serial)},
#if NUMKONG_TARGET_NEON
        {nk_cap_neon_k, select(nk_f32_sqrt_neon, nk_f64_sqrt_neon), select(nk_f32_rsqrt_neon, nk_f64_rsqrt_neon)},
#endif
#if NUMKONG_TARGET_HASWELL
        {nk_cap_haswell_k, select(nk_f32_sqrt_haswell, nk_f64_sqrt_haswell),
         select(nk_f32_rsqrt_haswell, nk_f64_rsqrt_haswell)},
#endif
#if NUMKONG_TARGET_RVV
        {nk_cap_rvv_k, select(nk_f32_sqrt_rvv, nk_f64_sqrt_rvv), select(nk_f32_rsqrt_rvv, nk_f64_rsqrt_rvv)},
#endif
#if NUMKONG_TARGET_V128
        {nk_cap_v128_k, select(nk_f32_sqrt_v128, nk_f64_sqrt_v128), select(nk_f32_rsqrt_v128, nk_f64_rsqrt_v128)},
#endif
#if NUMKONG_TARGET_POWERVSX
        {nk_cap_powervsx_k, select(nk_f32_sqrt_powervsx, nk_f64_sqrt_powervsx),
         select(nk_f32_rsqrt_powervsx, nk_f64_rsqrt_powervsx)},
#endif
#if NUMKONG_TARGET_LOONGSONASX
        {nk_cap_loongsonasx_k, select(nk_f32_sqrt_loongsonasx, nk_f64_sqrt_loongsonasx),
         select(nk_f32_rsqrt_loongsonasx, nk_f64_rsqrt_loongsonasx)},
#endif
    };
    auto const sqrt_best = select(nk_f32_sqrt_best, nk_f64_sqrt_best);
    auto const rsqrt_best = select(nk_f32_rsqrt_best, nk_f64_rsqrt_best);
    auto const sqrt_serial = capabilities[0].sqrt, rsqrt_serial = capabilities[0].rsqrt;
    using limits = std::numeric_limits<scalar_type_>;
    scalar_type_ const tolerance = 4 * limits::epsilon();
    scalar_type_ const tiny = limits::denorm_min(), normal = (limits::min)();
    scalar_type_ const inputs[] = {0, tiny, 3 * tiny,        normal - tiny,     normal, normal + tiny, 0.5,
                                   2, 3,    (limits::max)(), limits::infinity()};
    error_stats_t stats(comparison_family_t::exact_k);
    nk_capability_t const runnable = runnable_capabilities();
    for (auto const &[capability, sqrt, rsqrt] : capabilities) {
        if (!(capability & runnable)) continue;
        for (scalar_type_ input : inputs) {
            scalar_type_ const expected = std::sqrt(input), root = sqrt(input);
            stats.expect_true(root == expected || std::abs(root / expected - 1) <= tolerance,
                              "square root differs from the reference");
            stats.expect_true(sqrt_best(input, capability) == sqrt(input),
                              "square-root dispatch ran another capability's function");
            if (input == 0) continue;
            scalar_type_ const inverse_expected = 1 / expected, inverse_root = rsqrt(input);
            stats.expect_true(
                inverse_root == inverse_expected || std::abs(inverse_root / inverse_expected - 1) <= tolerance,
                "reciprocal square root differs from the reference");
            stats.expect_true(rsqrt_best(input, capability) == rsqrt(input),
                              "reciprocal-square-root dispatch ran another capability's function");
        }
    }
    stats.expect_true(sqrt_best(2, nk_cap_cuda_k) == sqrt_serial(2), "a GPU mask lost the serial square root");
    stats.expect_true(rsqrt_best(2, nk_cap_cuda_k) == rsqrt_serial(2),
                      "a GPU mask lost the serial reciprocal square root");
    return stats;
}

/** For every kind and dtype, under each prefix of the runnable capabilities and under the GPU
 *  capabilities alone, a found kernel reports one capability of that mask and a missing one comes
 *  back with null outputs. Under a CPU prefix, every pack sizer and reader, and the transposed
 *  pack of a training dtype, finds the capability its packer finds, as no kernel checks a pack. */
static error_stats_t test_find_kernel() {
    nk_kernel_kind_t const kinds[] = {
        nk_kernel_dot_k,
        nk_kernel_vdot_k,
        nk_kernel_angular_k,
        nk_kernel_euclidean_k,
        nk_kernel_sqeuclidean_k,
        nk_kernel_hamming_k,
        nk_kernel_jaccard_k,
        nk_kernel_bilinear_k,
        nk_kernel_mahalanobis_k,
        nk_kernel_sqeuclideans3d_k,
        nk_kernel_haversines_pack_size_k,
        nk_kernel_haversines_pack_k,
        nk_kernel_haversines_packed_shape_k,
        nk_kernel_haversines_packed_k,
        nk_kernel_vincentys_pack_size_k,
        nk_kernel_vincentys_pack_k,
        nk_kernel_vincentys_packed_shape_k,
        nk_kernel_vincentys_packed_k,
        nk_kernel_terrain_pack_size_k,
        nk_kernel_terrain_pack_k,
        nk_kernel_terrain_packed_shape_k,
        nk_kernel_terrain_heights_packed_k,
        nk_kernel_clearances_packed_k,
        nk_kernel_kullbackleibler_k,
        nk_kernel_jensenshannon_k,
        nk_kernel_sparse_dot_k,
        nk_kernel_sparse_intersect_k,
        nk_kernel_each_scale_k,
        nk_kernel_each_add_k,
        nk_kernel_each_blend_k,
        nk_kernel_each_fma_k,
        nk_kernel_each_swiglu_k,
        nk_kernel_each_rmsnorm_k,
        nk_kernel_each_rmscast_k,
        nk_kernel_each_swiglu_gradients_k,
        nk_kernel_each_rmsnorm_gradients_k,
        nk_kernel_each_crossentropy_k,
        nk_kernel_trig_sin_k,
        nk_kernel_trig_cos_k,
        nk_kernel_trig_atan_k,
        nk_kernel_reduce_moments_k,
        nk_kernel_reduce_minmax_k,
        nk_kernel_dots_pack_size_k,
        nk_kernel_dots_pack_k,
        nk_kernel_dots_packed_k,
        nk_kernel_dots_pack_transposed_k,
        nk_kernel_dots_packed_gradients_k,
        nk_kernel_dots_packed_shape_k,
        nk_kernel_dots_symmetric_k,
        nk_kernel_dots_packed_workspace_k,
        nk_kernel_dots_packed_gradients_workspace_k,
        nk_kernel_dots_symmetric_workspace_k,
        nk_kernel_hammings_packed_k,
        nk_kernel_hammings_symmetric_k,
        nk_kernel_jaccards_packed_k,
        nk_kernel_jaccards_symmetric_k,
        nk_kernel_hammings_packed_workspace_k,
        nk_kernel_hammings_symmetric_workspace_k,
        nk_kernel_jaccards_packed_workspace_k,
        nk_kernel_jaccards_symmetric_workspace_k,
        nk_kernel_angulars_packed_k,
        nk_kernel_angulars_symmetric_k,
        nk_kernel_euclideans_packed_k,
        nk_kernel_euclideans_symmetric_k,
        nk_kernel_angulars_packed_workspace_k,
        nk_kernel_angulars_symmetric_workspace_k,
        nk_kernel_euclideans_packed_workspace_k,
        nk_kernel_euclideans_symmetric_workspace_k,
        nk_kernel_maxsim_pack_size_k,
        nk_kernel_maxsim_pack_k,
        nk_kernel_maxsim_packed_k,
        nk_kernel_maxsim_packed_shape_k,
        nk_kernel_shapes_pack_size_k,
        nk_kernel_shapes_pack_k,
        nk_kernel_shapes_pack_normalized_k,
        nk_kernel_shapes_packed_poses_k,
        nk_kernel_shapes_unpack_k,
        nk_kernel_chamfers_packed_workspace_k,
        nk_kernel_chamfers_packed_k,
        nk_kernel_hausdorffs_packed_k,
        nk_kernel_wassersteinprocrustes_packed_workspace_k,
        nk_kernel_wassersteinprocrustes_packed_k,
        nk_kernel_gromovwassersteins_packed_workspace_k,
        nk_kernel_gromovwassersteins_packed_k,
        nk_kernel_rmsds_packed_k,
        nk_kernel_warpingprocrustes_packed_workspace_k,
        nk_kernel_warpingprocrustes_packed_k,
        nk_kernel_alignment_workspace_k,
        nk_kernel_alignment_k,
        nk_kernel_warping_k,
        nk_kernel_superposition_k,
        nk_kernel_attention_pack_size_k,
        nk_kernel_attention_pack_k,
        nk_kernel_attention_packed_k,
        nk_kernel_attention_packed_gradients_k,
        nk_kernel_attention_packed_shape_k,
        nk_kernel_attention_packed_workspace_k,
        nk_kernel_attention_packed_gradients_workspace_k,
        nk_kernel_attention_rope_k,
        nk_kernel_cast_k,
    };
    nk_dtype_t const dtypes[] = {
        nk_dtype_unknown_k, nk_f64c_k,      nk_f32c_k,      nk_bf16c_k, nk_f16c_k,   nk_f64_k,   nk_f32_k,
        nk_bf16_k,          nk_f16_k,       nk_e5m2_k,      nk_e4m3_k,  nk_e3m2_k,   nk_e2m3_k,  nk_e2m1_k,
        nk_i64_k,           nk_i32_k,       nk_i16_k,       nk_i8_k,    nk_i4_k,     nk_u64_k,   nk_u32_k,
        nk_u16_k,           nk_u8_k,        nk_u4_k,        nk_u1_k,    nk_ue8m0_k,  nk_ue4m3_k, nk_mxfp8e4m3_k,
        nk_mxfp8e5m2_k,     nk_mxfp6e3m2_k, nk_mxfp6e2m3_k, nk_mxfp4_k, nk_mxint8_k, nk_nvfp4_k,
    };
    error_stats_t stats(comparison_family_t::exact_k);
    nk_capability_t const runnable = runnable_capabilities();
    nk_capability_t masks[1 + 64] {nk_cap_gpus_k};
    std::size_t masks_count = 1;
    for (nk_capability_t highest = 1; highest && highest <= runnable; highest <<= 1)
        if (highest & runnable) masks[masks_count++] = runnable & (highest | (highest - 1));
    for (nk_kernel_kind_t kind : kinds)
        for (nk_dtype_t dtype : dtypes)
            for (nk_capability_t mask : std::span(masks, masks_count)) {
                nk_kernel_punned_t kernel = nullptr;
                nk_capability_t capability = nk_cap_any_k;
                nk_status_t const status = nk_find_kernel_punned(kind, dtype, mask, &kernel, &capability);
                if (status != nk_success_k)
                    stats.expect_true(status == nk_missing_kernel_k && !kernel && !capability,
                                      "a missing kernel came back with outputs");
                else
                    stats.expect_true(kernel && std::has_single_bit(capability) && (capability & mask),
                                      "a found kernel reported a capability outside its mask");
                nk_kernel_kind_t packer = nk_kernel_dots_pack_k;
                switch (kind) {
                case nk_kernel_dots_pack_size_k:
                case nk_kernel_dots_pack_transposed_k:
                case nk_kernel_dots_packed_k:
                case nk_kernel_hammings_packed_k:
                case nk_kernel_jaccards_packed_k:
                case nk_kernel_angulars_packed_k:
                case nk_kernel_euclideans_packed_k: break;
                case nk_kernel_maxsim_pack_size_k:
                case nk_kernel_maxsim_packed_k:
                case nk_kernel_maxsim_packed_shape_k: packer = nk_kernel_maxsim_pack_k; break;
                case nk_kernel_attention_pack_size_k:
                case nk_kernel_attention_packed_k:
                case nk_kernel_attention_packed_gradients_k:
                case nk_kernel_attention_packed_shape_k: packer = nk_kernel_attention_pack_k; break;
                default: continue;
                }
                bool const transposed = kind == nk_kernel_dots_pack_transposed_k;
                bool const training = dtype == nk_bf16_k || dtype == nk_f16_k || dtype == nk_f32_k;
                if ((mask & nk_cap_gpus_k) || (transposed ? !training : status != nk_success_k)) continue;
                nk_kernel_punned_t pack = nullptr;
                nk_capability_t pack_capability = 0;
                nk_status_t const pack_status = nk_find_kernel_punned(packer, dtype, mask, &pack, &pack_capability);
                stats.expect_true(pack_status == status && pack_capability == capability,
                                  "a pack reader and its packer found different capabilities");
            }
    struct tier_kernel_t {
        nk_kernel_kind_t kind;
        nk_dtype_t dtype;
        nk_capability_t capability;
        nk_kernel_punned_t kernel;
    };
    tier_kernel_t const tier_kernels[] = {
        {nk_kernel_dots_packed_k, nk_e2m3_k, nk_cap_serial_k, (nk_kernel_punned_t)&nk_dots_packed_e2m3_serial},
#if NUMKONG_TARGET_ICELAKE
        {nk_kernel_dots_packed_k, nk_e2m3_k, nk_cap_icelake_k, (nk_kernel_punned_t)&nk_dots_packed_e2m3_icelake},
        {nk_kernel_angulars_packed_k, nk_e2m1_k, nk_cap_icelake_k,
         (nk_kernel_punned_t)&nk_angulars_packed_e2m1_icelake},
#endif
#if NUMKONG_TARGET_SAPPHIREAMX
        {nk_kernel_dots_packed_k, nk_e2m3_k, nk_cap_sapphireamx_k,
         (nk_kernel_punned_t)&nk_dots_packed_e2m3_sapphireamx},
        {nk_kernel_angulars_packed_k, nk_e2m1_k, nk_cap_sapphireamx_k,
         (nk_kernel_punned_t)&nk_angulars_packed_e2m1_sapphireamx},
#endif
    };
    // A monoversioned build keeps only its top tier, so a lower tier may be missing, but AMX is always the top on x86.
    for (tier_kernel_t const &tier : tier_kernels) {
        if (!(tier.capability & runnable)) continue;
        nk_kernel_punned_t kernel = nullptr;
        nk_capability_t capability = 0;
        nk_status_t const status = nk_find_kernel_punned(tier.kind, tier.dtype, tier.capability, &kernel, &capability);
        stats.expect_true(status == nk_success_k ? capability == tier.capability && kernel == tier.kernel
                                                 : tier.capability != nk_cap_sapphireamx_k,
                          "a capability ran another tier's kernel");
    }
    for (nk_dtype_t dtype : {nk_bf16_k, nk_f16_k, nk_f32_k, nk_i8_k})
        stats.expect_true(nk_kernel_output_dtype(nk_kernel_dots_packed_gradients_k, dtype) ==
                              (dtype == nk_bf16_k || dtype == nk_f16_k ? nk_f32_k : nk_dtype_unknown_k),
                          "the gradient of a packed B reports an output for a dtype it has no kernel for");
    return stats;
}

/** One GPU vendor by its mask constant, its name in @c NUMKONG_DEVICES and its C queries. */
struct gpu_vendor_t {
    nk_capability_t capability;
    std::string_view name;
    nk_status_t (*count)(nk_size_t *);
    nk_status_t (*detected)(nk_size_t, nk_capability_t *);
    nk_status_t (*compiled)(nk_size_t, nk_capability_t *);
    nk_status_t (*enabled)(nk_size_t, nk_capability_t *);
};

static gpu_vendor_t const gpu_vendors[] = {
    {nk_cap_cuda_k, "cuda", nk_count_devices_cuda, nk_capabilities_detected_cuda, nk_capabilities_compiled_cuda,
     nk_capabilities_enabled_cuda},
    {nk_cap_rocm_k, "rocm", nk_count_devices_rocm, nk_capabilities_detected_rocm, nk_capabilities_compiled_rocm,
     nk_capabilities_enabled_rocm},
    {nk_cap_metal_k, "metal", nk_count_devices_metal, nk_capabilities_detected_metal, nk_capabilities_compiled_metal,
     nk_capabilities_enabled_metal},
};

/** One GPU of a vendor by its runtime's ordinal. */
struct gpu_t {
    gpu_vendor_t vendor;
    std::size_t ordinal;
};

/** The CPU enables what it detected and compiled, and every vendor refuses the ordinal past its
 *  last device. */
static error_stats_t test_device_capabilities() {
    error_stats_t stats(comparison_family_t::exact_k);
    nk_capability_t enabled = 0;
    stats.expect_status(nk_capabilities_enabled_cpu(&enabled));
    stats.expect_true(enabled == (capabilities_detected_cpu() & capabilities_compiled_cpu()),
                      "the CPU enabled more than it detected and compiled");
    stats.expect_status(nk_configure_thread_cpu(enabled));
    for (gpu_vendor_t const &vendor : gpu_vendors) {
        nk_size_t devices = 0;
        nk_status_t const counted = vendor.count(&devices);
        stats.expect_true(vendor.enabled(devices, &enabled) == nk_missing_gpu_k,
                          "a device past the last one was found");
        if (counted == nk_success_k && devices) stats.expect_status(vendor.enabled(0, &enabled));
    }
    return stats;
}

/** CPU masks hand out aligned heap blocks for pinned and device memory, and copy at once. */
static error_stats_t test_memory_cpu() {
    error_stats_t stats(comparison_family_t::exact_k);
    for (auto initialize : {nk_allocator_init_pinned_best, nk_allocator_init_device_best}) {
        nk_allocator_t policy {};
        if (!stats.expect_status(initialize(&policy, nk_cap_serial_k))) continue;
        void *const block = policy.allocate(64, policy.handle, nullptr);
        stats.expect_true(block && reinterpret_cast<std::uintptr_t>(block) % nk_default_alignment_k == 0,
                          "a CPU mask's block is missing or off the default alignment");
        policy.free(block, 64, policy.handle, nullptr);
    }
    char const source[] = "copied at once";
    char target[sizeof(source)] = {};
    stats.expect_status(nk::memory_copy(target, source, sizeof(source)));
    stats.expect_true(std::memcmp(target, source, sizeof(source)) == 0, "a CPU copy left its target unchanged");
    return stats;
}

static error_stats_t test_gpu_capabilities(gpu_t gpu) {
    error_stats_t stats(comparison_family_t::exact_k);
    nk_capability_t detected = 0, compiled = 0, enabled = 0;
    stats.expect_status(gpu.vendor.detected(gpu.ordinal, &detected));
    stats.expect_status(gpu.vendor.compiled(gpu.ordinal, &compiled));
    stats.expect_status(gpu.vendor.enabled(gpu.ordinal, &enabled));
    stats.expect_true(detected & gpu.vendor.capability, "the device baseline is missing");
    stats.expect_true(!(compiled & nk_cap_cpus_k), "a GPU compiled a CPU capability");
    stats.expect_true(enabled == (detected & compiled), "the device enabled more than it detected and compiled");
    stats.expect_true(!(detected & nk_cap_apple10_k) || (detected & nk_cap_apple9_k),
                      "Apple10 is reported without Apple9");
    return stats;
}

/** Pinned bytes reach the memory of GPU @p ordinal and come back by two copies queued on one
 *  stream, with no join between them. */
template <template <typename> typename device_allocator_, template <typename> typename pinned_allocator_>
static error_stats_t test_memory_copy(std::size_t ordinal) {
    error_stats_t stats(comparison_family_t::exact_k);
    constexpr std::size_t bytes = 1 << 20;
    auto const [stream, opened] = nk::stream<device_allocator_<nk::byte_t>::vendor_k>::make(ordinal);
    if (!stats.expect_status(opened)) return stats;
    auto const device_memory = device_allocator_<nk::byte_t>::make(stream);
    auto const pinned_memory = pinned_allocator_<nk::byte_t>::make(stream);
    if (!stats.expect_status(device_memory.status) || !stats.expect_status(pinned_memory.status)) return stats;

    auto [sent, sent_status] = nk::vector<nk::byte_t, pinned_allocator_<nk::byte_t>>::zeros(bytes, pinned_memory.value);
    auto [received, received_status] = nk::vector<nk::byte_t, pinned_allocator_<nk::byte_t>>::zeros(
        bytes, pinned_memory.value);
    auto [staged, staged_status] = nk::vector<nk::byte_t, device_allocator_<nk::byte_t>>::uninitialized(
        bytes, device_memory.value);
    if (!stats.expect_status(sent_status) || !stats.expect_status(received_status) ||
        !stats.expect_status(staged_status))
        return stats;
    for (std::size_t index = 0; index != bytes; ++index) sent[index] = static_cast<nk::byte_t>(index * 131 + 7);
    stats.expect_status(nk::memory_copy(staged.raw_values_data(), sent.raw_values_data(), bytes, stream));
    stats.expect_status(nk::memory_copy(received.raw_values_data(), staged.raw_values_data(), bytes, stream));
    stats.expect_status(nk_stream_synchronize_best(stream.capabilities(), stream.get()));
    stats.expect_true(std::memcmp(sent.raw_values_data(), received.raw_values_data(), bytes) == 0,
                      "copies queued on one stream lost bytes");
    return stats;
}

/** A pack in the memory of GPU @p ordinal grows between packs without the host copying it, tells
 *  its shape on its allocator's stream and refuses a stream of other capabilities. Its products of
 *  ones and twos are all 32: the depth is 16, as a GPU takes A in rows of multiples of 16 bytes. */
template <template <typename> typename device_allocator_, template <typename> typename unified_allocator_>
static error_stats_t test_device_pack(std::size_t ordinal) {
    error_stats_t stats(comparison_family_t::exact_k);
    auto const [stream, opened] = nk::stream<device_allocator_<nk::byte_t>::vendor_k>::make(ordinal);
    if (!stats.expect_status(opened)) return stats;
    auto const device_memory = device_allocator_<nk::byte_t>::make(stream);
    auto const unified_memory = unified_allocator_<nk::byte_t>::make(stream);
    if (!stats.expect_status(device_memory.status) || !stats.expect_status(unified_memory.status)) return stats;

    using inputs_t = nk::tensor<nk::i8_t, unified_allocator_<nk::i8_t>>;
    using products_t = nk::tensor<nk::i32_t, unified_allocator_<nk::i32_t>>;
    auto [a, a_status] = inputs_t::full({2, 16}, nk::i8_t {1}, unified_memory.value);
    auto [b, b_status] = inputs_t::full({1024, 16}, nk::i8_t {2}, unified_memory.value);
    auto [products, products_status] = products_t::zeros({2, 1024}, unified_memory.value);
    if (!stats.expect_status(a_status) || !stats.expect_status(b_status) || !stats.expect_status(products_status))
        return stats;

    nk::dots_packed_matrix<nk::i8_t, device_allocator_<nk::byte_t>> packed(device_memory.value);
    nk::matrix_view<nk::i8_t> const first_row(b.data(), 1, 16);
    if (!stats.expect_status(packed.assign(first_row))) return stats;
    std::size_t const narrow_bytes = packed.capacity_bytes();
    if (!stats.expect_status(packed.assign(b.as_matrix()))) return stats;
    stats.expect_true(packed.capacity_bytes() > narrow_bytes, "1024 columns fit where one did");
    auto const [shape, shape_status] = nk::dots_packed_shape(packed);
    stats.expect_status(shape_status);
    stats.expect_true(shape.columns == 1024 && shape.depth == 16, "the pack tells another shape");

    auto const [workspace, workspace_status] = nk::dots_packed_workspace<nk::i8_t>(2, 1024, 16, stream);
    if (!stats.expect_status(workspace_status)) return stats;
    auto [scratch, scratch_status] = nk::vector<nk::byte_t, device_allocator_<nk::byte_t>>::uninitialized(
        workspace.device.fastest_bytes, device_memory.value);
    if (!stats.expect_status(scratch_status)) return stats;
    stats.expect_status(
        nk::dots_packed(a.as_matrix(), packed, products.span(), {scratch.values_data(), scratch.size()}, stream));
    stats.expect_status(nk_stream_synchronize_best(stream.capabilities(), stream.get()));
    using stream_t = nk::stream<device_allocator_<nk::byte_t>::vendor_k>;
    auto const [adopted, adopted_status] = stream_t::adopt(ordinal, stream.get());
    stats.expect_status(adopted_status);
    stats.expect_true(adopted.get() == stream.get() && adopted.capabilities() == stream.capabilities(),
                      "an adopted stream enables other capabilities than its GPU");
    stats.expect_true(stream_t::adopt(4096, stream.get()).status == nk::status_t::missing_gpu_k,
                      "a stream was adopted on a GPU past the last");
    auto const narrower = stream_t::from_raw(0, stream.get());
    stats.expect_true(
        nk::dots_packed(a.as_matrix(), packed, products.span(), {}, narrower) == nk::status_t::missing_kernel_k,
        "a pack was read under other capabilities than it was laid out for");
    for (std::size_t index = 0; index != products.numel(); ++index)
        stats.expect_true(products[index].raw_ == 32, "a product of the pack in GPU memory is not 32");
    return stats;
}

/** The memory cases of GPU @p ordinal , over the allocators its vendor names. */
template <template <typename> typename device_allocator_, template <typename> typename pinned_allocator_,
          template <typename> typename unified_allocator_>
static void run_memory_cases(std::size_t ordinal) {
    nk_capability_t const any_gpu = nk_cap_cuda_k | nk_cap_rocm_k | nk_cap_metal_k;
    run_kernel_case("test_memory_copy(device)", test_memory_copy<device_allocator_, pinned_allocator_>, any_gpu,
                    ordinal);
    run_kernel_case("test_device_pack(device)", test_device_pack<device_allocator_, unified_allocator_>, any_gpu,
                    ordinal);
}

static void run_dispatch_cases() {
    run_kernel_case("test_best_sqrt<nk_f32_t>", test_best_sqrt<nk_f32_t>, nk_cap_serial_k);
    run_kernel_case("test_best_sqrt<nk_f64_t>", test_best_sqrt<nk_f64_t>, nk_cap_serial_k);
    run_kernel_case("test_find_kernel", test_find_kernel, nk_cap_serial_k);
    run_kernel_case("test_device_capabilities", test_device_capabilities, nk_cap_serial_k);
    run_kernel_case("test_memory_cpu", test_memory_cpu, nk_cap_serial_k);
}

#pragma endregion Dispatch Points

static std::optional<std::vector<gpu_t>> parse_devices(std::string_view text) {
    std::vector<gpu_t> devices;
    do {
        std::size_t const comma = text.find(',');
        std::string_view const entry = text.substr(0, comma);
        std::size_t const colon = entry.find(':');
        if (colon == std::string_view::npos) return std::nullopt;
        std::string_view const vendor = entry.substr(0, colon);
        auto const named = std::find_if(std::begin(gpu_vendors), std::end(gpu_vendors),
                                        [vendor](gpu_vendor_t const &candidate) { return candidate.name == vendor; });
        if (named == std::end(gpu_vendors)) return std::nullopt;
        std::string_view const number = entry.substr(colon + 1);
        std::size_t ordinal = 0;
        auto const [end, error] = std::from_chars(number.data(), number.data() + number.size(), ordinal);
        if (error != std::errc {} || end != number.data() + number.size()) return std::nullopt;
        devices.push_back({*named, ordinal});
        if (comma == std::string_view::npos) return devices;
        text.remove_prefix(comma + 1);
    } while (!text.empty());
    return std::nullopt;
}

/** The devices @c NUMKONG_DEVICES names, or the first of each vendor found when it is unset, each
 *  printed in the grammar the setting parses from. */
static std::vector<gpu_t> selected_devices(int argc, char **argv) {
    char const *text = setting_text(argc, argv, "NUMKONG_DEVICES", "--devices");
    nk_capability_t enabled = 0;
    if (!text) {
        fmt::println("- Devices: auto");
        std::vector<gpu_t> found;
        for (gpu_vendor_t const &vendor : gpu_vendors)
            if (vendor.enabled(0, &enabled) == nk_success_k) found.push_back({vendor, 0});
        return found;
    }
    std::optional<std::vector<gpu_t>> const requested = parse_devices(text);
    if (!requested) exit_unparsed("NUMKONG_DEVICES", text, "comma-separated devices such as cuda:0,rocm:1");
    for (gpu_t const &gpu : *requested) {
        fmt::println("- Device: {}:{}", gpu.vendor.name, gpu.ordinal);
        if (nk_status_t const status = gpu.vendor.enabled(gpu.ordinal, &enabled); status != nk_success_k) {
            fmt::println(stderr, "{}:{}: {}", gpu.vendor.name, gpu.ordinal, nk_status_name(status));
            std::exit(1);
        }
    }
    return *requested;
}

/** Runs every case of @p gpu , over the capabilities it enables. */
static nk::status_t run_device_cases(gpu_t gpu) {
    nk_capability_t capabilities = 0;
    if (nk_status_t const status = gpu.vendor.enabled(gpu.ordinal, &capabilities); status != nk_success_k)
        return static_cast<nk::status_t>(status);
    fmt::println("- {}:{}: {}", gpu.vendor.name, gpu.ordinal, capability_names_t {capabilities});
    test_run.settings.device_ordinal = gpu.ordinal;
    test_run.settings.capabilities = capabilities;
    run_kernel_case("test_gpu_capabilities(device)", test_gpu_capabilities,
                    nk_cap_cuda_k | nk_cap_rocm_k | nk_cap_metal_k, gpu);
    switch (gpu.vendor.capability) {
    case nk_cap_cuda_k:
        run_memory_cases<nk::cuda_device_allocator, nk::cuda_pinned_allocator, nk::cuda_unified_allocator>(gpu.ordinal);
        run_tensor_cuda_cases();
        run_cast_cuda_cases();
        run_each_cuda_cases();
        run_reduce_cuda_cases();
        run_shapes_cuda_cases();
        run_alignments_cuda_cases();
        run_cross_cuda_cases();
        break;
    case nk_cap_rocm_k:
        run_memory_cases<nk::hip_device_allocator, nk::hip_pinned_allocator, nk::hip_unified_allocator>(gpu.ordinal);
        run_cast_rocm_cases();
        run_each_rocm_cases();
        run_shapes_rocm_cases();
        run_alignments_rocm_cases();
        run_cross_rocm_cases();
        break;
    case nk_cap_metal_k:
        run_memory_cases<nk::metal_device_allocator, nk::metal_pinned_allocator, nk::metal_unified_allocator>(
            gpu.ordinal);
        run_cast_metal_cases();
        run_each_metal_cases();
        run_reduce_metal_cases();
        run_shapes_metal_cases();
        run_alignments_metal_cases();
        run_cross_metal_cases();
        break;
    default: return nk::status_t::missing_gpu_k;
    }
    return nk::status_t::success_k;
}

int main(int argc, char **argv) {
    start_test_run(argc, argv);
    machine_t const machine = probe_machine();
    print(test_run.settings);
    // ctest hides passing output; the blank line keeps the next binary's header out of this list
    if (char const *summary_path = std::getenv("GITHUB_STEP_SUMMARY"))
        if (std::FILE *summary = std::fopen(summary_path, "a"))
            std::fputc('\n', summary), print(machine, summary), std::fclose(summary);
    auto const devices = selected_devices(argc, argv);
    [[maybe_unused]] nk_status_t const configured = nk_configure_thread_cpu(machine.detected); // Also enables AMX

    run_vector_cases();
    run_tensor_cases();
    run_dispatch_cases();

    run_cast_cases();

    // Core operation tests
    run_dot_cases();
    run_spatial_cases();
    run_curved_cases();
    run_probability_cases();
    run_set_cases();
    run_each_cases();
    run_trigonometry_cases();
    run_reduce_cases();
    run_geospatial_cases();
    run_shapes_cases();
    run_alignments_cases();
    run_sparse_cases();
    run_maxsim_cases();

    // Cross/batch tests, from ISA-family files for parallel compilation
    run_cross_serial_cases();
    run_cross_runtime_cases();
    run_cross_x8664_cases();
    run_cross_x8664amx_cases();
    run_cross_arm64_cases();
    run_cross_blas_cases();
    run_cross_riscv64_cases();
    run_cross_ppc64_cases();
    run_cross_loongarch64_cases();
    run_cross_wasm_cases();

    for (gpu_t const &gpu : devices)
        if (auto const status = run_device_cases(gpu); nk::failed(status)) {
            fmt::println(stderr, "{}:{}: {}", gpu.vendor.name, gpu.ordinal, nk::status_name(status));
            return 1;
        }
    return finish_test_run();
}
