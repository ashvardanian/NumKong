/**
 *  @file cpp/numkong/devices.hpp
 *  @author Ash Vardanian
 *  @date November 27, 2026
 *  @brief Streams of each vendor, the allocators over them and queued copies, linking the library.
 */
#ifndef NUMKONG_DEVICES_HPP
#define NUMKONG_DEVICES_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include <cstddef> // `std::size_t`

#include <utility> // `std::move`, `std::exchange`

#include "numkong/capabilities.h" // `nk_capabilities_enabled_cpu`, `nk_stream_init_cuda`
#include "numkong/memory.h"       // `nk_allocator_init_device_cuda`, `nk_memory_copy_best`
#include "numkong/memory.hpp"     // `a_host_accessible_allocator`, `stream_allocator_`, `memory_access_t_`

namespace ashvardanian::numkong {

/**
 *  @brief The stream of one device with the capabilities to pick kernels from there.
 *  @tparam vendor_ @c nk_cap_cpus_k, @c nk_cap_cuda_k, @c nk_cap_rocm_k or @c nk_cap_metal_k.
 *
 *  A default one runs on the CPU with its best kernels. Device memory allocated on a GPU's stream
 *  must be freed first, while pinned and unified blocks may outlive it.
 */
template <nk_capability_t vendor_>
class stream {
    static_assert(vendor_ == nk_cap_cpus_k || vendor_ == nk_cap_cuda_k || vendor_ == nk_cap_rocm_k ||
                      vendor_ == nk_cap_metal_k,
                  "a stream belongs to a vendor, not to one of its generations");

    nk_capability_t capabilities_ = vendor_;
    nk_stream_t handle_ = nullptr;
    void (*free_)(nk_stream_t) = nullptr; // Null for a borrowed handle

    stream(nk_capability_t capabilities, nk_stream_t handle) noexcept : capabilities_(capabilities), handle_(handle) {}

  public:
    stream() noexcept
        requires(vendor_ == nk_cap_cpus_k)
    = default;
    stream(stream const &) = delete;
    stream &operator=(stream const &) = delete;
    stream(stream &&other) noexcept
        : capabilities_(other.capabilities_), handle_(std::exchange(other.handle_, nullptr)),
          free_(std::exchange(other.free_, nullptr)) {}
    stream &operator=(stream &&other) noexcept {
        if (this != &other) {
            if (free_) free_(handle_);
            capabilities_ = other.capabilities_;
            handle_ = std::exchange(other.handle_, nullptr);
            free_ = std::exchange(other.free_, nullptr);
        }
        return *this;
    }
    ~stream() {
        if (free_) free_(handle_);
    }

    /** Opens a stream on GPU @p ordinal with what it enables, or @c missing_gpu_k past the last. */
    static expected<stream> make(std::size_t ordinal = 0) noexcept
        requires(vendor_ != nk_cap_cpus_k)
    {
        auto const open = [ordinal](auto enabled, auto initialize, auto free) {
            stream result(vendor_, nullptr);
            nk_status_t status = enabled(ordinal, &result.capabilities_);
            if (status == nk_success_k) status = initialize(ordinal, &result.handle_);
            if (status == nk_success_k) result.free_ = free;
            return expected<stream> {std::move(result), static_cast<status_t>(status)};
        };
        if constexpr (vendor_ == nk_cap_cuda_k)
            return open(nk_capabilities_enabled_cuda, nk_stream_init_cuda, nk_stream_free_cuda);
        else if constexpr (vendor_ == nk_cap_rocm_k)
            return open(nk_capabilities_enabled_rocm, nk_stream_init_rocm, nk_stream_free_rocm);
        else return open(nk_capabilities_enabled_metal, nk_stream_init_metal, nk_stream_free_metal);
    }

    /** Wraps @p vendor_stream on GPU @p ordinal with what it enables, or @c missing_gpu_k past the
     *  last. Null is the default queue of the current device, so @p ordinal must be current then.
     *  Never freed here, so the caller's queue must outlive this one. */
    static expected<stream> adopt(std::size_t ordinal, nk_stream_t vendor_stream) noexcept
        requires(vendor_ != nk_cap_cpus_k)
    {
        stream result(vendor_, nullptr);
        nk_status_t status;
        if constexpr (vendor_ == nk_cap_cuda_k) status = nk_capabilities_enabled_cuda(ordinal, &result.capabilities_);
        else if constexpr (vendor_ == nk_cap_rocm_k)
            status = nk_capabilities_enabled_rocm(ordinal, &result.capabilities_);
        else status = nk_capabilities_enabled_metal(ordinal, &result.capabilities_);
        if (status == nk_success_k) result.handle_ = vendor_stream;
        return {std::move(result), static_cast<status_t>(status)};
    }

    /** Borrows @p handle, which the caller frees, and narrows dispatch to @p capabilities. */
    static stream from_raw(nk_capability_t capabilities, nk_stream_t handle) noexcept { return {capabilities, handle}; }

    nk_capability_t capabilities() const noexcept { return capabilities_; }
    nk_stream_t get() const noexcept { return handle_; }
};

using cpu_stream_t = stream<nk_cap_cpus_k>;
using cuda_stream_t = stream<nk_cap_cuda_k>;
using hip_stream_t = stream<nk_cap_rocm_k>;
using metal_stream_t = stream<nk_cap_metal_k>;

/** An allocator made from a stream, whose vendor it names. */
template <typename allocator_type_>
concept a_stream_allocator_ = requires { allocator_type_::vendor_k; };

/** Whose streams an allocator takes, the CPU's for one that names no vendor. */
template <typename allocator_type_>
constexpr nk_capability_t allocator_vendor_() noexcept {
    if constexpr (a_stream_allocator_<allocator_type_>) return allocator_type_::vendor_k;
    else return nk_cap_cpus_k;
}

/** Borrows the stream @p allocator was made from, the default CPU one if it names no vendor. */
template <typename allocator_type_>
stream<allocator_vendor_<allocator_type_>()> allocator_stream_(allocator_type_ const &allocator) noexcept {
    if constexpr (a_stream_allocator_<allocator_type_>)
        return stream<allocator_type_::vendor_k>::from_raw(allocator.capabilities, allocator.handle);
    else return {};
}

/** An allocator whose blocks streams of @p vendor_ reach: its own vendor's or any the host does. */
template <typename allocator_type_, nk_capability_t vendor_>
concept a_reachable_allocator_ = a_host_accessible_allocator<allocator_type_> ||
                                 allocator_vendor_<allocator_type_>() == vendor_;

/** Memory only the CUDA device of its stream reads and writes, freed in that stream's order. */
template <typename value_type_>
using cuda_device_allocator =
    stream_allocator_<value_type_, nk_cap_cuda_k, nk_allocator_init_device_cuda, memory_access_t_::device_only_k>;
using cuda_device_allocator_t = cuda_device_allocator<byte_t>;

/** Page-locked RAM, which CUDA copies to and from its devices without staging. */
template <typename value_type_>
using cuda_pinned_allocator =
    stream_allocator_<value_type_, nk_cap_cuda_k, nk_allocator_init_pinned_cuda, memory_access_t_::host_and_device_k>;
using cuda_pinned_allocator_t = cuda_pinned_allocator<byte_t>;

/** Managed memory, which the host reads once the CUDA stream is synchronized. */
template <typename value_type_>
using cuda_unified_allocator =
    stream_allocator_<value_type_, nk_cap_cuda_k, nk_allocator_init_unified_cuda, memory_access_t_::host_and_device_k>;
using cuda_unified_allocator_t = cuda_unified_allocator<byte_t>;

/** Memory only the ROCm device of its stream reads and writes, freed in that stream's order. */
template <typename value_type_>
using hip_device_allocator =
    stream_allocator_<value_type_, nk_cap_rocm_k, nk_allocator_init_device_rocm, memory_access_t_::device_only_k>;
using hip_device_allocator_t = hip_device_allocator<byte_t>;

/** Page-locked RAM, which ROCm copies to and from its devices without staging. */
template <typename value_type_>
using hip_pinned_allocator =
    stream_allocator_<value_type_, nk_cap_rocm_k, nk_allocator_init_pinned_rocm, memory_access_t_::host_and_device_k>;
using hip_pinned_allocator_t = hip_pinned_allocator<byte_t>;

/** Managed memory, which the host reads once the ROCm stream is synchronized. */
template <typename value_type_>
using hip_unified_allocator =
    stream_allocator_<value_type_, nk_cap_rocm_k, nk_allocator_init_unified_rocm, memory_access_t_::host_and_device_k>;
using hip_unified_allocator_t = hip_unified_allocator<byte_t>;

/** Memory of the Metal device of its stream. Its buffers are shared today, but the host is refused
 *  as on every other GPU, so code written for one vendor compiles for all. */
template <typename value_type_>
using metal_device_allocator =
    stream_allocator_<value_type_, nk_cap_metal_k, nk_allocator_init_device_metal, memory_access_t_::device_only_k>;
using metal_device_allocator_t = metal_device_allocator<byte_t>;

/** RAM a Metal device copies to and from without staging, a shared buffer. */
template <typename value_type_>
using metal_pinned_allocator =
    stream_allocator_<value_type_, nk_cap_metal_k, nk_allocator_init_pinned_metal, memory_access_t_::host_and_device_k>;
using metal_pinned_allocator_t = metal_pinned_allocator<byte_t>;

/** A shared buffer, which the host reads once the Metal stream is synchronized. */
template <typename value_type_>
using metal_unified_allocator = stream_allocator_<value_type_, nk_cap_metal_k, nk_allocator_init_unified_metal,
                                                  memory_access_t_::host_and_device_k>;
using metal_unified_allocator_t = metal_unified_allocator<byte_t>;

/** Queues a copy of @p bytes from @p source to @p target on @p stream, each in host or device
 *  memory, with the waits documented by @ref nk_memory_copy_best. */
template <nk_capability_t vendor_ = nk_cap_cpus_k>
status_t memory_copy(void *target, void const *source, std::size_t bytes, stream<vendor_> const &stream = {}) noexcept {
    return static_cast<status_t>(nk_memory_copy_best(target, source, bytes, stream.capabilities(), stream.get()));
}

} // namespace ashvardanian::numkong

#endif // NUMKONG_DEVICES_HPP
