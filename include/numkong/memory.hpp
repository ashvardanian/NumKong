/**
 *  @file include/numkong/memory.hpp
 *  @author Ash Vardanian
 *  @date October 5, 2026
 *  @brief The aligned heap allocator, and the one over a C policy bound to a stream.
 */
#ifndef NUMKONG_MEMORY_HPP
#define NUMKONG_MEMORY_HPP

#include <cstddef> // `std::size_t`, `std::ptrdiff_t`

#include <limits>      // `std::numeric_limits`
#include <type_traits> // `std::true_type`, `std::false_type`

#include "numkong/capabilities.h" // `nk_capability_t`, `nk_cap_cpus_k`
#include "numkong/memory.h"       // `nk_allocator_t`, `nk_allocator_init_heap`
#include "numkong/types.hpp"      // `expected`

namespace ashvardanian::numkong {

template <nk_capability_t vendor_ = nk_cap_cpus_k>
class stream;

/**
 *  @brief Cache-aligned allocator with non-throwing allocation.
 *  @tparam value_type_ Value type to allocate.
 *  @tparam alignment_ Alignment in bytes (default: @c nk_default_alignment_k).
 *
 *  Allocation returns @c nullptr on failure instead of throwing, so most standard containers refuse
 *  to compile over it; @c std::basic_string and @c std::vector<bool> skip that check, and must not
 *  use it either. It is stateless and always compares equal.
 */
template <typename value_type_, std::size_t alignment_ = nk_default_alignment_k>
struct heap_allocator {
    using value_type = value_type_;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using propagate_on_container_move_assignment = std::true_type;
    using is_always_equal = std::true_type;

    template <typename other_type_>
    struct rebind {
        using other = heap_allocator<other_type_, alignment_>;
    };

    static_assert(alignment_ && !(alignment_ & (alignment_ - 1)) && alignment_ >= alignof(value_type),
                  "the heap policy aligns only to powers of two, and every element it holds needs its own alignment");
    static constexpr std::size_t alignment = alignment_;

    constexpr heap_allocator() noexcept = default;

    template <typename other_type_>
    constexpr heap_allocator(heap_allocator<other_type_, alignment_> const &) noexcept {}

    [[nodiscard]] value_type *allocate(std::size_t n) noexcept {
        if (n > (std::numeric_limits<std::size_t>::max)() / sizeof(value_type)) return nullptr;
        nk_allocator_t policy;
        [[maybe_unused]] nk_status_t const status = nk_allocator_init_heap(&policy, alignment_);
        return static_cast<value_type *>(policy.allocate(n * sizeof(value_type), policy.handle, nullptr));
    }

    void deallocate(value_type *pointer, std::size_t n) noexcept {
        nk_allocator_t policy;
        [[maybe_unused]] nk_status_t const status = nk_allocator_init_heap(&policy, alignment_);
        policy.free(pointer, n * sizeof(value_type), policy.handle, nullptr);
    }

    /** Refuses standard containers, which write through the null of a failed @c allocate . */
    template <typename element_type_, typename... arguments_types_>
    void construct(element_type_ *, arguments_types_ &&...) noexcept {
        static_assert(sizeof(element_type_) == 0, "Standard containers don't check for null, use nk::vector");
    }

    template <typename other_type_>
    constexpr bool operator==(heap_allocator<other_type_, alignment_> const &) const noexcept {
        return true;
    }
};

/** Who reads and writes the blocks of a @ref stream_allocator_ . */
enum class memory_access_t_ { host_and_device_k, device_only_k };

/**
 *  @brief Allocator over the blocks of a C policy, handed out on the stream it was made from.
 *  @tparam value_type_ Value type to allocate.
 *  @tparam vendor_ Whose streams it takes, @c nk_cap_cuda_k for one.
 *  @tparam init_ The C function filling the policy, or null when the caller brings one.
 *  @tparam access_ Who reads and writes the blocks.
 *
 *  Allocation returns @c nullptr on failure instead of throwing, which standard containers refuse
 *  like those of @ref heap_allocator . Our own containers hold and move blocks the host can't
 *  access, but refuse to compile what would read or write them.
 *
 *  Blocks only the device reaches free behind the work queued on the stream, without waiting, so it
 *  must outlive them, and equality compares its handle. Blocks the host reaches name no stream to
 *  free, so they wait for all work on their device and may outlive theirs.
 */
template <typename value_type_, nk_capability_t vendor_, nk_status_t (*init_)(nk_allocator_t *),
          memory_access_t_ access_>
struct stream_allocator_ {
    static constexpr nk_capability_t vendor_k = vendor_;
    static constexpr bool host_accessible_k = access_ == memory_access_t_::host_and_device_k;
    using value_type = value_type_;
    using size_type = std::size_t;
    using difference_type = std::ptrdiff_t;
    using propagate_on_container_move_assignment = std::true_type;
    using propagate_on_container_swap = std::true_type;

    nk_allocator_t policy {};
    nk_capability_t capabilities = vendor_;
    nk_stream_t handle = nullptr;

    template <typename other_type_>
    struct rebind {
        using other = stream_allocator_<other_type_, vendor_, init_, access_>;
    };

    constexpr stream_allocator_() noexcept = default;
    constexpr stream_allocator_(nk_allocator_t const &policy, nk_stream_t handle,
                                nk_capability_t capabilities = vendor_) noexcept
        : policy(policy), capabilities(capabilities), handle(handle) {}
    template <typename other_type_>
    constexpr stream_allocator_(stream_allocator_<other_type_, vendor_, init_, access_> const &other) noexcept
        : policy(other.policy), capabilities(other.capabilities), handle(other.handle) {}

    /** Allocates on @p stream, or @c missing_gpu_k without its GPU. A null handle is the vendor's
     *  default, which memory only the device reaches refuses with the same status. */
    static expected<stream_allocator_> make(stream<vendor_> const &stream) noexcept
        requires(init_ != nullptr)
    {
        nk_allocator_t policy {};
        nk_status_t const status = host_accessible_k || stream.get() ? init_(&policy) : nk_missing_gpu_k;
        return {stream_allocator_(policy, stream.get(), stream.capabilities()), static_cast<status_t>(status)};
    }

    [[nodiscard]] value_type *allocate(std::size_t count) noexcept {
        if (!policy.allocate || !policy.free || count > (std::numeric_limits<std::size_t>::max)() / sizeof(value_type))
            return nullptr;
        count = count ? count : 1;
        void *pointer = policy.allocate(count * sizeof(value_type), policy.handle, handle);
        if (!pointer || reinterpret_cast<std::size_t>(pointer) % alignof(value_type) == 0)
            return static_cast<value_type *>(pointer);
        policy.free(pointer, count * sizeof(value_type), policy.handle, handle);
        return nullptr;
    }
    void deallocate(value_type *pointer, std::size_t count) noexcept {
        if (!pointer) return;
        policy.free(pointer, (count ? count : 1) * sizeof(value_type), policy.handle,
                    host_accessible_k ? nullptr : handle);
    }

    /** Refuses standard containers, which write through the null of a failed @c allocate . */
    template <typename element_type_, typename... arguments_types_>
    void construct(element_type_ *, arguments_types_ &&...) noexcept {
        static_assert(sizeof(element_type_) == 0, "Standard containers don't check for null, use nk::vector");
    }

    template <typename other_type_>
    constexpr bool operator==(stream_allocator_<other_type_, vendor_, init_, access_> const &other) const noexcept {
        return policy.allocate == other.policy.allocate && policy.free == other.policy.free &&
               policy.handle == other.policy.handle && (host_accessible_k || handle == other.handle);
    }
};

/** Adapts any C policy whose blocks the host reaches, such as an arena, allocating on a stream or
 *  null and freeing on null. */
template <typename value_type_>
using policy_allocator = stream_allocator_<value_type_, nk_cap_cpus_k, nullptr, memory_access_t_::host_and_device_k>;

/** An allocator whose blocks the host reads and writes, as every one does unless it declares a
 *  false @c host_accessible_k beside the @c handle of the stream its blocks follow. */
template <typename allocator_type_>
concept a_host_accessible_allocator = !requires { requires !allocator_type_::host_accessible_k; };

} // namespace ashvardanian::numkong

#endif // NUMKONG_MEMORY_HPP
