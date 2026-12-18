/**
 *  @file cpp/numkong/numkong.hpp
 *  @author Ash Vardanian
 *  @date January 7, 2026
 *  @brief NumKong SDK for C++23 and newer.
 *
 *  C lacks a strong type system and the composable infrastructure that C++ templates and Rust
 *  traits give complex kernels and data structures. Unlike C++, C also lacks function overloading,
 *  namespaces and templates, so it needs verbose signatures and naming conventions like:
 *
 *  @code{.c}
 *  nk_status_t nk_dot_f64_best(nk_f64_t const*, nk_f64_t const*, nk_size_t, nk_f64_t *, nk_capability_t, nk_stream_t);
 *  nk_status_t nk_dot_f32_best(nk_f32_t const*, nk_f32_t const*, nk_size_t, nk_f64_t *, nk_capability_t, nk_stream_t);
 *  nk_status_t nk_dot_f16_best(nk_f16_t const*, nk_f16_t const*, nk_size_t, nk_f32_t *, nk_capability_t, nk_stream_t);
 *  nk_status_t nk_dot_bf16_best(nk_bf16_t const*, nk_bf16_t const*, nk_size_t, nk_f32_t *, nk_capability_t,
 * nk_stream_t); nk_status_t nk_dot_e4m3_best(nk_e4m3_t const*, nk_e4m3_t const*, nk_size_t, nk_f32_t *,
 * nk_capability_t, nk_stream_t); nk_status_t nk_dot_e5m2_best(nk_e5m2_t const*, nk_e5m2_t const*, nk_size_t, nk_f32_t
 * *, nk_capability_t, nk_stream_t);
 *  @endcode
 *
 *  In C++, a vector operand can be a contiguous run satisfying @c a_vector_of, including C arrays,
 *  standard containers and @c vector_view. A matrix carries its extents and byte strides.
 *  Scalar results return with the @c status_t explaining success or failure.
 *
 *  @code{.cpp}
 *  std::vector<nk::f32_t> a {1, 2, 3}, b {4, 5, 6};
 *  auto [dot, status] = nk::dot(a, b); // nk::expected<nk::f64_t>
 *  @endcode
 *
 *  Runs must fill whole storage values, so odd bit and nibble lengths pad with zero bits up to the
 *  next byte; a view ending mid-value is refused with @c unexpected_dimensions_k.
 *
 *  Supply mutable spans for outputs. Packing grows its owner as needed, and the owner's storage
 *  is reused across calls once the preceding reads and writes have completed.
 *
 *  @code{.cpp}
 *  auto [b_matrix, b_status] = nk::matrix<nk::f32_t>::zeros({256, 512});
 *  if (nk::failed(b_status)) return b_status;
 *  nk::dots_packed_matrix<nk::f32_t> packed;
 *  return nk::dots_pack(b_matrix, packed);
 *  @endcode
 *
 *  The containers and scalar types live in the header-only @c numkong::types layer, and the verbs
 *  here link the library. Converting, ordering or taking the square root of a scalar is a verb too,
 *  like @c nk::cast, @c nk::to_f32, @c nk::order and @c nk::sqrt.
 *
 *  In HPC implementations, where pretty much every kernel and every datatype uses different
 *  Assembly instructions on different CPU generations/models, those higher-level abstractions
 *  aren't always productive for the primary implementation, but they can still be handy as a
 *  higher-level API for NumKong.
 */

#ifndef NUMKONG_NUMKONG_HPP
#define NUMKONG_NUMKONG_HPP

#if defined(NUMKONG_HEADER_ONLY) && NUMKONG_HEADER_ONLY
#error "The NumKong C++ SDK links the library; link numkong::cpp, not numkong::header"
#endif

#include "numkong/devices.hpp"
#include "numkong/random.hpp"
#include "numkong/scalar.hpp"
#include "numkong/cast.hpp"
#include "numkong/dot.hpp"
#include "numkong/spatial.hpp"
#include "numkong/spatials.hpp"
#include "numkong/probability.hpp"
#include "numkong/each.hpp"
#include "numkong/reduce.hpp"
#include "numkong/curved.hpp"
#include "numkong/geospatial.hpp"
#include "numkong/sparse.hpp"
#include "numkong/set.hpp"
#include "numkong/shapes.hpp"
#include "numkong/alignments.hpp"
#include "numkong/trigonometry.hpp"
#include "numkong/dots.hpp"
#include "numkong/attention.hpp"
#include "numkong/maxsim.hpp"
#include "numkong/tensor.hpp"

#endif // NUMKONG_NUMKONG_HPP
