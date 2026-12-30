/**
 *  @file cpp/test.cpp
 *  @author Ash Vardanian
 *  @date November 26, 2026
 *  @brief The smoke test of the C++ SDK: a tensor and a vector round trip, a dot product and a
 *      distance, the scalar verbs, a cast and a packed matrix product, each against a known answer.
 *
 *  It links the archive a @c numkong::cpp consumer links, not the header-only engine, so every call
 *  dispatches through the compiled kernels. The precision suites in @c test/ hold each kernel to
 *  its reference on every capability; this one only checks that the public entry points are wired.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <cstddef> // `std::size_t`
#include <cstdio>  // `std::printf`, `std::fprintf`

#include <array>           // `std::array` - an operand every verb takes as itself
#include <source_location> // `std::source_location` - where a check failed
#include <span>            // `std::span` - an operand every verb takes as itself
#include <vector>          // `std::vector` - the input vectors

#include "numkong/numkong.hpp" // `nk::tensor`, `nk::vector`, `nk::dot`, `nk::cast`, `nk::dots_packed_matrix`

namespace nk = ashvardanian::numkong;

static_assert(nk::a_readable_vector_of<std::vector<nk::f32_t>>, "Standard vectors pass to every verb as themselves");
static_assert(nk::a_readable_vector_of<std::array<nk::f32_t, 4>>, "Standard arrays pass to every verb as themselves");
static_assert(nk::a_readable_vector_of<std::span<nk::f32_t const>>, "Spans pass to every verb as themselves");
static_assert(nk::a_readable_vector_of<nk::f32_t[4]>, "C arrays pass to every verb as themselves");
static_assert(nk::a_readable_vector_of<nk::vector<nk::u4x2_t>>,
              "Owning sub-byte vectors pass to every verb as themselves");

#pragma region Run

/** The run in progress, the one mutable global: the checks that failed in any case. */
struct test_run_t {
    std::size_t failed_checks = 0;
};

inline test_run_t test_run;

/** Holds when @p is_satisfied does; otherwise counts a failed check at the caller's line. */
inline bool expect_true(bool is_satisfied, std::source_location where = std::source_location::current()) noexcept {
    if (is_satisfied) return true;
    std::fprintf(stderr, "  check failed at %s:%u\n", where.file_name(), static_cast<unsigned>(where.line()));
    ++test_run.failed_checks;
    return false;
}

/** Runs one case and prints whether its checks held. */
inline void run_test_case(char const *label, void (*case_function)() noexcept) noexcept {
    std::size_t const failed_before = test_run.failed_checks;
    case_function();
    if (test_run.failed_checks == failed_before) std::printf("- %s ... ok\n", label);
    else std::fprintf(stderr, "- %s ... FAILED\n", label);
}

#pragma endregion Run

/** A rank-2 @c nk::tensor reads back what it was built from, by coordinate, offset and row. */
static void test_tensor_from() noexcept {
    auto [matrix, status] = nk::tensor<nk::f32_t>::from({{1, 2, 3}, {4, 5, 6}});
    if (!expect_true(nk::succeeded(status))) return;
    expect_true(matrix.rank() == 2 && matrix.extent(0) == 2 && matrix.extent(1) == 3);
    expect_true(float(matrix[1, 2]) == 6 && float(matrix[4]) == 5);

    nk::vector_view<nk::f32_t> const row = matrix.row(1).as_vector();
    expect_true(row.size() == 3 && float(row[0]) == 4 && float(row[2]) == 6);
}

/** An @c nk::vector keeps what is written through its pointer and iterates it back. */
static void test_vector_full() noexcept {
    auto [values, status] = nk::vector<nk::f32_t>::full(4, nk::f32_t {2});
    if (!expect_true(nk::succeeded(status))) return;
    expect_true(values.size() == 4);
    nk::f32_t *data = values.data();
    data[3] = nk::f32_t {7};
    float sum = 0;
    for (nk::f32_t const value : values) sum += float(value);
    expect_true(sum == 2 + 2 + 2 + 7);
}

/** The dense and sparse products of three weights have distinct sets of matching positions. */
static void test_dot() noexcept {
    std::vector<nk::f32_t> const a {1, 2, 3}, b {4, 5, 6};
    auto [dot, status] = nk::dot(a, b);
    expect_true(nk::succeeded(status) && double(dot) == 32);

    nk::u32_t const left[] = {1, 2, 5}, right[] = {2, 4, 5};
    nk::u32_t common[3] {};
    auto [count, intersected] = nk::sparse_intersect(left, right, nk::vector_span<nk::u32_t>(common, 3u));
    expect_true(nk::succeeded(intersected) && count == 2 && common[0] == nk::u32_t(2) && common[1] == nk::u32_t(5));
    auto [weighted, weighted_status] = nk::sparse_dot(left, right, a, b);
    expect_true(nk::succeeded(weighted_status) && double(weighted) == 26);

    std::vector<nk::f32_t> const shorter {1, 2};
    expect_true(nk::dot(a, shorter).status == nk::status_t::unexpected_dimensions_k);
}

/** A vector may be empty but cannot end in the middle of a storage value. */
template <nk::a_packed_dtype format_>
static void check_packed_sqeuclidean(nk::vector_view<format_> input) noexcept {
    nk::vector_view<format_> const empty {input.data(), 0u}, incomplete {input.data(), input.size() - 1};
    auto [empty_distance, empty_status] = nk::sqeuclidean(empty, empty);
    expect_true(nk::succeeded(empty_status) && empty_distance.raw() == 0);
    expect_true(nk::sqeuclidean(input, empty).status == nk::status_t::unexpected_dimensions_k);
    expect_true(nk::sqeuclidean(incomplete, incomplete).status == nk::status_t::unexpected_dimensions_k);
}

/** Ones and twos can share all their codes and differ only in scale. */
template <nk::a_block_scaled_dtype format_>
static void check_scaled_pairwise() noexcept {
    using tensor_t = nk::block_scaled_tensor<format_>;
    constexpr std::size_t depth = format_::dimensions_per_value();
    auto [a, a_status] = tensor_t::uninitialized({depth});
    auto [b, b_status] = tensor_t::uninitialized({depth});
    if (!expect_true(nk::succeeded(a_status) && nk::succeeded(b_status))) return;
    std::array<nk::f32_t, depth> values;
    values.fill(1);
    if (!expect_true(nk::succeeded(nk::cast(values, a.span())))) return;
    values.fill(2);
    if (!expect_true(nk::succeeded(nk::cast(values, b.span())))) return;
    auto [product, product_status] = nk::dot(a.view(), b.view());
    expect_true(nk::succeeded(product_status) && product.raw() == 2 * depth);
    auto [distance, status] = nk::sqeuclidean(a.view(), b.view());
    expect_true(nk::succeeded(status) && distance.raw() == depth);
    auto [length, length_status] = nk::euclidean(a.view(), b.view());
    float const expected_length = float(nk::sqrt(distance));
    nk_error_bound_t const bound = nk_euclidean_error_bound(format_::dtype(), depth);
    float const tolerance = static_cast<float>((bound.relative + bound.magnitude) * expected_length + bound.absolute);
    expect_true(nk::succeeded(length_status) && float(length) >= expected_length - tolerance &&
                float(length) <= expected_length + tolerance);
    auto [zeros, zeros_status] = nk::vector<format_>::zeros(depth);
    if (!expect_true(nk::succeeded(zeros_status))) return;
    check_packed_sqeuclidean(zeros.view());
    auto [squares, squares_status] = nk::sqeuclidean(zeros.view(), b.view());
    expect_true(nk::succeeded(squares_status) && squares.raw() == 4 * depth);
    auto [angle, angle_status] = nk::angular(zeros.view(), b.view());
    expect_true(nk::succeeded(angle_status) && angle.raw() == 1);
    auto [zero_angle, zero_status] = nk::angular(zeros.view(), zeros.view());
    expect_true(nk::succeeded(zero_status) && zero_angle.raw() == 0);
    // Owners, spans and views read as one operand, and vectors of no values are zero apart.
    auto [mixed, mixed_status] = nk::dot(a, b.span());
    expect_true(nk::succeeded(mixed_status) && mixed.raw() == 2 * depth);
    auto [none, none_status] = tensor_t::uninitialized({0});
    auto const [nothing, nothing_status] = nk::sqeuclidean(none, none);
    expect_true(nk::succeeded(none_status) && nk::succeeded(nothing_status) && nothing.raw() == 0);
    static_assert(!nk::a_readable_vector_of<tensor_t, nk::f32_t>, "codes read as plain values would lose their scales");
    static_assert(!nk::a_readable_tensor_of<nk::vector<format_>>, "matrix kernels need a pitch vectors do not have");
    static_assert(!requires { nk::kullbackleibler(a.view(), b.view()); }, "no divergence kernel reads block scales");
    typename tensor_t::view_type const missing_scales {a.view().elements(), {}};
    expect_true(nk::sqeuclidean(missing_scales, b.view()).status == nk::status_t::unexpected_dimensions_k);
}

/** Squared differences sum over logical dimensions, including packed vectors. */
static void test_sqeuclidean() noexcept {
    std::vector<nk::f32_t> const a {1, 2, 3}, b {4, 5, 6};
    auto [distance, status] = nk::sqeuclidean(a, b);
    expect_true(nk::succeeded(status) && double(distance) == 27);

    nk::e2m1x2_t const low[] {nk::e2m1x2_t::finite_min()}, high[] {nk::e2m1x2_t::finite_max()};
    check_packed_sqeuclidean<nk::e2m1x2_t>(std::span(low));
    auto [squares, squares_status] = nk::sqeuclidean(low, high);
    expect_true(nk::succeeded(squares_status) && squares.raw() == 2 * 12 * 12);
    nk::u1x8_t const zeros[] {nk::u1x8_t::zero()}, ones[] {nk::u1x8_t::all_ones()};
    check_packed_sqeuclidean<nk::u1x8_t>(std::span(zeros));
    auto [bits, bits_status] = nk::sqeuclidean(zeros, ones);
    expect_true(nk::succeeded(bits_status) && bits.raw() == 8);
}

/** Every block-scaled format reaches its dot, squared Euclidean, Euclidean and angular kernels. */
static void test_scaled_pairwise() noexcept {
    check_scaled_pairwise<nk::nvfp4_t>();
    check_scaled_pairwise<nk::mxfp4_t>();
    check_scaled_pairwise<nk::mxfp6e2m3_t>();
    check_scaled_pairwise<nk::mxfp6e3m2_t>();
    check_scaled_pairwise<nk::mxfp8e4m3_t>();
    check_scaled_pairwise<nk::mxfp8e5m2_t>();
}

/** The scalar types hold storage only, so converting, ordering, rooting and saturating go through
 *  the verbs: 1.5 survives @c f32 → @c f16 → @c f32, it sorts after zero, √4 is 2, and 100 + 100
 *  saturates to 127 in @c i8. */
static void test_scalar_verbs() noexcept {
    nk::f16_t const half = nk::cast<nk::f32_t, nk::f16_t>(1.5f);
    expect_true(nk::to_f32(half) == 1.5f);
    expect_true(nk::order(half, nk::f16_t::zero()) > 0 && nk::order(half, half) == 0);
    expect_true(float(nk::sqrt(nk::f32_t {4.0f})) == 2.0f);
    expect_true(int(nk::saturating_add(nk::i8_t {100}, nk::i8_t {100})) == 127);

    auto [narrow, status] = nk::cast<nk::f32_t, nk::e4m3_t>(nk::f32_t {-2.0f}, nk::cpu_stream_t {});
    expect_true(nk::succeeded(status) && nk::to_f32(narrow) == -2.0f);
    expect_true(nk::sqrt(nk::f32_t {4.0f}, nk::cpu_stream_t::from_raw(0, nullptr)).status ==
                nk::status_t::missing_kernel_k);
}

/** Small integers and halves survive an @c f32 → @c bf16 → @c f32 round trip exactly, and an @c f64
 *  → @c bf16 cast over raw storage that names both dtypes rounds them alike. Ones survive an @c f32
 *  → MXFP8 → MXFP4 → @c f32 round trip through block-scaled tensors of a narrower rank. */
static void test_cast() noexcept {
    std::vector<nk::f32_t> const source {1, -2, 0.5f, 3, 0, 256};
    std::vector<nk::bf16_t> narrow(source.size());
    std::vector<nk::f32_t> wide(source.size());
    expect_true(nk::succeeded(nk::cast(source, narrow)));
    expect_true(nk::succeeded(nk::cast(narrow, wide)));
    std::vector<double> const raw_source {1, -2, 0.5, 3, 0, 256};
    std::vector<nk_bf16_t> raw_narrow(raw_source.size());
    expect_true(nk::succeeded(nk::cast<nk::f64_t, nk::bf16_t>(std::span(raw_source), std::span(raw_narrow))));
    for (std::size_t index = 0; index != source.size(); ++index)
        expect_true(float(wide[index]) == float(source[index]) && nk::to_f32(narrow[index]) == float(source[index]) &&
                    raw_narrow[index] == narrow[index].to_bits());
    using mxfp8_rank2_t = nk::block_scaled_tensor<nk::mxfp8e4m3_t, nk::heap_allocator<nk::mxfp8e4m3_t::element_t>,
                                                  nk::heap_allocator<nk::mxfp8e4m3_t::scale_t>, 2>;
    using mxfp4_rank2_t = nk::block_scaled_tensor<nk::mxfp4_t, nk::heap_allocator<nk::mxfp4_t::element_t>,
                                                  nk::heap_allocator<nk::mxfp4_t::scale_t>, 2>;
    std::vector<nk::f32_t> const ones(32, nk::f32_t {1});
    std::vector<nk::f32_t> decoded(ones.size());
    auto [mxfp8, mxfp8_status] = mxfp8_rank2_t::uninitialized({ones.size()});
    auto [mxfp4, mxfp4_status] = mxfp4_rank2_t::uninitialized({ones.size()});
    expect_true(nk::succeeded(mxfp8_status) && nk::succeeded(nk::cast(ones, mxfp8.span())));
    expect_true(nk::succeeded(mxfp4_status) && nk::succeeded(nk::cast(mxfp8.view(), mxfp4.span())));
    expect_true(nk::succeeded(nk::cast(mxfp4.view(), decoded)) && float(decoded.back()) == 1.0f);
}

/** Ones times a packed matrix of twos over a depth of 4 is a matrix of eights, one row per
 *  left-hand row and one column per packed row, and so is the pack of the transpose of B. Packing
 *  B again reuses the buffer of its pack. The gradient of B for a gradient of C of ones sums the
 *  two rows of ones of A into twos. */
static void test_dots_pack() noexcept {
    auto [a, a_status] = nk::tensor<nk::f32_t>::full({2, 4}, nk::f32_t {1});
    auto [b, b_status] = nk::tensor<nk::f32_t>::full({3, 4}, nk::f32_t {2});
    if (!expect_true(nk::succeeded(a_status) && nk::succeeded(b_status))) return;
    auto [packed, packed_status] = nk::dots_packed_matrix<nk::f32_t>::make(b);
    if (!expect_true(nk::succeeded(packed_status))) return;
    void const *const packed_bytes = packed.data();
    if (!expect_true(nk::succeeded(packed.assign(b)) && packed.data() == packed_bytes)) return;
    auto const [shape, shape_status] = nk::dots_packed_shape(packed);
    expect_true(nk::succeeded(shape_status) && shape.columns == 3 && shape.depth == 4);

    auto [products, products_status] = nk::matrix<nk::f32_t::dot_output_t>::zeros({a.extent(0), shape.columns});
    if (!expect_true(nk::succeeded(products_status))) return;
    if (!expect_true(nk::succeeded(nk::dots_packed(a, packed, products.span(), {})))) return;
    expect_true(products.extent(0) == 2 && products.extent(1) == 3);
    for (std::size_t row = 0; row != 2; ++row)
        for (std::size_t column = 0; column != 3; ++column) expect_true(double(products[row, column]) == 8);

    auto [b_transpose, b_transpose_status] = nk::tensor<nk::f32_t>::full({4, 3}, nk::f32_t {2});
    if (!expect_true(nk::succeeded(b_transpose_status))) return;
    auto [transposed, transposed_status] = nk::dots_packed_matrix<nk::f32_t>::make_transposed(b_transpose);
    if (!expect_true(nk::succeeded(transposed_status))) return;
    if (!expect_true(nk::succeeded(nk::dots_packed(a, transposed, products.span(), {})))) return;
    for (std::size_t row = 0; row != 2; ++row)
        for (std::size_t column = 0; column != 3; ++column) expect_true(double(products[row, column]) == 8);

    auto [c_gradient, c_gradient_status] = nk::tensor<nk::f32_t>::full({2, 3}, nk::f32_t {1});
    auto [a_narrow, a_narrow_status] = nk::tensor<nk::bf16_t>::full({2, 4}, nk::cast<nk::f32_t, nk::bf16_t>(1.0f));
    auto [b_gradient, b_gradient_status] = nk::matrix<nk::f32_t>::zeros({3, 4});
    if (!expect_true(nk::succeeded(c_gradient_status) && nk::succeeded(a_narrow_status) &&
                     nk::succeeded(b_gradient_status)))
        return;
    if (!expect_true(nk::succeeded(nk::dots_packed_gradients(c_gradient, a_narrow, b_gradient.span(), {})))) return;
    for (std::size_t column = 0; column != 3; ++column)
        for (std::size_t depth = 0; depth != 4; ++depth) expect_true(double(b_gradient[column, depth]) == 2);
}

int main() {
    std::printf("NumKong %d.%d.%d through the C++ SDK\n", NUMKONG_VERSION_MAJOR, NUMKONG_VERSION_MINOR,
                NUMKONG_VERSION_PATCH);
    run_test_case("nk::tensor::from", test_tensor_from);
    run_test_case("nk::vector::full", test_vector_full);
    run_test_case("nk::dot", test_dot);
    run_test_case("nk::sqeuclidean", test_sqeuclidean);
    run_test_case("test_scaled_pairwise", test_scaled_pairwise);
    run_test_case("nk::cast<f32_t, f16_t>, nk::order, nk::sqrt", test_scalar_verbs);
    run_test_case("nk::cast", test_cast);
    run_test_case("nk::dots_packed_matrix::make", test_dots_pack);

    if (test_run.failed_checks != 0) {
        std::fprintf(stderr, "%zu check(s) failed\n", test_run.failed_checks);
        return 1;
    }
    std::printf("All checks passed\n");
    return 0;
}
