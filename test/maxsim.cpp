/**
 *  @file test/maxsim.cpp
 *  @author Ash Vardanian
 *  @date February 28, 2026
 *  @brief MaxSim precision tests, ColBERT late-interaction.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include "harness.hpp" // `run_kernel_case`, `error_stats_t`

#include "numkong/maxsim.h" // `nk_maxsim_pack_size_bf16_best`
#include "numkong/maxsim.hpp" // `nk::matrix_view`

namespace ashvardanian::numkong::test {

/**
 *  @brief Exhaustive MaxSim, Σᵢ minⱼ angular(qᵢ, dⱼ), summed in @p result_type_.
 *  @param[in] queries Unpacked query vectors of shape @b [query_count,depth].
 *  @param[in] documents Unpacked document vectors of shape @b [document_count,depth].
 *  @return The sum of the nearest angular distances, or NaN if any pair gives NaN.
 *
 *  Each view carries its own row stride. Compute the norms from the original values so the
 *  reference is independent of the packed norms. Two zero vectors have distance zero, a single
 *  zero vector has distance one, and a clamped cosine keeps its rounding bound.
 */
template <nk::a_numeric_dtype in_type_, nk::a_numeric_dtype result_type_>
result_type_ maxsim_reference(nk::matrix_view<in_type_> queries, nk::matrix_view<in_type_> documents) noexcept {
    std::size_t const depth = queries.extent(1);
    result_type_ const zero(0), one(1);
    result_type_ total_angular_distance {};
    for (auto query_row : queries.rows()) {
        result_type_ query_squared_norm {};
        for (std::size_t index = 0; index < depth; ++index)
            query_squared_norm = fma_reference(query_row[index], query_row[index], query_squared_norm);
        result_type_ const query_norm = square_root_reference(query_squared_norm);
        result_type_ min_angular = result_type_::finite_max();
        for (auto document_row : documents.rows()) {
            result_type_ dot {}, document_squared_norm {};
            for (std::size_t i = 0; i < depth; i++) {
                dot = fma_reference(query_row[i], document_row[i], dot);
                document_squared_norm = fma_reference(document_row[i], document_row[i], document_squared_norm);
            }
            result_type_ angular_distance = one - dot / (query_norm * square_root_reference(document_squared_norm));
            // As in `spatial.h`: two zero norms give 0, one zero norm or a zero dot 1, NaN stays
            if (query_squared_norm == zero && document_squared_norm == zero) angular_distance = zero;
            else if (dot == zero || query_squared_norm == zero || document_squared_norm == zero) angular_distance = one;
            // Clamped, a distance keeps its cosine's rounding scale, as kernels near 0 err by it
            if (angular_distance < zero) angular_distance = result_type_(zero.value, angular_distance.magnitude);
            if (std::isnan(to_double(angular_distance.value))) return angular_distance;
            if (angular_distance < min_angular) min_angular = angular_distance;
        }
        total_angular_distance = total_angular_distance + min_angular;
    }
    return total_angular_distance;
}

/** The values queries and documents hold, the last three being one query beside two documents
 *  whose second vector is tiny, huge or infinite. */
enum class maxsim_values_t { random_k, tiny_k, huge_k, infinite_k };

inline std::string_view format_as(maxsim_values_t values) noexcept {
    switch (values) {
    case maxsim_values_t::random_k: return "random";
    case maxsim_values_t::tiny_k: return "tiny";
    case maxsim_values_t::huge_k: return "huge";
    case maxsim_values_t::infinite_k: return "infinite";
    }
    return "unknown";
}

/** One case: @b [query_count,depth] queries scored against @b [document_count,depth] documents. */
struct maxsim_case_t {
    std::size_t query_count;
    std::size_t document_count;
    std::size_t depth;
    maxsim_values_t values;
};

/** The row a failed MaxSim case prints, like "32×64×128, random". */
inline std::string format_as(maxsim_case_t const &test_case) {
    return fmt::format("{}×{}×{}, {}", test_case.query_count, test_case.document_count, test_case.depth,
                       test_case.values);
}

/** The configured shape, depth 1 where every cosine is ±1 and most best distances round near 0,
 *  and the three extreme documents. */
inline std::vector<maxsim_case_t> maxsim_cases() {
    return {
        {test_run.settings.matrix_height, test_run.settings.matrix_width, test_run.settings.matrix_depth,
         maxsim_values_t::random_k},
        {5, 3, 1, maxsim_values_t::random_k},
        {1, 2, 2, maxsim_values_t::tiny_k},
        {1, 2, 2, maxsim_values_t::huge_k},
        {1, 2, 2, maxsim_values_t::infinite_k},
    };
}

/** One @c test_maxsim_packed case: packs random or extreme vectors, expects the packed shape back
 *  and packs of different depths refused, and judges the score against @c maxsim_reference. A
 *  zero query beside a zero document scores 0, as two zero vectors do in <tt>spatials.h</tt>. */
template <typename scalar_type_, typename pack_size_kernel_type_, typename packed_shape_kernel_type_,
          typename pack_kernel_type_, typename maxsim_kernel_type_>
void check_maxsim_case(error_stats_t &stats, pack_size_kernel_type_ packed_size_fn,
                       packed_shape_kernel_type_ packed_shape_fn, pack_kernel_type_ pack_fn,
                       maxsim_kernel_type_ maxsim_fn, split_mix_generator_t &generator,
                       maxsim_case_t const &test_case) {
    using scalar_t = scalar_type_;
    using result_t = typename scalar_t::maxsim_result_t;
    using reference_t = bounded_reference_for<scalar_t, result_t>;

    std::size_t const query_count = test_case.query_count, document_count = test_case.document_count;
    std::size_t const depth = test_case.depth;
    stats.error_bound = nk_maxsim_error_bound(scalar_t::dtype(), query_count, depth);

    auto queries = make_vector<scalar_t>(query_count * depth);
    auto documents = make_vector<scalar_t>(document_count * depth);
    if (test_case.values == maxsim_values_t::random_k) {
        fill_random(generator, queries);
        fill_random(generator, documents);
        std::size_t const row_bytes = depth * sizeof(typename scalar_t::raw_t);
        std::memset(queries.raw_values_data(), 0, row_bytes), std::memset(documents.raw_values_data(), 0, row_bytes);
    }
    else {
        queries[0] = narrow<scalar_t>(to_double(scalar_t::positive_min()) / 16);
        documents[0] = narrow<scalar_t>(-1);
        if (test_case.values == maxsim_values_t::tiny_k)
            documents[2] = narrow<scalar_t>(-1), documents[3] = narrow<scalar_t>(0.1);
        else {
            documents[2] = scalar_t::finite_max(), documents[3] = narrow<scalar_t>(to_double(documents[2]) / 2);
            if (test_case.values == maxsim_values_t::infinite_k) documents[2] = scalar_t::positive_infinity();
        }
    }

    std::size_t const stride = depth * sizeof(typename scalar_t::raw_t);
    nk_workspace_t query_workspace {};
    nk_workspace_t document_workspace {};
    stats.expect_status(packed_size_fn(query_count, depth, &query_workspace));
    stats.expect_status(packed_size_fn(document_count, depth, &document_workspace));
    auto query_packed = make_vector<nk::byte_t>(query_workspace.device.fastest_bytes);
    auto document_packed = make_vector<nk::byte_t>(document_workspace.device.fastest_bytes);
    stats.expect_status(
        pack_fn(queries.raw_values_data(), query_count, depth, stride, query_packed.raw_values_data(), nullptr));
    stats.expect_status(pack_fn(documents.raw_values_data(), document_count, depth, stride,
                                document_packed.raw_values_data(), nullptr));
    nk_size_t query_vectors = 0, query_depth = 0, document_vectors = 0, document_depth = 0;
    stats.expect_status(packed_shape_fn(query_packed.raw_values_data(), &query_vectors, &query_depth, nullptr));
    stats.expect_status(
        packed_shape_fn(document_packed.raw_values_data(), &document_vectors, &document_depth, nullptr));
    stats.expect_true(query_vectors == query_count && query_depth == depth && document_vectors == document_count &&
                          document_depth == depth,
                      "packed_shape disagrees with the pack");

    result_t result;
    if (depth > 1) {
        nk_workspace_t shallow_workspace {};
        stats.expect_status(packed_size_fn(document_count, depth - 1, &shallow_workspace));
        auto shallow_packed = make_vector<nk::byte_t>(shallow_workspace.device.fastest_bytes);
        stats.expect_status(pack_fn(documents.raw_values_data(), document_count, depth - 1, stride,
                                    shallow_packed.raw_values_data(), nullptr));
        stats.expect_true(maxsim_fn(query_packed.raw_values_data(), shallow_packed.raw_values_data(), &result.raw_,
                                    nullptr) == nk_unexpected_dimensions_k,
                          "accepted packs of different depths");
    }
    stats.expect_status(
        maxsim_fn(query_packed.raw_values_data(), document_packed.raw_values_data(), &result.raw_, nullptr));

    reference_t const reference = maxsim_reference<scalar_t, reference_t>(
        {queries.values_data(), query_count, depth}, {documents.values_data(), document_count, depth});
    stats.accumulate(result, reference);
}

/** MaxSim over @c maxsim_cases through @c check_maxsim_case. */
template <typename scalar_type_, typename pack_size_kernel_type_, typename packed_shape_kernel_type_,
          typename pack_kernel_type_, typename maxsim_kernel_type_>
error_stats_t test_maxsim_packed(pack_size_kernel_type_ packed_size_fn, packed_shape_kernel_type_ packed_shape_fn,
                                 pack_kernel_type_ pack_fn, maxsim_kernel_type_ maxsim_fn) {
    error_stats_t stats(comparison_family_t::bounded_k);
    split_mix_generator_t generator(case_stream_key());
    deadline_t const deadline = test_run.settings.deadline();
    std::vector<maxsim_case_t> const cases = maxsim_cases();
    for (std::size_t trial = 0; trial < cases.size() || deadline.ahead(); ++trial) {
        maxsim_case_t const &test_case = cases[trial % cases.size()];
        stats.row = fmt::format("{}, trial {}", test_case, trial);
        check_maxsim_case<scalar_type_>(stats, packed_size_fn, packed_shape_fn, pack_fn, maxsim_fn, generator,
                                        test_case);
    }
    return stats;
}

void run_maxsim_cases() {
    auto const serial = nk_cap_serial_k;

    run_kernel_case("nk_maxsim_packed_bf16_serial", test_maxsim_packed<bf16_t>, serial, nk_maxsim_pack_size_bf16_serial,
                    nk_maxsim_packed_shape_bf16_serial, nk_maxsim_pack_bf16_serial, nk_maxsim_packed_bf16_serial);
    run_kernel_case("nk_maxsim_packed_f32_serial", test_maxsim_packed<f32_t>, serial, nk_maxsim_pack_size_f32_serial,
                    nk_maxsim_packed_shape_f32_serial, nk_maxsim_pack_f32_serial, nk_maxsim_packed_f32_serial);
    run_kernel_case("nk_maxsim_packed_f16_serial", test_maxsim_packed<f16_t>, serial, nk_maxsim_pack_size_f16_serial,
                    nk_maxsim_packed_shape_f16_serial, nk_maxsim_pack_f16_serial, nk_maxsim_packed_f16_serial);

    run_kernel_case("nk_maxsim_packed_bf16_best", test_maxsim_packed<bf16_t>, serial,
                    cpu_best<nk_maxsim_pack_size_bf16_best>, cpu_best<nk_maxsim_packed_shape_bf16_best>,
                    cpu_best<nk_maxsim_pack_bf16_best>, cpu_best<nk_maxsim_packed_bf16_best>);
    run_kernel_case("nk_maxsim_packed_f32_best", test_maxsim_packed<f32_t>, serial,
                    cpu_best<nk_maxsim_pack_size_f32_best>, cpu_best<nk_maxsim_packed_shape_f32_best>,
                    cpu_best<nk_maxsim_pack_f32_best>, cpu_best<nk_maxsim_packed_f32_best>);
    run_kernel_case("nk_maxsim_packed_f16_best", test_maxsim_packed<f16_t>, serial,
                    cpu_best<nk_maxsim_pack_size_f16_best>, cpu_best<nk_maxsim_packed_shape_f16_best>,
                    cpu_best<nk_maxsim_pack_f16_best>, cpu_best<nk_maxsim_packed_f16_best>);

#if NUMKONG_TARGET_HASWELL
    auto const haswell = nk_cap_haswell_k;
    run_kernel_case("nk_maxsim_packed_bf16_haswell", test_maxsim_packed<bf16_t>, haswell,
                    nk_maxsim_pack_size_bf16_haswell, nk_maxsim_packed_shape_bf16_haswell, nk_maxsim_pack_bf16_haswell,
                    nk_maxsim_packed_bf16_haswell);
    run_kernel_case("nk_maxsim_packed_f32_haswell", test_maxsim_packed<f32_t>, haswell, nk_maxsim_pack_size_f32_haswell,
                    nk_maxsim_packed_shape_f32_haswell, nk_maxsim_pack_f32_haswell, nk_maxsim_packed_f32_haswell);
    run_kernel_case("nk_maxsim_packed_f16_haswell", test_maxsim_packed<f16_t>, haswell, nk_maxsim_pack_size_f16_haswell,
                    nk_maxsim_packed_shape_f16_haswell, nk_maxsim_pack_f16_haswell, nk_maxsim_packed_f16_haswell);
#endif // NUMKONG_TARGET_HASWELL

#if NUMKONG_TARGET_ALDER
    auto const alder = nk_cap_alder_k;
    run_kernel_case("nk_maxsim_packed_bf16_alder", test_maxsim_packed<bf16_t>, alder, nk_maxsim_pack_size_bf16_alder,
                    nk_maxsim_packed_shape_bf16_alder, nk_maxsim_pack_bf16_alder, nk_maxsim_packed_bf16_alder);
    run_kernel_case("nk_maxsim_packed_f32_alder", test_maxsim_packed<f32_t>, alder, nk_maxsim_pack_size_f32_alder,
                    nk_maxsim_packed_shape_f32_alder, nk_maxsim_pack_f32_alder, nk_maxsim_packed_f32_alder);
    run_kernel_case("nk_maxsim_packed_f16_alder", test_maxsim_packed<f16_t>, alder, nk_maxsim_pack_size_f16_alder,
                    nk_maxsim_packed_shape_f16_alder, nk_maxsim_pack_f16_alder, nk_maxsim_packed_f16_alder);
#endif // NUMKONG_TARGET_ALDER

#if NUMKONG_TARGET_ICELAKE
    auto const icelake = nk_cap_icelake_k;
    run_kernel_case("nk_maxsim_packed_f32_icelake", test_maxsim_packed<f32_t>, icelake, nk_maxsim_pack_size_f32_icelake,
                    nk_maxsim_packed_shape_f32_icelake, nk_maxsim_pack_f32_icelake, nk_maxsim_packed_f32_icelake);
    run_kernel_case("nk_maxsim_packed_f16_icelake", test_maxsim_packed<f16_t>, icelake, nk_maxsim_pack_size_f16_icelake,
                    nk_maxsim_packed_shape_f16_icelake, nk_maxsim_pack_f16_icelake, nk_maxsim_packed_f16_icelake);
#endif // NUMKONG_TARGET_ICELAKE

#if NUMKONG_TARGET_GENOA
    auto const genoa = nk_cap_genoa_k;
    run_kernel_case("nk_maxsim_packed_bf16_genoa", test_maxsim_packed<bf16_t>, genoa, nk_maxsim_pack_size_bf16_genoa,
                    nk_maxsim_packed_shape_bf16_genoa, nk_maxsim_pack_bf16_genoa, nk_maxsim_packed_bf16_genoa);
#endif // NUMKONG_TARGET_GENOA

#if NUMKONG_TARGET_SAPPHIREAMX
    auto const sapphireamx = nk_cap_sapphireamx_k;
    run_kernel_case("nk_maxsim_packed_bf16_sapphireamx", test_maxsim_packed<bf16_t>, sapphireamx,
                    nk_maxsim_pack_size_bf16_sapphireamx, nk_maxsim_packed_shape_bf16_sapphireamx,
                    nk_maxsim_pack_bf16_sapphireamx, nk_maxsim_packed_bf16_sapphireamx);
    run_kernel_case("nk_maxsim_packed_f32_sapphireamx", test_maxsim_packed<f32_t>, sapphireamx,
                    nk_maxsim_pack_size_f32_sapphireamx, nk_maxsim_packed_shape_f32_sapphireamx,
                    nk_maxsim_pack_f32_sapphireamx, nk_maxsim_packed_f32_sapphireamx);
    run_kernel_case("nk_maxsim_packed_f16_sapphireamx", test_maxsim_packed<f16_t>, sapphireamx,
                    nk_maxsim_pack_size_f16_sapphireamx, nk_maxsim_packed_shape_f16_sapphireamx,
                    nk_maxsim_pack_f16_sapphireamx, nk_maxsim_packed_f16_sapphireamx);
#endif // NUMKONG_TARGET_SAPPHIREAMX

#if NUMKONG_TARGET_NEONSDOT
    auto const neonsdot = nk_cap_neonsdot_k;
    run_kernel_case("nk_maxsim_packed_bf16_neonsdot", test_maxsim_packed<bf16_t>, neonsdot,
                    nk_maxsim_pack_size_bf16_neonsdot, nk_maxsim_packed_shape_bf16_neonsdot,
                    nk_maxsim_pack_bf16_neonsdot, nk_maxsim_packed_bf16_neonsdot);
    run_kernel_case("nk_maxsim_packed_f32_neonsdot", test_maxsim_packed<f32_t>, neonsdot,
                    nk_maxsim_pack_size_f32_neonsdot, nk_maxsim_packed_shape_f32_neonsdot, nk_maxsim_pack_f32_neonsdot,
                    nk_maxsim_packed_f32_neonsdot);
    run_kernel_case("nk_maxsim_packed_f16_neonsdot", test_maxsim_packed<f16_t>, neonsdot,
                    nk_maxsim_pack_size_f16_neonsdot, nk_maxsim_packed_shape_f16_neonsdot, nk_maxsim_pack_f16_neonsdot,
                    nk_maxsim_packed_f16_neonsdot);
#endif // NUMKONG_TARGET_NEONSDOT

#if NUMKONG_TARGET_V128RELAXED
    auto const v128relaxed = nk_cap_v128relaxed_k;
    run_kernel_case("nk_maxsim_packed_bf16_v128relaxed", test_maxsim_packed<bf16_t>, v128relaxed,
                    nk_maxsim_pack_size_bf16_v128relaxed, nk_maxsim_packed_shape_bf16_v128relaxed,
                    nk_maxsim_pack_bf16_v128relaxed, nk_maxsim_packed_bf16_v128relaxed);
    run_kernel_case("nk_maxsim_packed_f32_v128relaxed", test_maxsim_packed<f32_t>, v128relaxed,
                    nk_maxsim_pack_size_f32_v128relaxed, nk_maxsim_packed_shape_f32_v128relaxed,
                    nk_maxsim_pack_f32_v128relaxed, nk_maxsim_packed_f32_v128relaxed);
    run_kernel_case("nk_maxsim_packed_f16_v128relaxed", test_maxsim_packed<f16_t>, v128relaxed,
                    nk_maxsim_pack_size_f16_v128relaxed, nk_maxsim_packed_shape_f16_v128relaxed,
                    nk_maxsim_pack_f16_v128relaxed, nk_maxsim_packed_f16_v128relaxed);
#endif // NUMKONG_TARGET_V128RELAXED

#if NUMKONG_TARGET_SME
    auto const sme = nk_cap_sme_k;
    run_kernel_case("nk_maxsim_packed_bf16_sme", test_maxsim_packed<bf16_t>, sme, nk_maxsim_pack_size_bf16_sme,
                    nk_maxsim_packed_shape_bf16_sme, nk_maxsim_pack_bf16_sme, nk_maxsim_packed_bf16_sme);
    run_kernel_case("nk_maxsim_packed_f32_sme", test_maxsim_packed<f32_t>, sme, nk_maxsim_pack_size_f32_sme,
                    nk_maxsim_packed_shape_f32_sme, nk_maxsim_pack_f32_sme, nk_maxsim_packed_f32_sme);
    run_kernel_case("nk_maxsim_packed_f16_sme", test_maxsim_packed<f16_t>, sme, nk_maxsim_pack_size_f16_sme,
                    nk_maxsim_packed_shape_f16_sme, nk_maxsim_pack_f16_sme, nk_maxsim_packed_f16_sme);
#endif // NUMKONG_TARGET_SME
}

} // namespace ashvardanian::numkong::test
