/**
 *  @file test/parallel.cpp
 *  @author Ash Vardanian
 *  @date November 16, 2026
 *  @brief Checks that @c nk_parallel_for_tiles runs every tile once at any thread count, each on a
 *      worker index below the thread and tile counts that no other worker holds meanwhile, and that
 *      the status of a failing tile comes back.
 */
#undef NDEBUG // ! A test's oracle must stay live in every build

#include <atomic> // `std::atomic_ref`
#include <vector> // `std::vector`

#include "harness.hpp" // `expect_equal`
#include "parallel.h"  // `nk_parallel_for_tiles`

namespace ashvardanian::numkong::test {

struct scheduler_log_t {
    std::vector<unsigned> runs_per_tile;
    std::vector<unsigned> workers_in_use;
    nk_size_t failing_tile = static_cast<nk_size_t>(-1);
    unsigned misnumbered_workers = 0;
};

nk_status_t record_tile_(nk_size_t tile_index, nk_size_t worker_index, void *context) {
    scheduler_log_t &log = *static_cast<scheduler_log_t *>(context);
    std::atomic_ref<unsigned>(log.runs_per_tile[tile_index]).fetch_add(1, std::memory_order_relaxed);
    if (worker_index >= log.workers_in_use.size() ||
        std::atomic_ref<unsigned>(log.workers_in_use[worker_index]).exchange(1, std::memory_order_relaxed)) {
        std::atomic_ref<unsigned>(log.misnumbered_workers).fetch_add(1, std::memory_order_relaxed);
        return nk_success_k;
    }
    std::atomic_ref<unsigned>(log.workers_in_use[worker_index]).store(0, std::memory_order_relaxed);
    return tile_index == log.failing_tile ? nk_bad_alloc_k : nk_success_k;
}

/** Thread counts to run: 0 for the affinity mask, then up past any core count, so the scheduler
 *  multiplexes them. */
constexpr nk_size_t thread_counts_k[] = {0, 1, 4, 64, 4096};
constexpr nk_size_t tiles_count_k = 10000;

/** Every tile runs exactly once on a worker index below the thread and tile counts that no other
 *  worker holds meanwhile, and the call reports success, at every thread count. Three tiles keep
 *  the larger thread counts above the tile count. */
void test_parallel_every_tile_once() {
    for (nk_size_t tile_count : {tiles_count_k, nk_size_t(3)})
        for (nk_size_t threads : thread_counts_k) {
            scheduler_log_t log;
            log.runs_per_tile.assign(tile_count, 0);
            log.workers_in_use.assign(nk::min_of(threads ? threads : nk_parallel_concurrency(), tile_count), 0);
            nk_status_t const status = nk_parallel_for_tiles(log.runs_per_tile.size(), threads, record_tile_, &log);
            std::size_t once = 0;
            for (unsigned runs : log.runs_per_tile) once += runs == 1;
            expect_equal(status, nk_success_k, "{} tiles on {} threads", tile_count, threads);
            expect_equal(once, log.runs_per_tile.size(), "{} tiles on {} threads", tile_count, threads);
            expect_equal(log.misnumbered_workers, 0u, "{} tiles on {} threads", tile_count, threads);
        }
}

/** The status of a failing tile comes back from the call, at every thread count. */
void test_parallel_failing_tile() {
    for (nk_size_t threads : thread_counts_k) {
        scheduler_log_t log;
        log.runs_per_tile.assign(tiles_count_k, 0);
        log.workers_in_use.assign(nk::min_of(threads ? threads : nk_parallel_concurrency(), tiles_count_k), 0);
        log.failing_tile = 777;
        expect_equal(nk_parallel_for_tiles(log.runs_per_tile.size(), threads, record_tile_, &log), nk_bad_alloc_k,
                     "{} threads", threads);
        expect_equal(log.misnumbered_workers, 0u, "{} threads", threads);
    }
}

} // namespace ashvardanian::numkong::test

int main(int argc, char **argv) {
    using namespace ashvardanian::numkong::test;
    start_test_run(argc, argv);
    run_test_case("test_parallel_every_tile_once", test_parallel_every_tile_once);
    run_test_case("test_parallel_failing_tile", test_parallel_failing_tile);
    return finish_test_run();
}
