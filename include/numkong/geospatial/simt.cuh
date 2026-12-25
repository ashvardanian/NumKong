/**
 *  @file include/numkong/geospatial/simt.cuh
 *  @author Ash Vardanian
 *  @date October 14, 2026
 *  @brief Many-to-many geodesics and terrain clearances on the SIMT cores of CUDA and ROCm devices,
 *      shared by the @c cuda and @c rocm exports.
 *
 *  @sa c/numkong/geospatial.h
 *  @sa include/numkong/geospatial/serial.h
 *
 *  Every pack keeps the serial layout and the serial arithmetic: the sines, cosines and arctangents
 *  below are the serial polynomials rounded one operation at a time, and a pack built here is read
 *  wherever a serial one is.
 *
 *  Each team of 32 lanes of a geodesic kernel takes 32 adjacent columns of a few rows and strides
 *  over the matrix, reading both shapes from the packs' headers on the device, so a launch never
 *  waits on the host. A team is a warp on CUDA, a whole wavefront on RDNA and gfx1250 and half of
 *  one on CDNA, and as no lane waits on another, two teams share a CDNA wavefront. Haversine sums
 *  both norms in Dot2 and takes hardware square roots; Vincenty iterates per pair, each warp or
 *  wavefront until the slowest of its lanes settles.
 *
 *  A clearance walks the pyramid on one thread, depth-first in the order of the serial recursion
 *  and with the serial arithmetic. Each team takes 32 adjacent targets of one viewpoint, and as
 *  sight lines differ in cost, the hardware schedules every block rather than a resident grid
 *  striding over them.
 */
#ifndef NUMKONG_GEOSPATIAL_SIMT_CUH
#define NUMKONG_GEOSPATIAL_SIMT_CUH

#if NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_

#include "numkong/simt.cuh"            // `nk_define_roots_simt_`
#include "numkong/geospatial/serial.h" // `nk_geospatial_packed_header_t`, `nk_terrain_packed_header_t`

#if defined(__cplusplus)
extern "C" {
#endif

enum {

    /** Threads of every geospatial block. */
    nk_geospatial_threads_simt_k = 256,

    /** Lanes taking adjacent columns of a tile: a warp on CUDA, a whole wavefront on RDNA, half of
     *  one on CDNA. */
    nk_geospatial_team_lanes_simt_k = 32,

    /** Rows each lane of a geodesic team takes for its one column. */
    nk_geodesics_rows_simt_k = 4,

    /** Pyramid levels a clearance walk keeps frames for: grids up to 2³² + 1 rows and columns. */
    nk_terrain_levels_simt_k = 32,
};

#pragma region Serial Arithmetic

#pragma endregion Serial Arithmetic

#pragma region Geodesics

/** A geodesic pack's latitudes and longitudes, its point count and the pack to fill. */
typedef struct nk_geodesics_pack_arguments_simt_t {
    nk_f64_t const *latitudes;
    nk_f64_t const *longitudes;
    nk_size_t count;
    void *packed;
} nk_geodesics_pack_arguments_simt_t;

/** A geodesic kernel's packs and the @b [rows,columns] matrix it fills. */
typedef struct nk_geodesics_arguments_simt_t {
    void const *a_packed;
    void const *b_packed;
    nk_f64_t *results;
    nk_size_t rows, columns, results_stride;
} nk_geodesics_arguments_simt_t;

#pragma endregion Geodesics

#pragma region Terrain

/** One launch of a terrain pack: the grid, the level it fills and the level below it. */
typedef struct nk_terrain_pack_arguments_simt_t {
    nk_f32_t const *heights;
    nk_size_t heights_stride;
    nk_size_t rows, columns;
    nk_f32_t const *finer;
    nk_size_t finer_rows, finer_columns;
    nk_f32_t *maxima;
    nk_size_t block_rows, block_columns;
    nk_terrain_packed_header_t header;
    void *packed;
} nk_terrain_pack_arguments_simt_t;

/** Bilinear heights under a list of points. */
typedef struct nk_terrain_heights_arguments_simt_t {
    nk_f32_t const *heights;
    void const *packed;
    nk_f32_t const *points;
    nk_size_t count;
    nk_f32_t *results;
} nk_terrain_heights_arguments_simt_t;

/** Clearances from every viewpoint to every target over one terrain. */
typedef struct nk_clearances_arguments_simt_t {
    nk_f32_t const *heights;
    void const *packed;
    nk_f32_t const *viewpoints;
    nk_f32_t const *views;
    nk_size_t rows;
    nk_f32_t const *targets;
    nk_size_t columns;
    nk_f64_t drop_scale;
    nk_f32_t *results;
    nk_size_t results_stride;
} nk_clearances_arguments_simt_t;

/** The shape of a terrain grid and its pyramid: where each level's maxima start, in values from the
 *  first level's, and how many blocks a level's rows and columns hold. */
typedef struct nk_terrain_grid_simt_t {
    nk_f32_t const *heights;
    nk_f32_t const *maxima;
    nk_size_t rows, columns, heights_stride, levels;
    nk_f64_t last_row, last_column;
    nk_size_t level_offsets[nk_terrain_levels_simt_k + 1];
    nk_u32_t level_rows[nk_terrain_levels_simt_k + 1];
    nk_u32_t level_columns[nk_terrain_levels_simt_k + 1];
} nk_terrain_grid_simt_t;

/** One sight line in cell coordinates, as the serial kernel lays it out: p(u) = start + u · delta
 *  for u in (0, 1), its height at u, and the scale of the curvature drop along it. */
typedef struct nk_terrain_ray_simt_t {
    nk_f64_t column_start, column_delta;
    nk_f64_t row_start, row_delta;
    nk_f64_t height_start, height_delta;
    nk_f64_t distance, drop_scale;
} nk_terrain_ray_simt_t;

/** The walk's state at a coarser level while it visits a finer one: where that level's segment
 *  ends and the block it stands in. */
typedef struct nk_terrain_frame_simt_t {
    nk_f64_t u_end;
    nk_u32_t block_row, block_column;
} nk_terrain_frame_simt_t;

/** Blocks along one axis of terrain level @p level over @p cells cells. */
NUMKONG_DEVICE nk_size_t nk_terrain_level_blocks_f32_simt_(nk_size_t cells, nk_size_t level) {
    nk_size_t const span = cells > 1 ? cells - 1 : 1;
    return nk_size_divide_round_up_(span, (nk_size_t)1 << level);
}

/** Fills @p grid from the header of @p packed, on one thread. */
NUMKONG_DEVICE void nk_terrain_grid_f32_simt_(nk_f32_t const *heights, void const *packed,
                                              nk_terrain_grid_simt_t *grid) {
    nk_terrain_packed_header_t const *header = (nk_terrain_packed_header_t const *)packed;
    grid->heights = heights;
    grid->maxima = (nk_f32_t const *)nk_advance_bytes_const_(packed, nk_default_alignment_k);
    grid->rows = (nk_size_t)header->rows, grid->columns = (nk_size_t)header->columns;
    grid->heights_stride = (nk_size_t)header->heights_stride, grid->levels = (nk_size_t)header->levels;
    grid->last_row = (nk_f64_t)(grid->rows - 1), grid->last_column = (nk_f64_t)(grid->columns - 1);
    nk_size_t offset = 0;
    for (nk_size_t level = 1; level <= grid->levels && level <= nk_terrain_levels_simt_k; ++level) {
        nk_size_t const level_rows = nk_terrain_level_blocks_f32_simt_(grid->rows, level);
        nk_size_t const level_columns = nk_terrain_level_blocks_f32_simt_(grid->columns, level);
        grid->level_offsets[level] = offset;
        grid->level_rows[level] = (nk_u32_t)level_rows, grid->level_columns[level] = (nk_u32_t)level_columns;
        offset += level_rows * level_columns;
    }
}

/** The height in row @p row and column @p column of @p grid. */
NUMKONG_DEVICE nk_f64_t nk_terrain_height_f32_simt_(nk_terrain_grid_simt_t const *grid, nk_size_t row,
                                                    nk_size_t column) {
    return *(nk_f32_t const *)nk_advance_bytes_const_(grid->heights,
                                                      row * grid->heights_stride + column * sizeof(nk_f32_t));
}

/** @c nk_terrain_clamp_f64_serial_ . */
NUMKONG_DEVICE nk_f64_t nk_terrain_clamp_f64_simt_(nk_f64_t coordinate, nk_f64_t last) {
    return coordinate < 0 ? 0 : (coordinate > last ? last : coordinate);
}

/** Steps the walk at @p level into the next block along each axis the ray crosses, returning 1
 *  when it would leave the level's blocks, as the serial walk ends a level there. */
NUMKONG_DEVICE int nk_terrain_step_f32_simt_(nk_terrain_grid_simt_t const *grid, nk_terrain_ray_simt_t const *ray,
                                             nk_size_t level, int crosses_row, int crosses_column, nk_u32_t *block_row,
                                             nk_u32_t *block_column) {
    if (crosses_row) {
        if (ray->row_delta > 0 ? *block_row + 1 >= grid->level_rows[level] : *block_row == 0) return 1;
        *block_row = ray->row_delta > 0 ? *block_row + 1 : *block_row - 1;
    }
    if (crosses_column) {
        if (ray->column_delta > 0 ? *block_column + 1 >= grid->level_columns[level] : *block_column == 0) return 1;
        *block_column = ray->column_delta > 0 ? *block_column + 1 : *block_column - 1;
    }
    return 0;
}

/** Fills the first pyramid level from the heights, a thread per block, and writes the header. */
NUMKONG_DEVICE void nk_terrain_pack_heights_f32_simt_(nk_terrain_pack_arguments_simt_t arguments) {
    if (blockIdx.x == 0 && threadIdx.x == 0) *(nk_terrain_packed_header_t *)arguments.packed = arguments.header;
    nk_size_t const rows = arguments.rows, columns = arguments.columns, block_columns = arguments.block_columns;
    nk_size_t const blocks = arguments.block_rows * block_columns, stride = (nk_size_t)gridDim.x * blockDim.x;
    // Rows 2i − 1 to 2i + 3, clipped; NaN never wins a comparison.
    for (nk_size_t block = (nk_size_t)blockIdx.x * blockDim.x + threadIdx.x; block < blocks; block += stride) {
        nk_size_t const block_row = block / block_columns, block_column = block % block_columns;
        nk_size_t const first_row = block_row * 2 ? block_row * 2 - 1 : 0;
        nk_size_t const last_row = block_row * 2 + 3 < rows ? block_row * 2 + 3 : rows - 1;
        nk_size_t const first_column = block_column * 2 ? block_column * 2 - 1 : 0;
        nk_size_t const last_column = block_column * 2 + 3 < columns ? block_column * 2 + 3 : columns - 1;
        nk_f32_t maximum = -NUMKONG_F32_INF;
        for (nk_size_t row = first_row; row <= last_row; ++row) {
            nk_f32_t const *heights = (nk_f32_t const *)nk_advance_bytes_const_(arguments.heights,
                                                                                row * arguments.heights_stride);
            for (nk_size_t column = first_column; column <= last_column; ++column)
                maximum = heights[column] > maximum ? heights[column] : maximum;
        }
        arguments.maxima[block] = maximum;
    }
}

/** Fills a pyramid level from the one below it, a thread per block. */
NUMKONG_DEVICE void nk_terrain_pack_maxima_f32_simt_(nk_terrain_pack_arguments_simt_t arguments) {
    nk_size_t const block_columns = arguments.block_columns, finer_columns = arguments.finer_columns;
    nk_size_t const blocks = arguments.block_rows * block_columns, stride = (nk_size_t)gridDim.x * blockDim.x;
    // Children 2i and 2i + 1 cover the same rows as their parent, rings included.
    for (nk_size_t block = (nk_size_t)blockIdx.x * blockDim.x + threadIdx.x; block < blocks; block += stride) {
        nk_size_t const block_row = block / block_columns, block_column = block % block_columns;
        nk_f32_t maximum = -NUMKONG_F32_INF;
        for (nk_size_t child_row = block_row * 2; child_row < block_row * 2 + 2 && child_row < arguments.finer_rows;
             ++child_row)
            for (nk_size_t child_column = block_column * 2;
                 child_column < block_column * 2 + 2 && child_column < finer_columns; ++child_column) {
                nk_f32_t const child = arguments.finer[child_row * finer_columns + child_column];
                maximum = child > maximum ? child : maximum;
            }
        arguments.maxima[block] = maximum;
    }
}

/** Generates the terrain walks, clearances and the terrain matrix bodies over the rounded
 *  arithmetic and roots of @p vendor , @c cuda or @c rocm . */
#define nk_define_geospatial_terrain_simt_(vendor)                                                                     \
    /* @c nk_terrain_fold_sample_f32_serial_ , rounded one operation at a time. */                                     \
    NUMKONG_DEVICE void nk_terrain_fold_sample_f32_##vendor##_(nk_terrain_ray_simt_t const *ray, nk_f64_t u,           \
                                                               nk_f64_t first, nk_f64_t second, nk_f64_t fraction,     \
                                                               nk_f64_t *clearance) {                                  \
        nk_f64_t const ground = fraction == 0 ? first                                                                  \
                                              : nk_f64_add_rn_##vendor##_(                                             \
                                                    first, nk_f64_mul_rn_##vendor##_(fraction, second - first));       \
        if (ground != ground) return;                                                                                  \
        nk_f64_t const along = u * ray->distance;                                                                      \
        nk_f64_t const line = nk_f64_add_rn_##vendor##_(ray->height_start,                                             \
                                                        nk_f64_mul_rn_##vendor##_(u, ray->height_delta));              \
        nk_f64_t const drop = nk_f64_mul_rn_##vendor##_(nk_f64_mul_rn_##vendor##_(ray->drop_scale, along), along);     \
        nk_f64_t const gap = line - nk_f64_sub_rn_##vendor##_(ground, drop);                                           \
        if (gap < *clearance) *clearance = gap;                                                                        \
    }                                                                                                                  \
                                                                                                                       \
    /* @c nk_terrain_fold_samples_f32_serial_ : every sample between @p u_begin and @p u_end, the                      \
     *  column lines, then the row lines. */                                                                           \
    NUMKONG_DEVICE void nk_terrain_fold_samples_f32_##vendor##_(nk_terrain_grid_simt_t const *grid,                    \
                                                                nk_terrain_ray_simt_t const *ray, nk_f64_t u_begin,    \
                                                                nk_f64_t u_end, nk_f64_t *clearance) {                 \
        if (ray->column_delta != 0) {                                                                                  \
            nk_f64_t low = nk_terrain_clamp_f64_simt_(                                                                 \
                nk_f64_add_rn_##vendor##_(ray->column_start, nk_f64_mul_rn_##vendor##_(u_begin, ray->column_delta)),   \
                grid->last_column);                                                                                    \
            nk_f64_t high = nk_terrain_clamp_f64_simt_(                                                                \
                nk_f64_add_rn_##vendor##_(ray->column_start, nk_f64_mul_rn_##vendor##_(u_end, ray->column_delta)),     \
                grid->last_column);                                                                                    \
            if (low > high) {                                                                                          \
                nk_f64_t const swapped = low;                                                                          \
                low = high, high = swapped;                                                                            \
            }                                                                                                          \
            nk_size_t const first = (nk_size_t)low + ((nk_f64_t)(nk_size_t)low < low);                                 \
            for (nk_size_t column = first; (nk_f64_t)column <= high; ++column) {                                       \
                nk_f64_t const u = ((nk_f64_t)column - ray->column_start) / ray->column_delta;                         \
                if (!(u > 0 && u < 1 && u >= u_begin && u <= u_end)) continue;                                         \
                nk_f64_t const row = nk_terrain_clamp_f64_simt_(                                                       \
                    nk_f64_add_rn_##vendor##_(ray->row_start, nk_f64_mul_rn_##vendor##_(u, ray->row_delta)),           \
                    grid->last_row);                                                                                   \
                nk_size_t const row_first = (nk_size_t)row;                                                            \
                nk_size_t const row_second = row_first + 1 < grid->rows ? row_first + 1 : row_first;                   \
                nk_terrain_fold_sample_f32_##vendor##_(ray, u, nk_terrain_height_f32_simt_(grid, row_first, column),   \
                                                       nk_terrain_height_f32_simt_(grid, row_second, column),          \
                                                       row - (nk_f64_t)row_first, clearance);                          \
            }                                                                                                          \
        }                                                                                                              \
        if (ray->row_delta != 0) {                                                                                     \
            nk_f64_t low = nk_terrain_clamp_f64_simt_(                                                                 \
                nk_f64_add_rn_##vendor##_(ray->row_start, nk_f64_mul_rn_##vendor##_(u_begin, ray->row_delta)),         \
                grid->last_row);                                                                                       \
            nk_f64_t high = nk_terrain_clamp_f64_simt_(                                                                \
                nk_f64_add_rn_##vendor##_(ray->row_start, nk_f64_mul_rn_##vendor##_(u_end, ray->row_delta)),           \
                grid->last_row);                                                                                       \
            if (low > high) {                                                                                          \
                nk_f64_t const swapped = low;                                                                          \
                low = high, high = swapped;                                                                            \
            }                                                                                                          \
            nk_size_t const first = (nk_size_t)low + ((nk_f64_t)(nk_size_t)low < low);                                 \
            for (nk_size_t row = first; (nk_f64_t)row <= high; ++row) {                                                \
                nk_f64_t const u = ((nk_f64_t)row - ray->row_start) / ray->row_delta;                                  \
                if (!(u > 0 && u < 1 && u >= u_begin && u <= u_end)) continue;                                         \
                nk_f64_t const column = nk_terrain_clamp_f64_simt_(                                                    \
                    nk_f64_add_rn_##vendor##_(ray->column_start, nk_f64_mul_rn_##vendor##_(u, ray->column_delta)),     \
                    grid->last_column);                                                                                \
                nk_size_t const column_first = (nk_size_t)column;                                                      \
                nk_size_t const column_second = column_first + 1 < grid->columns ? column_first + 1 : column_first;    \
                nk_terrain_fold_sample_f32_##vendor##_(ray, u, nk_terrain_height_f32_simt_(grid, row, column_first),   \
                                                       nk_terrain_height_f32_simt_(grid, row, column_second),          \
                                                       column - (nk_f64_t)column_first, clearance);                    \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* The block of @p level holding the ray at @p u, as the serial walk enters a level. */                            \
    NUMKONG_DEVICE void nk_terrain_enter_f32_##vendor##_(nk_terrain_grid_simt_t const *grid,                           \
                                                         nk_terrain_ray_simt_t const *ray, nk_size_t level,            \
                                                         nk_f64_t u, nk_u32_t *block_row, nk_u32_t *block_column) {    \
        nk_f64_t const span = (nk_f64_t)((nk_size_t)1 << level);                                                       \
        nk_f64_t const row = nk_terrain_clamp_f64_simt_(                                                               \
            nk_f64_add_rn_##vendor##_(ray->row_start, nk_f64_mul_rn_##vendor##_(u, ray->row_delta)), grid->last_row);  \
        nk_f64_t const column = nk_terrain_clamp_f64_simt_(                                                            \
            nk_f64_add_rn_##vendor##_(ray->column_start, nk_f64_mul_rn_##vendor##_(u, ray->column_delta)),             \
            grid->last_column);                                                                                        \
        nk_u32_t const rows_last = grid->level_rows[level] - 1, columns_last = grid->level_columns[level] - 1;         \
        nk_u32_t const row_block = (nk_u32_t)(row / span), column_block = (nk_u32_t)(column / span);                   \
        *block_row = row_block < rows_last ? row_block : rows_last;                                                    \
        *block_column = column_block < columns_last ? column_block : columns_last;                                     \
    }                                                                                                                  \
                                                                                                                       \
    /*                                                                                                                 \
     *  @brief The least gap between @p ray and the terrain, by the serial recursion of                                \
     *      @c nk_terrain_visit_serial_ unrolled into a loop over a stack of frames.                                   \
     *                                                                                                                 \
     *  Each level walks the blocks the ray crosses within its parent's segment, skipping a block                      \
     *  whose maximum cannot lower the running minimum and descending into the rest, with level 1                      \
     *  folding the samples of its segments directly.                                                                  \
     */                                                                                                                \
    NUMKONG_DEVICE nk_f64_t nk_terrain_clearance_f32_##vendor##_(nk_terrain_grid_simt_t const *grid,                   \
                                                                 nk_terrain_ray_simt_t const *ray) {                   \
        nk_f64_t clearance = NUMKONG_F64_INF;                                                                          \
        if (grid->levels == 0) {                                                                                       \
            nk_terrain_fold_samples_f32_##vendor##_(grid, ray, 0, 1, &clearance);                                      \
            return clearance;                                                                                          \
        }                                                                                                              \
        nk_terrain_frame_simt_t frames[nk_terrain_levels_simt_k + 1];                                                  \
        nk_u64_t row_crossings = 0, column_crossings = 0;                                                              \
        nk_size_t level = grid->levels;                                                                                \
        nk_f64_t u = 0, u_end = 1;                                                                                     \
        nk_u32_t block_row, block_column;                                                                              \
        nk_terrain_enter_f32_##vendor##_(grid, ray, level, u, &block_row, &block_column);                              \
        for (;;) {                                                                                                     \
            nk_f64_t const span = (nk_f64_t)((nk_size_t)1 << level);                                                   \
            nk_f64_t const infinity = NUMKONG_F64_INF;                                                                 \
            nk_f64_t u_row = infinity, u_column = infinity;                                                            \
            if (ray->row_delta > 0)                                                                                    \
                u_row = nk_f64_sub_rn_##vendor##_(nk_f64_mul_rn_##vendor##_((nk_f64_t)(block_row + 1), span),          \
                                                  ray->row_start) /                                                    \
                        ray->row_delta;                                                                                \
            else if (ray->row_delta < 0)                                                                               \
                u_row = nk_f64_sub_rn_##vendor##_(nk_f64_mul_rn_##vendor##_((nk_f64_t)block_row, span),                \
                                                  ray->row_start) /                                                    \
                        ray->row_delta;                                                                                \
            if (ray->column_delta > 0)                                                                                 \
                u_column = nk_f64_sub_rn_##vendor##_(nk_f64_mul_rn_##vendor##_((nk_f64_t)(block_column + 1), span),    \
                                                     ray->column_start) /                                              \
                           ray->column_delta;                                                                          \
            else if (ray->column_delta < 0)                                                                            \
                u_column = nk_f64_sub_rn_##vendor##_(nk_f64_mul_rn_##vendor##_((nk_f64_t)block_column, span),          \
                                                     ray->column_start) /                                              \
                           ray->column_delta;                                                                          \
            nk_f64_t u_next = u_row < u_column ? u_row : u_column;                                                     \
            if (u_next > u_end) u_next = u_end;                                                                        \
            if (u_next < u) u_next = u;                                                                                \
                                                                                                                       \
            /* The sight line is linear in u and the drop grows with u: the start bounds both. */                      \
            nk_f64_t const maximum = grid->maxima[grid->level_offsets[level] +                                         \
                                                  (nk_size_t)block_row * grid->level_columns[level] + block_column];   \
            nk_f64_t const line_begin = nk_f64_add_rn_##vendor##_(ray->height_start,                                   \
                                                                  nk_f64_mul_rn_##vendor##_(u, ray->height_delta));    \
            nk_f64_t const line_end = nk_f64_add_rn_##vendor##_(ray->height_start,                                     \
                                                                nk_f64_mul_rn_##vendor##_(u_next, ray->height_delta)); \
            nk_f64_t const along = u * ray->distance;                                                                  \
            nk_f64_t const drop = nk_f64_mul_rn_##vendor##_(nk_f64_mul_rn_##vendor##_(ray->drop_scale, along), along); \
            nk_f64_t const bound = (line_begin < line_end ? line_begin : line_end) -                                   \
                                   nk_f64_sub_rn_##vendor##_(maximum, drop);                                           \
            int crosses_row = u_row <= u_column, crosses_column = u_column <= u_row;                                   \
            if (bound < clearance) {                                                                                   \
                if (level == 1) nk_terrain_fold_samples_f32_##vendor##_(grid, ray, u, u_next, &clearance);             \
                else {                                                                                                 \
                    frames[level].u_end = u_end, frames[level].block_row = block_row;                                  \
                    frames[level].block_column = block_column;                                                         \
                    nk_u64_t const bit = (nk_u64_t)1 << level;                                                         \
                    row_crossings = crosses_row ? row_crossings | bit : row_crossings & ~bit;                          \
                    column_crossings = crosses_column ? column_crossings | bit : column_crossings & ~bit;              \
                    --level, u_end = u_next;                                                                           \
                    nk_terrain_enter_f32_##vendor##_(grid, ray, level, u, &block_row, &block_column);                  \
                    continue;                                                                                          \
                }                                                                                                      \
            }                                                                                                          \
            /* Steps to the next block, returning to coarser levels while their segments are done */                   \
            for (;;) {                                                                                                 \
                if (u_next < u_end && !nk_terrain_step_f32_simt_(grid, ray, level, crosses_row, crosses_column,        \
                                                                 &block_row, &block_column))                           \
                    break;                                                                                             \
                if (level == grid->levels) return clearance;                                                           \
                u_next = u_end, ++level;                                                                               \
                u_end = frames[level].u_end, block_row = frames[level].block_row;                                      \
                block_column = frames[level].block_column;                                                             \
                crosses_row = (int)((row_crossings >> level) & 1),                                                     \
                crosses_column = (int)((column_crossings >> level) & 1);                                               \
            }                                                                                                          \
            u = u_next;                                                                                                \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* @c nk_terrain_outside_view_f32_serial_ , rounded one operation at a time. */                                    \
    NUMKONG_DEVICE int nk_terrain_outside_view_f32_##vendor##_(nk_f64_t east, nk_f64_t north, nk_f64_t up,             \
                                                               nk_f64_t azimuth, nk_f64_t elevation, nk_f64_t field,   \
                                                               nk_f64_t range) {                                       \
        nk_f64_t const ground_squared = nk_f64_add_rn_##vendor##_(nk_f64_mul_rn_##vendor##_(east, east),               \
                                                                  nk_f64_mul_rn_##vendor##_(north, north));            \
        nk_f64_t const slant = nk_sqrt_f64_##vendor##_(                                                                \
            nk_f64_add_rn_##vendor##_(ground_squared, nk_f64_mul_rn_##vendor##_(up, up)));                             \
        if (range == range && slant > range) return 1;                                                                 \
        if (azimuth != azimuth || !(field < 2 * 3.14159265358979323846)) return 0;                                     \
        nk_f64_t const half_field = field / 2;                                                                         \
        nk_f64_t const sin_azimuth = nk_sin_f64_##vendor##_(azimuth), cos_azimuth = nk_cos_f64_##vendor##_(azimuth);   \
        if (elevation != elevation) {                                                                                  \
            nk_f64_t const ground = nk_sqrt_f64_##vendor##_(ground_squared);                                           \
            if (ground == 0) return 0;                                                                                 \
            nk_f64_t const cosine = nk_f64_add_rn_##vendor##_(nk_f64_mul_rn_##vendor##_(east, sin_azimuth),            \
                                                              nk_f64_mul_rn_##vendor##_(north, cos_azimuth)) /         \
                                    ground;                                                                            \
            return cosine < nk_cos_f64_##vendor##_(half_field);                                                        \
        }                                                                                                              \
        if (slant == 0) return 0;                                                                                      \
        nk_f64_t const cos_elevation = nk_cos_f64_##vendor##_(elevation);                                              \
        nk_f64_t const along = nk_f64_add_rn_##vendor##_(                                                              \
            nk_f64_add_rn_##vendor##_(                                                                                 \
                nk_f64_mul_rn_##vendor##_(nk_f64_mul_rn_##vendor##_(east, sin_azimuth), cos_elevation),                \
                nk_f64_mul_rn_##vendor##_(nk_f64_mul_rn_##vendor##_(north, cos_azimuth), cos_elevation)),              \
            nk_f64_mul_rn_##vendor##_(up, nk_sin_f64_##vendor##_(elevation)));                                         \
        return along / slant < nk_cos_f64_##vendor##_(half_field);                                                     \
    }                                                                                                                  \
                                                                                                                       \
    /* The clearance from viewpoint @p row to target @p column, as                                                     \
     *  @c nk_clearances_packed_f32_serial computes it. */                                                             \
    NUMKONG_DEVICE nk_f32_t nk_clearance_f32_##vendor##_(nk_terrain_grid_simt_t const *grid,                           \
                                                         nk_clearances_arguments_simt_t const *arguments,              \
                                                         nk_size_t row, nk_size_t column) {                            \
        nk_fui32_t off_grid;                                                                                           \
        off_grid.u = 0x7FC00000u;                                                                                      \
        nk_terrain_packed_header_t const *header = (nk_terrain_packed_header_t const *)arguments->packed;              \
        nk_f32_t const *viewpoint = arguments->viewpoints + row * 3, *target = arguments->targets + column * 3;        \
        nk_f64_t const column_start = viewpoint[0], row_start = viewpoint[1], height_start = viewpoint[2];             \
        nk_f64_t const column_end = target[0], row_end = target[1];                                                    \
        if (!(column_start >= 0 && column_start <= grid->last_column && row_start >= 0 &&                              \
              row_start <= grid->last_row) ||                                                                          \
            !(column_end >= 0 && column_end <= grid->last_column && row_end >= 0 && row_end <= grid->last_row) ||      \
            grid->levels > nk_terrain_levels_simt_k)                                                                   \
            return off_grid.f;                                                                                         \
        nk_terrain_ray_simt_t ray;                                                                                     \
        ray.column_start = column_start, ray.column_delta = column_end - column_start;                                 \
        ray.row_start = row_start, ray.row_delta = row_end - row_start;                                                \
        nk_f64_t const east = nk_f64_mul_rn_##vendor##_(ray.column_delta, header->column_metres);                      \
        nk_f64_t const south = nk_f64_mul_rn_##vendor##_(ray.row_delta, header->row_metres);                           \
        ray.distance = nk_sqrt_f64_##vendor##_(nk_f64_add_rn_##vendor##_(nk_f64_mul_rn_##vendor##_(east, east),        \
                                                                         nk_f64_mul_rn_##vendor##_(south, south)));    \
        ray.drop_scale = arguments->drop_scale;                                                                        \
        ray.height_start = height_start;                                                                               \
        ray.height_delta = nk_f64_sub_rn_##vendor##_(                                                                  \
                               (nk_f64_t)target[2],                                                                    \
                               nk_f64_mul_rn_##vendor##_(                                                              \
                                   nk_f64_mul_rn_##vendor##_(arguments->drop_scale, ray.distance), ray.distance)) -    \
                           height_start;                                                                               \
        if (arguments->views) {                                                                                        \
            nk_f32_t const *view = arguments->views + row * 4;                                                         \
            if (nk_terrain_outside_view_f32_##vendor##_(east, -south, ray.height_delta, view[0], view[1], view[2],     \
                                                        view[3]))                                                      \
                return -NUMKONG_F32_INF;                                                                               \
        }                                                                                                              \
        return (nk_f32_t)nk_terrain_clearance_f32_##vendor##_(grid, &ray);                                             \
    }                                                                                                                  \
                                                                                                                       \
    /* Bilinear heights under a list of points, a thread per point. */                                                 \
    NUMKONG_DEVICE void nk_terrain_heights_packed_f32_##vendor##_(nk_terrain_heights_arguments_simt_t arguments) {     \
        nk_terrain_packed_header_t const *header = (nk_terrain_packed_header_t const *)arguments.packed;               \
        nk_size_t const rows = (nk_size_t)header->rows, columns = (nk_size_t)header->columns;                          \
        nk_size_t const heights_stride = (nk_size_t)header->heights_stride;                                            \
        nk_fui32_t off_grid;                                                                                           \
        off_grid.u = 0x7FC00000u;                                                                                      \
        nk_size_t const stride = (nk_size_t)gridDim.x * blockDim.x;                                                    \
        for (nk_size_t point = (nk_size_t)blockIdx.x * blockDim.x + threadIdx.x; point < arguments.count;              \
             point += stride) {                                                                                        \
            nk_f64_t const column = arguments.points[point * 2], row = arguments.points[point * 2 + 1];                \
            if (!(column >= 0 && column <= (nk_f64_t)(columns - 1) && row >= 0 && row <= (nk_f64_t)(rows - 1))) {      \
                arguments.results[point] = off_grid.f;                                                                 \
                continue;                                                                                              \
            }                                                                                                          \
            nk_size_t column_first = (nk_size_t)column, row_first = (nk_size_t)row;                                    \
            if (column_first + 1 == columns && columns > 1) --column_first;                                            \
            if (row_first + 1 == rows && rows > 1) --row_first;                                                        \
            nk_size_t const column_second = columns > 1 ? column_first + 1 : column_first;                             \
            nk_size_t const row_second = rows > 1 ? row_first + 1 : row_first;                                         \
            nk_f64_t const column_fraction = column - (nk_f64_t)column_first,                                          \
                           row_fraction = row - (nk_f64_t)row_first;                                                   \
            nk_f32_t const *first = (nk_f32_t const *)nk_advance_bytes_const_(arguments.heights,                       \
                                                                              row_first * heights_stride);             \
            nk_f32_t const *second = (nk_f32_t const *)nk_advance_bytes_const_(arguments.heights,                      \
                                                                               row_second * heights_stride);           \
            nk_f64_t const north_west = first[column_first], north_east = first[column_second];                        \
            nk_f64_t const south_west = second[column_first], south_east = second[column_second];                      \
            nk_f64_t const north = nk_f64_add_rn_##vendor##_(                                                          \
                north_west, nk_f64_mul_rn_##vendor##_(column_fraction, north_east - north_west));                      \
            nk_f64_t const south = nk_f64_add_rn_##vendor##_(                                                          \
                south_west, nk_f64_mul_rn_##vendor##_(column_fraction, south_east - south_west));                      \
            arguments.results[point] = (nk_f32_t)nk_f64_add_rn_##vendor##_(                                            \
                north, nk_f64_mul_rn_##vendor##_(row_fraction, south - north));                                        \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* Clearances from every viewpoint to every target, a thread per sight line. */                                    \
    NUMKONG_DEVICE void nk_clearances_packed_f32_##vendor##_(nk_clearances_arguments_simt_t arguments) {               \
        __shared__ nk_terrain_grid_simt_t grid;                                                                        \
        if (threadIdx.x == 0) nk_terrain_grid_f32_simt_(arguments.heights, arguments.packed, &grid);                   \
        __syncthreads();                                                                                               \
        nk_size_t const team_lanes = nk_geospatial_team_lanes_simt_k, block_teams = blockDim.x / team_lanes;           \
        nk_size_t const column_tiles = nk_size_divide_round_up_(arguments.columns, team_lanes);                        \
        nk_size_t const tiles = arguments.rows * column_tiles;                                                         \
        nk_size_t const teams = (nk_size_t)gridDim.x * block_teams;                                                    \
        for (nk_size_t tile = (nk_size_t)blockIdx.x * block_teams + threadIdx.x / team_lanes; tile < tiles;            \
             tile += teams) {                                                                                          \
            nk_size_t const row = tile / column_tiles,                                                                 \
                            column = tile % column_tiles * team_lanes + threadIdx.x % team_lanes;                      \
            if (column >= arguments.columns) continue;                                                                 \
            nk_f32_t *output = (nk_f32_t *)nk_advance_bytes_(arguments.results, row * arguments.results_stride);       \
            output[column] = nk_clearance_f32_##vendor##_(&grid, &arguments, row, column);                             \
        }                                                                                                              \
    }

#pragma endregion Terrain

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
#endif // NUMKONG_GEOSPATIAL_SIMT_CUH
