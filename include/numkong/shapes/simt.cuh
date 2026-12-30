/**
 *  @file include/numkong/shapes/simt.cuh
 *  @author Ash Vardanian
 *  @date October 14, 2026
 *  @brief Many-to-many shape distances between 3D point clouds on the SIMT cores of CUDA and ROCm.
 *
 *  @sa c/numkong/shapes.h
 *  @sa include/numkong/shapes/serial.h
 *
 *  The serial network simplex solves the transport between uniform weights as integer masses, each
 *  of n row points supplying m units and each of m column points taking n. Here one block, a team,
 *  solves the same linear program by successive shortest paths with potentials: Dijkstra over the
 *  reduced costs closes one column per step, every thread scanning its columns a team apart, and a
 *  closed column without demand passes its distance on to the rows shipping into it, as those arcs
 *  are tight. Each path ships the least of the source's supply, the sink's demand and the flows it
 *  runs back along. Arc costs come from the coordinates on the fly, and the positive arcs live in
 *  one list per column. The potentials of f32 clouds stay in F64 like the serial duals. Those of
 *  f16 clouds are 64-bit fixed point on a grid anchored at the pair's squared radii, which holds
 *  their F32 costs and keeps every sum of them exact.
 *
 *  An f16 flip's first solve starts from column and row reductions, shipping along every arc they
 *  leave tight. Each later round walks potentials out of the last plan that leave it tight under
 *  the new rotation, and returns only the rows a cheaper column now undercuts. f32 solves take
 *  serial's assignment step for step instead, each row priced from u = 0, then a path per free row.
 *
 *  Equal clouds make assignments, where those paths stay short, but unequal ones make staircases
 *  of small flows, where each path ships a few units over dozens of steps. Those run the serial
 *  network simplex instead, warm across rounds, with every block of arcs priced across the team:
 *  f32 Wasserstein-Procrustes from serial's staircase over both clouds in x order, the rest from
 *  the northwest corner. An f16 team of any width keeps the tree in preorder, so the subtree each
 *  pivot moves shifts across its threads, while f32 teams pivot on one thread. A team of one warp
 *  folds its reductions through shuffles and wider ones through shared memory, and their 3 × 3 SVD
 *  repeats the serial McAdams iterations operation by operation.
 *
 *  The warp bodies score one pair on a team of one warp or of every warp of the block, each warp
 *  solving its share of the 8 flips and the starts of the plans it kept over a scratch span the
 *  caller keeps per warp, for a graph walk scoring a query against its candidates. Every flip runs
 *  on one 32-lane team, a whole warp, so a pair scores alike on any number of warps.
 */
#ifndef NUMKONG_SHAPES_SIMT_CUH
#define NUMKONG_SHAPES_SIMT_CUH

#if NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_

#include "numkong/shapes/serial.h"     // `nk_shapes_packed_header_f64_t`, `nk_shapes_alignment_k`
#include "numkong/alignments/simt.cuh" // `nk_define_alignments_svd_simt_`, `nk_conditional_swap_f64_simt_`
#include "numkong/cast/simt.cuh"       // `nk_f16_to_f32_simt_`

#if defined(__cplusplus)
extern "C" {
#endif

#pragma region Transport Network

/** One team's transport between up to @c rows row points and @c columns column points: residual
 *  supplies and demands as integer masses, potentials, the Dijkstra state, and the positive arcs,
 *  each in the list of its column. A plan never holds more than n + m arcs: the simplex keeps a
 *  spanning tree, and shortest paths run only between equal clouds, where every path ships a whole
 *  row and each row and column keeps one arc. The state lives in the block's shared memory when it
 *  fits, or in global memory for a team of one or more blocks. A team with no @c team_values is one
 *  warp, whose scans fold through shuffles and whose barrier is its own. */
typedef struct {
    nk_u64_t *team_values;
    nk_u32_t *row_supplies;
    nk_u32_t *row_reached_columns;
    nk_u32_t *row_reached_arcs;
    nk_u32_t *column_demands;
    nk_u32_t *column_predecessors;
    nk_u32_t *column_arcs;
    nk_u32_t *column_closed;
    nk_u32_t *arc_rows;
    nk_u32_t *arc_flows;
    nk_u32_t *arc_next;

    /** The plan as rows' lists, rebuilt by each warm start: every arc's column, and its next arc of
     *  the same row, from each row's first, and the order the start visits rows and columns in. */
    nk_u32_t *arc_columns;
    nk_u32_t *arc_row_next;
    nk_u32_t *row_arcs;
    nk_u32_t *visits;
    nk_u32_t *team_indices;

    /** The head of the free arcs. */
    nk_u32_t *free_arcs;

    /** The network simplex's spanning tree over row then column nodes, as the serial solver keeps
     *  it: each node's parent, the flow on the arc to it, its depth, first child and siblings. */
    nk_u32_t *tree_parents, *tree_flows, *tree_depths, *tree_first_children, *tree_next_siblings,
        *tree_previous_siblings;

    /** The same tree in preorder, which f16 teams keep over the depths and child lists: each
     *  position's node, each node's position and subtree size, and the span of the preorder that a
     *  pivot copies aside. */
    nk_u32_t *tree_order, *tree_positions, *tree_sizes, *tree_spare;

    /** Where a team of several blocks meets in global memory: their arrival count and generation,
     *  then each block's argmins and sums for the others to fold. Null for a team of one block. */
    nk_u32_t *team_meeting;

    /** The potentials, Dijkstra distances and tree potentials of a pair of f16 clouds as 64-bit
     *  fixed point: every F32 cost, capped at @c fixed_cap , scales by @c fixed_scale onto a grid
     *  that sums of them never leave, so no reduced cost is rounding. The F64 state of f32 clouds
     *  takes the same words through @c nk_shapes_potentials_f64_simt_t . */
    nk_i64_t *fixed_row_potentials, *fixed_column_potentials, *fixed_distances, *fixed_tree_potentials;

    /** The serial tolerance of the pair's scale on the grid: no reduced cost below its negation
     *  enters. */
    nk_i64_t fixed_tolerance;

    /** The grid's scale, a power of two, and the cap every cost takes first, NaN among them. */
    nk_f32_t fixed_scale, fixed_cap;

    /** The Frank-Wolfe gradient whose negation, shifted down by @c gradient_shift , replaces the
     *  squared distances as the arcs' costs on the grid. Null for Wasserstein-Procrustes. */
    nk_i64_t const *gradient;
    int gradient_shift;
    nk_u32_t rows, columns, arcs;

    /** This thread's index in the team and the team's threads, a whole number of blocks. */
    unsigned thread, team;
} nk_shapes_network_simt_t;

/** The F64 state of a pair of f32 clouds in the network's 64-bit words: the potentials, the
 *  Dijkstra distances and the tree potentials, with the serial tolerance of the pair's scale, no
 *  reduced cost above whose negation enters. */
typedef struct {
    nk_f64_t *row_potentials, *column_potentials, *distances, *tree_potentials;
    nk_f64_t tolerance;
} nk_shapes_potentials_f64_simt_t;

enum {

    /** Doubles each thread keeps in the team scratch: an argmin's two halves, or a plan's cost and
     *  cross-covariance. */
    nk_shapes_team_values_simt_k = 10,

    /** The most blocks a team spans. */
    nk_shapes_team_blocks_simt_k = 16,

    /** Bytes where a team of several blocks meets: the barrier, then 2 argmins and 10 sums of
     *  doubles per block, then the argmins' indices. */
    nk_shapes_meeting_bytes_simt_k = 64 + (2 + nk_shapes_team_values_simt_k) * nk_shapes_team_blocks_simt_k * 8 +
                                     2 * nk_shapes_team_blocks_simt_k * 4,
};

/** Bytes of a block's team scratch in shared memory for @p threads threads. */
NUMKONG_CONSTEXPR nk_size_t nk_shapes_scratch_bytes_simt_(nk_size_t threads) {
    return nk_shapes_team_values_simt_k * threads * sizeof(nk_f64_t) + 2 * threads * sizeof(nk_u32_t);
}

/** Bytes of one team's network and its two point arrays of @p point_bytes per coordinate, for
 *  clouds of up to @p rows and @p columns points. The shortest-path arrays and the simplex tree
 *  share one region, as a pair runs only one of the two solvers. */
NUMKONG_CONSTEXPR nk_size_t nk_shapes_state_bytes_simt_(nk_size_t rows, nk_size_t columns, nk_size_t point_bytes) {
    nk_size_t const arcs = rows + columns;
    nk_size_t const common_bytes = nk_size_divide_round_up_(3 * (rows + columns) * point_bytes, sizeof(nk_f64_t)) *
                                       sizeof(nk_f64_t) +
                                   (columns + 3 * arcs + 1) * sizeof(nk_u32_t);
    nk_size_t const paths_bytes = (rows + 2 * columns) * sizeof(nk_f64_t) +
                                  (5 * rows + 4 * columns + 2 * arcs) * sizeof(nk_u32_t);
    nk_size_t const tree_bytes = (rows + columns) * (sizeof(nk_f64_t) + 6 * sizeof(nk_u32_t));
    return nk_size_round_up_to_multiple_(common_bytes, sizeof(nk_f64_t)) +
           (paths_bytes > tree_bytes ? paths_bytes : tree_bytes);
}

/** Bytes of shared memory for a block of @p threads holding the whole state of its clouds. */
NUMKONG_INLINE nk_size_t nk_shapes_team_bytes_simt_(nk_size_t rows, nk_size_t columns, nk_size_t threads,
                                                    nk_size_t point_bytes) {
    return nk_shapes_scratch_bytes_simt_(threads) + nk_shapes_state_bytes_simt_(rows, columns, point_bytes);
}

/** The pack of cloud @p index of @p packs, as @c nk_shapes_pack_serial_ finds it on the host. */
NUMKONG_DEVICE void const *nk_shapes_pack_simt_(nk_shapes_packs_t packs, nk_size_t index) {
    nk_u64_t const *const pack_offsets = (nk_u64_t const *)packs.device;
    return packs.device + pack_offsets[packs.begin + index];
}

/** Carves the block's team scratch from @p scratch and the network of @p rows and @p columns
 *  points from @p state , after the two point arrays of @p point_bytes per coordinate, sized by
 *  the launch's largest clouds, for a team of this block alone. */
NUMKONG_DEVICE void nk_shapes_network_carve_simt_(void *scratch, void *state, nk_u32_t largest_rows,
                                                  nk_u32_t largest_columns, nk_u32_t rows, nk_u32_t columns,
                                                  nk_size_t point_bytes, nk_shapes_network_simt_t *network) {
    nk_u32_t const arcs = largest_rows + largest_columns, nodes = largest_rows + largest_columns;
    // Warps carve no team scratch: their teams reduce through shuffles
    network->team_values = (nk_u64_t *)scratch;
    network->team_indices = scratch ? (nk_u32_t *)(network->team_values + nk_shapes_team_values_simt_k * blockDim.x)
                                    : NUMKONG_NULL;
    nk_i64_t *states = (nk_i64_t *)state +
                       nk_size_divide_round_up_(3 * (largest_rows + largest_columns) * point_bytes, sizeof(nk_i64_t));
    nk_u32_t *words = (nk_u32_t *)states;
    network->column_arcs = words, words += largest_columns;
    network->arc_rows = words, words += arcs;
    network->arc_flows = words, words += arcs;
    network->arc_next = words, words += arcs;
    network->free_arcs = words, words += 1;
    char *shared_region = (char *)state +
                          nk_size_round_up_to_multiple_((nk_size_t)((char *)words - (char *)state), sizeof(nk_i64_t));
    states = (nk_i64_t *)shared_region;
    network->fixed_row_potentials = states, states += largest_rows;
    network->fixed_column_potentials = states, states += largest_columns;
    network->fixed_distances = states, states += largest_columns;
    words = (nk_u32_t *)states;
    network->row_supplies = words, words += largest_rows;
    network->row_reached_columns = words, words += largest_rows;
    network->row_reached_arcs = words, words += largest_rows;
    network->column_demands = words, words += largest_columns;
    network->column_predecessors = words, words += largest_columns;
    network->column_closed = words, words += largest_columns;
    network->arc_columns = words, words += arcs;
    network->arc_row_next = words, words += arcs;
    network->row_arcs = words, words += largest_rows;
    network->visits = words;
    network->fixed_tree_potentials = (nk_i64_t *)shared_region;
    network->fixed_tolerance = 0, network->fixed_scale = network->fixed_cap = 0;
    network->gradient = NUMKONG_NULL, network->gradient_shift = 0;
    nk_u32_t *tree_words = (nk_u32_t *)(network->fixed_tree_potentials + nodes);
    network->tree_parents = tree_words, network->tree_flows = tree_words + nodes;
    network->tree_depths = tree_words + 2 * nodes, network->tree_first_children = tree_words + 3 * nodes;
    network->tree_next_siblings = tree_words + 4 * nodes, network->tree_previous_siblings = tree_words + 5 * nodes;
    network->tree_order = network->tree_depths, network->tree_positions = network->tree_first_children;
    network->tree_sizes = network->tree_next_siblings, network->tree_spare = network->tree_previous_siblings;
    network->rows = rows, network->columns = columns, network->arcs = arcs;
    network->team_meeting = NUMKONG_NULL, network->thread = threadIdx.x, network->team = blockDim.x;
}

/** Lays the F64 state of a pair of f32 clouds over the words of @p network , with the pair's
 *  @p tolerance . */
NUMKONG_DEVICE void nk_shapes_potentials_carve_f64_simt_(nk_shapes_network_simt_t const *network, nk_f64_t tolerance,
                                                         nk_shapes_potentials_f64_simt_t *potentials) {
    potentials->row_potentials = (nk_f64_t *)network->fixed_row_potentials;
    potentials->column_potentials = (nk_f64_t *)network->fixed_column_potentials;
    potentials->distances = (nk_f64_t *)network->fixed_distances;
    potentials->tree_potentials = (nk_f64_t *)network->fixed_tree_potentials;
    potentials->tolerance = tolerance;
}

/** Narrows the team to the calling warp alone, this thread its @p lane , wherever its block keeps
 *  the warp. */
NUMKONG_DEVICE void nk_shapes_network_warp_simt_(nk_shapes_network_simt_t *network, unsigned lane) {
    network->team_values = NUMKONG_NULL, network->team_indices = NUMKONG_NULL;
    network->thread = lane, network->team = 32;
}

/** Widens the team to @p blocks blocks meeting at @p meeting in global memory, this one of
 *  @p rank , each scan splitting its elements over all of their threads. */
NUMKONG_DEVICE void nk_shapes_network_join_simt_(nk_shapes_network_simt_t *network, void *meeting, unsigned blocks,
                                                 unsigned rank) {
    network->team_meeting = (nk_u32_t *)meeting;
    network->thread = rank * blockDim.x + threadIdx.x, network->team = blocks * blockDim.x;
}

/** A team's merge slots past its barrier: 2 argmins, then 10 sums, of a word per block. */
NUMKONG_DEVICE nk_u64_t volatile *nk_shapes_team_merges_simt_(nk_shapes_network_simt_t const *network) {
    return (nk_u64_t volatile *)nk_advance_bytes_(network->team_meeting, 64);
}

/** Ships @p amount more from @p row to @p column , opening the arc if the plan had none. */
NUMKONG_DEVICE void nk_shapes_network_ship_simt_(nk_shapes_network_simt_t *network, nk_u32_t row, nk_u32_t column,
                                                 nk_u32_t amount) {
    nk_u32_t const no_node = 0xFFFFFFFFu;
    for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc])
        if (network->arc_rows[arc] == row) {
            network->arc_flows[arc] += amount;
            return;
        }
    nk_u32_t const arc = network->free_arcs[0];
    network->free_arcs[0] = network->arc_next[arc];
    network->arc_rows[arc] = row, network->arc_flows[arc] = amount;
    network->arc_next[arc] = network->column_arcs[column], network->column_arcs[column] = arc;
}

/** Ships @p amount less along @p arc of @p column , closing it once empty. */
NUMKONG_DEVICE void nk_shapes_network_return_simt_(nk_shapes_network_simt_t *network, nk_u32_t arc, nk_u32_t column,
                                                   nk_u32_t amount) {
    network->arc_flows[arc] -= amount;
    if (network->arc_flows[arc]) return;
    if (network->column_arcs[column] == arc) network->column_arcs[column] = network->arc_next[arc];
    else {
        nk_u32_t previous = network->column_arcs[column];
        while (network->arc_next[previous] != arc) previous = network->arc_next[previous];
        network->arc_next[previous] = network->arc_next[arc];
    }
    network->arc_next[arc] = network->free_arcs[0], network->free_arcs[0] = arc;
}

/** Lists the plan's arcs by row as well as by column, and clears the visit marks of a warm start.
 *  Runs on one thread. */
NUMKONG_DEVICE void nk_shapes_network_index_rows_simt_(nk_shapes_network_simt_t *network) {
    nk_u32_t const no_node = 0xFFFFFFFFu;
    for (nk_u32_t row = 0; row != network->rows; ++row)
        network->row_arcs[row] = no_node, network->row_reached_columns[row] = 0;
    for (nk_u32_t column = 0; column != network->columns; ++column) {
        network->column_closed[column] = 0;
        for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc]) {
            nk_u32_t const row = network->arc_rows[arc];
            network->arc_columns[arc] = column;
            network->arc_row_next[arc] = network->row_arcs[row], network->row_arcs[row] = arc;
        }
    }
}

/** Returns every arc of the rows a warm start marked with 2 to the supplies and demands. Runs on
 *  one thread. */
NUMKONG_DEVICE void nk_shapes_network_drop_rows_simt_(nk_shapes_network_simt_t *network) {
    nk_u32_t const no_node = 0xFFFFFFFFu;
    for (nk_u32_t row = 0; row != network->rows; ++row) {
        if (network->row_reached_columns[row] != 2) continue;
        for (nk_u32_t arc = network->row_arcs[row]; arc != no_node;) {
            nk_u32_t const next = network->arc_row_next[arc], column = network->arc_columns[arc];
            nk_u32_t const flow = network->arc_flows[arc];
            network->row_supplies[row] += flow, network->column_demands[column] += flow;
            nk_shapes_network_return_simt_(network, arc, column, flow);
            arc = next;
        }
        network->row_arcs[row] = no_node;
    }
}

/** Ships the most the path from @p source to @p sink carries: the least of the source's supply,
 *  the sink's demand, and the flows it runs back along. Runs on one thread. */
NUMKONG_DEVICE void nk_shapes_network_augment_simt_(nk_shapes_network_simt_t *network, nk_u32_t source, nk_u32_t sink) {
    nk_u32_t amount = network->row_supplies[source] < network->column_demands[sink] ? network->row_supplies[source]
                                                                                    : network->column_demands[sink];
    for (nk_u32_t column = sink;;) {
        nk_u32_t const row = network->column_predecessors[column];
        if (row == source) break;
        nk_u32_t const flow = network->arc_flows[network->row_reached_arcs[row]];
        amount = flow < amount ? flow : amount;
        column = network->row_reached_columns[row];
    }
    for (nk_u32_t column = sink;;) {
        nk_u32_t const row = network->column_predecessors[column];
        nk_shapes_network_ship_simt_(network, row, column, amount);
        if (row == source) break;
        nk_u32_t const previous_column = network->row_reached_columns[row];
        nk_shapes_network_return_simt_(network, network->row_reached_arcs[row], previous_column, amount);
        column = previous_column;
    }
    network->row_supplies[source] -= amount, network->column_demands[sink] -= amount;
}

/** Appends @p child to the children of @p parent in the simplex tree. */
NUMKONG_DEVICE void nk_shapes_tree_attach_simt_(nk_shapes_network_simt_t *network, nk_u32_t parent, nk_u32_t child) {
    nk_u32_t const no_node = 0xFFFFFFFFu, after = network->tree_first_children[parent];
    network->tree_next_siblings[child] = after, network->tree_previous_siblings[child] = no_node;
    if (after != no_node) network->tree_previous_siblings[after] = child;
    network->tree_first_children[parent] = child;
}

/** Removes @p child from the children of @p parent in the simplex tree. */
NUMKONG_DEVICE void nk_shapes_tree_detach_simt_(nk_shapes_network_simt_t *network, nk_u32_t parent, nk_u32_t child) {
    nk_u32_t const no_node = 0xFFFFFFFFu;
    nk_u32_t const before = network->tree_previous_siblings[child], after = network->tree_next_siblings[child];
    if (before != no_node) network->tree_next_siblings[before] = after;
    else network->tree_first_children[parent] = after;
    if (after != no_node) network->tree_previous_siblings[after] = before;
}

/** Seeds the simplex tree with the northwest-corner plan rooted at the first row point, as
 *  @c nk_shapes_northwest_corner_serial_ does. Runs on one thread. */
NUMKONG_DEVICE void nk_shapes_tree_northwest_simt_(nk_shapes_network_simt_t *network) {
    nk_u32_t const no_node = 0xFFFFFFFFu, row_nodes = network->rows, column_nodes = network->columns;
    for (nk_u32_t node = 0; node != row_nodes + column_nodes; ++node) network->tree_first_children[node] = no_node;
    network->tree_parents[0] = no_node, network->tree_flows[0] = 0, network->tree_depths[0] = 0;
    nk_u32_t row = 0, column = 0, supply = column_nodes, demand = row_nodes, newest = row_nodes;
    for (;;) {
        nk_u32_t const shipped = supply < demand ? supply : demand;
        nk_u32_t const above = newest < row_nodes ? row_nodes + column : row;
        network->tree_parents[newest] = above, network->tree_flows[newest] = shipped;
        network->tree_depths[newest] = network->tree_depths[above] + 1;
        nk_shapes_tree_attach_simt_(network, above, newest);
        supply -= shipped, demand -= shipped;
        if (row + 1 == row_nodes && column + 1 == column_nodes) return;
        if (!supply && row + 1 != row_nodes) ++row, supply = column_nodes, newest = row;
        else ++column, demand = row_nodes, newest = row_nodes + column;
    }
}

/** Lays the northwest tree in preorder for an f16 team, whose pivots keep it. The order the corner
 *  makes nodes in is a preorder: a node takes children only while it is the newest of its side, so
 *  its subtree is itself alone, or every later node once the next one hangs from it. It runs on
 *  one thread of the team. */
NUMKONG_DEVICE void nk_shapes_tree_order_simt_(nk_shapes_network_simt_t *network) {
    nk_u32_t const row_nodes = network->rows, nodes = row_nodes + network->columns;
    for (nk_u32_t node = 0; node != nodes; ++node) {
        // The corner makes a node per step, its row and column indices summing to the steps before
        nk_u32_t const above = network->tree_parents[node];
        nk_u32_t const position = node ? (node < row_nodes ? node : node - row_nodes) +
                                             (above < row_nodes ? above : above - row_nodes) + 1
                                       : 0;
        network->tree_order[position] = node, network->tree_positions[node] = position;
    }
    for (nk_u32_t position = 0; position != nodes; ++position) {
        nk_u32_t const node = network->tree_order[position];
        int const adopts_next = position + 1 != nodes &&
                                network->tree_parents[network->tree_order[position + 1]] == node;
        network->tree_sizes[node] = adopts_next ? nodes - position : 1;
    }
}

/** One pivot of the serial network simplex but its potentials: the entering arc closes a cycle
 *  through the join of its ends, Cunningham's rule picks the last blocking arc around it, the flow
 *  shifts, and the subtree cut off hangs from the entering arc. Returns that subtree's root,
 *  whether it hangs from the column's end, which negates its shift, and the mass it moved around
 *  the cycle in @p shipped . Runs on one thread. */
NUMKONG_DEVICE nk_u32_t nk_shapes_tree_rehang_simt_(nk_shapes_network_simt_t *network, nk_u32_t entering_row,
                                                    nk_u32_t entering_column, int *leaves_column_side,
                                                    nk_u32_t *shipped) {
    nk_u32_t const no_node = 0xFFFFFFFFu, row_nodes = network->rows;
    nk_u32_t *parent = network->tree_parents, *flow = network->tree_flows, *depth = network->tree_depths;
    nk_u32_t const row_node = entering_row, column_node = row_nodes + entering_column;
    nk_u32_t row_side = row_node, column_side = column_node;
    while (row_side != column_side) {
        if (depth[row_side] > depth[column_side]) row_side = parent[row_side];
        else if (depth[column_side] > depth[row_side]) column_side = parent[column_side];
        else row_side = parent[row_side], column_side = parent[column_side];
    }
    nk_u32_t const join = row_side;
    nk_u32_t row_side_flow = no_node, row_side_leaving = no_node;
    nk_u32_t column_side_flow = no_node, column_side_leaving = no_node;
    for (nk_u32_t node = row_node; node != join; node = parent[node])
        if (node < row_nodes && flow[node] < row_side_flow) row_side_flow = flow[node], row_side_leaving = node;
    for (nk_u32_t node = column_node; node != join; node = parent[node])
        if (node >= row_nodes && flow[node] <= column_side_flow)
            column_side_flow = flow[node], column_side_leaving = node;
    *leaves_column_side = column_side_flow <= row_side_flow;
    nk_u32_t const delta = *leaves_column_side ? column_side_flow : row_side_flow;
    nk_u32_t const leaving = *leaves_column_side ? column_side_leaving : row_side_leaving;
    *shipped = delta;
    for (nk_u32_t node = row_node; node != join; node = parent[node])
        flow[node] = node < row_nodes ? flow[node] - delta : flow[node] + delta;
    for (nk_u32_t node = column_node; node != join; node = parent[node])
        flow[node] = node < row_nodes ? flow[node] + delta : flow[node] - delta;
    nk_u32_t const moved_root = *leaves_column_side ? column_node : row_node;
    nk_u32_t node = moved_root, new_parent = *leaves_column_side ? row_node : column_node, carried_flow = delta;
    for (;;) {
        nk_u32_t const old_parent = parent[node], old_flow = flow[node];
        nk_shapes_tree_detach_simt_(network, old_parent, node);
        parent[node] = new_parent, flow[node] = carried_flow;
        nk_shapes_tree_attach_simt_(network, new_parent, node);
        if (node == leaving) break;
        new_parent = node, carried_flow = old_flow, node = old_parent;
    }
    return moved_root;
}

/** The next node of the subtree under @p root after @p node depth first, or @p root at its end. */
NUMKONG_DEVICE nk_u32_t nk_shapes_tree_next_simt_(nk_shapes_network_simt_t const *network, nk_u32_t root,
                                                  nk_u32_t node) {
    nk_u32_t const no_node = 0xFFFFFFFFu;
    if (network->tree_first_children[node] != no_node) return network->tree_first_children[node];
    while (node != root && network->tree_next_siblings[node] == no_node) node = network->tree_parents[node];
    return node == root ? root : network->tree_next_siblings[node];
}

/** Seeds the simplex tree with the staircase of @c nk_shapes_staircase_serial_ , over the row and
 *  column points in ascending order of @p row_keys and @p column_keys , each sorted by insertion
 *  into the tree potentials' words as @c nk_shapes_ascending_order_f64_serial_ sorts it, on one
 *  thread of the team. */
NUMKONG_DEVICE void nk_shapes_tree_staircase_simt_(nk_shapes_network_simt_t *network, nk_f64_t const *row_keys,
                                                   nk_f64_t const *column_keys) {
    nk_u32_t const no_node = 0xFFFFFFFFu, row_nodes = network->rows, column_nodes = network->columns;
    nk_u32_t *parent = network->tree_parents, *flow = network->tree_flows;
    nk_u32_t *row_order = (nk_u32_t *)network->fixed_tree_potentials, *column_order = row_order + row_nodes;
    for (nk_u32_t index = 0; index != row_nodes; ++index) {
        nk_u32_t slot = index;
        for (; slot && row_keys[row_order[slot - 1]] > row_keys[index]; --slot) row_order[slot] = row_order[slot - 1];
        row_order[slot] = index;
    }
    for (nk_u32_t index = 0; index != column_nodes; ++index) {
        nk_u32_t slot = index;
        for (; slot && column_keys[column_order[slot - 1]] > column_keys[index]; --slot)
            column_order[slot] = column_order[slot - 1];
        column_order[slot] = index;
    }
    nk_u32_t root_row = 0;
    while (row_order[root_row]) ++root_row;
    parent[row_order[0]] = no_node, flow[row_order[0]] = 0;
    nk_u32_t row = 0, column = 0, supply = column_nodes, demand = row_nodes, newest = row_nodes + column_order[0];
    for (;;) {
        nk_u32_t const shipped = supply < demand ? supply : demand;
        parent[newest] = newest < row_nodes ? row_nodes + column_order[column] : row_order[row];
        flow[newest] = shipped, supply -= shipped, demand -= shipped;
        if (row + 1 == row_nodes && column + 1 == column_nodes) break;
        if (!supply && (demand || row >= root_row) && row + 1 != row_nodes)
            ++row, supply = column_nodes, newest = row_order[row];
        else ++column, demand = row_nodes, newest = row_nodes + column_order[column];
    }
    // Reversing the path above the first row point makes it the root
    nk_u32_t below = no_node, below_flow = 0;
    for (nk_u32_t node = 0; node != no_node;) {
        nk_u32_t const above = parent[node], above_flow = flow[node];
        parent[node] = below, flow[node] = below_flow;
        below = node, below_flow = above_flow, node = above;
    }
    for (nk_u32_t node = 0; node != row_nodes + column_nodes; ++node) network->tree_first_children[node] = no_node;
    for (nk_u32_t node = 1; node != row_nodes + column_nodes; ++node)
        nk_shapes_tree_attach_simt_(network, parent[node], node);
    network->tree_depths[0] = 0;
    for (nk_u32_t node = nk_shapes_tree_next_simt_(network, 0, 0); node;
         node = nk_shapes_tree_next_simt_(network, 0, node))
        network->tree_depths[node] = network->tree_depths[parent[node]] + 1;
}

/** One pivot of the serial network simplex on the arc of reduced cost @p entering_cost , on one
 *  thread: the cut-off subtree hangs from the entering arc with updated depths and potentials.
 *  Returns the mass it moved. */
NUMKONG_DEVICE nk_u32_t nk_shapes_tree_pivot_f32_simt_(nk_shapes_network_simt_t *network,
                                                       nk_shapes_potentials_f64_simt_t *potentials,
                                                       nk_u32_t entering_row, nk_u32_t entering_column,
                                                       nk_f64_t entering_cost) {
    int leaves_column_side;
    nk_u32_t shipped;
    nk_u32_t const moved_root = nk_shapes_tree_rehang_simt_(network, entering_row, entering_column, &leaves_column_side,
                                                            &shipped);
    nk_f64_t const shift = leaves_column_side ? -entering_cost : entering_cost;
    nk_u32_t node = moved_root;
    do {
        network->tree_depths[node] = network->tree_depths[network->tree_parents[node]] + 1;
        potentials->tree_potentials[node] += shift;
        node = nk_shapes_tree_next_simt_(network, moved_root, node);
    } while (node != moved_root);
    return shipped;
}

/** Rebuilds the plan's column lists from the simplex tree's arcs with flow. Runs on one thread. */
NUMKONG_DEVICE void nk_shapes_tree_plan_simt_(nk_shapes_network_simt_t *network) {
    nk_u32_t const no_node = 0xFFFFFFFFu, rows = network->rows, nodes = network->rows + network->columns;
    for (nk_u32_t column = 0; column != network->columns; ++column) network->column_arcs[column] = no_node;
    nk_u32_t arc = 0;
    for (nk_u32_t node = 1; node != nodes; ++node) {
        nk_u32_t const flow = network->tree_flows[node];
        if (!flow) continue;
        nk_u32_t const above = network->tree_parents[node];
        nk_u32_t const row = node < rows ? node : above, column = (node < rows ? above : node) - rows;
        network->arc_rows[arc] = row, network->arc_flows[arc] = flow;
        network->arc_next[arc] = network->column_arcs[column], network->column_arcs[column] = arc;
        ++arc;
    }
    for (nk_u32_t free_arc = arc; free_arc < network->arcs; ++free_arc)
        network->arc_next[free_arc] = free_arc + 1 < network->arcs ? free_arc + 1 : no_node;
    network->free_arcs[0] = arc < network->arcs ? arc : no_node;
}

#pragma endregion Transport Network

#pragma region Transport F32

/** Generates the @p math_type coordinates of an @p input_type pair, the row points as packed and
 *  the column points rotated, and their layout. */
#define nk_define_shapes_points_simt_(input_type, math_type)                                                          \
    typedef struct {                                                                                                  \
        nk_##math_type##_t *row_x, *row_y, *row_z;                                                                    \
        nk_##math_type##_t *column_x, *column_y, *column_z;                                                           \
    } nk_shapes_points_##input_type##_simt_t;                                                                         \
                                                                                                                      \
    /* Lays a pair's point arrays at the start of @p shared , sized by the largest clouds. */                         \
    NUMKONG_DEVICE void nk_shapes_points_carve_##input_type##_simt_(void *shared, nk_u32_t largest_rows,              \
                                                                    nk_u32_t largest_columns,                         \
                                                                    nk_shapes_points_##input_type##_simt_t *points) { \
        nk_##math_type##_t *values = (nk_##math_type##_t *)shared;                                                    \
        points->row_x = values, points->row_y = values + largest_rows, points->row_z = values + 2 * largest_rows;     \
        values += 3 * largest_rows;                                                                                   \
        points->column_x = values, points->column_y = values + largest_columns;                                       \
        points->column_z = values + 2 * largest_columns;                                                              \
    }

nk_define_shapes_points_simt_(f32, f64)
nk_define_shapes_points_simt_(f16, f32)

/** Widens the row pack's points into the team's state, times @p factor onto the pair's unit. */
NUMKONG_DEVICE void nk_shapes_load_rows_f32_simt_(nk_shapes_network_simt_t const *network,
                                                  nk_shapes_points_f32_simt_t *points, nk_f32_t const *axes,
                                                  nk_size_t axis_stride, nk_u32_t rows, nk_f64_t factor) {
    for (nk_u32_t row = network->thread; row < rows; row += network->team)
        points->row_x[row] = axes[row] * factor, points->row_y[row] = axes[axis_stride + row] * factor,
        points->row_z[row] = axes[2 * axis_stride + row] * factor;
}

#pragma endregion Transport F32

#pragma region Transport F16

NUMKONG_DEVICE void nk_shapes_load_rows_f16_simt_(nk_shapes_network_simt_t const *network,
                                                  nk_shapes_points_f16_simt_t *points, nk_f16_t const *axes,
                                                  nk_size_t axis_stride, nk_u32_t rows, nk_f32_t factor) {
    for (nk_u32_t row = network->thread; row < rows; row += network->team) {
        nk_f16_to_f32_simt_(axes + row, points->row_x + row);
        nk_f16_to_f32_simt_(axes + axis_stride + row, points->row_y + row);
        nk_f16_to_f32_simt_(axes + 2 * axis_stride + row, points->row_z + row);
        points->row_x[row] *= factor, points->row_y[row] *= factor, points->row_z[row] *= factor;
    }
}

/** The serial tolerance of a pair of f16 clouds whose radii sum to @p radii , over @p points
 *  points, which grows with the points from one point's constant share. */
NUMKONG_DEVICE nk_f32_t nk_shapes_transport_tolerance_f16_simt_(nk_f32_t radii, nk_size_t points) {
    // One point's share of nk_shapes_transport_tolerance_, 2 × 2⁻⁵¹
    return radii * radii * (nk_f32_t)points * 0x1p-50f;
}

/** Lays the fixed-point grid of a pair whose radii sum to the root of @p reach_squared , and moves
 *  its @p tolerance onto it, with the exponents @c nk_shapes_pair_tolerance_f16_serial_ derives:
 *  the cap every cost takes lands at 2^(60 − point_bits), and no potential or distance passes 4
 *  costs per point, so every sum stays under 2⁶². */
NUMKONG_DEVICE void nk_shapes_network_fix_simt_(nk_shapes_network_simt_t *network, nk_f32_t reach_squared,
                                                nk_f32_t tolerance) {
    int point_bits = 2;
    while ((network->rows + network->columns) >> point_bits) ++point_bits;
    int const reach_exponent = nk_f32_exponent_simt_(reach_squared);
    int const grid_exponent = nk_min_of_two(58 - point_bits - reach_exponent, 127);
    network->fixed_scale = ldexpf(1, grid_exponent);
    network->fixed_cap = ldexpf(1, nk_min_of_two(reach_exponent + 2, 127));
    network->fixed_tolerance = (nk_i64_t)ldexpf(tolerance, grid_exponent);
}

#pragma endregion Transport F16

#pragma region Transport Costs

/** Generates the squared distance between point @p row of an @p input_type pair's rows and point
 *  @p column of its columns in @p math_type for @p vendor , every product and sum rounding on its
 *  own like the serial cost, as near-ties between plans follow its last bit. */
#define nk_define_shapes_point_cost_simt_(input_type, math_type, vendor)                                \
    NUMKONG_DEVICE nk_##math_type##_t nk_shapes_point_cost_##input_type##_##vendor##_(                  \
        nk_shapes_points_##input_type##_simt_t const *points, nk_u32_t row, nk_u32_t column) {          \
        nk_##math_type##_t const delta_x = points->row_x[row] - points->column_x[column];               \
        nk_##math_type##_t const delta_y = points->row_y[row] - points->column_y[column];               \
        nk_##math_type##_t const delta_z = points->row_z[row] - points->column_z[column];               \
        return nk_##math_type##_add_rn_##vendor##_(                                                     \
            nk_##math_type##_add_rn_##vendor##_(nk_##math_type##_mul_rn_##vendor##_(delta_x, delta_x),  \
                                                nk_##math_type##_mul_rn_##vendor##_(delta_y, delta_y)), \
            nk_##math_type##_mul_rn_##vendor##_(delta_z, delta_z));                                     \
    }

/** Generates the arc costs, simplex tree potentials and block pricing of f32 and f16 transport
 *  pairs for @p vendor , @c cuda or @c rocm , over the point costs it generates. */
#define nk_define_shapes_costs_simt_(vendor)                                                                           \
    nk_define_shapes_point_cost_simt_(f32, f64, vendor)                                                                \
    nk_define_shapes_point_cost_simt_(f16, f32, vendor)                                                                \
                                                                                                                       \
    /* The simplex tree's potentials walked from its root, as @c nk_shapes_tree_potentials_serial_                     \
     *  sets them. Runs on one thread. */                                                                              \
    NUMKONG_DEVICE void nk_shapes_tree_potentials_f32_##vendor##_(nk_shapes_network_simt_t *network,                   \
                                                                  nk_shapes_potentials_f64_simt_t *potentials,         \
                                                                  nk_shapes_points_f32_simt_t const *points) {         \
        nk_u32_t const no_node = 0xFFFFFFFFu, row_nodes = network->rows;                                               \
        nk_u32_t node = 0;                                                                                             \
        potentials->tree_potentials[0] = 0;                                                                            \
        for (;;) {                                                                                                     \
            if (network->tree_first_children[node] != no_node) node = network->tree_first_children[node];              \
            else {                                                                                                     \
                while (node && network->tree_next_siblings[node] == no_node) node = network->tree_parents[node];       \
                if (!node) return;                                                                                     \
                node = network->tree_next_siblings[node];                                                              \
            }                                                                                                          \
            nk_u32_t const above = network->tree_parents[node];                                                        \
            if (node < row_nodes)                                                                                      \
                potentials->tree_potentials[node] = potentials->tree_potentials[above] +                               \
                                                    nk_shapes_point_cost_f32_##vendor##_(points, node,                 \
                                                                                         above - row_nodes);           \
            else                                                                                                       \
                potentials->tree_potentials[node] = potentials->tree_potentials[above] -                               \
                                                    nk_shapes_point_cost_f32_##vendor##_(points, above,                \
                                                                                         node - row_nodes);            \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* The reduced cost of the arc @p offset past @p start in the plan's grid, wrapping at its                         \
     *  end. */                                                                                                        \
    NUMKONG_DEVICE nk_f64_t nk_shapes_reduced_cost_f32_##vendor##_(                                                    \
        nk_shapes_network_simt_t const *network, nk_shapes_potentials_f64_simt_t const *potentials,                    \
        nk_shapes_points_f32_simt_t const *points, nk_size_t start, nk_size_t offset) {                                \
        nk_u32_t const rows = network->rows, columns = network->columns;                                               \
        nk_size_t const arcs = (nk_size_t)rows * columns;                                                              \
        nk_size_t position = start + offset;                                                                           \
        position = position >= arcs ? position - arcs : position;                                                      \
        nk_u32_t const row = (nk_u32_t)(position / columns), column = (nk_u32_t)(position % columns);                  \
        return nk_shapes_point_cost_f32_##vendor##_(points, row, column) - potentials->tree_potentials[row] +          \
               potentials->tree_potentials[rows + column];                                                             \
    }                                                                                                                  \
                                                                                                                       \
    /* The least reduced cost of the block of @p count arcs from @p start among this thread's arcs,                    \
     *  a team apart, into @p value and its offset into @p index , both kept when none is lower. */                    \
    NUMKONG_DEVICE void nk_shapes_price_block_f32_##vendor##_(                                                         \
        nk_shapes_network_simt_t const *network, nk_shapes_potentials_f64_simt_t const *potentials,                    \
        nk_shapes_points_f32_simt_t const *points, nk_size_t start, nk_size_t count, nk_f64_t *value,                  \
        nk_u32_t *index) {                                                                                             \
        for (nk_size_t offset = network->thread; offset < count; offset += network->team) {                            \
            nk_f64_t const reduced = nk_shapes_reduced_cost_f32_##vendor##_(network, potentials, points, start,        \
                                                                            offset);                                   \
            if (reduced < *value) *value = reduced, *index = (nk_u32_t)offset;                                         \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* The plan's mean cost, and its cross-covariance Σ flow / (n × m) × bⱼ × aᵢᵀ over the unrotated         \
     *  column points at @p column_axes , as @c nk_shapes_procrustes_next_f64_serial_ sums them: arc                   \
     *  by arc as @c nk_shapes_plan_arc_serial_ lists them, the matches of equal clouds by row, else                   \
     *  the tree's nodes, every product and sum rounding on its own. */                                                \
    NUMKONG_DEVICE nk_f64_t nk_shapes_plan_moments_f32_##vendor##_(                                                    \
        nk_shapes_network_simt_t const *network, nk_shapes_points_f32_simt_t const *points,                            \
        nk_f32_t const *column_axes, nk_size_t axis_stride, nk_f64_t *cross_covariance) {                              \
        nk_u32_t const rows = network->rows, columns = network->columns;                                               \
        int const matched = rows == columns;                                                                           \
        nk_f64_t const mass = (nk_f64_t)((nk_size_t)rows * columns);                                                   \
        nk_f64_t cost = 0;                                                                                             \
        for (int cell = 0; cell != 9; ++cell) cross_covariance[cell] = 0;                                              \
        for (nk_u32_t arc = 0; arc != (matched ? rows : rows + columns - 1); ++arc) {                                  \
            nk_u32_t const node = arc + 1, above = matched ? 0 : network->tree_parents[node];                          \
            nk_u32_t const row = matched ? arc : node < rows ? node : above;                                           \
            nk_u32_t const column = matched ? network->row_reached_columns[arc] : (node < rows ? above : node) - rows; \
            nk_u32_t const flow = matched ? columns : network->tree_flows[node];                                       \
            nk_f64_t const arc_cost = nk_shapes_point_cost_f32_##vendor##_(points, row, column);                       \
            cost = nk_f64_add_rn_##vendor##_(                                                                          \
                cost, matched ? arc_cost : nk_f64_mul_rn_##vendor##_((nk_f64_t)flow, arc_cost));                       \
            if (!flow) continue;                                                                                       \
            nk_f64_t const weight = (nk_f64_t)flow / mass;                                                             \
            nk_f64_t const row_point[3] = {points->row_x[row], points->row_y[row], points->row_z[row]};                \
            for (int column_axis = 0; column_axis != 3; ++column_axis) {                                               \
                nk_f64_t const weighted = nk_f64_mul_rn_##vendor##_(                                                   \
                    weight, (nk_f64_t)column_axes[column_axis * axis_stride + column]);                                \
                for (int row_axis = 0; row_axis != 3; ++row_axis)                                                      \
                    cross_covariance[column_axis * 3 + row_axis] = nk_f64_add_rn_##vendor##_(                          \
                        cross_covariance[column_axis * 3 + row_axis],                                                  \
                        nk_f64_mul_rn_##vendor##_(weighted, row_point[row_axis]));                                     \
            }                                                                                                          \
        }                                                                                                              \
        return cost / (matched ? (nk_f64_t)rows : mass);                                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* An arc's cost on the pair's fixed-point grid: its F32 squared distance capped, scaled to the                    \
     *  grid and truncated, all exact, or the negated gradient of a Frank-Wolfe step. */                               \
    NUMKONG_DEVICE nk_i64_t nk_shapes_fixed_cost_f16_##vendor##_(nk_shapes_network_simt_t const *network,              \
                                                                 nk_shapes_points_f16_simt_t const *points,            \
                                                                 nk_u32_t row, nk_u32_t column) {                      \
        if (network->gradient)                                                                                         \
            return -(network->gradient[(nk_size_t)row * network->columns + column] >> network->gradient_shift);        \
        nk_f32_t const cost = fminf(nk_shapes_point_cost_f16_##vendor##_(points, row, column), network->fixed_cap);    \
        return __float2ll_rz(cost * network->fixed_scale);                                                             \
    }                                                                                                                  \
                                                                                                                       \
    /* Relaxes the open columns through @p row , reached at distance @p base , for a Dijkstra step:                    \
     *  a column whose distance falls remembers the row. Each thread scans its columns a team                          \
     *  apart. */                                                                                                      \
    NUMKONG_DEVICE void nk_shapes_relax_row_f16_##vendor##_(                                                           \
        nk_shapes_network_simt_t *network, nk_shapes_points_f16_simt_t const *points, nk_u32_t row, nk_i64_t base) {   \
        nk_i64_t const row_potential = network->fixed_row_potentials[row];                                             \
        for (nk_u32_t column = network->thread; column < network->columns; column += network->team) {                  \
            if (network->column_closed[column]) continue;                                                              \
            nk_i64_t const candidate = base + (nk_shapes_fixed_cost_f16_##vendor##_(network, points, row, column) -    \
                                               network->fixed_column_potentials[column] - row_potential);              \
            if (candidate < network->fixed_distances[column])                                                          \
                network->fixed_distances[column] = candidate, network->column_predecessors[column] = row;              \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* The simplex tree's potentials down its preorder, each parent's before its children's, on one                    \
     *  thread of the team. */                                                                                         \
    NUMKONG_DEVICE void nk_shapes_tree_potentials_f16_##vendor##_(nk_shapes_network_simt_t *network,                   \
                                                                  nk_shapes_points_f16_simt_t const *points) {         \
        nk_u32_t const row_nodes = network->rows, nodes = row_nodes + network->columns;                                \
        network->fixed_tree_potentials[0] = 0;                                                                         \
        for (nk_u32_t position = 1; position != nodes; ++position) {                                                   \
            nk_u32_t const node = network->tree_order[position];                                                       \
            nk_u32_t const above = network->tree_parents[node];                                                        \
            if (node < row_nodes)                                                                                      \
                network->fixed_tree_potentials[node] = network->fixed_tree_potentials[above] +                         \
                                                       nk_shapes_fixed_cost_f16_##vendor##_(network, points, node,     \
                                                                                            above - row_nodes);        \
            else                                                                                                       \
                network->fixed_tree_potentials[node] = network->fixed_tree_potentials[above] -                         \
                                                       nk_shapes_fixed_cost_f16_##vendor##_(network, points, above,    \
                                                                                            node - row_nodes);         \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* The reduced cost of the arc @p offset past @p start in the plan's grid, wrapping at its                         \
     *  end. */                                                                                                        \
    NUMKONG_DEVICE nk_i64_t nk_shapes_reduced_cost_f16_##vendor##_(nk_shapes_network_simt_t const *network,            \
                                                                   nk_shapes_points_f16_simt_t const *points,          \
                                                                   nk_size_t start, nk_size_t offset) {                \
        nk_u32_t const rows = network->rows, columns = network->columns;                                               \
        nk_size_t const arcs = (nk_size_t)rows * columns;                                                              \
        nk_size_t position = start + offset;                                                                           \
        position = position >= arcs ? position - arcs : position;                                                      \
        nk_u32_t const row = (nk_u32_t)(position / columns), column = (nk_u32_t)(position % columns);                  \
        return nk_shapes_fixed_cost_f16_##vendor##_(network, points, row, column) -                                    \
               network->fixed_tree_potentials[row] + network->fixed_tree_potentials[rows + column];                    \
    }                                                                                                                  \
                                                                                                                       \
    /* The least reduced cost of the block of @p count arcs from @p start , as the f32 pair prices                     \
     *  it. */                                                                                                         \
    NUMKONG_DEVICE void nk_shapes_price_block_f16_##vendor##_(                                                         \
        nk_shapes_network_simt_t const *network, nk_shapes_points_f16_simt_t const *points, nk_size_t start,           \
        nk_size_t count, nk_i64_t *value, nk_u32_t *index) {                                                           \
        for (nk_size_t offset = network->thread; offset < count; offset += network->team) {                            \
            nk_i64_t const reduced = nk_shapes_reduced_cost_f16_##vendor##_(network, points, start, offset);           \
            if (reduced < *value) *value = reduced, *index = (nk_u32_t)offset;                                         \
        }                                                                                                              \
    }

#pragma endregion Transport Costs

#pragma region Gromov Wasserstein

/** One Gromov-Wasserstein start's dense F64 state of a pair of f32 clouds in global memory: the
 *  plan, its gradient, a vertex's gradient and the vertex times the column distances, rows ×
 *  columns each, then the distances within each cloud. */
typedef struct {
    nk_f64_t *plan;
    nk_f64_t *gradient;
    nk_f64_t *vertex_gradient;
    nk_f64_t *products;
    nk_f64_t *row_distances;
    nk_f64_t *column_distances;
} nk_shapes_gromov_f32_simt_t;

/** Bytes of one start's dense state for clouds of up to @p largest points of either input type. */
NUMKONG_CONSTEXPR nk_size_t nk_shapes_gromov_bytes_simt_(nk_size_t largest) {
    return 6 * largest * largest * sizeof(nk_f64_t);
}

NUMKONG_DEVICE void nk_shapes_gromov_carve_f32_simt_(void *memory, nk_u32_t largest,
                                                     nk_shapes_gromov_f32_simt_t *gromov) {
    nk_f64_t *doubles = (nk_f64_t *)memory;
    nk_size_t const cells = (nk_size_t)largest * largest;
    gromov->plan = doubles, gromov->gradient = doubles + cells, gromov->vertex_gradient = doubles + 2 * cells;
    gromov->products = doubles + 3 * cells, gromov->row_distances = doubles + 4 * cells;
    gromov->column_distances = doubles + 5 * cells;
}

/** An arc's cost in the Frank-Wolfe transport: the negated gradient. */
NUMKONG_DEVICE nk_f64_t nk_shapes_gradient_cost_f32_simt_(nk_shapes_gromov_f32_simt_t const *gromov, nk_u32_t columns,
                                                          nk_u32_t row, nk_u32_t column) {
    return -gromov->gradient[(nk_size_t)row * columns + column];
}

/** The arc of @p column with the least row from @p lowest_row on, or none past its last row. */
NUMKONG_DEVICE nk_u32_t nk_shapes_column_arc_simt_(nk_shapes_network_simt_t const *network, nk_u32_t column,
                                                   nk_u32_t lowest_row) {
    nk_u32_t const no_node = 0xFFFFFFFFu;
    nk_u32_t found = no_node, found_row = no_node;
    for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc]) {
        nk_u32_t const row = network->arc_rows[arc];
        if (row >= lowest_row && row < found_row) found = arc, found_row = row;
    }
    return found;
}

/** Generates the assignment reduced costs, line search, plan scores and losses of
 *  Gromov-Wasserstein for @p vendor , @c cuda or @c rocm , each rounded as its serial twin. */
#define nk_define_shapes_gromov_simt_(vendor)                                                                         \
    /* The reduced cost of an f32 pair's assignment arc at @p row_potential , held at zero against                    \
     *  rounding, the arc costing −G when @p gromov is given and the squared distance of @p points                  \
     *  else, unfused in the association of @c nk_shapes_relax_row_f64_serial_ . */                                   \
    NUMKONG_DEVICE nk_f64_t nk_shapes_assignment_reduced_f32_##vendor##_(                                             \
        nk_shapes_gromov_f32_simt_t const *gromov, nk_shapes_points_f32_simt_t const *points,                         \
        nk_f64_t const *column_potentials, nk_u32_t columns, nk_u32_t row, nk_u32_t column, nk_f64_t row_potential) { \
        nk_f64_t const cost = gromov ? nk_shapes_gradient_cost_f32_simt_(gromov, columns, row, column)                \
                                     : nk_shapes_point_cost_f32_##vendor##_(points, row, column);                     \
        nk_f64_t const reduced = nk_f64_sub_rn_##vendor##_(nk_f64_sub_rn_##vendor##_(cost, row_potential),            \
                                                           column_potentials[column]);                                \
        return reduced > 0 ? reduced : 0;                                                                             \
    }                                                                                                                 \
                                                                                                                      \
    /* The exact line-search step of @c nk_shapes_gromov_line_search_f64_serial_ , rounded as it                      \
     *  is. */                                                                                                        \
    NUMKONG_DEVICE nk_f64_t nk_shapes_gromov_line_search_f64_##vendor##_(                                             \
        nk_f64_t vertex_score, nk_f64_t vertex_curvature, nk_f64_t plan_score) {                                      \
        nk_f64_t const slope = nk_f64_sub_rn_##vendor##_(vertex_score, plan_score);                                   \
        nk_f64_t const curvature = nk_f64_add_rn_##vendor##_(                                                         \
            nk_f64_sub_rn_##vendor##_(vertex_curvature, nk_f64_mul_rn_##vendor##_(2.0, vertex_score)), plan_score);   \
        nk_f64_t const quadratic = nk_f64_mul_rn_##vendor##_(-2.0, curvature),                                        \
                       linear = nk_f64_mul_rn_##vendor##_(-4.0, slope);                                               \
        nk_f64_t step = nk_f64_add_rn_##vendor##_(quadratic, linear) < 0 ? 1 : 0;                                     \
        if (quadratic > 0) {                                                                                          \
            step = nk_f64_div_rn_##vendor##_(-linear, nk_f64_mul_rn_##vendor##_(2.0, quadratic));                     \
            step = step < 0 ? 0 : step > 1 ? 1 : step;                                                                \
        }                                                                                                             \
        return step;                                                                                                  \
    }                                                                                                                 \
                                                                                                                      \
    /* The new ⟨G, P⟩ of @c nk_shapes_gromov_land_f64_serial_ after a step to a vertex of ⟨G, V⟩ and          \
     *  ⟨Gᵥ, V⟩ in @p scores , rounded as it is. */                                                             \
    NUMKONG_DEVICE nk_f64_t nk_shapes_gromov_mix_f64_##vendor##_(nk_f64_t plan_score, nk_f64_t const *scores,         \
                                                                 nk_f64_t keep, nk_f64_t step) {                      \
        nk_f64_t const towards = nk_f64_add_rn_##vendor##_(nk_f64_mul_rn_##vendor##_(keep, plan_score),               \
                                                           nk_f64_mul_rn_##vendor##_(step, scores[0]));               \
        nk_f64_t const away = nk_f64_add_rn_##vendor##_(nk_f64_mul_rn_##vendor##_(keep, scores[0]),                   \
                                                        nk_f64_mul_rn_##vendor##_(step, scores[1]));                  \
        return nk_f64_add_rn_##vendor##_(nk_f64_mul_rn_##vendor##_(keep, towards),                                    \
                                         nk_f64_mul_rn_##vendor##_(step, away));                                      \
    }                                                                                                                 \
                                                                                                                      \
    /* The loss of an f32 pair, both clouds' @p spreads minus twice the plan's score, as                              \
     *  @c nk_shapes_gromov_next_f64_serial_ rounds it. */                                                            \
    NUMKONG_DEVICE nk_f64_t nk_shapes_gromov_loss_f32_##vendor##_(nk_f64_t spreads, nk_f64_t plan_score) {            \
        return nk_f64_sub_rn_##vendor##_(spreads, nk_f64_mul_rn_##vendor##_(2.0, plan_score));                        \
    }

NUMKONG_DEVICE void nk_shapes_tree_potentials_gradient_f32_simt_(nk_shapes_network_simt_t *network,
                                                                 nk_shapes_potentials_f64_simt_t *potentials,
                                                                 nk_shapes_gromov_f32_simt_t const *gromov) {
    nk_u32_t const no_node = 0xFFFFFFFFu, row_nodes = network->rows, columns = network->columns;
    nk_u32_t node = 0;
    potentials->tree_potentials[0] = 0;
    for (;;) {
        if (network->tree_first_children[node] != no_node) node = network->tree_first_children[node];
        else {
            while (node && network->tree_next_siblings[node] == no_node) node = network->tree_parents[node];
            if (!node) return;
            node = network->tree_next_siblings[node];
        }
        nk_u32_t const above = network->tree_parents[node];
        if (node < row_nodes)
            potentials->tree_potentials[node] = potentials->tree_potentials[above] +
                                                nk_shapes_gradient_cost_f32_simt_(gromov, columns, node,
                                                                                  above - row_nodes);
        else
            potentials->tree_potentials[node] = potentials->tree_potentials[above] -
                                                nk_shapes_gradient_cost_f32_simt_(gromov, columns, above,
                                                                                  node - row_nodes);
    }
}

/** The reduced cost of the gradient arc @p offset past @p start, wrapping at the grid's end. */
NUMKONG_DEVICE nk_f64_t nk_shapes_reduced_cost_gradient_f32_simt_(nk_shapes_network_simt_t const *network,
                                                                  nk_shapes_potentials_f64_simt_t const *potentials,
                                                                  nk_shapes_gromov_f32_simt_t const *gromov,
                                                                  nk_size_t start, nk_size_t offset) {
    nk_u32_t const rows = network->rows, columns = network->columns;
    nk_size_t const arcs = (nk_size_t)rows * columns;
    nk_size_t position = start + offset;
    position = position >= arcs ? position - arcs : position;
    nk_u32_t const row = (nk_u32_t)(position / columns), column = (nk_u32_t)(position % columns);
    return nk_shapes_gradient_cost_f32_simt_(gromov, columns, row, column) - potentials->tree_potentials[row] +
           potentials->tree_potentials[rows + column];
}

NUMKONG_DEVICE void nk_shapes_price_block_gradient_f32_simt_(nk_shapes_network_simt_t const *network,
                                                             nk_shapes_potentials_f64_simt_t const *potentials,
                                                             nk_shapes_gromov_f32_simt_t const *gromov, nk_size_t start,
                                                             nk_size_t count, nk_f64_t *value, nk_u32_t *index) {
    for (nk_size_t offset = network->thread; offset < count; offset += network->team) {
        nk_f64_t const reduced = nk_shapes_reduced_cost_gradient_f32_simt_(network, potentials, gromov, start, offset);
        if (reduced < *value) *value = reduced, *index = (nk_u32_t)offset;
    }
}

/** One Gromov-Wasserstein start's dense state of a pair of f16 clouds, in the bytes of
 *  @c nk_shapes_gromov_bytes_simt_ : the plan's gradient Σ flow × Dx × Dy, a vertex's gradient and
 *  its sparse product by Dy as 64-bit integers, the distances within each cloud rounded to 𝐵 bits
 *  at @c distance_scale , and the dense plan in F32 for the fit. A step mixes gradients in 32-bit
 *  fractions, and the line search reads exact differences of scores in F32, as only the step comes
 *  out of it. */
typedef struct {
    nk_i64_t *gradient, *vertex_gradient, *products;
    nk_u32_t *row_distances, *column_distances;
    nk_f32_t *plan;
    nk_f32_t distance_scale;

    /** The pair's tolerance on the gap between a vertex's score and the plan's. */
    nk_f32_t gap_tolerance;
} nk_shapes_gromov_f16_simt_t;

/** Carves a start's dense state from @p memory for clouds of up to @p largest points, and moves the
 *  pair's @p tolerance onto the fixed point of distances within a @p reach . Its gradient becomes
 *  the costs of @p network . Sums over the n², m² or n × m cells of squared 𝐵-bit distances fit 62
 *  bits, and the transport over them shifts down to at most 42. */
NUMKONG_DEVICE void nk_shapes_gromov_carve_f16_simt_(void *memory, nk_u32_t largest, nk_f32_t reach, nk_f32_t tolerance,
                                                     nk_shapes_network_simt_t *network,
                                                     nk_shapes_gromov_f16_simt_t *gromov) {
    nk_size_t const capacity = (nk_size_t)largest * largest;
    nk_size_t const rows = network->rows, columns = network->columns, cells = rows * columns;
    nk_size_t const larger = rows > columns ? rows : columns;
    nk_i64_t *integers = (nk_i64_t *)memory;
    gromov->gradient = integers, gromov->vertex_gradient = integers + capacity;
    gromov->products = integers + 2 * capacity, gromov->row_distances = (nk_u32_t *)(integers + 3 * capacity);
    gromov->column_distances = gromov->row_distances + capacity;
    gromov->plan = (nk_f32_t *)(gromov->column_distances + capacity);
    int cell_bits = 1, mass_bits = 1;
    while ((larger * larger - 1) >> cell_bits) ++cell_bits;
    while ((cells - 1) >> mass_bits) ++mass_bits;
    int const distance_bits = (62 - cell_bits) / 2 < 24 ? (62 - cell_bits) / 2 : 24;
    int const solver_bits = 62 - cell_bits < 42 ? 62 - cell_bits : 42, gradient_bits = 2 * distance_bits + mass_bits;
    nk_fui32_t bits;
    bits.f = reach;
    int scale_field = 127 + distance_bits - ((int)((bits.u >> 23) & 0xFF) - 126);
    scale_field = scale_field < 1 ? 1 : scale_field > 254 ? 254 : scale_field;
    bits.u = (nk_u32_t)scale_field << 23;
    gromov->distance_scale = bits.f;
    network->gradient = gromov->gradient;
    network->gradient_shift = gradient_bits > solver_bits ? gradient_bits - solver_bits : 0;
    // A loss is ⟨G, P⟩ over (n × m)² flows of squared scales, so a unit of flow takes n × m of them
    nk_f32_t const flow_tolerance = ldexpf(tolerance * (nk_f32_t)cells,
                                           2 * (scale_field - 127) - network->gradient_shift);
    network->fixed_tolerance = (nk_i64_t)flow_tolerance;
    gromov->gap_tolerance = flow_tolerance * (nk_f32_t)cells;
}

/** @p value × @p fraction / 2³², with @p fraction at most 2³². */
NUMKONG_DEVICE nk_u64_t nk_shapes_mix_simt_(nk_u64_t value, nk_u64_t fraction) {
    return (value >> 32) * fraction + (((value & 0xFFFFFFFFull) * fraction) >> 32);
}

/** The square loss Σ Dx² / n² + Σ Dy² / m² − 2 ⟨G, P⟩ of a plan, from the cloud @p spreads and its
 *  @p plan_score , the mass dividing the mean score once rather than each cell. */
NUMKONG_DEVICE nk_f32_t nk_shapes_gromov_loss_f16_simt_(nk_shapes_network_simt_t const *network,
                                                        nk_shapes_gromov_f16_simt_t const *gromov, nk_i64_t spreads,
                                                        nk_i64_t plan_score) {
    nk_i64_t const cells = (nk_i64_t)network->rows * network->columns;
    nk_i64_t const mean_score = ((plan_score / cells) << network->gradient_shift) / cells;
    return (nk_f32_t)(spreads - 2 * mean_score) / (gromov->distance_scale * gromov->distance_scale);
}

#pragma endregion Gromov Wasserstein

#pragma region Pack

/** Whether @p x is finite, as @c nk_shapes_finite_f64_serial_ reads it from the exponent bits. */
NUMKONG_DEVICE int nk_shapes_finite_f64_simt_(nk_f64_t x) {
    return ((nk_u64_t)__double_as_longlong(x) & 0x7FF0000000000000ull) != 0x7FF0000000000000ull;
}

/** @copydoc nk_shapes_finite_f64_simt_ */
NUMKONG_DEVICE int nk_shapes_finite_f32_simt_(nk_f32_t x) { return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u; }

/** Generates the @p math_type eigenvector basis of a pack's moments and the header closing it for
 *  @p vendor , as their serial twins sort and close them, counting points in @p points_type ,
 *  over the quaternion matrix of @p suffix . */
#define nk_define_shapes_pack_basis_simt_(math_type, suffix, points_type, vendor)                                  \
    /* The eigenvector basis rows and ties, as the serial twin sorts them. */                                      \
    NUMKONG_DEVICE void nk_shapes_sorted_basis_##math_type##_##vendor##_(                                          \
        nk_##math_type##_t const *spreads, nk_##math_type##_t const *quaternion, nk_##math_type##_t tie_tolerance, \
        nk_##math_type##_t *basis, int *upper_tied, int *lower_tied) {                                             \
        nk_##math_type##_t axes[9];                                                                                \
        nk_quaternion_to_mat3x3_##math_type##_##suffix##_(quaternion, axes);                                       \
        nk_##math_type##_t eigenvalue_0 = spreads[0], eigenvalue_1 = spreads[2], eigenvalue_2 = spreads[5];        \
        int should_swap = eigenvalue_0 < eigenvalue_1;                                                             \
        for (int row = 0; row != 3; ++row)                                                                         \
            nk_conditional_negating_swap_##math_type##_simt_(should_swap, &axes[row * 3 + 0], &axes[row * 3 + 1]); \
        nk_conditional_swap_##math_type##_simt_(should_swap, &eigenvalue_0, &eigenvalue_1);                        \
        should_swap = eigenvalue_0 < eigenvalue_2;                                                                 \
        for (int row = 0; row != 3; ++row)                                                                         \
            nk_conditional_negating_swap_##math_type##_simt_(should_swap, &axes[row * 3 + 0], &axes[row * 3 + 2]); \
        nk_conditional_swap_##math_type##_simt_(should_swap, &eigenvalue_0, &eigenvalue_2);                        \
        should_swap = eigenvalue_1 < eigenvalue_2;                                                                 \
        for (int row = 0; row != 3; ++row)                                                                         \
            nk_conditional_negating_swap_##math_type##_simt_(should_swap, &axes[row * 3 + 1], &axes[row * 3 + 2]); \
        nk_conditional_swap_##math_type##_simt_(should_swap, &eigenvalue_1, &eigenvalue_2);                        \
        nk_##math_type##_t const tie = tie_tolerance * eigenvalue_0;                                               \
        *upper_tied = eigenvalue_0 - eigenvalue_1 <= tie, *lower_tied = eigenvalue_1 - eigenvalue_2 <= tie;        \
        int const first = *upper_tied ? 0 : 1;                                                                     \
        for (int row = 0; row != 3; ++row)                                                                         \
            for (int cell = 0; cell != 3; ++cell) basis[row * 3 + cell] = axes[cell * 3 + (first + row) % 3];      \
    }                                                                                                              \
                                                                                                                   \
    /* The header from the stored points' moments, as the serial twin closes it. */                                \
    NUMKONG_DEVICE void nk_shapes_finalize_pack_##math_type##_##vendor##_(                                         \
        nk_shapes_packed_header_##math_type##_t *header, nk_size_t count, nk_##math_type##_t const *centroid,      \
        nk_##math_type##_t *moments, nk_##math_type##_t max_radius) {                                              \
        nk_conditional_swap_##math_type##_simt_(moments[0] < moments[2], &moments[0], &moments[2]);                \
        nk_conditional_swap_##math_type##_simt_(moments[0] < moments[5], &moments[0], &moments[5]);                \
        nk_conditional_swap_##math_type##_simt_(moments[2] < moments[5], &moments[2], &moments[5]);                \
        header->points = (points_type)count;                                                                       \
        header->centroid[0] = centroid[0], header->centroid[1] = centroid[1], header->centroid[2] = centroid[2];   \
        header->spreads[0] = moments[0], header->spreads[1] = moments[2], header->spreads[2] = moments[5];         \
        /* A non-finite stored point leaves the spreads non-finite, and the largest radius NaN */                  \
        header->max_radius = nk_shapes_finite_##math_type##_simt_(moments[0] + moments[2] + moments[5])            \
                                 ? max_radius                                                                      \
                                 : nk_##math_type##_nan_();                                                        \
    }

/** Generates the @p math_type eigenanalysis and frame of a pack for @p vendor over its SVD and the
 *  roots of @p suffix , the sweeps stopping at @p epsilon . */
#define nk_define_shapes_pack_frame_simt_(math_type, suffix, epsilon, vendor)                                          \
    /* The Jacobi eigenanalysis of the 6 lower-triangle entries of @p matrix , stopping once its                       \
     *  off-diagonal converges, as the serial Jacobi eigenanalysis does. */                                            \
    NUMKONG_DEVICE void nk_shapes_eigenanalysis_##math_type##_##vendor##_(nk_##math_type##_t *matrix,                  \
                                                                          nk_##math_type##_t *quaternion) {            \
        quaternion[0] = 0, quaternion[1] = 0, quaternion[2] = 0, quaternion[3] = 1;                                    \
        for (int sweep = 0; sweep != 16; ++sweep) {                                                                    \
            nk_jacobi_conjugation_##math_type##_##suffix##_(0, 1, 2, matrix, matrix + 1, matrix + 2, matrix + 3,       \
                                                            matrix + 4, matrix + 5, quaternion);                       \
            nk_jacobi_conjugation_##math_type##_##suffix##_(1, 2, 0, matrix, matrix + 1, matrix + 2, matrix + 3,       \
                                                            matrix + 4, matrix + 5, quaternion);                       \
            nk_jacobi_conjugation_##math_type##_##suffix##_(2, 0, 1, matrix, matrix + 1, matrix + 2, matrix + 3,       \
                                                            matrix + 4, matrix + 5, quaternion);                       \
            nk_##math_type##_t const off_diagonal = matrix[1] * matrix[1] + matrix[3] * matrix[3] +                    \
                                                    matrix[4] * matrix[4];                                             \
            nk_##math_type##_t const diagonal = matrix[0] * matrix[0] + matrix[2] * matrix[2] + matrix[5] * matrix[5]; \
            if (off_diagonal <= epsilon * epsilon * diagonal) break;                                                   \
        }                                                                                                              \
        nk_##math_type##_t const inverse_length = nk_rsqrt_##math_type##_##suffix##_(                                  \
            nk_sum_two_products_##math_type##_##suffix##_(quaternion[0], quaternion[0], quaternion[1],                 \
                                                          quaternion[1]) +                                             \
            nk_sum_two_products_##math_type##_##suffix##_(quaternion[2], quaternion[2], quaternion[3],                 \
                                                          quaternion[3]));                                             \
        quaternion[0] *= inverse_length, quaternion[1] *= inverse_length;                                              \
        quaternion[2] *= inverse_length, quaternion[3] *= inverse_length;                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* The frame quaternion and its matrix, as the serial twin derives them. */                                        \
    NUMKONG_DEVICE void nk_shapes_frame_##math_type##_##vendor##_(                                                     \
        nk_##math_type##_t const *basis, int upper_tied, nk_##math_type##_t *frame, nk_##math_type##_t *axes) {        \
        int const first = upper_tied ? 0 : 1;                                                                          \
        for (int row = 0; row != 3; ++row)                                                                             \
            for (int cell = 0; cell != 3; ++cell) axes[cell * 3 + (first + row) % 3] = basis[row * 3 + cell];          \
        nk_##math_type##_t const trace = axes[0] + axes[4] + axes[8];                                                  \
        nk_##math_type##_t quaternion[4], divisor;                                                                     \
        if (trace > 0) {                                                                                               \
            divisor = 2 * nk_sqrt_##math_type##_##suffix##_(trace + 1);                                                \
            quaternion[0] = (axes[7] - axes[5]) / divisor, quaternion[1] = (axes[2] - axes[6]) / divisor;              \
            quaternion[2] = (axes[3] - axes[1]) / divisor, quaternion[3] = divisor / 4;                                \
        }                                                                                                              \
        else if (axes[0] > axes[4] && axes[0] > axes[8]) {                                                             \
            divisor = 2 * nk_sqrt_##math_type##_##suffix##_(1 + axes[0] - axes[4] - axes[8]);                          \
            quaternion[0] = divisor / 4, quaternion[1] = (axes[1] + axes[3]) / divisor;                                \
            quaternion[2] = (axes[2] + axes[6]) / divisor, quaternion[3] = (axes[7] - axes[5]) / divisor;              \
        }                                                                                                              \
        else if (axes[4] > axes[8]) {                                                                                  \
            divisor = 2 * nk_sqrt_##math_type##_##suffix##_(1 + axes[4] - axes[0] - axes[8]);                          \
            quaternion[0] = (axes[1] + axes[3]) / divisor, quaternion[1] = divisor / 4;                                \
            quaternion[2] = (axes[5] + axes[7]) / divisor, quaternion[3] = (axes[2] - axes[6]) / divisor;              \
        }                                                                                                              \
        else {                                                                                                         \
            divisor = 2 * nk_sqrt_##math_type##_##suffix##_(1 + axes[8] - axes[0] - axes[4]);                          \
            quaternion[0] = (axes[2] + axes[6]) / divisor, quaternion[1] = (axes[5] + axes[7]) / divisor;              \
            quaternion[2] = divisor / 4, quaternion[3] = (axes[3] - axes[1]) / divisor;                                \
        }                                                                                                              \
        nk_##math_type##_t const inverse_norm = nk_rsqrt_##math_type##_##suffix##_(                                    \
            nk_sum_two_products_##math_type##_##suffix##_(quaternion[0], quaternion[0], quaternion[1],                 \
                                                          quaternion[1]) +                                             \
            nk_sum_two_products_##math_type##_##suffix##_(quaternion[2], quaternion[2], quaternion[3],                 \
                                                          quaternion[3]));                                             \
        frame[0] = -quaternion[0] * inverse_norm, frame[1] = -quaternion[1] * inverse_norm;                            \
        frame[2] = -quaternion[2] * inverse_norm, frame[3] = quaternion[3] * inverse_norm;                             \
        nk_quaternion_to_mat3x3_##math_type##_##suffix##_(frame, axes);                                                \
    }

/** Eigenvalues within 2⁻¹⁶ of the largest tie; F16's coarser rounding widens that to 2⁻⁷. */
nk_define_shapes_settle_(f16, f32, nk_f16_to_f32_simt_, nk_sqrt_f32_simt_, nk_rsqrt_f32_simt_, 0x1p-7f, NUMKONG_DEVICE,
                         simt)

#pragma endregion Pack

#pragma region Warp Pack

/** What a normalized pack divides by, from the RMS @p radius , as
 *  @c nk_shapes_normalized_scale_f32_serial_ picks it. */
NUMKONG_DEVICE nk_f32_t nk_shapes_normalized_scale_f32_simt_(nk_f32_t radius) {
    nk_u32_t bits = __float_as_uint(radius);
    if (bits > 0x3F800000u && bits < 0x7F800000u && !(bits & 0x007FFFFFu)) ++bits;
    return bits - 1 < 0x7F800000u ? __uint_as_float(bits) : 1;
}

/** @copydoc nk_shapes_normalized_scale_f32_simt_ */
NUMKONG_DEVICE nk_f64_t nk_shapes_normalized_scale_f64_simt_(nk_f64_t radius) {
    nk_u64_t bits = (nk_u64_t)__double_as_longlong(radius);
    if (bits > 0x3FF0000000000000ull && bits < 0x7FF0000000000000ull && !(bits & 0x000FFFFFFFFFFFFFull)) ++bits;
    return bits - 1 < 0x7FF0000000000000ull ? __longlong_as_double((long long)bits) : 1;
}

/** The power of two bringing an F64 cloud's @p largest coordinate into [1, 4) for its moments, or 1
 *  up to 2²⁵⁰ and for a non-finite one, as @c nk_shapes_moments_f64_serial_ picks it. */
NUMKONG_DEVICE nk_f64_t nk_shapes_moments_prescale_f64_simt_(nk_f64_t largest) {
    nk_u64_t const exponent = (nk_u64_t)__double_as_longlong(largest) >> 52;
    if (!(largest > 0x1p250) || exponent == 2047) return 1;
    // The top binade takes 2⁻¹⁰²², the least normal power
    return __longlong_as_double((long long)((exponent == 2046 ? 1ull : 2046ull - exponent) << 52));
}

/** @copydoc nk_shapes_moments_prescale_f64_simt_ F32 holds the moments of every F16 cloud as is. */
NUMKONG_DEVICE nk_f32_t nk_shapes_moments_prescale_f32_simt_(nk_f32_t largest) {
    nk_unused_(largest);
    return 1;
}

/** Generates the pack of @p input_type points by a whole team of 32 lanes for @p vendor , @c cuda
 *  or @c rocm , after @c nk_define_shapes_pack_ of the serial backend, laying points out as it
 *  does: the moments by xor shuffles of the vendor, the frame on lane zero, the points by every
 *  lane. Also the team's sums of @p math_type values, leaving every lane the same totals, as each
 *  butterfly step adds the same two values in either order, and the broadcast of lane zero's
 *  values, bit for bit with negative zeros, named by @p input_type so each takes its own
 *  instance. A plain pack divides by the least power of two that keeps the stored points within
 *  @p limit , a normalized one by the RMS distance from the centroid. Tied eigenvalues settle
 *  through @p turn_plane and @p pick_axis , which @c nk_define_shapes_settle_ generates beside
 *  @p compute_sqrt , @p compute_eigenanalysis and @p compute_frame ; the axes come from the
 *  quaternion matrix of @p suffix . */
#define nk_define_shapes_pack_simt_(input_type, math_type, suffix, load_and_convert, convert_and_store, compute_sqrt,  \
                                    compute_eigenanalysis, compute_frame, turn_plane, pick_axis, tie_tolerance, limit, \
                                    vendor)                                                                            \
    NUMKONG_DEVICE void nk_shapes_warp_sum_##input_type##_##vendor##_(nk_##math_type##_t *values, int count) {         \
        for (unsigned offset = 16; offset; offset >>= 1)                                                               \
            for (int index = 0; index != count; ++index)                                                               \
                values[index] += nk_shuffle_xor_##math_type##_##vendor##_(values[index], offset);                      \
    }                                                                                                                  \
    NUMKONG_DEVICE nk_##math_type##_t nk_shapes_warp_max_##input_type##_##vendor##_(nk_##math_type##_t value) {        \
        for (unsigned offset = 16; offset; offset >>= 1) {                                                             \
            nk_##math_type##_t const other = nk_shuffle_xor_##math_type##_##vendor##_(value, offset);                  \
            value = other > value ? other : value;                                                                     \
        }                                                                                                              \
        return value;                                                                                                  \
    }                                                                                                                  \
    NUMKONG_DEVICE void nk_shapes_warp_broadcast_##input_type##_##vendor##_(nk_##math_type##_t *values, int count,     \
                                                                            unsigned lane) {                           \
        for (unsigned offset = 16; offset; offset >>= 1)                                                               \
            for (int index = 0; index != count; ++index) {                                                             \
                nk_##math_type##_t const other = nk_shuffle_xor_##math_type##_##vendor##_(values[index], offset);      \
                values[index] = lane & offset ? other : values[index];                                                 \
            }                                                                                                          \
    }                                                                                                                  \
    NUMKONG_DEVICE void nk_shapes_pack_##input_type##_##vendor##_(nk_##input_type##_t const *points, nk_size_t count,  \
                                                                  void *packed, int normalized) {                      \
        unsigned const lane = threadIdx.x % 32;                                                                        \
        nk_shapes_packed_header_##math_type##_t *header = (nk_shapes_packed_header_##math_type##_t *)packed;           \
        nk_u64_t *header_words = (nk_u64_t *)packed;                                                                   \
        nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_##math_type##_t),  \
                                                                     nk_shapes_alignment_k);                           \
        nk_size_t const axis_stride = nk_size_round_up_to_multiple_(count * sizeof(nk_##input_type##_t),               \
                                                                    nk_shapes_alignment_k) /                           \
                                      sizeof(nk_##input_type##_t);                                                     \
        nk_##input_type##_t *packed_x = (nk_##input_type##_t *)nk_advance_bytes_(packed, header_bytes);                \
        if (lane == 0) {                                                                                               \
            for (nk_size_t word = 0; word != header_bytes / sizeof(nk_u64_t); ++word) header_words[word] = 0;          \
            header->frame[3] = 1, header->scale = 1;                                                                   \
        }                                                                                                              \
        for (nk_size_t index = count + lane; index < axis_stride; index += 32)                                         \
            for (int axis = 0; axis != 3; ++axis) packed_x[axis * axis_stride + index] = 0;                            \
        if (!count) return;                                                                                            \
        nk_##math_type##_t x, y, z, product, sums[3] = {0, 0, 0}, covariance[6] = {0, 0, 0, 0, 0, 0}, first[3];        \
        nk_##math_type##_t differing = 0, largest = 0, moments_prescale = 1, sums_prescale = 1;                        \
        /* Only F64 clouds can overflow their own math type, so only they prescale it */                               \
        int const prescales = sizeof(nk_##input_type##_t) == sizeof(nk_f64_t);                                         \
        load_and_convert(points + 0, &first[0]), load_and_convert(points + 1, &first[1]);                              \
        load_and_convert(points + 2, &first[2]);                                                                       \
        for (nk_size_t index = lane; index < count; index += 32) {                                                     \
            load_and_convert(points + index * 3 + 0, &x), load_and_convert(points + index * 3 + 1, &y);                \
            load_and_convert(points + index * 3 + 2, &z);                                                              \
            sums[0] += x, sums[1] += y, sums[2] += z;                                                                  \
            differing += !(x == first[0] && y == first[1] && z == first[2]);                                           \
            if (!prescales) continue;                                                                                  \
            x = x < 0 ? -x : x, y = y < 0 ? -y : y, z = z < 0 ? -z : z;                                                \
            largest = x > largest ? x : largest, largest = y > largest ? y : largest;                                  \
            largest = z > largest ? z : largest;                                                                       \
        }                                                                                                              \
        nk_shapes_warp_sum_##input_type##_##vendor##_(sums, 3);                                                        \
        nk_shapes_warp_sum_##input_type##_##vendor##_(&differing, 1);                                                  \
        if (prescales) {                                                                                               \
            largest = nk_shapes_warp_max_##input_type##_##vendor##_(largest);                                          \
            moments_prescale = nk_shapes_moments_prescale_##math_type##_simt_(largest);                                \
        }                                                                                                              \
        /* Sums past the range restart over the prescaled coordinates */                                               \
        if (moments_prescale != 1 &&                                                                                   \
            !(nk_shapes_finite_##math_type##_simt_(sums[0]) && nk_shapes_finite_##math_type##_simt_(sums[1]) &&        \
              nk_shapes_finite_##math_type##_simt_(sums[2]))) {                                                        \
            sums_prescale = moments_prescale, sums[0] = 0, sums[1] = 0, sums[2] = 0;                                   \
            for (nk_size_t index = lane; index < count; index += 32) {                                                 \
                load_and_convert(points + index * 3 + 0, &x), load_and_convert(points + index * 3 + 1, &y);            \
                load_and_convert(points + index * 3 + 2, &z);                                                          \
                product = x * sums_prescale, sums[0] += product, product = y * sums_prescale, sums[1] += product;      \
                product = z * sums_prescale, sums[2] += product;                                                       \
            }                                                                                                          \
            nk_shapes_warp_sum_##input_type##_##vendor##_(sums, 3);                                                    \
        }                                                                                                              \
        nk_##math_type##_t const points_count = (nk_##math_type##_t)count;                                             \
        nk_##math_type##_t const centroid[3] = {sums[0] / points_count / sums_prescale,                                \
                                                sums[1] / points_count / sums_prescale,                                \
                                                sums[2] / points_count / sums_prescale};                               \
        for (nk_size_t index = lane; index < count; index += 32) {                                                     \
            load_and_convert(points + index * 3 + 0, &x), load_and_convert(points + index * 3 + 1, &y);                \
            load_and_convert(points + index * 3 + 2, &z);                                                              \
            x = x * moments_prescale - centroid[0] * moments_prescale;                                                 \
            y = y * moments_prescale - centroid[1] * moments_prescale;                                                 \
            z = z * moments_prescale - centroid[2] * moments_prescale;                                                 \
            product = x * x, covariance[0] += product, product = y * x, covariance[1] += product;                      \
            product = y * y, covariance[2] += product, product = z * x, covariance[3] += product;                      \
            product = z * y, covariance[4] += product, product = z * z, covariance[5] += product;                      \
        }                                                                                                              \
        nk_shapes_warp_sum_##input_type##_##vendor##_(covariance, 6);                                                  \
        for (int entry = 0; entry != 6; ++entry) covariance[entry] /= points_count;                                    \
        nk_##math_type##_t const spread = covariance[0] + covariance[2] + covariance[5];                               \
        nk_##math_type##_t frame[4] = {0, 0, 0, 1}, quaternion[4], basis[9], axes[9];                                  \
        if (lane == 0) {                                                                                               \
            int upper_tied, lower_tied;                                                                                \
            compute_eigenanalysis(covariance, quaternion);                                                             \
            nk_shapes_sorted_basis_##math_type##_##vendor##_(covariance, quaternion, tie_tolerance, basis,             \
                                                             &upper_tied, &lower_tied);                                \
            if (upper_tied && lower_tied) pick_axis(points, count, centroid, basis);                                   \
            else if (upper_tied || lower_tied) turn_plane(points, count, centroid, basis);                             \
            compute_frame(basis, upper_tied, frame, axes);                                                             \
        }                                                                                                              \
        nk_shapes_warp_broadcast_##input_type##_##vendor##_(frame, 4, lane);                                           \
        nk_##math_type##_t rotated[3], moments[6], max_norm_squared, quarter_scale = 0;                                \
        nk_##math_type##_t const radius = differing ? compute_sqrt(spread) / moments_prescale : 0;                     \
        nk_##math_type##_t scale = normalized ? nk_shapes_normalized_scale_##math_type##_simt_(radius) : 1;            \
        /* Points past the storage range pack again by the least power of two keeping them finite */                   \
        for (int attempt = 0; attempt != 2; ++attempt) {                                                               \
            /* Rescaled clouds halve points before centering, as the serial pack does */                               \
            nk_##math_type##_t prescale = scale >= 2 ? 0.5 : 1, divisor = scale * prescale;                            \
            if (!nk_shapes_finite_##math_type##_simt_(scale)) {                                                        \
                nk_##math_type##_t sum = 0;                                                                            \
                prescale = sizeof(nk_##math_type##_t) == sizeof(nk_f32_t) ? 0x1p-60 : 0x1p-600;                        \
                for (nk_size_t index = lane; index < count; index += 32) {                                             \
                    load_and_convert(points + index * 3 + 0, &x), load_and_convert(points + index * 3 + 1, &y);        \
                    load_and_convert(points + index * 3 + 2, &z);                                                      \
                    x = x * prescale - centroid[0] * prescale, y = y * prescale - centroid[1] * prescale;              \
                    z = z * prescale - centroid[2] * prescale;                                                         \
                    product = x * x, sum += product, product = y * y, sum += product, product = z * z, sum += product; \
                }                                                                                                      \
                nk_shapes_warp_sum_##input_type##_##vendor##_(&sum, 1);                                                \
                divisor = compute_sqrt(sum / points_count);                                                            \
                quarter_scale = divisor * ((nk_##math_type##_t)0.25 / prescale);                                       \
            }                                                                                                          \
            nk_quaternion_to_mat3x3_##math_type##_##suffix##_(frame, axes);                                            \
            /* F64 divides the points instead, as a huge divisor leaves the frame subnormal */                         \
            if (!prescales)                                                                                            \
                for (int cell = 0; cell != 9; ++cell) axes[cell] /= divisor;                                           \
            for (int entry = 0; entry != 6; ++entry) moments[entry] = 0;                                               \
            max_norm_squared = 0;                                                                                      \
            for (nk_size_t index = lane; index < count; index += 32) {                                                 \
                load_and_convert(points + index * 3 + 0, &x), load_and_convert(points + index * 3 + 1, &y);            \
                load_and_convert(points + index * 3 + 2, &z);                                                          \
                x = x * prescale - centroid[0] * prescale, y = y * prescale - centroid[1] * prescale;                  \
                z = z * prescale - centroid[2] * prescale;                                                             \
                if (prescales) x /= divisor, y /= divisor, z /= divisor;                                               \
                for (int axis = 0; axis != 3; ++axis) {                                                                \
                    rotated[axis] = axes[axis * 3 + 0] * x;                                                            \
                    product = axes[axis * 3 + 1] * y, rotated[axis] += product;                                        \
                    product = axes[axis * 3 + 2] * z, rotated[axis] += product;                                        \
                    convert_and_store(&rotated[axis], packed_x + axis * axis_stride + index);                          \
                    load_and_convert(packed_x + axis * axis_stride + index, &rotated[axis]);                           \
                }                                                                                                      \
                x = rotated[0], y = rotated[1], z = rotated[2];                                                        \
                nk_##math_type##_t const xx = x * x, yy = y * y, zz = z * z, norm_squared = xx + yy + zz;              \
                moments[0] += xx, moments[2] += yy, moments[5] += zz;                                                  \
                product = y * x, moments[1] += product, product = z * x, moments[3] += product;                        \
                product = z * y, moments[4] += product;                                                                \
                max_norm_squared = norm_squared > max_norm_squared ? norm_squared : max_norm_squared;                  \
            }                                                                                                          \
            nk_shapes_warp_sum_##input_type##_##vendor##_(moments, 6);                                                 \
            max_norm_squared = nk_shapes_warp_max_##input_type##_##vendor##_(max_norm_squared);                        \
            /* A NaN norm loses every comparison, so the moments tell of an overflow */                                \
            nk_##math_type##_t const trace = moments[0] + moments[2] + moments[5];                                     \
            if (normalized || !nk_shapes_finite_##math_type##_simt_(spread) ||                                         \
                (nk_shapes_finite_##math_type##_simt_(trace) &&                                                        \
                 nk_shapes_finite_##math_type##_simt_(max_norm_squared) &&                                             \
                 (!prescales || compute_sqrt(max_norm_squared) <= (limit))))                                           \
                break;                                                                                                 \
            nk_##math_type##_t const reach_prescale = prescales ? 0x1p-600 : 1;                                        \
            nk_##math_type##_t reach = 0;                                                                              \
            for (nk_size_t index = lane; index < count; index += 32) {                                                 \
                load_and_convert(points + index * 3 + 0, &x), load_and_convert(points + index * 3 + 1, &y);            \
                load_and_convert(points + index * 3 + 2, &z);                                                          \
                x = x * reach_prescale - centroid[0] * reach_prescale;                                                 \
                y = y * reach_prescale - centroid[1] * reach_prescale;                                                 \
                z = z * reach_prescale - centroid[2] * reach_prescale;                                                 \
                nk_##math_type##_t const norm_squared = x * x + y * y + z * z;                                         \
                reach = norm_squared > reach ? norm_squared : reach;                                                   \
            }                                                                                                          \
            reach = compute_sqrt(nk_shapes_warp_max_##input_type##_##vendor##_(reach));                                \
            while (reach > (limit) * reach_prescale * scale) scale *= 2;                                               \
        }                                                                                                              \
        if (lane != 0) return;                                                                                         \
        header->scale = scale, header->quarter_scale = quarter_scale;                                                  \
        for (int entry = 0; entry != 6; ++entry) moments[entry] /= points_count;                                       \
        compute_eigenanalysis(moments, quaternion);                                                                    \
        for (int component = 0; component != 4; ++component) header->frame[component] = frame[component];              \
        nk_shapes_finalize_pack_##math_type##_##vendor##_(header, count, centroid, moments,                            \
                                                          compute_sqrt(max_norm_squared));                             \
    }

#pragma endregion Warp Pack

#pragma region Chamfer and Hausdorff

/** Generates the x array of a pack of @p input_type points over its @p math_type header, with the
 *  elements from each axis to the next. */
#define nk_define_shapes_packed_axes_simt_(input_type, math_type)                                                     \
    NUMKONG_DEVICE nk_##input_type##_t const *nk_shapes_packed_axes_##input_type##_simt_(void const *packed,          \
                                                                                         nk_size_t *axis_stride) {    \
        nk_size_t const points = (nk_size_t)((nk_shapes_packed_header_##math_type##_t const *)packed)->points;        \
        nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_##math_type##_t), \
                                                                     nk_shapes_alignment_k);                          \
        *axis_stride = nk_size_round_up_to_multiple_(points * sizeof(nk_##input_type##_t), nk_shapes_alignment_k) /   \
                       sizeof(nk_##input_type##_t);                                                                   \
        return (nk_##input_type##_t const *)nk_advance_bytes_const_(packed, header_bytes);                            \
    }

nk_define_shapes_packed_axes_simt_(f32, f64)
nk_define_shapes_packed_axes_simt_(f16, f32)
nk_define_shapes_packed_axes_simt_(f64, f64)

/** Generates whether two packs of @p input_type points hold only finite points, as their largest
 *  radii tell, like @c nk_shapes_packs_finite_f64_serial_ . */
#define nk_define_shapes_packs_finite_simt_(input_type, math_type)                                               \
    NUMKONG_DEVICE int nk_shapes_packs_finite_##input_type##_simt_(void const *a_packed, void const *b_packed) { \
        return nk_shapes_finite_##math_type##_simt_(                                                             \
                   ((nk_shapes_packed_header_##math_type##_t const *)a_packed)->max_radius) &                    \
               nk_shapes_finite_##math_type##_simt_(                                                             \
                   ((nk_shapes_packed_header_##math_type##_t const *)b_packed)->max_radius);                     \
    }

nk_define_shapes_packs_finite_simt_(f32, f64)
nk_define_shapes_packs_finite_simt_(f16, f32)

/** The unit of a pack of F32 points, which its distances multiply its points by, as
 *  @c nk_shapes_unit_f64_serial_ reads it from the pack's scale. */
NUMKONG_DEVICE nk_f64_t nk_shapes_unit_f32_simt_(void const *packed) {
    nk_f64_t const scale = ((nk_shapes_packed_header_f64_t const *)packed)->scale;
    nk_u64_t const bits = (nk_u64_t)__double_as_longlong(scale);
    return bits > 0x3FF0000000000000ull && bits < 0x7FF0000000000000ull && !(bits & 0x000FFFFFFFFFFFFFull) ? scale : 1;
}

/** The unit of a pack of F16 points, as @c nk_shapes_unit_f32_serial_ reads it. */
NUMKONG_DEVICE nk_f32_t nk_shapes_unit_f16_simt_(void const *packed) {
    nk_f32_t const scale = ((nk_shapes_packed_header_f32_t const *)packed)->scale;
    nk_u32_t const bits = __float_as_uint(scale);
    return bits > 0x3F800000u && bits < 0x7F800000u && !(bits & 0x007FFFFFu) ? scale : 1;
}

/** One packed F16 coordinate in F32, exactly. Packs hold finite coordinates, so it skips the
 *  compare and select per value that @c nk_f16_to_f32_simt_ spends keeping NaN payloads. */
NUMKONG_DEVICE nk_f32_t nk_shapes_coordinate_f16_simt_(nk_f16_t const *coordinate) {
    return __half2float(__ushort_as_half(*(unsigned short const *)coordinate));
}

/** Generates a lower bound of the Hausdorff distance between two packs of @p input_type points
 *  from their headers alone: the gap between their largest radii, less 8 roundings of @p epsilon
 *  of those radii, as each is stored 3 off and the gap and the computed distance add 5. */
#define nk_define_shapes_hausdorff_bound_simt_(input_type, math_type, epsilon)                                        \
    NUMKONG_DEVICE nk_##math_type##_t nk_hausdorff_bound_packed_##input_type##_simt_(void const *a_packed,            \
                                                                                     void const *b_packed) {          \
        nk_##math_type##_t const a_radius = ((nk_shapes_packed_header_##math_type##_t const *)a_packed)->max_radius * \
                                            nk_shapes_unit_##input_type##_simt_(a_packed);                            \
        nk_##math_type##_t const b_radius = ((nk_shapes_packed_header_##math_type##_t const *)b_packed)->max_radius * \
                                            nk_shapes_unit_##input_type##_simt_(b_packed);                            \
        nk_##math_type##_t const slack = 8 * epsilon * (a_radius + b_radius);                                         \
        nk_##math_type##_t const difference = a_radius - b_radius;                                                    \
        nk_##math_type##_t const gap = (difference < 0 ? -difference : difference) - slack;                           \
        return gap > 0 ? gap : 0;                                                                                     \
    }

nk_define_shapes_hausdorff_bound_simt_(f32, f64, 0x1p-53)
nk_define_shapes_hausdorff_bound_simt_(f16, f32, 0x1p-24f)

/** Generates the nearest squares under each flip and the Chamfer and Hausdorff distances of one
 *  thread between two packs of f32 or f16 points, rounded by @p vendor , @c cuda or @c rocm . */
#define nk_define_shapes_chamfer_hausdorff_simt_(vendor)                                                              \
    /* The least squared distance from the outer point to the inner points of F32 under each of the                   \
     *  8 axis flips whose bit @p live_flips holds, widened to F64 and rounded in the serial order,                   \
     *  each times @p squared_unit , the square of the inner cloud's unit. The other flips read 0,                    \
     *  so they add nothing to a sum. */                                                                              \
    NUMKONG_DEVICE void nk_shapes_nearest_squares_f32_##vendor##_(                                                    \
        nk_f64_t outer_x, nk_f64_t outer_y, nk_f64_t outer_z, nk_f32_t const *inner_axes, nk_size_t inner_stride,     \
        nk_size_t inner_count, unsigned live_flips, nk_f64_t squared_unit, nk_f64_t *nearest) {                       \
        for (int flip = 0; flip != 8; ++flip) nearest[flip] = (live_flips >> flip) & 1 ? NUMKONG_F64_INF : 0;         \
        for (nk_size_t index = 0; index != inner_count; ++index) {                                                    \
            nk_f64_t const inner_x = inner_axes[index], inner_y = inner_axes[inner_stride + index],                   \
                           inner_z = inner_axes[2 * inner_stride + index];                                            \
            /* A flip negates an inner axis, turning its difference into a sum */                                     \
            nk_f64_t const minus_x = outer_x - inner_x, plus_x = outer_x + inner_x;                                   \
            nk_f64_t const minus_y = outer_y - inner_y, plus_y = outer_y + inner_y;                                   \
            nk_f64_t const minus_z = outer_z - inner_z, plus_z = outer_z + inner_z;                                   \
            nk_f64_t const minus_xx = nk_f64_mul_rn_##vendor##_(minus_x, minus_x),                                    \
                           plus_xx = nk_f64_mul_rn_##vendor##_(plus_x, plus_x);                                       \
            nk_f64_t const minus_yy = nk_f64_mul_rn_##vendor##_(minus_y, minus_y),                                    \
                           plus_yy = nk_f64_mul_rn_##vendor##_(plus_y, plus_y);                                       \
            nk_f64_t const minus_zz = nk_f64_mul_rn_##vendor##_(minus_z, minus_z),                                    \
                           plus_zz = nk_f64_mul_rn_##vendor##_(plus_z, plus_z);                                       \
            nk_f64_t const planar[4] = {minus_xx + minus_yy, plus_xx + minus_yy, minus_xx + plus_yy,                  \
                                        plus_xx + plus_yy};                                                           \
            for (int flip = 0; flip != 8; ++flip) {                                                                   \
                if (!((live_flips >> flip) & 1)) continue;                                                            \
                nk_f64_t const distance_squared = planar[flip & 3] + ((flip & 4) ? plus_zz : minus_zz);               \
                nearest[flip] = distance_squared < nearest[flip] ? distance_squared : nearest[flip];                  \
            }                                                                                                         \
        }                                                                                                             \
        for (int flip = 0; flip != 8; ++flip) nearest[flip] *= squared_unit;                                          \
    }                                                                                                                 \
                                                                                                                      \
    /* The least squared distance from the outer point to the inner points of F16 under each of the                   \
     *  8 axis flips whose bit @p live_flips holds, widened to F32 and rounded in the serial order,                   \
     *  each times @p squared_unit , the square of the inner cloud's unit. The other flips read 0,                    \
     *  so they add nothing to a sum. The minimum is @c fminf , one instruction where a select takes                  \
     *  two, as no square is NaN or −0. */                                                                          \
    NUMKONG_DEVICE void nk_shapes_nearest_squares_f16_##vendor##_(                                                    \
        nk_f32_t outer_x, nk_f32_t outer_y, nk_f32_t outer_z, nk_f16_t const *inner_axes, nk_size_t inner_stride,     \
        nk_size_t inner_count, unsigned live_flips, nk_f32_t squared_unit, nk_f32_t *nearest) {                       \
        for (int flip = 0; flip != 8; ++flip) nearest[flip] = (live_flips >> flip) & 1 ? NUMKONG_F32_INF : 0;         \
        for (nk_size_t index = 0; index != inner_count; ++index) {                                                    \
            nk_f32_t const inner_x = nk_shapes_coordinate_f16_simt_(inner_axes + index);                              \
            nk_f32_t const inner_y = nk_shapes_coordinate_f16_simt_(inner_axes + inner_stride + index);               \
            nk_f32_t const inner_z = nk_shapes_coordinate_f16_simt_(inner_axes + 2 * inner_stride + index);           \
            /* A flip negates an inner axis, turning its difference into a sum */                                     \
            nk_f32_t const minus_x = outer_x - inner_x, plus_x = outer_x + inner_x;                                   \
            nk_f32_t const minus_y = outer_y - inner_y, plus_y = outer_y + inner_y;                                   \
            nk_f32_t const minus_z = outer_z - inner_z, plus_z = outer_z + inner_z;                                   \
            nk_f32_t const minus_xx = nk_f32_mul_rn_##vendor##_(minus_x, minus_x),                                    \
                           plus_xx = nk_f32_mul_rn_##vendor##_(plus_x, plus_x);                                       \
            nk_f32_t const minus_yy = nk_f32_mul_rn_##vendor##_(minus_y, minus_y),                                    \
                           plus_yy = nk_f32_mul_rn_##vendor##_(plus_y, plus_y);                                       \
            nk_f32_t const minus_zz = nk_f32_mul_rn_##vendor##_(minus_z, minus_z),                                    \
                           plus_zz = nk_f32_mul_rn_##vendor##_(plus_z, plus_z);                                       \
            nk_f32_t const planar[4] = {minus_xx + minus_yy, plus_xx + minus_yy, minus_xx + plus_yy,                  \
                                        plus_xx + plus_yy};                                                           \
            for (int flip = 0; flip != 8; ++flip)                                                                     \
                if ((live_flips >> flip) & 1)                                                                         \
                    nearest[flip] = fminf(planar[flip & 3] + ((flip & 4) ? plus_zz : minus_zz), nearest[flip]);       \
        }                                                                                                             \
        for (int flip = 0; flip != 8; ++flip) nearest[flip] *= squared_unit;                                          \
    }                                                                                                                 \
                                                                                                                      \
    /* The Chamfer distance between two packs of F32 points on one thread, for clouds too small to                    \
     *  split across a warp. Distances up to @p limit are exact; past it, the thread may stop early                   \
     *  and return a lower bound that also lies past @p limit . */                                                    \
    NUMKONG_DEVICE nk_f64_t nk_chamfer_packed_f32_##vendor##_(void const *a_packed, void const *b_packed,             \
                                                              nk_f64_t limit) {                                       \
        nk_size_t const a_count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)a_packed)->points;               \
        nk_size_t const b_count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)b_packed)->points;               \
        if (!nk_shapes_packs_finite_f32_simt_(a_packed, b_packed)) return nk_f64_nan_();                              \
        if (!a_count || !b_count) return a_count == b_count ? 0 : NUMKONG_F64_INF;                                    \
        nk_size_t a_stride, b_stride;                                                                                 \
        nk_f32_t const *a_axes = nk_shapes_packed_axes_f32_simt_(a_packed, &a_stride);                                \
        nk_f32_t const *b_axes = nk_shapes_packed_axes_f32_simt_(b_packed, &b_stride);                                \
        /* Per flip, the finished directions' mean distances: F/n after one, F/n + B/m after both */                  \
        nk_f64_t means[8] = {0, 0, 0, 0, 0, 0, 0, 0};                                                                 \
        for (int direction = 0; direction != 2; ++direction) {                                                        \
            nk_f32_t const *outer_axes = direction ? b_axes : a_axes, *inner_axes = direction ? a_axes : b_axes;      \
            nk_size_t const outer_stride = direction ? b_stride : a_stride,                                           \
                            inner_stride = direction ? a_stride : b_stride;                                           \
            nk_size_t const outer_count = direction ? b_count : a_count, inner_count = direction ? a_count : b_count; \
            /* The pass runs on the inner cloud's unit, with the outer points moved onto it */                        \
            nk_f64_t const inner_unit = nk_shapes_unit_f32_simt_(direction ? a_packed : b_packed);                    \
            nk_f64_t const outer_factor = nk_shapes_unit_f32_simt_(direction ? b_packed : a_packed) / inner_unit;     \
            nk_f64_t const squared_unit = inner_unit * inner_unit;                                                    \
            nk_f64_t const count = (nk_f64_t)outer_count;                                                             \
            nk_f64_t sums[8] = {0, 0, 0, 0, 0, 0, 0, 0}, nearest[8];                                                  \
            for (nk_size_t point = 0; point != outer_count; ++point) {                                                \
                nk_shapes_nearest_squares_f32_##vendor##_(                                                            \
                    outer_axes[point] * outer_factor, outer_axes[outer_stride + point] * outer_factor,                \
                    outer_axes[2 * outer_stride + point] * outer_factor, inner_axes, inner_stride, inner_count, 0xFF, \
                    squared_unit, nearest);                                                                           \
                int exceeded = 1;                                                                                     \
                for (int flip = 0; flip != 8; ++flip) {                                                               \
                    sums[flip] += nk_f64_sqrt_rn_##vendor##_(nearest[flip]);                                          \
                    exceeded &= sums[flip] > (2 * limit - means[flip]) * count;                                       \
                }                                                                                                     \
                if (!exceeded) continue;                                                                              \
                nk_f64_t partial = NUMKONG_F64_INF;                                                                   \
                for (int flip = 0; flip != 8; ++flip) {                                                               \
                    nk_f64_t const chamfer = (means[flip] + sums[flip] / count) / 2;                                  \
                    partial = chamfer < partial ? chamfer : partial;                                                  \
                }                                                                                                     \
                if (partial > limit) return partial;                                                                  \
            }                                                                                                         \
            for (int flip = 0; flip != 8; ++flip) means[flip] += sums[flip] / count;                                  \
        }                                                                                                             \
        nk_f64_t best = means[0] / 2;                                                                                 \
        for (int flip = 1; flip != 8; ++flip) best = means[flip] / 2 < best ? means[flip] / 2 : best;                 \
        return best;                                                                                                  \
    }                                                                                                                 \
                                                                                                                      \
    /* The Chamfer distance between two packs of F16 points on one thread, for clouds too small to                    \
     *  split across a warp. Distances up to @p limit are exact; past it, the thread may stop early                   \
     *  and return a lower bound that also lies past @p limit . */                                                    \
    NUMKONG_DEVICE nk_f32_t nk_chamfer_packed_f16_##vendor##_(void const *a_packed, void const *b_packed,             \
                                                              nk_f32_t limit) {                                       \
        nk_size_t const a_count = ((nk_shapes_packed_header_f32_t const *)a_packed)->points;                          \
        nk_size_t const b_count = ((nk_shapes_packed_header_f32_t const *)b_packed)->points;                          \
        if (!nk_shapes_packs_finite_f16_simt_(a_packed, b_packed)) return nk_f32_nan_();                              \
        if (!a_count || !b_count) return a_count == b_count ? 0 : NUMKONG_F32_INF;                                    \
        nk_size_t a_stride, b_stride;                                                                                 \
        nk_f16_t const *a_axes = nk_shapes_packed_axes_f16_simt_(a_packed, &a_stride);                                \
        nk_f16_t const *b_axes = nk_shapes_packed_axes_f16_simt_(b_packed, &b_stride);                                \
        /* Per flip, the finished directions' mean distances: F/n after one, F/n + B/m after both */                  \
        nk_f32_t means[8] = {0, 0, 0, 0, 0, 0, 0, 0};                                                                 \
        for (int direction = 0; direction != 2; ++direction) {                                                        \
            nk_f16_t const *outer_axes = direction ? b_axes : a_axes, *inner_axes = direction ? a_axes : b_axes;      \
            nk_size_t const outer_stride = direction ? b_stride : a_stride,                                           \
                            inner_stride = direction ? a_stride : b_stride;                                           \
            nk_size_t const outer_count = direction ? b_count : a_count, inner_count = direction ? a_count : b_count; \
            /* The pass runs on the inner cloud's unit, with the outer points moved onto it */                        \
            nk_f32_t const inner_unit = nk_shapes_unit_f16_simt_(direction ? a_packed : b_packed);                    \
            nk_f32_t const outer_factor = nk_shapes_unit_f16_simt_(direction ? b_packed : a_packed) / inner_unit;     \
            nk_f32_t const squared_unit = inner_unit * inner_unit;                                                    \
            nk_f32_t const count = (nk_f32_t)outer_count;                                                             \
            nk_f32_t sums[8] = {0, 0, 0, 0, 0, 0, 0, 0}, nearest[8];                                                  \
            for (nk_size_t point = 0; point != outer_count; ++point) {                                                \
                nk_shapes_nearest_squares_f16_##vendor##_(                                                            \
                    nk_shapes_coordinate_f16_simt_(outer_axes + point) * outer_factor,                                \
                    nk_shapes_coordinate_f16_simt_(outer_axes + outer_stride + point) * outer_factor,                 \
                    nk_shapes_coordinate_f16_simt_(outer_axes + 2 * outer_stride + point) * outer_factor, inner_axes, \
                    inner_stride, inner_count, 0xFF, squared_unit, nearest);                                          \
                int exceeded = 1;                                                                                     \
                for (int flip = 0; flip != 8; ++flip) {                                                               \
                    sums[flip] += nk_f32_sqrt_rn_##vendor##_(nearest[flip]);                                          \
                    exceeded &= sums[flip] > (2 * limit - means[flip]) * count;                                       \
                }                                                                                                     \
                if (!exceeded) continue;                                                                              \
                nk_f32_t partial = NUMKONG_F32_INF;                                                                   \
                for (int flip = 0; flip != 8; ++flip) {                                                               \
                    nk_f32_t const chamfer = (means[flip] + sums[flip] / count) / 2;                                  \
                    partial = chamfer < partial ? chamfer : partial;                                                  \
                }                                                                                                     \
                if (partial > limit) return partial;                                                                  \
            }                                                                                                         \
            for (int flip = 0; flip != 8; ++flip) means[flip] += sums[flip] / count;                                  \
        }                                                                                                             \
        nk_f32_t best = means[0] / 2;                                                                                 \
        for (int flip = 1; flip != 8; ++flip) best = means[flip] / 2 < best ? means[flip] / 2 : best;                 \
        return best;                                                                                                  \
    }                                                                                                                 \
                                                                                                                      \
    /* The Hausdorff distance between two packs of F32 points on one thread, for clouds too small to                  \
     *  split across a warp. Distances up to @p limit are exact; past it, the thread may return                       \
     *  early, even before reading a point, with a lower bound that also lies past @p limit . A                       \
     *  square root keeps the order of its inputs, so the farthest nearest point is found among                       \
     *  squares. */                                                                                                   \
    NUMKONG_DEVICE nk_f64_t nk_hausdorff_packed_f32_##vendor##_(void const *a_packed, void const *b_packed,           \
                                                                nk_f64_t limit) {                                     \
        nk_size_t const a_count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)a_packed)->points;               \
        nk_size_t const b_count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)b_packed)->points;               \
        if (!nk_shapes_packs_finite_f32_simt_(a_packed, b_packed)) return nk_f64_nan_();                              \
        if (!a_count || !b_count) return a_count == b_count ? 0 : NUMKONG_F64_INF;                                    \
        nk_f64_t const bound = nk_hausdorff_bound_packed_f32_simt_(a_packed, b_packed);                               \
        if (bound > limit) return bound;                                                                              \
        nk_size_t a_stride, b_stride;                                                                                 \
        nk_f32_t const *a_axes = nk_shapes_packed_axes_f32_simt_(a_packed, &a_stride);                                \
        nk_f32_t const *b_axes = nk_shapes_packed_axes_f32_simt_(b_packed, &b_stride);                                \
        nk_f64_t const limit_squared = limit * limit;                                                                 \
        nk_f64_t farthest[8] = {0, 0, 0, 0, 0, 0, 0, 0}, nearest[8];                                                  \
        for (int direction = 0; direction != 2; ++direction) {                                                        \
            nk_f32_t const *outer_axes = direction ? b_axes : a_axes, *inner_axes = direction ? a_axes : b_axes;      \
            nk_size_t const outer_stride = direction ? b_stride : a_stride,                                           \
                            inner_stride = direction ? a_stride : b_stride;                                           \
            nk_size_t const outer_count = direction ? b_count : a_count, inner_count = direction ? a_count : b_count; \
            /* The pass runs on the inner cloud's unit, with the outer points moved onto it */                        \
            nk_f64_t const inner_unit = nk_shapes_unit_f32_simt_(direction ? a_packed : b_packed);                    \
            nk_f64_t const outer_factor = nk_shapes_unit_f32_simt_(direction ? b_packed : a_packed) / inner_unit;     \
            nk_f64_t const squared_unit = inner_unit * inner_unit;                                                    \
            for (nk_size_t point = 0; point != outer_count; ++point) {                                                \
                nk_shapes_nearest_squares_f32_##vendor##_(                                                            \
                    outer_axes[point] * outer_factor, outer_axes[outer_stride + point] * outer_factor,                \
                    outer_axes[2 * outer_stride + point] * outer_factor, inner_axes, inner_stride, inner_count, 0xFF, \
                    squared_unit, nearest);                                                                           \
                nk_f64_t least = NUMKONG_F64_INF;                                                                     \
                for (int flip = 0; flip != 8; ++flip) {                                                               \
                    farthest[flip] = nearest[flip] > farthest[flip] ? nearest[flip] : farthest[flip];                 \
                    least = farthest[flip] < least ? farthest[flip] : least;                                          \
                }                                                                                                     \
                if (least > limit_squared && nk_f64_sqrt_rn_##vendor##_(least) > limit)                               \
                    return nk_f64_sqrt_rn_##vendor##_(least);                                                         \
            }                                                                                                         \
        }                                                                                                             \
        nk_f64_t least = farthest[0];                                                                                 \
        for (int flip = 1; flip != 8; ++flip) least = farthest[flip] < least ? farthest[flip] : least;                \
        return nk_f64_sqrt_rn_##vendor##_(least);                                                                     \
    }                                                                                                                 \
                                                                                                                      \
    /* The Hausdorff distance between two packs of F16 points on one thread, for clouds too small to                  \
     *  split across a warp. Distances up to @p limit are exact; past it, the thread may return                       \
     *  early, even before reading a point, with a lower bound that also lies past @p limit . A                       \
     *  square root keeps the order of its inputs, so the farthest nearest point is found among                       \
     *  squares. */                                                                                                   \
    NUMKONG_DEVICE nk_f32_t nk_hausdorff_packed_f16_##vendor##_(void const *a_packed, void const *b_packed,           \
                                                                nk_f32_t limit) {                                     \
        nk_size_t const a_count = ((nk_shapes_packed_header_f32_t const *)a_packed)->points;                          \
        nk_size_t const b_count = ((nk_shapes_packed_header_f32_t const *)b_packed)->points;                          \
        if (!nk_shapes_packs_finite_f16_simt_(a_packed, b_packed)) return nk_f32_nan_();                              \
        if (!a_count || !b_count) return a_count == b_count ? 0 : NUMKONG_F32_INF;                                    \
        nk_f32_t const bound = nk_hausdorff_bound_packed_f16_simt_(a_packed, b_packed);                               \
        if (bound > limit) return bound;                                                                              \
        nk_size_t a_stride, b_stride;                                                                                 \
        nk_f16_t const *a_axes = nk_shapes_packed_axes_f16_simt_(a_packed, &a_stride);                                \
        nk_f16_t const *b_axes = nk_shapes_packed_axes_f16_simt_(b_packed, &b_stride);                                \
        nk_f32_t const limit_squared = limit * limit;                                                                 \
        nk_f32_t farthest[8] = {0, 0, 0, 0, 0, 0, 0, 0}, nearest[8];                                                  \
        for (int direction = 0; direction != 2; ++direction) {                                                        \
            nk_f16_t const *outer_axes = direction ? b_axes : a_axes, *inner_axes = direction ? a_axes : b_axes;      \
            nk_size_t const outer_stride = direction ? b_stride : a_stride,                                           \
                            inner_stride = direction ? a_stride : b_stride;                                           \
            nk_size_t const outer_count = direction ? b_count : a_count, inner_count = direction ? a_count : b_count; \
            /* The pass runs on the inner cloud's unit, with the outer points moved onto it */                        \
            nk_f32_t const inner_unit = nk_shapes_unit_f16_simt_(direction ? a_packed : b_packed);                    \
            nk_f32_t const outer_factor = nk_shapes_unit_f16_simt_(direction ? b_packed : a_packed) / inner_unit;     \
            nk_f32_t const squared_unit = inner_unit * inner_unit;                                                    \
            for (nk_size_t point = 0; point != outer_count; ++point) {                                                \
                nk_shapes_nearest_squares_f16_##vendor##_(                                                            \
                    nk_shapes_coordinate_f16_simt_(outer_axes + point) * outer_factor,                                \
                    nk_shapes_coordinate_f16_simt_(outer_axes + outer_stride + point) * outer_factor,                 \
                    nk_shapes_coordinate_f16_simt_(outer_axes + 2 * outer_stride + point) * outer_factor, inner_axes, \
                    inner_stride, inner_count, 0xFF, squared_unit, nearest);                                          \
                nk_f32_t least = NUMKONG_F32_INF;                                                                     \
                for (int flip = 0; flip != 8; ++flip) {                                                               \
                    farthest[flip] = nearest[flip] > farthest[flip] ? nearest[flip] : farthest[flip];                 \
                    least = farthest[flip] < least ? farthest[flip] : least;                                          \
                }                                                                                                     \
                if (least > limit_squared && nk_f32_sqrt_rn_##vendor##_(least) > limit)                               \
                    return nk_f32_sqrt_rn_##vendor##_(least);                                                         \
            }                                                                                                         \
        }                                                                                                             \
        nk_f32_t least = farthest[0];                                                                                 \
        for (int flip = 1; flip != 8; ++flip) least = farthest[flip] < least ? farthest[flip] : least;                \
        return nk_f32_sqrt_rn_##vendor##_(least);                                                                     \
    }

#pragma endregion Chamfer and Hausdorff

#pragma region Transport Schedules

enum {

    /** Pairs the Wasserstein-Procrustes workspace keeps in flight, enough for every multiprocessor
     *  many times over. */
    nk_shapes_pair_slots_simt_k = 16384,

    /** Pairs times points the Gromov-Wasserstein workspace keeps in flight, between 16 and 4096
     *  pairs, so its bytes grow with the clouds it was sized for and give that bound back. */
    nk_gromov_pair_points_simt_k = 131072,

    /** Doubles of a flip's or start's record: its least cost or loss, then its rotation's 9. */
    nk_shapes_record_simt_k = 10,

    /** Offset of a slot's 8 flip records, after its counters of flips and of starts done. */
    nk_shapes_slot_records_simt_k = 8,

    /** Offset of a slot's 3 start records. */
    nk_shapes_slot_starts_simt_k = 8 + 8 * nk_shapes_record_simt_k * 8,

    /** Offset of a Gromov-Wasserstein slot's flip plans. */
    nk_shapes_slot_plans_simt_k = nk_shapes_slot_starts_simt_k + 3 * nk_shapes_record_simt_k * 8,

    /** Most classes of cloud sizes a Wasserstein-Procrustes chunk sorts its pairs into, up to
     *  98,304 points. */
    nk_shapes_classes_simt_k = 24,

    /** Bytes the workspace spends on teams' states in global memory, for clouds past one block. */
    nk_shapes_team_budget_simt_k = 256 << 20,

    /** Most teams' states the workspace keeps, enough for every resident block. */
    nk_shapes_teams_simt_k = 1024,
};

/** One transport launch: the packs, the outputs, the pair slots of the workspace, a slot's layout,
 *  and the pairs it walks, from @c pair_begin on. Gromov-Wasserstein slots add each flip's best
 *  plan at @c plans_offset , then the dense state of each start, @c gromov_stride bytes apart from
 *  @c gromov_offset on. A Wasserstein-Procrustes launch solves the @c class_count pairs listed at
 *  @c class_slots , whose larger clouds hold at most @c class_ceiling points, which sizes its
 *  state. Every launch records a pair whose row cloud is above @c row_points or column cloud above
 *  @c column_points as unsolvable. Without a list, a launch takes every pair of its chunk. With
 *  @c team_states , teams of blocks keep their state in global memory, @c team_stride bytes apart,
 *  at most @c teams of them. Without, one-warp blocks take the @c items items from the @c queue
 *  word, the classes up to @c class_count largest first, each block keeping its state at
 *  @c warp_scratch , @c warp_stride bytes per block, or in shared memory for a zero stride. */
typedef struct {
    nk_shapes_packs_t a_packed;
    nk_shapes_packs_t b_packed;
    void *results;
    nk_f32_t *rotations;
    nk_size_t rows, columns, results_stride;
    nk_size_t pair_begin, pairs;
    unsigned char *slots;
    nk_size_t slot_stride, plans_offset, gromov_offset, gromov_stride;
    nk_u32_t *class_counts;
    nk_u32_t const *class_count, *class_slots;
    nk_u32_t class_ceiling, row_points, column_points;
    int gromov;
    unsigned char *team_states;
    nk_size_t team_stride, teams;
    unsigned char *warp_scratch;
    nk_size_t warp_stride, items;
    nk_u32_t *queue;
} nk_shapes_transport_schedule_simt_t;

/** The blocks solving one item at a time, from @c first on, @c count teams apart: one block over
 *  shared memory, or @c blocks blocks over the state at @c region , this one of @c rank . */
typedef struct {
    nk_size_t first, count;
    unsigned blocks, rank;
    unsigned char *region;
} nk_shapes_team_simt_t;

/** Bytes of a Wasserstein-Procrustes pair slot: two counters and 8 flip records. */
NUMKONG_INLINE nk_size_t nk_shapes_slot_bytes_simt_(void) { return nk_shapes_slot_starts_simt_k; }

/** Bytes of a team's meeting place and state in global memory for clouds of up to @p largest
 *  points of @p point_bytes per coordinate. */
NUMKONG_INLINE nk_size_t nk_shapes_team_stride_simt_(nk_size_t largest, nk_size_t point_bytes) {
    return nk_size_round_up_to_multiple_(
        nk_shapes_meeting_bytes_simt_k + nk_shapes_state_bytes_simt_(largest, largest, point_bytes), 256);
}

/** Teams' states a workspace keeps for clouds of up to @p largest points. */
NUMKONG_INLINE nk_size_t nk_shapes_teams_simt_(nk_size_t largest, nk_size_t point_bytes) {
    nk_size_t const teams = (nk_size_t)nk_shapes_team_budget_simt_k / nk_shapes_team_stride_simt_(largest, point_bytes);
    return teams < 1 ? 1 : teams > nk_shapes_teams_simt_k ? nk_shapes_teams_simt_k : teams;
}

/** Bytes of a Wasserstein-Procrustes workspace of @p slots pair slots for clouds of up to
 *  @p largest points: the class counts, the queue word and a spare that keeps the slots 8-byte
 *  aligned, a list of slots per class, the slots, then the teams' states, which one-warp blocks
 *  reuse as their warp slots. The teams take the whole budget their count is cut to, so the bytes
 *  never shrink for a larger cloud. */
NUMKONG_INLINE nk_size_t nk_shapes_workspace_bytes_simt_(nk_size_t slots, nk_size_t largest, nk_size_t point_bytes) {
    nk_size_t const team_stride = nk_shapes_team_stride_simt_(largest, point_bytes);
    nk_size_t const all_teams = team_stride * nk_shapes_teams_simt_k;
    nk_size_t const team_bytes = all_teams < (nk_size_t)nk_shapes_team_budget_simt_k ? all_teams
                                                                                     : nk_shapes_team_budget_simt_k;
    return (nk_shapes_classes_simt_k * (1 + slots) + 2) * sizeof(nk_u32_t) + slots * nk_shapes_slot_bytes_simt_() +
           (team_bytes > team_stride ? team_bytes : team_stride);
}

/** The largest cloud of class @p class_index : 32, 48, 64, 96, 128 and on, two per doubling. */
NUMKONG_CONSTEXPR nk_u32_t nk_shapes_class_ceiling_simt_(nk_u32_t class_index) {
    return (32u << (class_index / 2)) + ((class_index & 1u) ? (16u << (class_index / 2)) : 0u);
}

/** Offset of a Gromov-Wasserstein slot's dense state, after the 8 flips' plans of up to
 *  2 × @p largest arcs each. */
NUMKONG_INLINE nk_size_t nk_gromov_dense_offset_simt_(nk_size_t largest) {
    return nk_size_round_up_to_multiple_(nk_shapes_slot_plans_simt_k + 8 * 3 * 2 * largest * sizeof(nk_u32_t), 128);
}

/** Bytes of a Gromov-Wasserstein pair slot for clouds of up to @p largest points: the records, the
 *  plans, and the 3 starts' dense state, padded so the slots end where the teams' states start. */
NUMKONG_INLINE nk_size_t nk_gromov_slot_bytes_simt_(nk_size_t largest) {
    return nk_size_round_up_to_multiple_(
        nk_gromov_dense_offset_simt_(largest) + 3 * nk_shapes_gromov_bytes_simt_(largest), 256);
}

/** Pair slots of a Gromov-Wasserstein workspace for clouds of up to @p largest points. */
NUMKONG_INLINE nk_size_t nk_gromov_slots_simt_(nk_size_t largest) {
    nk_size_t const slots = nk_gromov_pair_points_simt_k / (largest ? largest : 1);
    return slots < 16 ? 16 : slots > 4096 ? 4096 : slots;
}

/** Bytes of a Gromov-Wasserstein workspace of @p slots pair slots for clouds of up to @p largest
 *  points of @p point_bytes per coordinate: the slots, then the teams, which one-warp blocks reuse
 *  as their warp slots, and last the queue word those blocks take their items from. */
NUMKONG_INLINE nk_size_t nk_gromov_workspace_bytes_simt_(nk_size_t slots, nk_size_t largest, nk_size_t point_bytes) {
    return slots * nk_gromov_slot_bytes_simt_(largest) +
           nk_shapes_teams_simt_(largest, point_bytes) * nk_shapes_team_stride_simt_(largest, point_bytes) +
           sizeof(nk_u32_t);
}

/** Generates whether the column pack of an @p input_type pair goes first in the canonical order of
 *  @c nk_shapes_column_first_f32_serial_ : by points, spreads, radius and then bytes. */
#define nk_define_shapes_column_first_simt_(input_type, math_type)                                                    \
    NUMKONG_DEVICE int nk_shapes_column_first_##input_type##_simt_(void const *row_packed,                            \
                                                                   void const *column_packed) {                       \
        nk_shapes_packed_header_##math_type##_t const *row_header =                                                   \
            (nk_shapes_packed_header_##math_type##_t const *)row_packed;                                              \
        nk_shapes_packed_header_##math_type##_t const *column_header =                                                \
            (nk_shapes_packed_header_##math_type##_t const *)column_packed;                                           \
        if (row_header->points != column_header->points) return column_header->points < row_header->points;           \
        for (int axis = 0; axis != 3; ++axis)                                                                         \
            if (row_header->spreads[axis] != column_header->spreads[axis])                                            \
                return column_header->spreads[axis] < row_header->spreads[axis];                                      \
        if (row_header->max_radius != column_header->max_radius)                                                      \
            return column_header->max_radius < row_header->max_radius;                                                \
        nk_size_t const header_bytes = nk_size_round_up_to_multiple_(sizeof(nk_shapes_packed_header_##math_type##_t), \
                                                                     nk_shapes_alignment_k);                          \
        nk_size_t const axis_bytes = nk_size_round_up_to_multiple_(row_header->points * sizeof(nk_##input_type##_t),  \
                                                                   nk_shapes_alignment_k);                            \
        nk_size_t const points_bytes = row_header->points * sizeof(nk_##input_type##_t);                              \
        nk_u8_t const *row_bytes = (nk_u8_t const *)row_packed + header_bytes;                                        \
        nk_u8_t const *column_bytes = (nk_u8_t const *)column_packed + header_bytes;                                  \
        for (nk_size_t axis_offset = 0; axis_offset != 3 * axis_bytes; axis_offset += axis_bytes)                     \
            for (nk_size_t byte_index = axis_offset; byte_index != axis_offset + points_bytes; ++byte_index)          \
                if (row_bytes[byte_index] != column_bytes[byte_index])                                                \
                    return column_bytes[byte_index] < row_bytes[byte_index];                                          \
        return column_header->scale < row_header->scale;                                                              \
    }

nk_define_shapes_column_first_simt_(f32, f64)
nk_define_shapes_column_first_simt_(f16, f32)

/** Generates the @p math_type rotation 𝑄ₐᵀ × inner × 𝑄ᵦ of @c nk_shapes_rotation_f64_serial_ for
 *  @p vendor , taking the column cloud onto the row cloud. Each product goes through @p multiply ,
 *  which rounds it on its own for f64, as the serial twin does, and lets f32 fuse it, over the
 *  quaternion matrix of @p suffix . */
#define nk_define_shapes_rotation_simt_(math_type, suffix, multiply, vendor)                                          \
    NUMKONG_DEVICE void nk_shapes_rotation_##math_type##_##vendor##_(                                                 \
        nk_##math_type##_t const *row_frame, nk_##math_type##_t const *inner, nk_##math_type##_t const *column_frame, \
        nk_##math_type##_t *rotation) {                                                                               \
        nk_##math_type##_t row_axes[9], column_axes[9], inner_column[9];                                              \
        nk_quaternion_to_mat3x3_##math_type##_##suffix##_(row_frame, row_axes);                                       \
        nk_quaternion_to_mat3x3_##math_type##_##suffix##_(column_frame, column_axes);                                 \
        for (int row = 0; row != 3; ++row)                                                                            \
            for (int column = 0; column != 3; ++column)                                                               \
                inner_column[row * 3 + column] = multiply(inner[row * 3], column_axes[column]) +                      \
                                                 multiply(inner[row * 3 + 1], column_axes[3 + column]) +              \
                                                 multiply(inner[row * 3 + 2], column_axes[6 + column]);               \
        for (int row = 0; row != 3; ++row)                                                                            \
            for (int column = 0; column != 3; ++column)                                                               \
                rotation[row * 3 + column] = multiply(row_axes[row], inner_column[column]) +                          \
                                             multiply(row_axes[3 + row], inner_column[3 + column]) +                  \
                                             multiply(row_axes[6 + row], inner_column[6 + column]);                   \
    }

/** Whether a pair with @p rows and @p columns points, its sides @p swapped , is above the launch's
 *  largest cloud or either side's bound. */
NUMKONG_DEVICE int nk_shapes_pair_oversize_simt_(nk_shapes_transport_schedule_simt_t const *schedule, nk_u32_t rows,
                                                 nk_u32_t columns, int swapped) {
    return (rows > columns ? rows : columns) > schedule->class_ceiling ||
           (swapped ? columns : rows) > schedule->row_points || (swapped ? rows : columns) > schedule->column_points;
}

/** This block's team for a launch of @p items items: itself alone without team states, else as
 *  many blocks per item as the grid spares, up to 16, which every block derives alike. Tells
 *  whether the block has a team, as the grid's last blocks may not fill one. */
NUMKONG_DEVICE int nk_shapes_find_team_simt_(nk_shapes_transport_schedule_simt_t const *schedule, nk_size_t items,
                                             nk_shapes_team_simt_t *team) {
    team->first = blockIdx.x, team->count = gridDim.x, team->blocks = 1, team->rank = 0;
    team->region = NUMKONG_NULL;
    if (!schedule->team_states) return 1;
    nk_size_t const spare = gridDim.x / (items ? items : 1);
    team->blocks = spare >= nk_shapes_team_blocks_simt_k ? nk_shapes_team_blocks_simt_k : spare ? (unsigned)spare : 1;
    team->count = gridDim.x / team->blocks;
    team->count = team->count < schedule->teams ? team->count : schedule->teams;
    team->first = blockIdx.x / team->blocks, team->rank = blockIdx.x % team->blocks;
    team->region = schedule->team_states + team->first * schedule->team_stride;
    return team->first < team->count;
}

/** Carves a team's network over the pair's own clouds, as the warp entries carve theirs, the
 *  block's scratch at @p shared and the state at @p state , and joins the team's blocks. */
NUMKONG_DEVICE void nk_shapes_team_carve_simt_(nk_shapes_team_simt_t const *team, void *shared, void *state,
                                               nk_u32_t rows, nk_u32_t columns, nk_size_t point_bytes,
                                               nk_shapes_network_simt_t *network) {
    nk_shapes_network_carve_simt_(shared, state, rows, columns, rows, columns, point_bytes, network);
    if (team->blocks != 1) nk_shapes_network_join_simt_(network, team->region, team->blocks, team->rank);
}

/** Lists each pair of the chunk under the class of its larger cloud, the last class taking every
 *  cloud above both sides' bounds. */
NUMKONG_DEVICE void nk_shapes_classify_simt_(nk_shapes_transport_schedule_simt_t const *schedule, nk_size_t slot_index,
                                             nk_u32_t largest) {
    nk_u32_t const bound = schedule->row_points > schedule->column_points ? schedule->row_points
                                                                          : schedule->column_points;
    nk_u32_t class_index = 0;
    while (nk_shapes_class_ceiling_simt_(class_index) < largest && nk_shapes_class_ceiling_simt_(class_index) < bound &&
           class_index + 1 != nk_shapes_classes_simt_k)
        ++class_index;
    nk_u32_t const position = atomicAdd(&schedule->class_counts[class_index], 1u);
    // The classifying launch fills the lists every solving launch then reads through `class_slots`.
    nk_u32_t *const lists = (nk_u32_t *)schedule->class_slots;
    lists[class_index * schedule->pairs + position] = (nk_u32_t)slot_index;
}

/** The slot of a queue launch's @p position th pair, walking the class lists from @c class_count
 *  down so the largest clouds start first, or every pair of the chunk in turn without lists. Past
 *  the last pair, @c pairs . */
NUMKONG_DEVICE nk_size_t nk_shapes_item_slot_simt_(nk_shapes_transport_schedule_simt_t const *schedule,
                                                   nk_size_t position) {
    if (!schedule->class_slots) return position < schedule->pairs ? position : schedule->pairs;
    for (nk_size_t class_index = (nk_size_t)(schedule->class_count - schedule->class_counts) + 1; class_index--;) {
        nk_size_t const count = schedule->class_counts[class_index];
        if (position < count) return schedule->class_slots[class_index * schedule->pairs + position];
        position -= count;
    }
    return schedule->pairs;
}

#pragma endregion Transport Schedules

#pragma region Transport Walks

/** Generates the finish of an @p input_type pair over @p math_type records and the root
 *  @p compute_sqrt for @p vendor : it picks the pair's best flip in the serial order from its
 *  8 records, and writes its distance and rotation, on one thread of the pair's last block. */
#define nk_define_shapes_wassersteinprocrustes_finalize_simt_(input_type, math_type, compute_sqrt, vendor)             \
    NUMKONG_DEVICE void nk_wassersteinprocrustes_finalize_##input_type##_##vendor##_(                                  \
        nk_shapes_transport_schedule_simt_t const *schedule, nk_size_t pair,                                           \
        nk_##math_type##_t const volatile *records) {                                                                  \
        nk_size_t const row = pair / schedule->columns, column = pair % schedule->columns;                             \
        void const *a = nk_shapes_pack_simt_(schedule->a_packed, row),                                                 \
                   *b = nk_shapes_pack_simt_(schedule->b_packed, column);                                              \
        int const swapped = nk_shapes_column_first_##input_type##_simt_(a, b);                                         \
        nk_shapes_packed_header_##math_type##_t const *row_header =                                                    \
            (nk_shapes_packed_header_##math_type##_t const *)(swapped ? b : a);                                        \
        nk_shapes_packed_header_##math_type##_t const *column_header =                                                 \
            (nk_shapes_packed_header_##math_type##_t const *)(swapped ? a : b);                                        \
        int best_flip = 0;                                                                                             \
        for (int flip = 1; flip != 8; ++flip)                                                                          \
            if (records[flip * nk_shapes_record_simt_k] < records[best_flip * nk_shapes_record_simt_k])                \
                best_flip = flip;                                                                                      \
        nk_##math_type##_t const best = records[best_flip * nk_shapes_record_simt_k];                                  \
        nk_##math_type##_t *results_row = (nk_##math_type##_t *)nk_advance_bytes_(schedule->results,                   \
                                                                                  row * schedule->results_stride);     \
        int const empty = !row_header->points || !column_header->points;                                               \
        /* A pair over the launch's largest cloud records NaN, which the root would make zero */                       \
        int const finite = nk_shapes_packs_finite_##input_type##_simt_(a, b);                                          \
        results_row[column] = !finite ? nk_##math_type##_nan_()                                                        \
                              : empty || !nk_shapes_finite_##math_type##_simt_(best)                                   \
                                  ? best                                                                               \
                                  : nk_shapes_unit_##input_type##_simt_(column_header) * compute_sqrt(best);           \
        if (!schedule->rotations) return;                                                                              \
        nk_##math_type##_t inner[9], pair_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                   \
        for (int cell = 0; cell != 9; ++cell) inner[cell] = records[best_flip * nk_shapes_record_simt_k + 1 + cell];   \
        if (!empty)                                                                                                    \
            nk_shapes_rotation_##math_type##_##vendor##_(row_header->frame, inner, column_header->frame,               \
                                                         pair_rotation);                                               \
        nk_f32_t *output = schedule->rotations + pair * 9;                                                             \
        for (int cell = 0; cell != 9; ++cell)                                                                          \
            output[cell] = finite ? (nk_f32_t)pair_rotation[swapped ? cell % 3 * 3 + cell / 3 : cell] : nk_f32_nan_(); \
    }

/** Generates the records of an @p input_type pair's flips and starts, @p math_type each, and the
 *  flip a start of Gromov-Wasserstein begins from, with costs below @p infinity . */
#define nk_define_shapes_records_simt_(input_type, math_type, infinity)                                             \
    /* Stores the record of the @p index th of a slot's @p count flips or starts at @p offset ,                     \
     *  and tells whether it was the last of them to arrive, which then resets its @p counter . */                  \
    NUMKONG_DEVICE void nk_shapes_record_##input_type##_simt_(nk_byte_t *slot, nk_size_t offset, nk_u32_t *counter, \
                                                              int index, unsigned count, nk_##math_type##_t cost,   \
                                                              nk_##math_type##_t const *rotation, int *last) {      \
        if (threadIdx.x == 0) {                                                                                     \
            nk_##math_type##_t *record = (nk_##math_type##_t *)(slot + offset) + index * nk_shapes_record_simt_k;   \
            record[0] = cost;                                                                                       \
            for (int cell = 0; cell != 9; ++cell) record[1 + cell] = rotation[cell];                                \
            __threadfence();                                                                                        \
            *last = atomicAdd(counter, 1u) == count - 1;                                                            \
            if (*last) __threadfence(), *counter = 0;                                                               \
        }                                                                                                           \
        __syncthreads();                                                                                            \
    }                                                                                                               \
                                                                                                                    \
    /* The flip whose plan starts @p start , the best proper flip for 0 and mirrored for 1, the                     \
     *  first of equal ones as the serial solver keeps it, and the first of its kind when no cost                   \
     *  is below @p infinity . */                                                                                   \
    NUMKONG_DEVICE int nk_gromov_start_flip_##input_type##_simt_(nk_##math_type##_t const *records, int start) {    \
        int best = start;                                                                                           \
        nk_##math_type##_t best_cost = infinity;                                                                    \
        for (int flip = 0; flip != 8; ++flip) {                                                                     \
            int const mirrored = ((flip & 1) + ((flip >> 1) & 1) + ((flip >> 2) & 1)) & 1;                          \
            if (mirrored != start || !(records[flip * nk_shapes_record_simt_k] < best_cost)) continue;              \
            best = flip, best_cost = records[flip * nk_shapes_record_simt_k];                                       \
        }                                                                                                           \
        return best;                                                                                                \
    }

nk_define_shapes_records_simt_(f32, f64, NUMKONG_F64_INF)
nk_define_shapes_records_simt_(f16, f32, NUMKONG_F32_INF)

#pragma endregion Transport Walks

#pragma region Warp Transport

/** Bytes of scratch a warp takes for Wasserstein-Procrustes between two packs of @p input_type
 *  points, @p points at most in either: its transport network and the two point arrays. */
NUMKONG_CONSTEXPR nk_size_t nk_wassersteinprocrustes_warp_scratch_bytes_f16_simt_(nk_size_t points) {
    return nk_size_round_up_to_multiple_(nk_shapes_state_bytes_simt_(points, points, sizeof(nk_f32_t)),
                                         sizeof(nk_i64_t));
}

NUMKONG_CONSTEXPR nk_size_t nk_wassersteinprocrustes_warp_scratch_bytes_f32_simt_(nk_size_t points) {
    return nk_size_round_up_to_multiple_(nk_shapes_state_bytes_simt_(points, points, sizeof(nk_f64_t)),
                                         sizeof(nk_f64_t));
}

/** Bytes of scratch a warp takes for Gromov-Wasserstein between two packs of up to @p points
 *  points: the Wasserstein-Procrustes state, the best proper and mirrored plans and the plan of the
 *  flip in flight, then one start's dense matrices. */
NUMKONG_CONSTEXPR nk_size_t nk_gromovwassersteins_warp_scratch_bytes_f16_simt_(nk_size_t points) {
    return nk_wassersteinprocrustes_warp_scratch_bytes_f16_simt_(points) +
           nk_size_round_up_to_multiple_(3 * 3 * 2 * points * sizeof(nk_u32_t), sizeof(nk_i64_t)) +
           nk_shapes_gromov_bytes_simt_(points);
}

NUMKONG_CONSTEXPR nk_size_t nk_gromovwassersteins_warp_scratch_bytes_f32_simt_(nk_size_t points) {
    return nk_wassersteinprocrustes_warp_scratch_bytes_f32_simt_(points) +
           nk_size_round_up_to_multiple_(3 * 3 * 2 * points * sizeof(nk_u32_t), sizeof(nk_f64_t)) +
           nk_shapes_gromov_bytes_simt_(points);
}

/** Bytes of the records the warps of a block share when the Wasserstein-Procrustes walker entry
 *  runs on several of them: a cost and rotation per flip of an F16 pair. */
NUMKONG_CONSTEXPR nk_size_t nk_wassersteinprocrustes_warp_records_bytes_f16_simt_(void) {
    return 8 * nk_shapes_record_simt_k * sizeof(nk_f32_t);
}

NUMKONG_CONSTEXPR nk_size_t nk_wassersteinprocrustes_warp_records_bytes_f32_simt_(void) {
    return 8 * nk_shapes_record_simt_k * sizeof(nk_f64_t);
}

/** Bytes of the records the warps of a block share for the Gromov-Wasserstein walker entry: the 8
 *  flips', then a loss and fit per start of an F16 pair. */
NUMKONG_CONSTEXPR nk_size_t nk_gromovwassersteins_warp_records_bytes_f16_simt_(void) {
    return (8 + 3) * nk_shapes_record_simt_k * sizeof(nk_f32_t);
}

NUMKONG_CONSTEXPR nk_size_t nk_gromovwassersteins_warp_records_bytes_f32_simt_(void) {
    return (8 + 3) * nk_shapes_record_simt_k * sizeof(nk_f64_t);
}

#pragma endregion Warp Transport

#pragma region Chamfer and Hausdorff Schedules

enum {

    /** Threads of a Chamfer or Hausdorff block: one team of the warp bodies, a pair per block. */
    nk_shapes_lanes_simt_k = 32,

    /** Threads of a block scoring one transport pair on the walker entry, a warp per flip. */
    nk_shapes_pair_threads_simt_k = 8 * nk_shapes_lanes_simt_k,
};

/** One Chamfer, Hausdorff or RMSD launch: the packs, the outputs in the kind's dtype, and the limit
 *  in F32, rounded up from an F64 one so every distance within the caller's limit stays exact. */
typedef struct {
    nk_shapes_packs_t a_packed;
    nk_shapes_packs_t b_packed;
    void *results;
    nk_f32_t *rotations;
    nk_size_t rows, columns, results_stride;
    nk_f32_t limit;
} nk_shapes_schedule_simt_t;

/** The clouds of @p packs from @p begin on. */
NUMKONG_INLINE nk_shapes_packs_t nk_shapes_packs_from_simt_(nk_shapes_packs_t packs, nk_size_t begin) {
    packs.begin += begin;
    return packs;
}

/** The slot of @p cloud in a device block of @p clouds , with its first point and count. */
NUMKONG_DEVICE nk_byte_t *nk_shapes_pack_slot_simt_(nk_byte_t *packed_device, nk_size_t clouds, nk_size_t cloud,
                                                    nk_size_t *first, nk_size_t *count) {
    nk_u64_t const *table = (nk_u64_t const *)packed_device;
    nk_u32_t const *firsts = (nk_u32_t const *)(packed_device + clouds * sizeof(nk_u64_t));
    *first = firsts[cloud], *count = firsts[cloud + 1] - firsts[cloud];
    return packed_device + table[cloud];
}

/** Copies the header of @p pack into pose @p cloud of @p poses on lane zero, which wrote it, and
 *  zeroes the padding past the poses for the last of @p clouds . */
NUMKONG_DEVICE void nk_shapes_keep_pose_simt_(nk_byte_t *poses, nk_size_t cloud, nk_size_t clouds,
                                              nk_byte_t const *pack, nk_size_t pose_bytes) {
    if (threadIdx.x % nk_shapes_lanes_simt_k) return;
    nk_u32_t const *source = (nk_u32_t const *)pack;
    nk_u32_t *target = (nk_u32_t *)(poses + cloud * pose_bytes);
    for (nk_size_t word = 0; word != pose_bytes / sizeof(nk_u32_t); ++word) target[word] = source[word];
    if (cloud + 1 != clouds) return;
    for (nk_size_t byte = clouds * pose_bytes;
         byte != nk_size_round_up_to_multiple_(clouds * pose_bytes, nk_default_alignment_k); ++byte)
        poses[byte] = 0;
}

/** Zeroes the bytes of a slot past its pack of @p count points, up to the slot's alignment. */
NUMKONG_DEVICE void nk_shapes_pack_tail_simt_(nk_byte_t *pack, nk_size_t count, nk_size_t header_bytes,
                                              nk_size_t point_bytes) {
    nk_size_t const bytes = nk_size_round_up_to_multiple_(header_bytes, nk_shapes_alignment_k) +
                            3 * nk_size_round_up_to_multiple_(count * point_bytes, nk_shapes_alignment_k);
    for (nk_size_t byte = bytes + threadIdx.x % nk_shapes_lanes_simt_k;
         byte < nk_size_round_up_to_multiple_(bytes, nk_default_alignment_k); byte += nk_shapes_lanes_simt_k)
        pack[byte] = 0;
}

/** The F32 limit of a launch over f32 packs, the least F32 at or above the caller's @p limit . */
NUMKONG_INLINE nk_f32_t nk_shapes_limit_f64_to_f32_simt_(nk_f64_t limit) {
    nk_fui32_t bits;
    bits.f = (nk_f32_t)limit;
    if (!(bits.f < limit)) return bits.f;
    bits.u = bits.f < 0 ? bits.u - 1 : bits.u + 1;
    return bits.f;
}

/** Generates the least of a pair's 8 flip distances and the writer of its best flip, for an
 *  @p input_type pair with @p math_type distances, for @p vendor . */
#define nk_define_shapes_best_flip_simt_(input_type, math_type, vendor)                                              \
    NUMKONG_DEVICE nk_##math_type##_t nk_shapes_least_flip_##math_type##_##vendor##_(                                \
        nk_##math_type##_t const *flip_distances) {                                                                  \
        nk_##math_type##_t least = flip_distances[0];                                                                \
        for (int flip = 1; flip != 8; ++flip) least = flip_distances[flip] < least ? flip_distances[flip] : least;   \
        return least;                                                                                                \
    }                                                                                                                \
                                                                                                                     \
    /* Writes a pair's best flip and, when asked, its rotation, or the identity for an empty                         \
     *  cloud, as @c nk_shapes_best_flip_f64_serial_ does. Runs on one thread of the pair's team. */                 \
    NUMKONG_DEVICE void nk_shapes_write_best_flip_##math_type##_##vendor##_(                                         \
        nk_shapes_schedule_simt_t const *schedule, nk_size_t row, nk_size_t column,                                  \
        nk_##math_type##_t const *flip_distances) {                                                                  \
        int best_flip = 0;                                                                                           \
        for (int flip = 1; flip != 8; ++flip)                                                                        \
            if (flip_distances[flip] < flip_distances[best_flip]) best_flip = flip;                                  \
        /* A non-finite coordinate propagates as NaN, whatever its passes found */                                   \
        int const finite = nk_shapes_packs_finite_##input_type##_simt_(                                              \
            nk_shapes_pack_simt_(schedule->a_packed, row), nk_shapes_pack_simt_(schedule->b_packed, column));        \
        ((nk_##math_type##_t *)nk_advance_bytes_(schedule->results, row * schedule->results_stride))[column] =       \
            finite ? flip_distances[best_flip] : nk_##math_type##_nan_();                                            \
        if (!schedule->rotations) return;                                                                            \
        nk_shapes_packed_header_##math_type##_t const *row_header =                                                  \
            (nk_shapes_packed_header_##math_type##_t const *)nk_shapes_pack_simt_(schedule->a_packed, row);          \
        nk_shapes_packed_header_##math_type##_t const *column_header =                                               \
            (nk_shapes_packed_header_##math_type##_t const *)nk_shapes_pack_simt_(schedule->b_packed, column);       \
        nk_##math_type##_t flip_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1},                                           \
                           pair_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                           \
        if (row_header->points && column_header->points) {                                                           \
            flip_rotation[0] = (best_flip & 1) ? -1 : 1, flip_rotation[4] = (best_flip & 2) ? -1 : 1;                \
            flip_rotation[8] = (best_flip & 4) ? -1 : 1;                                                             \
            nk_shapes_rotation_##math_type##_##vendor##_(row_header->frame, flip_rotation, column_header->frame,     \
                                                         pair_rotation);                                             \
        }                                                                                                            \
        nk_f32_t *output = schedule->rotations + (row * schedule->columns + column) * 9;                             \
        for (int cell = 0; cell != 9; ++cell) output[cell] = finite ? (nk_f32_t)pair_rotation[cell] : nk_f32_nan_(); \
    }

#pragma endregion Chamfer and Hausdorff Schedules

#pragma region RMSD

enum {

    /** Threads of an RMSD block, each scoring its own pairs a grid stride apart. */
    nk_rmsds_threads_simt_k = 128,
};

/** Generates the f32 fold and the f16, f32 and f64 RMSD pairs over the SVD, roots and rounding of
 *  @p vendor , @c cuda or @c rocm . */
#define nk_define_shapes_rmsds_simt_(vendor)                                                                          \
    /* The sum of squared distances at the best rotation, clamped at zero, as computed by                             \
     *  @c nk_rmsds_folded_f32_serial_ from the norms and the row-major cross-covariance. */                          \
    NUMKONG_DEVICE nk_f32_t nk_rmsds_folded_f32_##vendor##_(nk_f32_t const *cross_covariance,                         \
                                                            nk_f32_t norms_squared) {                                 \
        nk_f32_t const upper = norms_squared / 2;                                                                     \
        if (!(upper > 0)) return 0;                                                                                   \
        nk_f32_t const inverse = 1 / upper;                                                                           \
        nk_f32_t const xx = cross_covariance[0] * inverse, xy = cross_covariance[1] * inverse;                        \
        nk_f32_t const xz = cross_covariance[2] * inverse, yx = cross_covariance[3] * inverse;                        \
        nk_f32_t const yy = cross_covariance[4] * inverse, yz = cross_covariance[5] * inverse;                        \
        nk_f32_t const zx = cross_covariance[6] * inverse, zy = cross_covariance[7] * inverse;                        \
        nk_f32_t const zz = cross_covariance[8] * inverse;                                                            \
        nk_f32_t const xx2 = xx * xx, yy2 = yy * yy, zz2 = zz * zz, xy2 = xy * xy, yz2 = yz * yz;                     \
        nk_f32_t const xz2 = xz * xz, yx2 = yx * yx, zy2 = zy * zy, zx2 = zx * zx;                                    \
        nk_f32_t const xz_plus_zx = xz + zx, yz_plus_zy = yz + zy, xy_plus_yx = xy + yx;                              \
        nk_f32_t const yz_minus_zy = yz - zy, xz_minus_zx = xz - zx, xy_minus_yx = xy - yx;                           \
        nk_f32_t const xx_plus_yy = xx + yy, xx_minus_yy = xx - yy;                                                   \
        nk_f32_t const off_diagonal = xy2 + xz2 - yx2 - zx2;                                                          \
        nk_f32_t const quadratic = -2 * (xx2 + yy2 + zz2 + xy2 + yx2 + xz2 + zx2 + yz2 + zy2);                        \
        nk_f32_t const linear = 8 * (xx * yz * zy + yy * zx * xz + zz * xy * yx - xx * yy * zz - yz * zx * xy -       \
                                     zy * yx * xz);                                                                   \
        nk_f32_t const twice_minor = 2 * (yz * zy - yy * zz);                                                         \
        nk_f32_t const squares = yy2 + zz2 - xx2 + yz2 + zy2;                                                         \
        nk_f32_t const constant = off_diagonal * off_diagonal + (squares + twice_minor) * (squares - twice_minor) +   \
                                  (-xz_plus_zx * yz_minus_zy + xy_minus_yx * (xx_minus_yy - zz)) *                    \
                                      (-xz_minus_zx * yz_plus_zy + xy_minus_yx * (xx_minus_yy + zz)) +                \
                                  (-xz_plus_zx * yz_plus_zy - xy_plus_yx * (xx_plus_yy - zz)) *                       \
                                      (-xz_minus_zx * yz_minus_zy - xy_plus_yx * (xx_plus_yy + zz)) +                 \
                                  (xy_plus_yx * yz_plus_zy + xz_plus_zx * (xx_minus_yy + zz)) *                       \
                                      (-xy_minus_yx * yz_minus_zy + xz_plus_zx * (xx_plus_yy + zz)) +                 \
                                  (xy_plus_yx * yz_minus_zy + xz_minus_zx * (xx_minus_yy - zz)) *                     \
                                      (-xy_minus_yx * yz_plus_zy + xz_minus_zx * (xx_plus_yy - zz));                  \
        nk_f32_t const k00 = xx + yy + zz, k01 = yz_minus_zy, k02 = -xz_minus_zx, k03 = xy_minus_yx;                  \
        nk_f32_t const k11 = xx - yy - zz, k12 = xy_plus_yx, k13 = xz_plus_zx;                                        \
        nk_f32_t const k22 = -xx + yy - zz, k23 = yz_plus_zy, k33 = -xx - yy + zz;                                    \
        /* λ never falls below the largest diagonal entry of K, which stops a rounded step running                   \
         *  away */                                                                                                   \
        nk_f32_t const floor_01 = k00 > k11 ? k00 : k11, floor_23 = k22 > k33 ? k22 : k33;                            \
        nk_f32_t const floor = floor_01 > floor_23 ? floor_01 : floor_23;                                             \
        /* ‖M‖ sets the scale of K's eigenvalues, so the adjugate's rounding noise is that cubed */                   \
        nk_f32_t const frobenius = nk_f32_sqrt_rn_##vendor##_(-quadratic / 2),                                        \
                       noise = 64 * 0x1p-24f * 8 * frobenius * frobenius * frobenius;                                 \
        nk_f32_t eigenvalue = 1, slope = 0;                                                                           \
        for (int iteration = 0; iteration != 50; ++iteration) {                                                       \
            nk_f32_t const squared = eigenvalue * eigenvalue;                                                         \
            nk_f32_t const cubic = (squared + quadratic) * eigenvalue;                                                \
            nk_f32_t const shifted = cubic + linear;                                                                  \
            nk_f32_t const derivative = 2 * squared * eigenvalue + cubic + shifted;                                   \
            /* A repeated largest root leaves no slope, and the iterate already sits on it */                         \
            if (!(derivative > 0)) break;                                                                             \
            slope = derivative;                                                                                       \
            nk_f32_t const step = (shifted * eigenvalue + constant) / derivative;                                     \
            eigenvalue -= step;                                                                                       \
            if (eigenvalue < floor) {                                                                                 \
                eigenvalue = floor;                                                                                   \
                break;                                                                                                \
            }                                                                                                         \
            if (!(nk_f32_abs_(step) > 1e-7f)) break;                                                                  \
        }                                                                                                             \
        /* Newton lands within ε of a root as steep as an isotropic or planar frame's, so it                         \
         *  stays */                                                                                                  \
        int refined = slope > 4 * frobenius * frobenius * frobenius;                                                  \
        for (int refinement = refined ? 2 : 0; refinement != 2; ++refinement) {                                       \
            nk_f32_t const a00 = k00 - eigenvalue, a11 = k11 - eigenvalue, a22 = k22 - eigenvalue;                    \
            nk_f32_t const a33 = k33 - eigenvalue;                                                                    \
            nk_f32_t const s0 = a00 * a11 - k01 * k01, s1 = a00 * k12 - k01 * k02, s2 = a00 * k13 - k01 * k03;        \
            nk_f32_t const s3 = k01 * k12 - a11 * k02, s4 = k01 * k13 - a11 * k03, s5 = k02 * k13 - k12 * k03;        \
            nk_f32_t const c0 = k02 * k13 - k03 * k12, c1 = k02 * k23 - k03 * a22, c2 = k02 * a33 - k03 * k23;        \
            nk_f32_t const c3 = k12 * k23 - k13 * a22, c4 = k12 * a33 - k13 * k23, c5 = a22 * a33 - k23 * k23;        \
            nk_f32_t const adjugate[4][4] = {{a11 * c5 - k12 * c4 + k13 * c3, -k01 * c5 + k02 * c4 - k03 * c3,        \
                                              k13 * s5 - k23 * s4 + a33 * s3, -k12 * s5 + a22 * s4 - k23 * s3},       \
                                             {-k01 * c5 + k12 * c2 - k13 * c1, a00 * c5 - k02 * c2 + k03 * c1,        \
                                              -k03 * s5 + k23 * s2 - a33 * s1, k02 * s5 - a22 * s2 + k23 * s1},       \
                                             {k01 * c4 - a11 * c2 + k13 * c0, -a00 * c4 + k01 * c2 - k03 * c0,        \
                                              k03 * s4 - k13 * s2 + a33 * s0, -k02 * s4 + k12 * s2 - k23 * s0},       \
                                             {-k01 * c3 + a11 * c1 - k12 * c0, a00 * c3 - k01 * c1 + k02 * c0,        \
                                              -k03 * s3 + k13 * s1 - k23 * s0, k02 * s3 - k12 * s1 + a22 * s0}};      \
            /* The eigenvalue nearest λ dominates the adjugate, with either sign once λ lands below                 \
             *  it */                                                                                                 \
            int column = 0;                                                                                           \
            for (int candidate = 1; candidate != 4; ++candidate)                                                      \
                if (nk_f32_abs_(adjugate[candidate][candidate]) > nk_f32_abs_(adjugate[column][column]))              \
                    column = candidate;                                                                               \
            if (!(nk_f32_abs_(adjugate[column][column]) > noise)) break;                                              \
            nk_f32_t const *vector = adjugate[column];                                                                \
            nk_f32_t const image[4] = {k00 * vector[0] + k01 * vector[1] + k02 * vector[2] + k03 * vector[3],         \
                                       k01 * vector[0] + k11 * vector[1] + k12 * vector[2] + k13 * vector[3],         \
                                       k02 * vector[0] + k12 * vector[1] + k22 * vector[2] + k23 * vector[3],         \
                                       k03 * vector[0] + k13 * vector[1] + k23 * vector[2] + k33 * vector[3]};        \
            nk_f32_t const length = vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2] +           \
                                    vector[3] * vector[3];                                                            \
            nk_f32_t const quotient =                                                                                 \
                (vector[0] * image[0] + vector[1] * image[1] + vector[2] * image[2] + vector[3] * image[3]) / length; \
            /* λ lies between the diagonal bound and the iterate, so a quotient outside is noise */                   \
            if (!(quotient >= floor && quotient <= eigenvalue)) break;                                                \
            eigenvalue = quotient, refined = 1;                                                                       \
        }                                                                                                             \
        nk_f32_t residual = 2 * upper * (1 - eigenvalue);                                                             \
        /* Exactly linear frames repeat the root, so they fold over the Kabsch SVD rotation                           \
         *  instead */                                                                                                \
        if (!refined) {                                                                                               \
            nk_f32_t const transposed[9] = {cross_covariance[0], cross_covariance[3], cross_covariance[6],            \
                                            cross_covariance[1], cross_covariance[4], cross_covariance[7],            \
                                            cross_covariance[2], cross_covariance[5], cross_covariance[8]};           \
            nk_f32_t svd_left[9], svd_diagonal[9], svd_right[9], rotation[9], trace = 0;                              \
            nk_svd3x3_f32_simt_(transposed, svd_left, svd_diagonal, svd_right);                                       \
            nk_rotation_from_svd_f32_simt_(svd_left, svd_right, rotation);                                            \
            if (nk_det3x3_f32_simt_(rotation) < 0) {                                                                  \
                svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];             \
                nk_rotation_from_svd_f32_simt_(svd_left, svd_right, rotation);                                        \
            }                                                                                                         \
            for (int cell = 0; cell != 9; ++cell) trace += rotation[cell] * cross_covariance[cell];                   \
            residual = norms_squared - 2 * trace;                                                                     \
        }                                                                                                             \
        return residual < 0 ? 0 : residual;                                                                           \
    }                                                                                                                 \
                                                                                                                      \
    /* Superposed RMSD of one pair of F16 packs on one thread: M and both G in F32, folded. A pair                    \
     *  of unequal sizes reports NaN, as a launch cannot read the packs to refuse it. */                              \
    NUMKONG_DEVICE nk_f32_t nk_rmsds_pair_f16_##vendor##_(void const *row_packed, void const *column_packed) {        \
        nk_size_t const count = ((nk_shapes_packed_header_f32_t const *)row_packed)->points;                          \
        if (count != ((nk_shapes_packed_header_f32_t const *)column_packed)->points) return nk_f32_nan_();            \
        if (!nk_shapes_packs_finite_f16_simt_(row_packed, column_packed)) return nk_f32_nan_();                       \
        if (!count) return 0;                                                                                         \
        /* Both frames on the larger of their units, by exact powers of two */                                        \
        nk_f32_t const a_unit = nk_shapes_unit_f16_simt_(row_packed),                                                 \
                       b_unit = nk_shapes_unit_f16_simt_(column_packed);                                              \
        nk_f32_t const unit = a_unit > b_unit ? a_unit : b_unit, a_factor = a_unit / unit, b_factor = b_unit / unit;  \
        nk_size_t axis_stride;                                                                                        \
        nk_f16_t const *a_axes = nk_shapes_packed_axes_f16_simt_(row_packed, &axis_stride);                           \
        nk_f16_t const *b_axes = nk_shapes_packed_axes_f16_simt_(column_packed, &axis_stride);                        \
        nk_f32_t cross_covariance[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, a_norm = 0, b_norm = 0, a[3], b[3];               \
        for (nk_size_t index = 0; index != count; ++index) {                                                          \
            for (int axis = 0; axis != 3; ++axis) {                                                                   \
                a[axis] = nk_shapes_coordinate_f16_simt_(a_axes + axis * axis_stride + index) * a_factor;             \
                b[axis] = nk_shapes_coordinate_f16_simt_(b_axes + axis * axis_stride + index) * b_factor;             \
                a_norm += a[axis] * a[axis], b_norm += b[axis] * b[axis];                                             \
            }                                                                                                         \
            for (int row = 0; row != 3; ++row)                                                                        \
                for (int column = 0; column != 3; ++column) cross_covariance[row * 3 + column] += a[row] * b[column]; \
        }                                                                                                             \
        nk_f32_t const residual = nk_rmsds_folded_f32_##vendor##_(cross_covariance, a_norm + b_norm);                 \
        return unit * nk_f32_sqrt_rn_##vendor##_(residual / (nk_f32_t)count);                                         \
    }                                                                                                                 \
                                                                                                                      \
    /* The proper rotation R minimizing Σ |aᵢ − R × bᵢ|², from the SVD of                                    \
     *  H = Σ bᵢ × aᵢᵀ, row major, as @c nk_rmsds_rotation_f64_serial_ fits it, under its public              \
     *  @c _simt_ name. */                                                                                            \
    NUMKONG_DEVICE void nk_rmsds_rotation_f64_simt_(nk_f64_t const *cross_covariance, nk_f64_t *rotation) {           \
        nk_f64_t svd_left[9], svd_diagonal[9], svd_right[9];                                                          \
        nk_svd3x3_f64_##vendor##_(cross_covariance, svd_left, svd_diagonal, svd_right);                               \
        nk_rotation_from_svd_f64_##vendor##_(svd_left, svd_right, rotation);                                          \
        if (nk_det3x3_f64_##vendor##_(rotation) < 0) {                                                                \
            svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];                 \
            nk_rotation_from_svd_f64_##vendor##_(svd_left, svd_right, rotation);                                      \
        }                                                                                                             \
    }                                                                                                                 \
                                                                                                                      \
    /* Superposed RMSD of one pair of F32 packs on one thread: H in plain F64, its Kabsch rotation,                   \
     *  then a second pass summing the residuals directly, as the fold would cancel to √ε once the                 \
     *  frames align. A pair of unequal sizes reports NaN. */                                                         \
    NUMKONG_DEVICE nk_f64_t nk_rmsds_pair_f32_##vendor##_(void const *row_packed, void const *column_packed) {        \
        nk_size_t const count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;               \
        if (count != (nk_size_t)((nk_shapes_packed_header_f64_t const *)column_packed)->points) return nk_f64_nan_(); \
        if (!nk_shapes_packs_finite_f32_simt_(row_packed, column_packed)) return nk_f64_nan_();                       \
        if (!count) return 0;                                                                                         \
        /* Both frames on the larger of their units, by exact powers of two */                                        \
        nk_f64_t const a_unit = nk_shapes_unit_f32_simt_(row_packed),                                                 \
                       b_unit = nk_shapes_unit_f32_simt_(column_packed);                                              \
        nk_f64_t const unit = a_unit > b_unit ? a_unit : b_unit, a_factor = a_unit / unit, b_factor = b_unit / unit;  \
        nk_size_t axis_stride;                                                                                        \
        nk_f32_t const *a_axes = nk_shapes_packed_axes_f32_simt_(row_packed, &axis_stride);                           \
        nk_f32_t const *b_axes = nk_shapes_packed_axes_f32_simt_(column_packed, &axis_stride);                        \
        nk_f64_t cross_covariance[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, rotation[9], sum = 0;                             \
        for (nk_size_t index = 0; index != count; ++index)                                                            \
            for (int column = 0; column != 3; ++column)                                                               \
                for (int row = 0; row != 3; ++row)                                                                    \
                    cross_covariance[column * 3 + row] += (nk_f64_t)b_axes[column * axis_stride + index] * b_factor * \
                                                          ((nk_f64_t)a_axes[row * axis_stride + index] * a_factor);   \
        nk_rmsds_rotation_f64_simt_(cross_covariance, rotation);                                                      \
        for (nk_size_t index = 0; index != count; ++index)                                                            \
            for (int axis = 0; axis != 3; ++axis) {                                                                   \
                nk_f64_t residual = a_axes[axis * axis_stride + index] * a_factor;                                    \
                for (int column = 0; column != 3; ++column)                                                           \
                    residual -= rotation[axis * 3 + column] *                                                         \
                                ((nk_f64_t)b_axes[column * axis_stride + index] * b_factor);                          \
                sum += residual * residual;                                                                           \
            }                                                                                                         \
        return unit * nk_f64_sqrt_rn_##vendor##_(sum / (nk_f64_t)count);                                              \
    }                                                                                                                 \
                                                                                                                      \
    /* Superposed RMSD of one pair of F64 packs on one thread, like the F32 pair with both sums                       \
     *  compensated. A pair of unequal sizes reports NaN. */                                                          \
    NUMKONG_DEVICE nk_f64_t nk_rmsds_pair_f64_##vendor##_(void const *row_packed, void const *column_packed) {        \
        nk_size_t const count = (nk_size_t)((nk_shapes_packed_header_f64_t const *)row_packed)->points;               \
        if (count != (nk_size_t)((nk_shapes_packed_header_f64_t const *)column_packed)->points) return nk_f64_nan_(); \
        if (!nk_shapes_packs_finite_f32_simt_(row_packed, column_packed)) return nk_f64_nan_();                       \
        if (!count) return 0;                                                                                         \
        /* Both frames on the larger of their units, by exact powers of two */                                        \
        nk_f64_t const a_unit = nk_shapes_unit_f32_simt_(row_packed),                                                 \
                       b_unit = nk_shapes_unit_f32_simt_(column_packed);                                              \
        nk_f64_t const unit = a_unit > b_unit ? a_unit : b_unit, a_factor = a_unit / unit, b_factor = b_unit / unit;  \
        nk_size_t axis_stride;                                                                                        \
        nk_f64_t const *a_axes = nk_shapes_packed_axes_f64_simt_(row_packed, &axis_stride);                           \
        nk_f64_t const *b_axes = nk_shapes_packed_axes_f64_simt_(column_packed, &axis_stride);                        \
        nk_f64_t sums[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, compensations[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};               \
        for (nk_size_t index = 0; index != count; ++index)                                                            \
            for (int column = 0; column != 3; ++column)                                                               \
                for (int row = 0; row != 3; ++row)                                                                    \
                    nk_dot2_f64_##vendor##_(&sums[column * 3 + row], &compensations[column * 3 + row],                \
                                            b_axes[column * axis_stride + index] * b_factor,                          \
                                            a_axes[row * axis_stride + index] * a_factor);                            \
        nk_f64_t cross_covariance[9], rotation[9], sum = 0, compensation = 0;                                         \
        for (int cell = 0; cell != 9; ++cell) cross_covariance[cell] = sums[cell] + compensations[cell];              \
        nk_rmsds_rotation_f64_simt_(cross_covariance, rotation);                                                      \
        for (nk_size_t index = 0; index != count; ++index)                                                            \
            for (int axis = 0; axis != 3; ++axis) {                                                                   \
                nk_f64_t residual = a_axes[axis * axis_stride + index] * a_factor;                                    \
                for (int column = 0; column != 3; ++column)                                                           \
                    residual -= rotation[axis * 3 + column] * (b_axes[column * axis_stride + index] * b_factor);      \
                nk_dot2_f64_##vendor##_(&sum, &compensation, residual, residual);                                     \
            }                                                                                                         \
        return unit *                                                                                                 \
               nk_f64_sqrt_rn_##vendor##_(nk_f64_compensated_sum_##vendor##_(sum, compensation) / (nk_f64_t)count);   \
    }

#pragma endregion RMSD

#pragma region Transport Stamp

/** Generates the team's sums of @p math_type values for @p vendor , each of the @p count values
 *  every thread holds summed over the team in one fixed order. */
#define nk_define_shapes_team_sum_simt_(math_type, vendor)                                                           \
    NUMKONG_DEVICE void nk_shapes_team_sum_##math_type##_##vendor##_(nk_shapes_network_simt_t *network,              \
                                                                     nk_##math_type##_t *values, unsigned count) {   \
        if (!network->team_values) {                                                                                 \
            for (unsigned offset = 16; offset; offset >>= 1)                                                         \
                for (unsigned entry = 0; entry != count; ++entry)                                                    \
                    values[entry] += nk_shuffle_xor_##math_type##_##vendor##_(values[entry], offset);                \
            return;                                                                                                  \
        }                                                                                                            \
        unsigned const thread = threadIdx.x, threads = blockDim.x;                                                   \
        nk_##math_type##_t *scratch = (nk_##math_type##_t *)network->team_values;                                    \
        __syncthreads();                                                                                             \
        for (unsigned entry = 0; entry != count; ++entry) scratch[entry * threads + thread] = values[entry];         \
        __syncthreads();                                                                                             \
        if (thread < count) {                                                                                        \
            nk_##math_type##_t total = 0;                                                                            \
            for (unsigned other = 0; other != threads; ++other) total += scratch[thread * threads + other];          \
            scratch[thread * threads] = total;                                                                       \
        }                                                                                                            \
        __syncthreads();                                                                                             \
        for (unsigned entry = 0; entry != count; ++entry) values[entry] = scratch[entry * threads];                  \
        __syncthreads();                                                                                             \
        if (!network->team_meeting) return;                                                                          \
        unsigned const blocks = network->team / threads, block = network->thread / threads;                          \
        nk_##math_type##_t volatile *merges = (nk_##math_type##_t volatile *)(nk_shapes_team_merges_simt_(network) + \
                                                                              2 * nk_shapes_team_blocks_simt_k);     \
        if (thread < count) merges[thread * nk_shapes_team_blocks_simt_k + block] = values[thread];                  \
        nk_shapes_team_sync_##vendor##_(network);                                                                    \
        for (unsigned entry = 0; entry != count; ++entry) {                                                          \
            nk_##math_type##_t total = 0;                                                                            \
            for (unsigned rank = 0; rank != blocks; ++rank)                                                          \
                total += merges[entry * nk_shapes_team_blocks_simt_k + rank];                                        \
            values[entry] = total;                                                                                   \
        }                                                                                                            \
        nk_shapes_team_sync_##vendor##_(network);                                                                    \
    }

/** Generates the Wasserstein-Procrustes distance between two packs of @p input_type points on
 *  @p warps warps for @p vendor : 1, or every warp of the block, warp @p rank solving flips rank,
 *  rank + warps, … over its own @p scratch. Whenever set, @p records of 8 · nk_shapes_record_simt_k
 *  @p math_type values take each flip's cost and rotation, and several warps meet through them;
 *  one warp may pass NULL. Every lane of every warp returns the distance, by @p compute_sqrt . */
#define nk_define_shapes_wassersteinprocrustes_warp_simt_(input_type, math_type, compute_sqrt, infinity, vendor)    \
    NUMKONG_DEVICE nk_##math_type##_t nk_wassersteinprocrustes_warp_packed_##input_type##_##vendor##_(              \
        void const *a_packed, void const *b_packed, void *scratch, nk_##math_type##_t *records, unsigned rank,      \
        unsigned warps, unsigned lane) {                                                                            \
        if (!nk_shapes_packs_finite_##input_type##_simt_(a_packed, b_packed)) return nk_##math_type##_nan_();       \
        nk_##math_type##_t const unit = nk_shapes_unit_##input_type##_simt_(                                        \
            nk_shapes_column_first_##input_type##_simt_(a_packed, b_packed) ? a_packed : b_packed);                 \
        nk_##math_type##_t best = nk_wassersteinprocrustes_flips_packed_##input_type##_##vendor##_(                 \
            a_packed, b_packed, scratch, records, rank, warps, lane);                                               \
        if (warps == 1) return unit * compute_sqrt(best);                                                           \
        nk_shapes_block_sync_##vendor##_();                                                                         \
        best = infinity;                                                                                            \
        for (int flip = 0; flip != 8; ++flip)                                                                       \
            best = records[flip * nk_shapes_record_simt_k] < best ? records[flip * nk_shapes_record_simt_k] : best; \
        /* No warp scores its next pair into records before every warp has read them */                             \
        nk_shapes_block_sync_##vendor##_();                                                                         \
        return unit * compute_sqrt(best);                                                                           \
    }

/** Generates the transport parts that reach a warp's shuffles or barrier, over the primitives of
 *  @p vendor , @c cuda or @c rocm : the team syncs, argmins and sums, the Wasserstein-Procrustes
 *  and Gromov-Wasserstein flips, starts and walks, and the warp entry points, each named for it. */
#define nk_define_shapes_transport_simt_(vendor)                                                                       \
    nk_define_shapes_wassersteinprocrustes_finalize_simt_(f32, f64, nk_sqrt_f64_##vendor##_, vendor)                   \
    nk_define_shapes_wassersteinprocrustes_finalize_simt_(f16, f32, nk_sqrt_f32_simt_, vendor)                         \
                                                                                                                       \
    /* Picks a pair's best start in the serial order from its 3 records, and writes its distance and                   \
     *  rotation. Runs on one thread of the last block of the pair. */                                                 \
    NUMKONG_DEVICE void nk_gromovwassersteins_finalize_f32_##vendor##_(                                                \
        nk_shapes_transport_schedule_simt_t const *schedule, nk_size_t pair, nk_f64_t const volatile *records) {       \
        nk_size_t const row = pair / schedule->columns, column = pair % schedule->columns;                             \
        void const *a = nk_shapes_pack_simt_(schedule->a_packed, row),                                                 \
                   *b = nk_shapes_pack_simt_(schedule->b_packed, column);                                              \
        int const swapped = nk_shapes_column_first_f32_simt_(a, b);                                                    \
        nk_shapes_packed_header_f64_t const *row_header = (nk_shapes_packed_header_f64_t const *)(swapped ? b : a);    \
        nk_shapes_packed_header_f64_t const *column_header = (nk_shapes_packed_header_f64_t const *)(swapped ? a : b); \
        nk_f64_t *results_row = (nk_f64_t *)nk_advance_bytes_(schedule->results, row * schedule->results_stride);      \
        nk_f64_t inner[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, pair_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};               \
        int const finite = nk_shapes_packs_finite_f32_simt_(a, b);                                                     \
        if (!finite) results_row[column] = nk_f64_nan_();                                                              \
        /* A pair over the launch's largest cloud records NaN, which no start's loss replaces */                       \
        else if (!row_header->points || !column_header->points || nk_f64_is_nan_simt_(records[0]))                     \
            results_row[column] = records[0];                                                                          \
        else {                                                                                                         \
            nk_f64_t best = NUMKONG_F64_INF;                                                                           \
            for (int start = 0; start != 3; ++start) {                                                                 \
                if (!(records[start * nk_shapes_record_simt_k] < best)) continue;                                      \
                best = records[start * nk_shapes_record_simt_k];                                                       \
                for (int cell = 0; cell != 9; ++cell)                                                                  \
                    inner[cell] = records[start * nk_shapes_record_simt_k + 1 + cell];                                 \
            }                                                                                                          \
            results_row[column] = nk_shapes_unit_f32_simt_(column_header) * nk_sqrt_f64_##vendor##_(best) / 2;         \
            nk_shapes_rotation_f64_##vendor##_(row_header->frame, inner, column_header->frame, pair_rotation);         \
        }                                                                                                              \
        if (!schedule->rotations) return;                                                                              \
        nk_f32_t *output = schedule->rotations + pair * 9;                                                             \
        for (int cell = 0; cell != 9; ++cell)                                                                          \
            output[cell] = finite ? (nk_f32_t)pair_rotation[swapped ? cell % 3 * 3 + cell / 3 : cell] : nk_f32_nan_(); \
    }                                                                                                                  \
                                                                                                                       \
    /* The same for an f16 pair, over F32 records. */                                                                  \
    NUMKONG_DEVICE void nk_gromovwassersteins_finalize_f16_##vendor##_(                                                \
        nk_shapes_transport_schedule_simt_t const *schedule, nk_size_t pair, nk_f32_t const volatile *records) {       \
        nk_size_t const row = pair / schedule->columns, column = pair % schedule->columns;                             \
        void const *a = nk_shapes_pack_simt_(schedule->a_packed, row),                                                 \
                   *b = nk_shapes_pack_simt_(schedule->b_packed, column);                                              \
        int const swapped = nk_shapes_column_first_f16_simt_(a, b);                                                    \
        nk_shapes_packed_header_f32_t const *row_header = (nk_shapes_packed_header_f32_t const *)(swapped ? b : a);    \
        nk_shapes_packed_header_f32_t const *column_header = (nk_shapes_packed_header_f32_t const *)(swapped ? a : b); \
        nk_f32_t *results_row = (nk_f32_t *)nk_advance_bytes_(schedule->results, row * schedule->results_stride);      \
        nk_f32_t inner[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, pair_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};               \
        int const finite = nk_shapes_packs_finite_f16_simt_(a, b);                                                     \
        if (!finite) results_row[column] = nk_f32_nan_();                                                              \
        else if (!row_header->points || !column_header->points ||                                                      \
                 (__float_as_uint(records[0]) & 0x7FFFFFFFu) > 0x7F800000u)                                            \
            results_row[column] = records[0];                                                                          \
        else {                                                                                                         \
            nk_f32_t best = NUMKONG_F32_INF;                                                                           \
            for (int start = 0; start != 3; ++start) {                                                                 \
                if (!(records[start * nk_shapes_record_simt_k] < best)) continue;                                      \
                best = records[start * nk_shapes_record_simt_k];                                                       \
                for (int cell = 0; cell != 9; ++cell)                                                                  \
                    inner[cell] = records[start * nk_shapes_record_simt_k + 1 + cell];                                 \
            }                                                                                                          \
            results_row[column] = nk_shapes_unit_f16_simt_(column_header) * nk_sqrt_f32_simt_(best) / 2;               \
            nk_shapes_rotation_f32_##vendor##_(row_header->frame, inner, column_header->frame, pair_rotation);         \
        }                                                                                                              \
        if (!schedule->rotations) return;                                                                              \
        nk_f32_t *output = schedule->rotations + pair * 9;                                                             \
        for (int cell = 0; cell != 9; ++cell)                                                                          \
            output[cell] = finite ? pair_rotation[swapped ? cell % 3 * 3 + cell / 3 : cell] : nk_f32_nan_();           \
    }                                                                                                                  \
                                                                                                                       \
    /* Waits for every thread of the team: the block's barrier, then across blocks an arrival count                    \
     *  in global memory, whose last arrival opens the next generation. */                                             \
    NUMKONG_DEVICE void nk_shapes_team_sync_##vendor##_(nk_shapes_network_simt_t const *network) {                     \
        if (!network->team_values) {                                                                                   \
            nk_warp_sync_##vendor##_();                                                                                \
            return;                                                                                                    \
        }                                                                                                              \
        __syncthreads();                                                                                               \
        if (!network->team_meeting) return;                                                                            \
        if (threadIdx.x == 0) {                                                                                        \
            nk_u32_t volatile *generation = network->team_meeting + 1;                                                 \
            nk_u32_t const seen = *generation;                                                                         \
            __threadfence();                                                                                           \
            if (atomicAdd(network->team_meeting, 1u) == network->team / blockDim.x - 1) {                              \
                atomicExch(network->team_meeting, 0u);                                                                 \
                __threadfence();                                                                                       \
                atomicAdd(network->team_meeting + 1, 1u);                                                              \
            }                                                                                                          \
            else                                                                                                       \
                while (*generation == seen) {}                                                                         \
            __threadfence();                                                                                           \
        }                                                                                                              \
        __syncthreads();                                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* Empties the plan: every row supplies @c columns units and every column takes @c rows . */                       \
    NUMKONG_DEVICE void nk_shapes_network_reset_##vendor##_(nk_shapes_network_simt_t *network) {                       \
        nk_u32_t const no_node = 0xFFFFFFFFu;                                                                          \
        unsigned const thread = network->thread, team = network->team;                                                 \
        for (nk_u32_t row = thread; row < network->rows; row += team) network->row_supplies[row] = network->columns;   \
        for (nk_u32_t column = thread; column < network->columns; column += team)                                      \
            network->column_demands[column] = network->rows, network->column_arcs[column] = no_node;                   \
        for (nk_u32_t arc = thread; arc < network->arcs; arc += team)                                                  \
            network->arc_next[arc] = arc + 1 < network->arcs ? arc + 1 : no_node;                                      \
        if (thread == 0) network->free_arcs[0] = 0;                                                                    \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The least @p value over the team, the lower @p index breaking ties, left in every thread. */                    \
    NUMKONG_DEVICE void nk_shapes_team_argmin_i64_##vendor##_(nk_shapes_network_simt_t *network, nk_i64_t *value,      \
                                                              nk_u32_t *index, unsigned *parity) {                     \
        if (!network->team_values) {                                                                                   \
            nk_i64_t best_value = *value;                                                                              \
            nk_u32_t best_index = *index;                                                                              \
            for (unsigned offset = 16; offset; offset >>= 1) {                                                         \
                nk_i64_t const other_value = (nk_i64_t)nk_shuffle_xor_u64_##vendor##_((nk_u64_t)best_value, offset);   \
                nk_u32_t const other_index = nk_shuffle_xor_u32_##vendor##_(best_index, offset);                       \
                if (other_value < best_value || (other_value == best_value && other_index < best_index))               \
                    best_value = other_value, best_index = other_index;                                                \
            }                                                                                                          \
            *value = best_value, *index = best_index;                                                                  \
            return;                                                                                                    \
        }                                                                                                              \
        unsigned const thread = threadIdx.x, threads = blockDim.x;                                                     \
        nk_i64_t *values = (nk_i64_t *)network->team_values + *parity * threads;                                       \
        nk_u32_t *indices = network->team_indices + *parity * threads;                                                 \
        values[thread] = *value, indices[thread] = *index;                                                             \
        __syncthreads();                                                                                               \
        /* Two barriers per step: every eighth thread folds its 8 entries in place, then all fold                      \
         *  those */                                                                                                   \
        if (thread < threads / 8) {                                                                                    \
            nk_i64_t best_value = values[thread * 8];                                                                  \
            nk_u32_t best_index = indices[thread * 8];                                                                 \
            for (unsigned other = thread * 8 + 1; other != thread * 8 + 8; ++other)                                    \
                if (values[other] < best_value || (values[other] == best_value && indices[other] < best_index))        \
                    best_value = values[other], best_index = indices[other];                                           \
            values[thread * 8] = best_value, indices[thread * 8] = best_index;                                         \
        }                                                                                                              \
        __syncthreads();                                                                                               \
        nk_i64_t best_value = values[0];                                                                               \
        nk_u32_t best_index = indices[0];                                                                              \
        for (unsigned group = 8; group < threads; group += 8)                                                          \
            if (values[group] < best_value || (values[group] == best_value && indices[group] < best_index))            \
                best_value = values[group], best_index = indices[group];                                               \
        if (network->team_meeting) {                                                                                   \
            /* The two parities keep a late block's reads apart from the next argmin's writes */                       \
            unsigned const blocks = network->team / threads, block = network->thread / threads;                        \
            nk_i64_t volatile *merges = (nk_i64_t volatile *)nk_shapes_team_merges_simt_(network);                     \
            nk_u32_t volatile *merge_indices = (nk_u32_t volatile *)(merges + (2 + nk_shapes_team_values_simt_k) *     \
                                                                                  nk_shapes_team_blocks_simt_k);       \
            merges += *parity * nk_shapes_team_blocks_simt_k, merge_indices += *parity * nk_shapes_team_blocks_simt_k; \
            if (thread == 0) {                                                                                         \
                merges[block] = best_value;                                                                            \
                merge_indices[block] = best_index;                                                                     \
            }                                                                                                          \
            nk_shapes_team_sync_##vendor##_(network);                                                                  \
            best_value = merges[0], best_index = merge_indices[0];                                                     \
            for (unsigned rank = 1; rank != blocks; ++rank) {                                                          \
                nk_i64_t const other_value = merges[rank];                                                             \
                nk_u32_t const other_index = merge_indices[rank];                                                      \
                if (other_value < best_value || (other_value == best_value && other_index < best_index))               \
                    best_value = other_value, best_index = other_index;                                                \
            }                                                                                                          \
        }                                                                                                              \
        *value = best_value, *index = best_index;                                                                      \
        *parity ^= 1u;                                                                                                 \
    }                                                                                                                  \
                                                                                                                       \
    /* The least F64 @p value over the team, the lower @p index breaking ties, left in every thread.                   \
     *  The team folds integer keys: an F64's bits order as a signed integer once the negative ones                    \
     *  flip, with both zeros alike. */                                                                                \
    NUMKONG_DEVICE void nk_shapes_team_argmin_##vendor##_(nk_shapes_network_simt_t *network, nk_f64_t *value,          \
                                                          nk_u32_t *index, unsigned *parity) {                         \
        nk_fui64_t bits;                                                                                               \
        bits.f = *value;                                                                                               \
        nk_i64_t key = bits.i < 0 ? (nk_i64_t)(bits.u ^ 0x7FFFFFFFFFFFFFFFull) : bits.i;                               \
        key = key == -1 ? 0 : key;                                                                                     \
        nk_shapes_team_argmin_i64_##vendor##_(network, &key, index, parity);                                           \
        bits.i = key < 0 ? (nk_i64_t)((nk_u64_t)key ^ 0x7FFFFFFFFFFFFFFFull) : key;                                    \
        *value = bits.f;                                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    nk_define_shapes_team_sum_simt_(f64, vendor)                                                                       \
    nk_define_shapes_team_sum_simt_(f32, vendor)                                                                       \
                                                                                                                       \
    NUMKONG_DEVICE void nk_shapes_team_sum_i64_##vendor##_(nk_shapes_network_simt_t *network, nk_i64_t *values,        \
                                                           unsigned count) {                                           \
        if (!network->team_values) {                                                                                   \
            for (unsigned offset = 16; offset; offset >>= 1)                                                           \
                for (unsigned entry = 0; entry != count; ++entry)                                                      \
                    values[entry] += (nk_i64_t)nk_shuffle_xor_u64_##vendor##_((nk_u64_t)values[entry], offset);        \
            return;                                                                                                    \
        }                                                                                                              \
        unsigned const thread = threadIdx.x, threads = blockDim.x;                                                     \
        nk_i64_t *scratch = (nk_i64_t *)network->team_values;                                                          \
        __syncthreads();                                                                                               \
        for (unsigned entry = 0; entry != count; ++entry) scratch[entry * threads + thread] = values[entry];           \
        __syncthreads();                                                                                               \
        if (thread < count) {                                                                                          \
            nk_i64_t total = 0;                                                                                        \
            for (unsigned other = 0; other != threads; ++other) total += scratch[thread * threads + other];            \
            scratch[thread * threads] = total;                                                                         \
        }                                                                                                              \
        __syncthreads();                                                                                               \
        for (unsigned entry = 0; entry != count; ++entry) values[entry] = scratch[entry * threads];                    \
        __syncthreads();                                                                                               \
        if (!network->team_meeting) return;                                                                            \
        unsigned const blocks = network->team / threads, block = network->thread / threads;                            \
        nk_i64_t volatile *merges = (nk_i64_t volatile *)(nk_shapes_team_merges_simt_(network) +                       \
                                                          2 * nk_shapes_team_blocks_simt_k);                           \
        if (thread < count) merges[thread * nk_shapes_team_blocks_simt_k + block] = values[thread];                    \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (unsigned entry = 0; entry != count; ++entry) {                                                            \
            nk_i64_t total = 0;                                                                                        \
            for (unsigned rank = 0; rank != blocks; ++rank)                                                            \
                total += merges[entry * nk_shapes_team_blocks_simt_k + rank];                                          \
            values[entry] = total;                                                                                     \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Copies the plan's arcs to @p saved as rows, columns and flows, @c arcs apart, empty slots                       \
     *  without flow, for Gromov-Wasserstein to start from. */                                                         \
    NUMKONG_DEVICE void nk_shapes_network_save_##vendor##_(nk_shapes_network_simt_t const *network, nk_u32_t *saved) { \
        nk_u32_t const no_node = 0xFFFFFFFFu, arcs = network->arcs;                                                    \
        unsigned const thread = network->thread, team = network->team;                                                 \
        for (nk_u32_t arc = thread; arc < arcs; arc += team) saved[2 * arcs + arc] = 0;                                \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t column = thread; column < network->columns; column += team)                                      \
            for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc])            \
                saved[arc] = network->arc_rows[arc], saved[arcs + arc] = column,                                       \
                saved[2 * arcs + arc] = network->arc_flows[arc];                                                       \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Shifts the potentials by the distances of a Dijkstra that reached a sink at @p nearest ,                        \
     *  which leaves every arc of the tree tight and none negative. */                                                 \
    NUMKONG_DEVICE void nk_shapes_network_lift_f16_##vendor##_(nk_shapes_network_simt_t *network, nk_i64_t nearest) {  \
        nk_u32_t const no_node = 0xFFFFFFFFu, source_marker = 0xFFFFFFFEu;                                             \
        unsigned const thread = network->thread, team = network->team;                                                 \
        for (nk_u32_t column = thread; column < network->columns; column += team)                                      \
            if (network->column_closed[column])                                                                        \
                network->fixed_column_potentials[column] -= nearest - network->fixed_distances[column];                \
        for (nk_u32_t row = thread; row < network->rows; row += team) {                                                \
            nk_u32_t const reached = network->row_reached_columns[row];                                                \
            if (reached == no_node) continue;                                                                          \
            network->fixed_row_potentials[row] += nearest -                                                            \
                                                  (reached == source_marker ? 0 : network->fixed_distances[reached]);  \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Rotates the column pack's points by @p rotation into the team's state like the serial                           \
     *  solver. */                                                                                                     \
    NUMKONG_DEVICE void nk_shapes_rotate_columns_f32_##vendor##_(                                                      \
        nk_shapes_network_simt_t const *network, nk_shapes_points_f32_simt_t *points, nk_f32_t const *axes,            \
        nk_size_t axis_stride, nk_u32_t columns, nk_f64_t const *rotation) {                                           \
        for (nk_u32_t column = network->thread; column < columns; column += network->team) {                           \
            nk_f64_t const x = axes[column], y = axes[axis_stride + column], z = axes[2 * axis_stride + column];       \
            points->column_x[column] = nk_f64_add_rn_##vendor##_(                                                      \
                nk_f64_add_rn_##vendor##_(nk_f64_mul_rn_##vendor##_(rotation[0], x),                                   \
                                          nk_f64_mul_rn_##vendor##_(rotation[1], y)),                                  \
                nk_f64_mul_rn_##vendor##_(rotation[2], z));                                                            \
            points->column_y[column] = nk_f64_add_rn_##vendor##_(                                                      \
                nk_f64_add_rn_##vendor##_(nk_f64_mul_rn_##vendor##_(rotation[3], x),                                   \
                                          nk_f64_mul_rn_##vendor##_(rotation[4], y)),                                  \
                nk_f64_mul_rn_##vendor##_(rotation[5], z));                                                            \
            points->column_z[column] = nk_f64_add_rn_##vendor##_(                                                      \
                nk_f64_add_rn_##vendor##_(nk_f64_mul_rn_##vendor##_(rotation[6], x),                                   \
                                          nk_f64_mul_rn_##vendor##_(rotation[7], y)),                                  \
                nk_f64_mul_rn_##vendor##_(rotation[8], z));                                                            \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The exact plan by the serial network simplex from the tree in @p network : the team prices                      \
     *  each block of √(n × m) arcs from the cursor at once, entering the first arc within the                      \
     *  tolerance of the block's least, as every solver orders ties, and one thread pivots. Leaves                     \
     *  the plan's arcs in the column lists, and returns the mass the pivots moved. */                                 \
    NUMKONG_DEVICE nk_u32_t nk_shapes_simplex_f32_##vendor##_(                                                         \
        nk_shapes_network_simt_t *network, nk_shapes_potentials_f64_simt_t *potentials,                                \
        nk_shapes_points_f32_simt_t const *points, unsigned *parity) {                                                 \
        nk_u32_t const no_node = 0xFFFFFFFFu, rows = network->rows, columns = network->columns;                        \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_size_t const arcs = (nk_size_t)rows * columns;                                                              \
        nk_f64_t const tolerance = potentials->tolerance;                                                              \
        nk_size_t block = 10, cursor = 0;                                                                              \
        nk_i64_t shipped = 0;                                                                                          \
        while (block * block < arcs) ++block;                                                                          \
        if (thread == 0) nk_shapes_tree_potentials_f32_##vendor##_(network, potentials, points);                       \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (;;) {                                                                                                     \
            nk_size_t entering = arcs;                                                                                 \
            for (nk_size_t scanned = 0; scanned < arcs;) {                                                             \
                nk_size_t const count = arcs - scanned < block ? arcs - scanned : block;                               \
                nk_f64_t value = -tolerance;                                                                           \
                nk_u32_t index = no_node;                                                                              \
                nk_shapes_price_block_f32_##vendor##_(network, potentials, points, cursor, count, &value, &index);     \
                nk_shapes_team_argmin_##vendor##_(network, &value, &index, parity);                                    \
                nk_size_t const block_start = cursor;                                                                  \
                cursor += count, cursor = cursor >= arcs ? cursor - arcs : cursor;                                     \
                scanned += count;                                                                                      \
                if (!(value < -tolerance)) continue;                                                                   \
                /* Keyed by offset, the least's own standing when no earlier arc ties */                               \
                nk_f64_t const tie_cost = value + tolerance;                                                           \
                nk_size_t offset = thread;                                                                             \
                while (offset < index && !(nk_shapes_reduced_cost_f32_##vendor##_(network, potentials, points,         \
                                                                                  block_start, offset) < tie_cost))    \
                    offset += team;                                                                                    \
                nk_f64_t tied_key = offset < index ? (nk_f64_t)offset : NUMKONG_F64_INF;                               \
                nk_u32_t tied = offset < index ? (nk_u32_t)offset : index;                                             \
                nk_shapes_team_argmin_##vendor##_(network, &tied_key, &tied, parity);                                  \
                entering = block_start + tied;                                                                         \
                entering = entering >= arcs ? entering - arcs : entering;                                              \
                break;                                                                                                 \
            }                                                                                                          \
            if (entering == arcs) break;                                                                               \
            if (thread == 0) {                                                                                         \
                nk_u32_t const row = (nk_u32_t)(entering / columns), column = (nk_u32_t)(entering % columns);          \
                shipped += nk_shapes_tree_pivot_f32_simt_(network, potentials, row, column,                            \
                                                          nk_shapes_point_cost_f32_##vendor##_(points, row, column) -  \
                                                              potentials->tree_potentials[row] +                       \
                                                              potentials->tree_potentials[rows + column]);             \
            }                                                                                                          \
            nk_shapes_team_sync_##vendor##_(network);                                                                  \
        }                                                                                                              \
        if (thread == 0) nk_shapes_tree_plan_simt_(network);                                                           \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        /* Only thread 0 pivots, so the team's sum hands every thread its mass */                                      \
        nk_shapes_team_sum_i64_##vendor##_(network, &shipped, 1);                                                      \
        return shipped < 0xFFFFFFFF ? (nk_u32_t)shipped : 0xFFFFFFFFu;                                                 \
    }                                                                                                                  \
                                                                                                                       \
    /* Relaxes the open columns of an f32 pair's equal clouds through @p row , at @p row_potential                     \
     *  and distance @p base , as @c nk_shapes_relax_row_f64_serial_ does, each thread over its                        \
     *  columns, an arc costing −G when @p gromov is given and the squared distance of @p points                     \
     *  else. Returns the least open distance, with its first column in @p nearest_column , or                         \
     *  column 0 past none. */                                                                                         \
    NUMKONG_DEVICE nk_f64_t nk_shapes_assignment_relax_f32_##vendor##_(                                                \
        nk_shapes_network_simt_t *network, nk_shapes_potentials_f64_simt_t *potentials,                                \
        nk_shapes_gromov_f32_simt_t const *gromov, nk_shapes_points_f32_simt_t const *points, nk_u32_t row,            \
        nk_f64_t row_potential, nk_f64_t base, nk_u32_t *nearest_column, unsigned *parity) {                           \
        nk_u32_t const no_node = 0xFFFFFFFFu, columns = network->columns;                                              \
        nk_f64_t value = NUMKONG_F64_INF;                                                                              \
        nk_u32_t index = no_node;                                                                                      \
        for (nk_u32_t column = network->thread; column < columns; column += network->team) {                           \
            if (network->column_closed[column]) continue;                                                              \
            nk_f64_t const reached = nk_f64_add_rn_##vendor##_(                                                        \
                base, nk_shapes_assignment_reduced_f32_##vendor##_(gromov, points, potentials->column_potentials,      \
                                                                   columns, row, column, row_potential));              \
            if (reached < potentials->distances[column])                                                               \
                potentials->distances[column] = reached, network->row_reached_arcs[column] = row;                      \
            if (potentials->distances[column] < value) value = potentials->distances[column], index = column;          \
        }                                                                                                              \
        nk_shapes_team_argmin_##vendor##_(network, &value, &index, parity);                                            \
        *nearest_column = index == no_node ? 0 : index;                                                                \
        return value;                                                                                                  \
    }                                                                                                                  \
                                                                                                                       \
    /* Matches the free row @p source of an f32 pair's equal clouds along a shortest path, as the                      \
     *  Dijkstra steps of @c nk_shapes_assignment_next_row_f64_serial_ take it: rows relax through                     \
     *  the columns they close until a free column closes, then every closed column and its row lift                   \
     *  by its distance below that column's, and the path flips. Matches are over the shortest-path                    \
     *  words: rows' in the reached columns, columns' in the predecessors, each column's reaching                      \
     *  row in the reached arcs, and the closed columns in order in the visits. */                                     \
    NUMKONG_DEVICE void nk_shapes_assignment_path_f32_##vendor##_(                                                     \
        nk_shapes_network_simt_t *network, nk_shapes_potentials_f64_simt_t *potentials,                                \
        nk_shapes_gromov_f32_simt_t const *gromov, nk_shapes_points_f32_simt_t const *points, nk_u32_t source,         \
        unsigned *parity) {                                                                                            \
        nk_u32_t const no_node = 0xFFFFFFFFu, count = network->rows;                                                   \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_u32_t *row_matches = network->row_reached_columns, *column_matches = network->column_predecessors;          \
        nk_u32_t *reached_from = network->row_reached_arcs, *closed_columns = network->visits;                         \
        nk_u32_t row = source, column, closed_count = 0;                                                               \
        nk_f64_t base = 0, nearest;                                                                                    \
        for (nk_u32_t open = thread; open < count; open += team) potentials->distances[open] = NUMKONG_F64_INF;        \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (;; row = column_matches[column], base = nearest) {                                                        \
            nearest = nk_shapes_assignment_relax_f32_##vendor##_(                                                      \
                network, potentials, gromov, points, row, potentials->row_potentials[row], base, &column, parity);     \
            /* Costs that compare with nothing, as NaN points give, still match the source */                          \
            if (!(nearest < NUMKONG_F64_INF)) {                                                                        \
                for (column = 0; column_matches[column] != no_node;) ++column;                                         \
                if (thread == 0) reached_from[column] = source;                                                        \
            }                                                                                                          \
            if (thread == 0) network->column_closed[column] = 1, closed_columns[closed_count] = column;                \
            ++closed_count;                                                                                            \
            nk_shapes_team_sync_##vendor##_(network);                                                                  \
            if (column_matches[column] == no_node) break;                                                              \
        }                                                                                                              \
        for (nk_u32_t closing = thread; closing < closed_count; closing += team) {                                     \
            nk_u32_t const closed_column = closed_columns[closing], matched = column_matches[closed_column];           \
            nk_f64_t const delta = nk_f64_sub_rn_##vendor##_(nearest, potentials->distances[closed_column]);           \
            potentials->column_potentials[closed_column] = nk_f64_sub_rn_##vendor##_(                                  \
                potentials->column_potentials[closed_column], delta);                                                  \
            network->column_closed[closed_column] = 0;                                                                 \
            if (matched != no_node)                                                                                    \
                potentials->row_potentials[matched] = nk_f64_add_rn_##vendor##_(potentials->row_potentials[matched],   \
                                                                                delta);                                \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        if (thread == 0) {                                                                                             \
            potentials->row_potentials[source] = nk_f64_add_rn_##vendor##_(potentials->row_potentials[source],         \
                                                                           nearest);                                   \
            for (nk_u32_t path_column = column;;) {                                                                    \
                nk_u32_t const path_row = reached_from[path_column], previous = row_matches[path_row];                 \
                row_matches[path_row] = path_column, column_matches[path_column] = path_row;                           \
                if (path_row == source) break;                                                                         \
                path_column = previous;                                                                                \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The plan of least cost between an f32 pair's equal clouds by serial's successive shortest                       \
     *  paths step for step, as @c nk_shapes_assignment_next_row_f64_serial_ takes them, the arcs                      \
     *  costing as @c nk_shapes_assignment_relax_f32_ prices them: every row priced from u = 0,                        \
     *  then a path from each row left free, each relaxation across the team and the bookkeeping on                    \
     *  its thread 0. The first solve of a start opens an empty plan under the column potentials'                      \
     *  @p floor . The plan's arcs, one per column, close the solve, which returns the matches it                      \
     *  made. */                                                                                                       \
    NUMKONG_DEVICE nk_u32_t nk_shapes_assignment_f32_##vendor##_(                                                      \
        nk_shapes_network_simt_t *network, nk_shapes_potentials_f64_simt_t *potentials,                                \
        nk_shapes_gromov_f32_simt_t const *gromov, nk_shapes_points_f32_simt_t const *points, int first,               \
        nk_f64_t floor, unsigned *parity) {                                                                            \
        nk_u32_t const no_node = 0xFFFFFFFFu, count = network->rows;                                                   \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_u32_t *row_matches = network->row_reached_columns, *column_matches = network->column_predecessors;          \
        nk_i64_t shipped = 0;                                                                                          \
        for (nk_u32_t point = thread; point < count; point += team) {                                                  \
            if (first)                                                                                                 \
                row_matches[point] = column_matches[point] = no_node, potentials->column_potentials[point] = floor;    \
            network->column_closed[point] = 0;                                                                         \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        /* No row priced from u = 0 reads another, so threads price whole rows, keeping the first                      \
         *  least column in the supplies, and thread 0 settles the matches in row order */                             \
        for (nk_u32_t row = thread; row < count; row += team) {                                                        \
            nk_f64_t nearest = NUMKONG_F64_INF;                                                                        \
            nk_u32_t least = 0;                                                                                        \
            for (nk_u32_t column = 0; column != count; ++column) {                                                     \
                nk_f64_t const reached = nk_shapes_assignment_reduced_f32_##vendor##_(                                 \
                    gromov, points, potentials->column_potentials, count, row, column, 0);                             \
                if (reached < nearest) nearest = reached, least = column;                                              \
            }                                                                                                          \
            potentials->row_potentials[row] = nearest, network->row_supplies[row] = least;                             \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        if (thread == 0)                                                                                               \
            for (nk_u32_t row = 0; row != count; ++row) {                                                              \
                nk_u32_t const matched = row_matches[row], least = network->row_supplies[row];                         \
                nk_f64_t const nearest = potentials->row_potentials[row];                                              \
                nk_f64_t const matched_distance = matched == no_node                                                   \
                                                      ? 0                                                              \
                                                      : nk_shapes_assignment_reduced_f32_##vendor##_(                  \
                                                            gromov, points, potentials->column_potentials, count, row, \
                                                            matched, 0);                                               \
                if (matched != no_node &&                                                                              \
                    nk_f64_sub_rn_##vendor##_(matched_distance < NUMKONG_F64_INF ? matched_distance : NUMKONG_F64_INF, \
                                              nearest) > potentials->tolerance)                                        \
                    row_matches[row] = column_matches[matched] = no_node;                                              \
                if (row_matches[row] == no_node && column_matches[least] == no_node)                                   \
                    row_matches[row] = least, column_matches[least] = row, ++shipped;                                  \
            }                                                                                                          \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t source = 0; source != count; ++source) {                                                         \
            if (row_matches[source] != no_node) continue;                                                              \
            nk_shapes_assignment_path_f32_##vendor##_(network, potentials, gromov, points, source, parity);            \
            shipped += thread == 0;                                                                                    \
        }                                                                                                              \
        for (nk_u32_t column = thread; column < count; column += team)                                                 \
            network->column_arcs[column] = column, network->arc_rows[column] = column_matches[column],                 \
            network->arc_flows[column] = count, network->arc_next[column] = no_node;                                   \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        /* Only thread 0 counts the matches, so the team's sum hands every thread their count */                       \
        nk_shapes_team_sum_i64_##vendor##_(network, &shipped, 1);                                                      \
        return (nk_u32_t)shipped;                                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* One flip of Wasserstein-Procrustes: exact transport alternating with the Kabsch fit of its                      \
     *  plan while the mean cost falls, from the axis signs of @p flip . Leaves the least cost and                     \
     *  its rotation of the column points in @p best and @p best_rotation , and its plan in                            \
     *  @p saved_plan unless null. Every thread fits the same rotation, as the team leaves each the                    \
     *  same moments. */                                                                                               \
    NUMKONG_DEVICE void nk_wassersteinprocrustes_flip_f32_##vendor##_(                                                 \
        nk_shapes_network_simt_t *network, nk_shapes_potentials_f64_simt_t *potentials,                                \
        nk_shapes_points_f32_simt_t *points, nk_f32_t const *column_axes, nk_size_t axis_stride, int flip,             \
        nk_f64_t *best, nk_f64_t *best_rotation, nk_u32_t *saved_plan, unsigned *parity) {                             \
        nk_f64_t current[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                             \
        current[0] = (flip & 1) ? -1 : 1, current[4] = (flip & 2) ? -1 : 1, current[8] = (flip & 4) ? -1 : 1;          \
        nk_f64_t const flip_determinant = current[0] * current[4] * current[8];                                        \
        *best = NUMKONG_F64_INF;                                                                                       \
        for (int cell = 0; cell != 9; ++cell) best_rotation[cell] = current[cell];                                     \
        /* Unequal clouds run the simplex from serial's staircase, equal ones serial's assignment */                   \
        int const simplex = network->rows != network->columns;                                                         \
        for (int round = 0;; ++round) {                                                                                \
            nk_shapes_rotate_columns_f32_##vendor##_(network, points, column_axes, axis_stride, network->columns,      \
                                                     current);                                                         \
            if (simplex && round == 0 && network->thread == 0)                                                         \
                nk_shapes_tree_staircase_simt_(network, points->row_x, points->column_x);                              \
            nk_u32_t const shipped = simplex ? nk_shapes_simplex_f32_##vendor##_(network, potentials, points, parity)  \
                                             : nk_shapes_assignment_f32_##vendor##_(network, potentials, NUMKONG_NULL, \
                                                                                    points, round == 0, 0, parity);    \
            /* Thread 0 sums in serial's order, and the team sum shares them after every read */                       \
            nk_f64_t moments[10] = {0};                                                                                \
            if (network->thread == 0)                                                                                  \
                moments[9] = nk_shapes_plan_moments_f32_##vendor##_(network, points, column_axes, axis_stride,         \
                                                                    moments);                                          \
            nk_shapes_team_sum_f64_##vendor##_(network, moments, 10);                                                  \
            nk_f64_t const cost = moments[9];                                                                          \
            if (!(cost < *best)) return;                                                                               \
            *best = cost;                                                                                              \
            for (int cell = 0; cell != 9; ++cell) best_rotation[cell] = current[cell];                                 \
            if (saved_plan) nk_shapes_network_save_##vendor##_(network, saved_plan);                                   \
            /* A refit of a plan that moved nothing repeats its rotation */                                            \
            if (round && !shipped) return;                                                                             \
            nk_f64_t svd_left[9], svd_diagonal[9], svd_right[9];                                                       \
            nk_svd3x3_f64_##vendor##_(moments, svd_left, svd_diagonal, svd_right);                                     \
            nk_rotation_from_svd_f64_##vendor##_(svd_left, svd_right, current);                                        \
            /* Each start stays among the rotations, or among the reflections, it began with */                        \
            if (nk_det3x3_f64_##vendor##_(current) * flip_determinant < 0) {                                           \
                svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];              \
                nk_rotation_from_svd_f64_##vendor##_(svd_left, svd_right, current);                                    \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_shapes_rotate_columns_f16_##vendor##_(                                                      \
        nk_shapes_network_simt_t const *network, nk_shapes_points_f16_simt_t *points, nk_f16_t const *axes,            \
        nk_size_t axis_stride, nk_u32_t columns, nk_f32_t const *rotation) {                                           \
        for (nk_u32_t column = network->thread; column < columns; column += network->team) {                           \
            nk_f32_t x, y, z;                                                                                          \
            nk_f16_to_f32_simt_(axes + column, &x);                                                                    \
            nk_f16_to_f32_simt_(axes + axis_stride + column, &y);                                                      \
            nk_f16_to_f32_simt_(axes + 2 * axis_stride + column, &z);                                                  \
            points->column_x[column] = nk_f32_add_rn_##vendor##_(                                                      \
                nk_f32_add_rn_##vendor##_(nk_f32_mul_rn_##vendor##_(rotation[0], x),                                   \
                                          nk_f32_mul_rn_##vendor##_(rotation[1], y)),                                  \
                nk_f32_mul_rn_##vendor##_(rotation[2], z));                                                            \
            points->column_y[column] = nk_f32_add_rn_##vendor##_(                                                      \
                nk_f32_add_rn_##vendor##_(nk_f32_mul_rn_##vendor##_(rotation[3], x),                                   \
                                          nk_f32_mul_rn_##vendor##_(rotation[4], y)),                                  \
                nk_f32_mul_rn_##vendor##_(rotation[5], z));                                                            \
            points->column_z[column] = nk_f32_add_rn_##vendor##_(                                                      \
                nk_f32_add_rn_##vendor##_(nk_f32_mul_rn_##vendor##_(rotation[6], x),                                   \
                                          nk_f32_mul_rn_##vendor##_(rotation[7], y)),                                  \
                nk_f32_mul_rn_##vendor##_(rotation[8], z));                                                            \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The first solve's start: column then row reductions, shipping along each arc left tight. */                     \
    NUMKONG_DEVICE void nk_shapes_seed_f16_##vendor##_(nk_shapes_network_simt_t *network,                              \
                                                       nk_shapes_points_f16_simt_t const *points) {                    \
        unsigned const thread = network->thread, team = network->team;                                                 \
        for (nk_u32_t column = thread; column < network->columns; column += team) {                                    \
            nk_i64_t best = NUMKONG_I64_MAX;                                                                           \
            nk_u32_t best_row = 0;                                                                                     \
            for (nk_u32_t row = 0; row != network->rows; ++row) {                                                      \
                nk_i64_t const cost = nk_shapes_fixed_cost_f16_##vendor##_(network, points, row, column);              \
                if (cost < best) best = cost, best_row = row;                                                          \
            }                                                                                                          \
            network->fixed_column_potentials[column] = best, network->column_predecessors[column] = best_row;          \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t row = thread; row < network->rows; row += team) {                                                \
            nk_i64_t best = NUMKONG_I64_MAX;                                                                           \
            for (nk_u32_t column = 0; column != network->columns; ++column) {                                          \
                nk_i64_t const reduced = nk_shapes_fixed_cost_f16_##vendor##_(network, points, row, column) -          \
                                         network->fixed_column_potentials[column];                                     \
                best = reduced < best ? reduced : best;                                                                \
            }                                                                                                          \
            network->fixed_row_potentials[row] = best;                                                                 \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        if (thread == 0)                                                                                               \
            for (nk_u32_t column = 0; column != network->columns; ++column) {                                          \
                nk_u32_t const row = network->column_predecessors[column];                                             \
                nk_i64_t const reduced = nk_shapes_fixed_cost_f16_##vendor##_(network, points, row, column) -          \
                                         network->fixed_column_potentials[column] -                                    \
                                         network->fixed_row_potentials[row];                                           \
                nk_u32_t const supply = network->row_supplies[row], demand = network->column_demands[column];          \
                nk_u32_t const amount = supply < demand ? supply : demand;                                             \
                if (!(reduced <= 0) || !amount) continue;                                                              \
                nk_shapes_network_ship_simt_(network, row, column, amount);                                            \
                network->row_supplies[row] -= amount, network->column_demands[column] -= amount;                       \
            }                                                                                                          \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* A later round's start from the last plan: potentials that leave every arc of the plan tight                     \
     *  under the new rotation, walked out from each tree's first row, which keeps its potential.                      \
     *  Rows that a cheaper column now undercuts return their flows and drop to their least reduced                    \
     *  cost. */                                                                                                       \
    NUMKONG_DEVICE void nk_shapes_reseed_f16_##vendor##_(nk_shapes_network_simt_t *network,                            \
                                                         nk_shapes_points_f16_simt_t const *points) {                  \
        nk_u32_t const no_node = 0xFFFFFFFFu;                                                                          \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_u32_t const rows = network->rows;                                                                           \
        if (thread == 0) nk_shapes_network_index_rows_simt_(network);                                                  \
        /* One thread walks the plan, and an empty queue takes the next unreached root with arcs */                    \
        for (nk_u32_t root = 0, head = 0, tail = 0; thread == 0 && (head != tail || root != rows);) {                  \
            if (head == tail) {                                                                                        \
                if (!network->row_reached_columns[root] && network->row_arcs[root] != no_node)                         \
                    network->row_reached_columns[root] = 1, network->visits[tail++] = root;                            \
                ++root;                                                                                                \
                continue;                                                                                              \
            }                                                                                                          \
            nk_u32_t const node = network->visits[head++];                                                             \
            /* A row node walks its arcs to columns, a column node its arcs to rows */                                 \
            for (nk_u32_t arc = node < rows ? network->row_arcs[node] : no_node; arc != no_node;                       \
                 arc = network->arc_row_next[arc]) {                                                                   \
                nk_u32_t const column = network->arc_columns[arc];                                                     \
                if (network->column_closed[column]) continue;                                                          \
                network->column_closed[column] = 1, network->visits[tail++] = rows + column;                           \
                network->fixed_column_potentials[column] = nk_shapes_fixed_cost_f16_##vendor##_(network, points, node, \
                                                                                                column) -              \
                                                           network->fixed_row_potentials[node];                        \
            }                                                                                                          \
            for (nk_u32_t column = node - rows, arc = node < rows ? no_node : network->column_arcs[column];            \
                 arc != no_node; arc = network->arc_next[arc]) {                                                       \
                nk_u32_t const row = network->arc_rows[arc];                                                           \
                if (network->row_reached_columns[row]) continue;                                                       \
                network->row_reached_columns[row] = 1, network->visits[tail++] = row;                                  \
                network->fixed_row_potentials[row] = nk_shapes_fixed_cost_f16_##vendor##_(network, points, row,        \
                                                                                          column) -                    \
                                                     network->fixed_column_potentials[column];                         \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t row = thread; row < rows; row += team) {                                                         \
            nk_i64_t best = NUMKONG_I64_MAX;                                                                           \
            for (nk_u32_t column = 0; column != network->columns; ++column) {                                          \
                nk_i64_t const reduced = nk_shapes_fixed_cost_f16_##vendor##_(network, points, row, column) -          \
                                         network->fixed_column_potentials[column];                                     \
                best = reduced < best ? reduced : best;                                                                \
            }                                                                                                          \
            nk_i64_t const potential = network->fixed_row_potentials[row];                                             \
            int const undercut = best < potential - network->fixed_tolerance;                                          \
            network->row_reached_columns[row] = undercut ? 2 : 0;                                                      \
            network->fixed_row_potentials[row] = best < potential ? best : potential;                                  \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        if (thread == 0) nk_shapes_network_drop_rows_simt_(network);                                                   \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Dijkstra from @p source over the reduced costs until it closes a column with demand, which it                   \
     *  returns with its distance in @p nearest . Closing a column without demand reaches every row                    \
     *  shipping into it at the same distance, as their arcs are tight. Returns no node once no open                   \
     *  column compares below infinity. */                                                                             \
    NUMKONG_DEVICE nk_u32_t nk_shapes_shortest_path_f16_##vendor##_(                                                   \
        nk_shapes_network_simt_t *network, nk_shapes_points_f16_simt_t const *points, nk_u32_t source,                 \
        nk_i64_t *nearest, unsigned *parity) {                                                                         \
        nk_u32_t const no_node = 0xFFFFFFFFu, source_marker = 0xFFFFFFFEu;                                             \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_u32_t const columns = network->columns;                                                                     \
        nk_i64_t const source_potential = network->fixed_row_potentials[source];                                       \
        for (nk_u32_t column = thread; column < columns; column += team) {                                             \
            network->fixed_distances[column] = nk_shapes_fixed_cost_f16_##vendor##_(network, points, source, column) - \
                                               network->fixed_column_potentials[column] - source_potential;            \
            network->column_predecessors[column] = source, network->column_closed[column] = 0;                         \
        }                                                                                                              \
        for (nk_u32_t row = thread; row < network->rows; row += team)                                                  \
            network->row_reached_columns[row] = row == source ? source_marker : no_node;                               \
        for (;;) {                                                                                                     \
            nk_i64_t value = NUMKONG_I64_MAX;                                                                          \
            nk_u32_t index = no_node;                                                                                  \
            for (nk_u32_t column = thread; column < columns; column += team)                                           \
                if (!network->column_closed[column] && network->fixed_distances[column] < value)                       \
                    value = network->fixed_distances[column], index = column;                                          \
            nk_shapes_team_argmin_i64_##vendor##_(network, &value, &index, parity);                                    \
            if (index == no_node) return no_node;                                                                      \
            if (index % team == thread) network->column_closed[index] = 1;                                             \
            if (network->column_demands[index]) {                                                                      \
                *nearest = value;                                                                                      \
                nk_shapes_team_sync_##vendor##_(network);                                                              \
                return index;                                                                                          \
            }                                                                                                          \
            for (nk_u32_t arc = network->column_arcs[index]; arc != no_node; arc = network->arc_next[arc]) {           \
                nk_u32_t const row = network->arc_rows[arc];                                                           \
                if (thread == 0 && network->row_reached_columns[row] == no_node)                                       \
                    network->row_reached_columns[row] = index, network->row_reached_arcs[row] = arc;                   \
                nk_shapes_relax_row_f16_##vendor##_(network, points, row, value);                                      \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* The optimal plan for the current rotation, from the reductions on the first round or from the                   \
     *  last plan after. Tells whether every path reached a column. */                                                 \
    NUMKONG_DEVICE int nk_shapes_transport_f16_##vendor##_(                                                            \
        nk_shapes_network_simt_t *network, nk_shapes_points_f16_simt_t const *points, int first, unsigned *parity) {   \
        nk_u32_t const no_node = 0xFFFFFFFFu;                                                                          \
        if (first) nk_shapes_seed_f16_##vendor##_(network, points);                                                    \
        else nk_shapes_reseed_f16_##vendor##_(network, points);                                                        \
        for (nk_u32_t source = 0; source != network->rows; ++source)                                                   \
            while (network->row_supplies[source]) {                                                                    \
                nk_i64_t nearest;                                                                                      \
                nk_u32_t const sink = nk_shapes_shortest_path_f16_##vendor##_(network, points, source, &nearest,       \
                                                                              parity);                                 \
                if (sink == no_node) return 0;                                                                         \
                nk_shapes_network_lift_f16_##vendor##_(network, nearest);                                              \
                if (network->thread == 0) nk_shapes_network_augment_simt_(network, source, sink);                      \
                nk_shapes_team_sync_##vendor##_(network);                                                              \
            }                                                                                                          \
        return 1;                                                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The plan's mean cost and cross-covariance over the unrotated column points, summed in F32                       \
     *  like the serial ones of f16 inputs. */                                                                         \
    NUMKONG_DEVICE nk_f32_t nk_shapes_plan_moments_f16_##vendor##_(                                                    \
        nk_shapes_network_simt_t *network, nk_shapes_points_f16_simt_t const *points, nk_f16_t const *column_axes,     \
        nk_size_t axis_stride, nk_f32_t *cross_covariance) {                                                           \
        nk_u32_t const no_node = 0xFFFFFFFFu;                                                                          \
        nk_f32_t const mass = (nk_f32_t)((nk_size_t)network->rows * network->columns);                                 \
        nk_f32_t sums[10] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0};                                                            \
        for (nk_u32_t column = network->thread; column < network->columns; column += network->team) {                  \
            nk_f32_t column_point[3];                                                                                  \
            nk_f16_to_f32_simt_(column_axes + column, &column_point[0]);                                               \
            nk_f16_to_f32_simt_(column_axes + axis_stride + column, &column_point[1]);                                 \
            nk_f16_to_f32_simt_(column_axes + 2 * axis_stride + column, &column_point[2]);                             \
            for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc]) {          \
                nk_u32_t const row = network->arc_rows[arc];                                                           \
                nk_f32_t const flow = (nk_f32_t)network->arc_flows[arc];                                               \
                nk_f32_t const row_point[3] = {points->row_x[row], points->row_y[row], points->row_z[row]};            \
                sums[9] = nk_f32_add_rn_##vendor##_(                                                                   \
                    sums[9],                                                                                           \
                    nk_f32_mul_rn_##vendor##_(flow, nk_shapes_point_cost_f16_##vendor##_(points, row, column)));       \
                nk_f32_t const weight = flow / mass;                                                                   \
                for (int axes = 0; axes != 9; ++axes)                                                                  \
                    sums[axes] = nk_f32_add_rn_##vendor##_(                                                            \
                        sums[axes], nk_f32_mul_rn_##vendor##_(weight * column_point[axes / 3], row_point[axes % 3]));  \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sum_f32_##vendor##_(network, sums, 10);                                                         \
        for (int cell = 0; cell != 9; ++cell) cross_covariance[cell] = sums[cell];                                     \
        return sums[9] / mass;                                                                                         \
    }                                                                                                                  \
                                                                                                                       \
    /* One pivot of the serial simplex on the arc of reduced cost @p entering_cost , over the tree                     \
     *  kept in preorder: the team's thread 0 walks the cycle, re-hangs the path and lists its old                     \
     *  ranges after its five results, then the team rotates the span of the preorder that the                         \
     *  subtree leaves and lands in, and shifts the potentials of the nodes it moves. */                               \
    NUMKONG_DEVICE void nk_shapes_tree_pivot_f16_##vendor##_(nk_shapes_network_simt_t *network, nk_u32_t entering_row, \
                                                             nk_u32_t entering_column, nk_i64_t entering_cost) {       \
        nk_u32_t const no_node = 0xFFFFFFFFu, row_nodes = network->rows;                                               \
        unsigned const lane = network->thread, team = network->team;                                                   \
        nk_u32_t *parent = network->tree_parents, *flow = network->tree_flows, *order = network->tree_order;           \
        nk_u32_t *position = network->tree_positions, *size = network->tree_sizes, *spare = network->tree_spare;       \
        /* The team's state over the arcs the plan rewrites, as blocks share no scratch */                             \
        nk_u32_t volatile *published = network->arc_rows, *segments = published + 5;                                   \
        if (lane == 0) {                                                                                               \
            nk_u32_t const row_node = entering_row, column_node = row_nodes + entering_column;                         \
            nk_u32_t const column_position = position[column_node];                                                    \
            /* The join is the first ancestor of the row's end whose range holds the column's end */                   \
            nk_u32_t join = row_node;                                                                                  \
            while (column_position < position[join] || column_position >= position[join] + size[join])                 \
                join = parent[join];                                                                                   \
            nk_u32_t row_side_flow = no_node, row_side_leaving = no_node;                                              \
            nk_u32_t column_side_flow = no_node, column_side_leaving = no_node;                                        \
            for (nk_u32_t node = row_node; node != join; node = parent[node])                                          \
                if (node < row_nodes && flow[node] < row_side_flow)                                                    \
                    row_side_flow = flow[node], row_side_leaving = node;                                               \
            for (nk_u32_t node = column_node; node != join; node = parent[node])                                       \
                if (node >= row_nodes && flow[node] <= column_side_flow)                                               \
                    column_side_flow = flow[node], column_side_leaving = node;                                         \
            nk_u32_t const leaves_column_side = column_side_flow <= row_side_flow;                                     \
            nk_u32_t const delta = leaves_column_side ? column_side_flow : row_side_flow;                              \
            nk_u32_t const leaving = leaves_column_side ? column_side_leaving : row_side_leaving;                      \
            for (nk_u32_t node = row_node; node != join; node = parent[node])                                          \
                flow[node] = node < row_nodes ? flow[node] - delta : flow[node] + delta;                               \
            for (nk_u32_t node = column_node; node != join; node = parent[node])                                       \
                flow[node] = node < row_nodes ? flow[node] + delta : flow[node] - delta;                               \
            nk_u32_t const moved_root = leaves_column_side ? column_node : row_node;                                   \
            nk_u32_t const new_parent = leaves_column_side ? row_node : column_node;                                   \
            nk_u32_t const moved = size[leaving];                                                                      \
            for (nk_u32_t node = parent[leaving]; node != join; node = parent[node]) size[node] -= moved;              \
            for (nk_u32_t node = new_parent; node != join; node = parent[node]) size[node] += moved;                   \
            /* Up the path, each node's old range, then its size, parent and flow once re-rooted */                    \
            nk_u32_t path = 0, node = moved_root, above = new_parent, carried_flow = delta, below_size = 0;            \
            for (;;) {                                                                                                 \
                nk_u32_t const old_parent = parent[node], old_flow = flow[node], old_size = size[node];                \
                segments[2 * path] = position[node];                                                                   \
                segments[2 * path + 1] = position[node] + old_size;                                                    \
                ++path;                                                                                                \
                size[node] = moved - below_size, below_size = old_size;                                                \
                parent[node] = above, flow[node] = carried_flow;                                                       \
                if (node == leaving) break;                                                                            \
                above = node, carried_flow = old_flow, node = old_parent;                                              \
            }                                                                                                          \
            published[0] = path;                                                                                       \
            published[1] = moved;                                                                                      \
            published[2] = position[leaving];                                                                          \
            published[3] = position[new_parent] + 1;                                                                   \
            published[4] = leaves_column_side;                                                                         \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        nk_u32_t const path = published[0], moved = published[1], subtree_start = published[2];                        \
        nk_u32_t const landing = published[3], leaves_column_side = published[4];                                      \
        /* The subtree and the nodes between it and its landing trade places within one span */                        \
        int const lands_before = landing <= subtree_start;                                                             \
        nk_u32_t const subtree_end = subtree_start + moved;                                                            \
        nk_u32_t const span_start = lands_before ? landing : subtree_start;                                            \
        nk_u32_t const span_end = lands_before ? subtree_end : landing;                                                \
        for (nk_u32_t at = span_start + lane; at < span_end; at += team) spare[at] = order[at];                        \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        /* The subtree's new preorder runs up the path, each node's old range less its child's */                      \
        nk_i64_t const shift = leaves_column_side ? -entering_cost : entering_cost;                                    \
        nk_u32_t written = lands_before ? landing : landing - moved;                                                   \
        for (nk_u32_t index = 0; index != path; ++index) {                                                             \
            nk_u32_t const start = segments[2 * index], end = segments[2 * index + 1];                                 \
            nk_u32_t const hole_start = index ? segments[2 * index - 2] : end;                                         \
            nk_u32_t const hole_end = index ? segments[2 * index - 1] : end;                                           \
            for (int piece = 0; piece != 2; ++piece) {                                                                 \
                nk_u32_t const from = piece ? hole_end : start, until = piece ? end : hole_start;                      \
                for (nk_u32_t offset = lane; offset < until - from; offset += team) {                                  \
                    nk_u32_t const node = spare[from + offset];                                                        \
                    order[written + offset] = node, position[node] = written + offset;                                 \
                    network->fixed_tree_potentials[node] += shift;                                                     \
                }                                                                                                      \
                written += until - from;                                                                               \
            }                                                                                                          \
        }                                                                                                              \
        nk_u32_t const rest_start = lands_before ? landing : subtree_end;                                              \
        nk_u32_t const rest_end = lands_before ? subtree_start : landing;                                              \
        nk_u32_t const rest_target = lands_before ? landing + moved : subtree_start;                                   \
        for (nk_u32_t at = rest_start + lane; at < rest_end; at += team) {                                             \
            nk_u32_t const node = spare[at];                                                                           \
            order[rest_target + at - rest_start] = node, position[node] = rest_target + at - rest_start;               \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_shapes_simplex_f16_##vendor##_(                                                             \
        nk_shapes_network_simt_t *network, nk_shapes_points_f16_simt_t const *points, unsigned *parity) {              \
        nk_u32_t const no_node = 0xFFFFFFFFu, rows = network->rows, columns = network->columns;                        \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_size_t const arcs = (nk_size_t)rows * columns;                                                              \
        nk_i64_t const tolerance = network->fixed_tolerance;                                                           \
        nk_size_t block = 10, cursor = 0;                                                                              \
        while (block * block < arcs) ++block;                                                                          \
        if (thread == 0) nk_shapes_tree_potentials_f16_##vendor##_(network, points);                                   \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (;;) {                                                                                                     \
            nk_size_t entering = arcs;                                                                                 \
            for (nk_size_t scanned = 0; scanned < arcs;) {                                                             \
                nk_size_t const count = arcs - scanned < block ? arcs - scanned : block;                               \
                nk_i64_t value = -tolerance;                                                                           \
                nk_u32_t index = no_node;                                                                              \
                nk_shapes_price_block_f16_##vendor##_(network, points, cursor, count, &value, &index);                 \
                nk_shapes_team_argmin_i64_##vendor##_(network, &value, &index, parity);                                \
                nk_size_t const block_start = cursor;                                                                  \
                cursor += count, cursor = cursor >= arcs ? cursor - arcs : cursor;                                     \
                scanned += count;                                                                                      \
                if (!(value < -tolerance)) continue;                                                                   \
                /* Keyed by offset, the least's own standing when no earlier arc ties */                               \
                nk_i64_t const tie_cost = value + tolerance;                                                           \
                nk_size_t offset = thread;                                                                             \
                while (offset < index &&                                                                               \
                       !(nk_shapes_reduced_cost_f16_##vendor##_(network, points, block_start, offset) < tie_cost))     \
                    offset += team;                                                                                    \
                nk_i64_t tied_key = offset < index ? (nk_i64_t)offset : NUMKONG_I64_MAX;                               \
                nk_u32_t tied = offset < index ? (nk_u32_t)offset : index;                                             \
                nk_shapes_team_argmin_i64_##vendor##_(network, &tied_key, &tied, parity);                              \
                entering = block_start + tied;                                                                         \
                entering = entering >= arcs ? entering - arcs : entering;                                              \
                break;                                                                                                 \
            }                                                                                                          \
            if (entering == arcs) break;                                                                               \
            nk_u32_t const row = (nk_u32_t)(entering / columns), column = (nk_u32_t)(entering % columns);              \
            nk_shapes_tree_pivot_f16_##vendor##_(                                                                      \
                network, row, column, nk_shapes_reduced_cost_f16_##vendor##_(network, points, entering, 0));           \
        }                                                                                                              \
        if (thread == 0) nk_shapes_tree_plan_simt_(network);                                                           \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_wassersteinprocrustes_flip_f16_##vendor##_(                                                 \
        nk_shapes_network_simt_t *network, nk_shapes_points_f16_simt_t *points, nk_f16_t const *column_axes,           \
        nk_size_t axis_stride, int flip, nk_f32_t *best, nk_f32_t *best_rotation, nk_u32_t *saved_plan,                \
        unsigned *parity) {                                                                                            \
        nk_f32_t current[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                             \
        current[0] = (flip & 1) ? -1 : 1, current[4] = (flip & 2) ? -1 : 1, current[8] = (flip & 4) ? -1 : 1;          \
        nk_f32_t const flip_determinant = current[0] * current[4] * current[8];                                        \
        *best = NUMKONG_F32_INF;                                                                                       \
        for (int cell = 0; cell != 9; ++cell) best_rotation[cell] = current[cell];                                     \
        int const simplex = network->rows != network->columns;                                                         \
        nk_shapes_network_reset_##vendor##_(network);                                                                  \
        if (simplex && network->thread == 0) {                                                                         \
            nk_shapes_tree_northwest_simt_(network);                                                                   \
            nk_shapes_tree_order_simt_(network);                                                                       \
        }                                                                                                              \
        for (int round = 0;; ++round) {                                                                                \
            nk_shapes_rotate_columns_f16_##vendor##_(network, points, column_axes, axis_stride, network->columns,      \
                                                     current);                                                         \
            if (simplex) nk_shapes_simplex_f16_##vendor##_(network, points, parity);                                   \
            /* A path to no column, as no open column is left to reach, ends the flip unimproved */                    \
            else if (!nk_shapes_transport_f16_##vendor##_(network, points, round == 0, parity)) return;                \
            nk_f32_t cross_covariance[9];                                                                              \
            nk_f32_t const cost = nk_shapes_plan_moments_f16_##vendor##_(network, points, column_axes, axis_stride,    \
                                                                         cross_covariance);                            \
            if (!(cost < *best)) return;                                                                               \
            *best = cost;                                                                                              \
            for (int cell = 0; cell != 9; ++cell) best_rotation[cell] = current[cell];                                 \
            if (saved_plan) nk_shapes_network_save_##vendor##_(network, saved_plan);                                   \
            nk_f32_t svd_left[9], svd_diagonal[9], svd_right[9];                                                       \
            nk_svd3x3_f32_simt_(cross_covariance, svd_left, svd_diagonal, svd_right);                                  \
            nk_rotation_from_svd_f32_simt_(svd_left, svd_right, current);                                              \
            /* Each start stays among the rotations, or among the reflections, it began with */                        \
            if (nk_det3x3_f32_simt_(current) * flip_determinant < 0) {                                                 \
                svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];              \
                nk_rotation_from_svd_f32_simt_(svd_left, svd_right, current);                                          \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* The Frank-Wolfe vertex by the serial network simplex over the costs −G, team-priced. */                         \
    NUMKONG_DEVICE void nk_shapes_simplex_gradient_f32_##vendor##_(                                                    \
        nk_shapes_network_simt_t *network, nk_shapes_potentials_f64_simt_t *potentials,                                \
        nk_shapes_gromov_f32_simt_t const *gromov, unsigned *parity) {                                                 \
        nk_u32_t const no_node = 0xFFFFFFFFu, rows = network->rows, columns = network->columns;                        \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_size_t const arcs = (nk_size_t)rows * columns;                                                              \
        nk_f64_t const tolerance = potentials->tolerance;                                                              \
        nk_size_t block = 10, cursor = 0;                                                                              \
        while (block * block < arcs) ++block;                                                                          \
        if (thread == 0) nk_shapes_tree_potentials_gradient_f32_simt_(network, potentials, gromov);                    \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (;;) {                                                                                                     \
            nk_size_t entering = arcs;                                                                                 \
            for (nk_size_t scanned = 0; scanned < arcs;) {                                                             \
                nk_size_t const count = arcs - scanned < block ? arcs - scanned : block;                               \
                nk_f64_t value = -tolerance;                                                                           \
                nk_u32_t index = no_node;                                                                              \
                nk_shapes_price_block_gradient_f32_simt_(network, potentials, gromov, cursor, count, &value, &index);  \
                nk_shapes_team_argmin_##vendor##_(network, &value, &index, parity);                                    \
                nk_size_t const block_start = cursor;                                                                  \
                cursor += count, cursor = cursor >= arcs ? cursor - arcs : cursor;                                     \
                scanned += count;                                                                                      \
                if (!(value < -tolerance)) continue;                                                                   \
                /* Keyed by offset, the least's own standing when no earlier arc ties */                               \
                nk_f64_t const tie_cost = value + tolerance;                                                           \
                nk_size_t offset = thread;                                                                             \
                while (offset < index && !(nk_shapes_reduced_cost_gradient_f32_simt_(network, potentials, gromov,      \
                                                                                     block_start, offset) < tie_cost)) \
                    offset += team;                                                                                    \
                nk_f64_t tied_key = offset < index ? (nk_f64_t)offset : NUMKONG_F64_INF;                               \
                nk_u32_t tied = offset < index ? (nk_u32_t)offset : index;                                             \
                nk_shapes_team_argmin_##vendor##_(network, &tied_key, &tied, parity);                                  \
                entering = block_start + tied;                                                                         \
                entering = entering >= arcs ? entering - arcs : entering;                                              \
                break;                                                                                                 \
            }                                                                                                          \
            if (entering == arcs) break;                                                                               \
            if (thread == 0) {                                                                                         \
                nk_u32_t const row = (nk_u32_t)(entering / columns), column = (nk_u32_t)(entering % columns);          \
                nk_shapes_tree_pivot_f32_simt_(network, potentials, row, column,                                       \
                                               nk_shapes_gradient_cost_f32_simt_(gromov, columns, row, column) -       \
                                                   potentials->tree_potentials[row] +                                  \
                                                   potentials->tree_potentials[rows + column]);                        \
            }                                                                                                          \
            nk_shapes_team_sync_##vendor##_(network);                                                                  \
        }                                                                                                              \
        if (thread == 0) nk_shapes_tree_plan_simt_(network);                                                           \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Dx × V × Dy into @c vertex_gradient for the plan V in @p network : first V × Dy into                         \
     *  @c products from the arcs, each cell's sum over the plan's columns ascending, then the                         \
     *  product by the symmetric Dx, each thread a 4 × 4 tile and each cell's sum over Dx ascending.                  \
     *  Unfused on purpose, so every cell rounds as on every capability. */                                            \
    NUMKONG_DEVICE void nk_shapes_vertex_gradient_f32_##vendor##_(nk_shapes_network_simt_t const *network,             \
                                                                  nk_shapes_gromov_f32_simt_t *gromov) {               \
        nk_u32_t const no_node = 0xFFFFFFFFu, rows = network->rows, columns = network->columns;                        \
        unsigned const thread = network->thread, team = network->team;                                                 \
        nk_f64_t const mass = (nk_f64_t)((nk_size_t)rows * columns);                                                   \
        for (nk_size_t cell = thread; cell < (nk_size_t)rows * columns; cell += team) gromov->products[cell] = 0;      \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t column = thread; column < columns; column += team)                                               \
            for (nk_u32_t arc_column = 0; arc_column != columns; ++arc_column) {                                       \
                nk_f64_t const distance = gromov->column_distances[(nk_size_t)arc_column * columns + column];          \
                for (nk_u32_t arc = network->column_arcs[arc_column]; arc != no_node; arc = network->arc_next[arc]) {  \
                    nk_f64_t const weight = (nk_f64_t)network->arc_flows[arc] / mass;                                  \
                    nk_f64_t *product = gromov->products + (nk_size_t)network->arc_rows[arc] * columns + column;       \
                    *product = nk_f64_add_rn_##vendor##_(*product, nk_f64_mul_rn_##vendor##_(weight, distance));       \
                }                                                                                                      \
            }                                                                                                          \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        nk_u32_t const tile_rows = (nk_u32_t)nk_size_divide_round_up_(rows, 4),                                        \
                       tile_columns = (nk_u32_t)nk_size_divide_round_up_(columns, 4);                                  \
        for (nk_u32_t tile = thread; tile < tile_rows * tile_columns; tile += team) {                                  \
            nk_u32_t const row_begin = tile / tile_columns * 4, column_begin = tile % tile_columns * 4;                \
            nk_f64_t sums[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};                            \
            for (nk_u32_t inner = 0; inner != rows; ++inner) {                                                         \
                nk_f64_t left[4], right[4];                                                                            \
                for (int lane = 0; lane != 4; ++lane) {                                                                \
                    left[lane] = row_begin + lane < rows                                                               \
                                     ? gromov->row_distances[(nk_size_t)inner * rows + row_begin + lane]               \
                                     : 0;                                                                              \
                    right[lane] = column_begin + lane < columns                                                        \
                                      ? gromov->products[(nk_size_t)inner * columns + column_begin + lane]             \
                                      : 0;                                                                             \
                }                                                                                                      \
                for (int cell = 0; cell != 16; ++cell)                                                                 \
                    sums[cell / 4][cell % 4] = nk_f64_add_rn_##vendor##_(                                              \
                        sums[cell / 4][cell % 4], nk_f64_mul_rn_##vendor##_(left[cell / 4], right[cell % 4]));         \
            }                                                                                                          \
            for (int cell = 0; cell != 16; ++cell) {                                                                   \
                nk_u32_t const row = row_begin + cell / 4, column = column_begin + cell % 4;                           \
                if (row < rows && column < columns)                                                                    \
                    gromov->vertex_gradient[(nk_size_t)row * columns + column] = sums[cell / 4][cell % 4];             \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Σ G × w and Σ Gᵥ × w over the plan's arcs by column, then row, ascending, the line search's               \
     *  score and curvature, which every thread sums alike in the order the serial solver sorts its                    \
     *  arcs into. */                                                                                                  \
    NUMKONG_DEVICE void nk_shapes_arc_scores_f32_##vendor##_(                                                          \
        nk_shapes_network_simt_t const *network, nk_shapes_gromov_f32_simt_t const *gromov, nk_f64_t *scores) {        \
        nk_u32_t const no_node = 0xFFFFFFFFu, columns = network->columns;                                              \
        nk_f64_t const mass = (nk_f64_t)((nk_size_t)network->rows * columns);                                          \
        scores[0] = 0, scores[1] = 0;                                                                                  \
        for (nk_u32_t column = 0; column != columns; ++column)                                                         \
            for (nk_u32_t arc = nk_shapes_column_arc_simt_(network, column, 0); arc != no_node;                        \
                 arc = nk_shapes_column_arc_simt_(network, column, network->arc_rows[arc] + 1)) {                      \
                nk_size_t const cell = (nk_size_t)network->arc_rows[arc] * columns + column;                           \
                nk_f64_t const weight = (nk_f64_t)network->arc_flows[arc] / mass;                                      \
                scores[0] = nk_f64_add_rn_##vendor##_(scores[0],                                                       \
                                                      nk_f64_mul_rn_##vendor##_(gromov->gradient[cell], weight));      \
                scores[1] = nk_f64_add_rn_##vendor##_(                                                                 \
                    scores[1], nk_f64_mul_rn_##vendor##_(gromov->vertex_gradient[cell], weight));                      \
            }                                                                                                          \
        /* Every thread walks the arcs, so none may reset them before the slowest is done */                           \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Moves the plan and its gradient a Frank-Wolfe step, keeping @p keep of them and taking                          \
     *  @p step of the vertex in @p network , rounded as @c nk_shapes_plan_step_f64_serial_ rounds                     \
     *  it and every capability does. */                                                                               \
    NUMKONG_DEVICE void nk_shapes_plan_step_f32_##vendor##_(                                                           \
        nk_shapes_network_simt_t const *network, nk_shapes_gromov_f32_simt_t *gromov, nk_f64_t keep, nk_f64_t step) {  \
        nk_u32_t const no_node = 0xFFFFFFFFu, columns = network->columns;                                              \
        nk_f64_t const mass = (nk_f64_t)((nk_size_t)network->rows * columns);                                          \
        for (nk_size_t cell = network->thread; cell < (nk_size_t)network->rows * columns; cell += network->team)       \
            gromov->plan[cell] = nk_f64_mul_rn_##vendor##_(keep, gromov->plan[cell]),                                  \
            gromov->gradient[cell] = nk_f64_add_rn_##vendor##_(                                                        \
                nk_f64_mul_rn_##vendor##_(keep, gromov->gradient[cell]),                                               \
                nk_f64_mul_rn_##vendor##_(step, gromov->vertex_gradient[cell]));                                       \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t column = network->thread; column < columns; column += network->team)                             \
            for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc]) {          \
                nk_f64_t *plan = gromov->plan + (nk_size_t)network->arc_rows[arc] * columns + column;                  \
                *plan = nk_f64_add_rn_##vendor##_(                                                                     \
                    *plan, nk_f64_mul_rn_##vendor##_(step, (nk_f64_t)network->arc_flows[arc] / mass));                 \
            }                                                                                                          \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The product plan and its gradient, the outer product of the two matrices' row sums, returning                   \
     *  its ⟨G, P⟩ summed along each row and then over the rows, as the serial solver sums it. */                  \
    NUMKONG_DEVICE nk_f64_t nk_shapes_product_start_f32_##vendor##_(nk_shapes_network_simt_t const *network,           \
                                                                    nk_shapes_gromov_f32_simt_t *gromov) {             \
        nk_u32_t const rows = network->rows, columns = network->columns;                                               \
        nk_f64_t const mass = (nk_f64_t)((nk_size_t)rows * columns);                                                   \
        /* The vertex gradient holds the column sums, and the products each row's score */                             \
        for (nk_u32_t column = network->thread; column < columns; column += network->team) {                           \
            nk_f64_t column_sum = 0;                                                                                   \
            for (nk_u32_t other = 0; other != columns; ++other)                                                        \
                column_sum = nk_f64_add_rn_##vendor##_(column_sum,                                                     \
                                                       gromov->column_distances[(nk_size_t)other * columns + column]); \
            gromov->vertex_gradient[column] = column_sum;                                                              \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t row = network->thread; row < rows; row += network->team) {                                       \
            nk_f64_t row_sum = 0, row_score = 0;                                                                       \
            for (nk_u32_t other = 0; other != rows; ++other)                                                           \
                row_sum = nk_f64_add_rn_##vendor##_(row_sum, gromov->row_distances[(nk_size_t)row * rows + other]);    \
            for (nk_u32_t column = 0; column != columns; ++column) {                                                   \
                nk_size_t const cell = (nk_size_t)row * columns + column;                                              \
                gromov->plan[cell] = 1 / mass;                                                                         \
                gromov->gradient[cell] = nk_f64_div_rn_##vendor##_(                                                    \
                    nk_f64_mul_rn_##vendor##_(row_sum, gromov->vertex_gradient[column]), mass);                        \
                row_score = nk_f64_add_rn_##vendor##_(                                                                 \
                    row_score, nk_f64_mul_rn_##vendor##_(gromov->gradient[cell], gromov->plan[cell]));                 \
            }                                                                                                          \
            gromov->products[row] = row_score;                                                                         \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        nk_f64_t score = 0;                                                                                            \
        for (nk_u32_t row = 0; row != rows; ++row) score = nk_f64_add_rn_##vendor##_(score, gromov->products[row]);    \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        return score;                                                                                                  \
    }                                                                                                                  \
                                                                                                                       \
    /* Starts from the plan in @p network : its dense copy and its gradient, returning ⟨G, P⟩. */                      \
    NUMKONG_DEVICE nk_f64_t nk_shapes_plan_start_f32_##vendor##_(nk_shapes_network_simt_t const *network,              \
                                                                 nk_shapes_gromov_f32_simt_t *gromov) {                \
        nk_u32_t const no_node = 0xFFFFFFFFu, columns = network->columns;                                              \
        nk_f64_t const mass = (nk_f64_t)((nk_size_t)network->rows * columns);                                          \
        for (nk_size_t cell = network->thread; cell < (nk_size_t)network->rows * columns; cell += network->team)       \
            gromov->plan[cell] = 0;                                                                                    \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t column = network->thread; column < columns; column += network->team)                             \
            for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc])            \
                gromov->plan[(nk_size_t)network->arc_rows[arc] * columns + column] =                                   \
                    (nk_f64_t)network->arc_flows[arc] / mass;                                                          \
        nk_shapes_vertex_gradient_f32_##vendor##_(network, gromov);                                                    \
        /* The serial start steps a zero gradient by a whole step, which turns −0 into +0 */                           \
        for (nk_size_t cell = network->thread; cell < (nk_size_t)network->rows * columns; cell += network->team)       \
            gromov->gradient[cell] = nk_f64_add_rn_##vendor##_(0.0, gromov->vertex_gradient[cell]);                    \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        nk_f64_t scores[2];                                                                                            \
        nk_shapes_arc_scores_f32_##vendor##_(network, gromov, scores);                                                 \
        return scores[0];                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* Loads a plan the team's save left at @p saved into the emptied @p network . */                                  \
    NUMKONG_DEVICE void nk_shapes_network_load_##vendor##_(nk_shapes_network_simt_t *network, nk_u32_t const *saved,   \
                                                           nk_u32_t saved_arcs) {                                      \
        nk_shapes_network_reset_##vendor##_(network);                                                                  \
        if (network->thread == 0)                                                                                      \
            for (nk_u32_t arc = 0; arc != saved_arcs; ++arc) {                                                         \
                nk_u32_t const flow = saved[2 * saved_arcs + arc];                                                     \
                if (!flow) continue;                                                                                   \
                nk_u32_t const row = saved[arc], column = saved[saved_arcs + arc];                                     \
                nk_shapes_network_ship_simt_(network, row, column, flow);                                              \
                network->row_supplies[row] -= flow, network->column_demands[column] -= flow;                           \
            }                                                                                                          \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Frank-Wolfe from the start already in @p gromov , of ⟨G, P⟩ @p plan_score : up to 32                        \
     *  steps toward exact transport vertices with closed-form line searches, until the gap in loss                    \
     *  units is within the network's tolerance, rounding every step as the serial solver does.                        \
     *  Equal clouds open each start's assignment under the column potentials' floor, the negated                      \
     *  @p ceiling . Returns the last ⟨G, P⟩. */                                                                   \
    NUMKONG_DEVICE nk_f64_t nk_shapes_frank_wolfe_f32_##vendor##_(                                                     \
        nk_shapes_network_simt_t *network, nk_shapes_potentials_f64_simt_t *potentials,                                \
        nk_shapes_gromov_f32_simt_t *gromov, nk_f64_t plan_score, nk_f64_t ceiling, unsigned *parity) {                \
        int const simplex = network->rows != network->columns;                                                         \
        nk_shapes_network_reset_##vendor##_(network);                                                                  \
        if (simplex && network->thread == 0) nk_shapes_tree_northwest_simt_(network);                                  \
        for (int step_index = 0; step_index != 32; ++step_index) {                                                     \
            if (simplex) nk_shapes_simplex_gradient_f32_##vendor##_(network, potentials, gromov, parity);              \
            else                                                                                                       \
                nk_shapes_assignment_f32_##vendor##_(network, potentials, gromov, NUMKONG_NULL, step_index == 0,       \
                                                     -ceiling, parity);                                                \
            nk_shapes_vertex_gradient_f32_##vendor##_(network, gromov);                                                \
            nk_f64_t scores[2];                                                                                        \
            nk_shapes_arc_scores_f32_##vendor##_(network, gromov, scores);                                             \
            if (nk_f64_mul_rn_##vendor##_(4.0, nk_f64_sub_rn_##vendor##_(scores[0], plan_score)) <=                    \
                potentials->tolerance)                                                                                 \
                break;                                                                                                 \
            nk_f64_t const step = nk_shapes_gromov_line_search_f64_##vendor##_(scores[0], scores[1], plan_score);      \
            if (step == 0) break;                                                                                      \
            nk_f64_t const keep = nk_f64_sub_rn_##vendor##_(1.0, step);                                                \
            nk_shapes_plan_step_f32_##vendor##_(network, gromov, keep, step);                                          \
            plan_score = nk_shapes_gromov_mix_f64_##vendor##_(plan_score, scores, keep, step);                         \
        }                                                                                                              \
        return plan_score;                                                                                             \
    }                                                                                                                  \
                                                                                                                       \
    /* Σ Dᵢⱼ² / count² of one cloud's distances, each row's sum by one thread and then the                      \
     *  rows' in ascending order by every thread, as the serial solver sums them, with the largest                     \
     *  distance in @p reach . Each row's sum and largest distance pass through the vertex gradient                    \
     *  and the products of @p gromov . */                                                                             \
    NUMKONG_DEVICE nk_f64_t nk_shapes_distance_spread_f32_##vendor##_(                                                 \
        nk_shapes_network_simt_t *network, nk_shapes_gromov_f32_simt_t *gromov, nk_f64_t const *distances,             \
        nk_u32_t count, nk_f64_t *reach) {                                                                             \
        for (nk_u32_t row = network->thread; row < count; row += network->team) {                                      \
            nk_f64_t row_spread = 0, largest = 0;                                                                      \
            for (nk_u32_t other = 0; other != count; ++other) {                                                        \
                nk_f64_t const distance = distances[(nk_size_t)row * count + other];                                   \
                row_spread = nk_f64_add_rn_##vendor##_(row_spread, nk_f64_mul_rn_##vendor##_(distance, distance));     \
                largest = distance > largest ? distance : largest;                                                     \
            }                                                                                                          \
            gromov->vertex_gradient[row] = row_spread, gromov->products[row] = largest;                                \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        nk_f64_t spread = 0, largest = 0;                                                                              \
        for (nk_u32_t row = 0; row != count; ++row) {                                                                  \
            spread = nk_f64_add_rn_##vendor##_(spread, gromov->vertex_gradient[row]);                                  \
            largest = gromov->products[row] > largest ? gromov->products[row] : largest;                               \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        *reach = largest;                                                                                              \
        return nk_f64_div_rn_##vendor##_(spread, (nk_f64_t)((nk_size_t)count * count));                                \
    }                                                                                                                  \
                                                                                                                       \
    /* The distances within a cloud of f32 points, rounded as @c nk_shapes_distances_f64_serial_                       \
     *  rounds them, times @p factor , the power of two moving them onto the pair's unit. */                           \
    NUMKONG_DEVICE void nk_shapes_distances_f32_##vendor##_(nk_shapes_network_simt_t const *network,                   \
                                                            nk_f32_t const *axes, nk_size_t axis_stride,               \
                                                            nk_u32_t count, nk_f64_t factor, nk_f64_t *distances) {    \
        for (nk_size_t cell = network->thread; cell < (nk_size_t)count * count; cell += network->team) {               \
            nk_size_t const first = cell / count, second = cell % count;                                               \
            nk_f64_t const delta_x = (nk_f64_t)axes[first] - (nk_f64_t)axes[second];                                   \
            nk_f64_t const delta_y = (nk_f64_t)axes[axis_stride + first] - (nk_f64_t)axes[axis_stride + second];       \
            nk_f64_t const delta_z = (nk_f64_t)axes[2 * axis_stride + first] -                                         \
                                     (nk_f64_t)axes[2 * axis_stride + second];                                         \
            distances[cell] = nk_f64_mul_rn_##vendor##_(                                                               \
                factor, nk_sqrt_f64_##vendor##_(nk_f64_add_rn_##vendor##_(                                             \
                            nk_f64_add_rn_##vendor##_(nk_f64_mul_rn_##vendor##_(delta_x, delta_x),                     \
                                                      nk_f64_mul_rn_##vendor##_(delta_y, delta_y)),                    \
                            nk_f64_mul_rn_##vendor##_(delta_z, delta_z))));                                            \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
    /* The orthogonal Procrustes fit of the dense plan over f32 points, in F64 with the                                \
     *  determinant's sign moved into V, as the serial fit takes it. Left in @p fit in every                           \
     *  thread. */                                                                                                     \
    NUMKONG_DEVICE void nk_shapes_plan_fit_f32_##vendor##_(                                                            \
        nk_shapes_network_simt_t *network, nk_shapes_gromov_f32_simt_t const *gromov, nk_f32_t const *row_axes,        \
        nk_size_t row_stride, nk_f32_t const *column_axes, nk_size_t column_stride, nk_f64_t *fit) {                   \
        nk_u32_t const rows = network->rows, columns = network->columns;                                               \
        nk_f64_t sums[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};                                                                \
        for (nk_u32_t column = network->thread; column < columns; column += network->team) {                           \
            nk_f64_t const column_point[3] = {column_axes[column], column_axes[column_stride + column],                \
                                              column_axes[2 * column_stride + column]};                                \
            for (nk_u32_t row = 0; row != rows; ++row) {                                                               \
                nk_f64_t const weight = gromov->plan[(nk_size_t)row * columns + column];                               \
                nk_f64_t const row_point[3] = {row_axes[row], row_axes[row_stride + row],                              \
                                               row_axes[2 * row_stride + row]};                                        \
                for (int axes = 0; axes != 9; ++axes)                                                                  \
                    sums[axes] += weight * column_point[axes / 3] * row_point[axes % 3];                               \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sum_f64_##vendor##_(network, sums, 9);                                                          \
        nk_f64_t svd_left[9], svd_diagonal[9], svd_right[9];                                                           \
        nk_svd3x3_f64_##vendor##_(sums, svd_left, svd_diagonal, svd_right);                                            \
        /* The McAdams factors are proper, so det H's sign moves into V to fit over O(3) */                            \
        if (nk_det3x3_f64_##vendor##_(sums) < 0)                                                                       \
            svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];                  \
        nk_rotation_from_svd_f64_##vendor##_(svd_left, svd_right, fit);                                                \
    }                                                                                                                  \
                                                                                                                       \
    /* The distances within a cloud of f16 points at @p distance_scale , rounded to integers. */                       \
    NUMKONG_DEVICE void nk_shapes_distances_f16_##vendor##_(                                                           \
        nk_shapes_network_simt_t const *network, nk_f16_t const *axes, nk_size_t axis_stride, nk_u32_t count,          \
        nk_f32_t distance_scale, nk_u32_t *distances) {                                                                \
        for (nk_size_t cell = network->thread; cell < (nk_size_t)count * count; cell += network->team) {               \
            nk_size_t const first = cell / count, second = cell % count;                                               \
            nk_f32_t first_x, first_y, first_z, second_x, second_y, second_z;                                          \
            nk_f16_to_f32_simt_(axes + first, &first_x);                                                               \
            nk_f16_to_f32_simt_(axes + axis_stride + first, &first_y);                                                 \
            nk_f16_to_f32_simt_(axes + 2 * axis_stride + first, &first_z);                                             \
            nk_f16_to_f32_simt_(axes + second, &second_x);                                                             \
            nk_f16_to_f32_simt_(axes + axis_stride + second, &second_y);                                               \
            nk_f16_to_f32_simt_(axes + 2 * axis_stride + second, &second_z);                                           \
            nk_f32_t const delta_x = first_x - second_x, delta_y = first_y - second_y, delta_z = first_z - second_z;   \
            nk_f32_t const squares = nk_f32_add_rn_##vendor##_(                                                        \
                nk_f32_add_rn_##vendor##_(nk_f32_mul_rn_##vendor##_(delta_x, delta_x),                                 \
                                          nk_f32_mul_rn_##vendor##_(delta_y, delta_y)),                                \
                nk_f32_mul_rn_##vendor##_(delta_z, delta_z));                                                          \
            distances[cell] = __float2uint_rn(nk_f32_sqrt_rn_##vendor##_(squares) * distance_scale);                   \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Σ Dᵢⱼ² / count² of one cloud's fixed-point distances, the same in every thread. */                              \
    NUMKONG_DEVICE nk_i64_t nk_shapes_distance_spread_f16_##vendor##_(nk_shapes_network_simt_t *network,               \
                                                                      nk_u32_t const *distances, nk_u32_t count) {     \
        nk_i64_t spread[1] = {0};                                                                                      \
        for (nk_size_t cell = network->thread; cell < (nk_size_t)count * count; cell += network->team)                 \
            spread[0] += (nk_i64_t)distances[cell] * distances[cell];                                                  \
        nk_shapes_team_sum_i64_##vendor##_(network, spread, 1);                                                        \
        return spread[0] / ((nk_i64_t)count * count);                                                                  \
    }                                                                                                                  \
                                                                                                                       \
    /* Dx × V × Dy into @p target for the plan V in @p network , in sums of flow × Dx × Dy: V × Dy                \
     *  into @c products from the arcs first, then its product by the symmetric Dx, 4 × 4 per                         \
     *  thread. */                                                                                                     \
    NUMKONG_DEVICE void nk_shapes_distance_gradient_f16_##vendor##_(                                                   \
        nk_shapes_network_simt_t const *network, nk_shapes_gromov_f16_simt_t const *gromov, nk_i64_t *target) {        \
        nk_u32_t const no_node = 0xFFFFFFFFu, rows = network->rows, columns = network->columns;                        \
        unsigned const thread = network->thread, team = network->team;                                                 \
        for (nk_size_t cell = thread; cell < (nk_size_t)rows * columns; cell += team) gromov->products[cell] = 0;      \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t column = thread; column < columns; column += team)                                               \
            for (nk_u32_t arc_column = 0; arc_column != columns; ++arc_column)                                         \
                for (nk_u32_t arc = network->column_arcs[arc_column]; arc != no_node; arc = network->arc_next[arc])    \
                    gromov->products[(nk_size_t)network->arc_rows[arc] * columns + column] +=                          \
                        (nk_i64_t)network->arc_flows[arc] *                                                            \
                        gromov->column_distances[(nk_size_t)arc_column * columns + column];                            \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        nk_u32_t const tile_rows = (nk_u32_t)nk_size_divide_round_up_(rows, 4),                                        \
                       tile_columns = (nk_u32_t)nk_size_divide_round_up_(columns, 4);                                  \
        for (nk_u32_t tile = thread; tile < tile_rows * tile_columns; tile += team) {                                  \
            nk_u32_t const row_begin = tile / tile_columns * 4, column_begin = tile % tile_columns * 4;                \
            nk_i64_t sums[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};                            \
            for (nk_u32_t inner = 0; inner != rows; ++inner) {                                                         \
                nk_i64_t left[4], right[4];                                                                            \
                for (int lane = 0; lane != 4; ++lane) {                                                                \
                    left[lane] = row_begin + lane < rows                                                               \
                                     ? gromov->row_distances[(nk_size_t)inner * rows + row_begin + lane]               \
                                     : 0;                                                                              \
                    right[lane] = column_begin + lane < columns                                                        \
                                      ? gromov->products[(nk_size_t)inner * columns + column_begin + lane]             \
                                      : 0;                                                                             \
                }                                                                                                      \
                for (int cell = 0; cell != 16; ++cell) sums[cell / 4][cell % 4] += left[cell / 4] * right[cell % 4];   \
            }                                                                                                          \
            for (int cell = 0; cell != 16; ++cell) {                                                                   \
                nk_u32_t const row = row_begin + cell / 4, column = column_begin + cell % 4;                           \
                if (row < rows && column < columns)                                                                    \
                    target[(nk_size_t)row * columns + column] = sums[cell / 4][cell % 4];                              \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Σ flow × G and Σ flow × G_vertex over the arcs in @p network , on the transport's shifted                   \
     *  scale, the line search's score and curvature, the same in every thread. */                                     \
    NUMKONG_DEVICE void nk_shapes_vertex_scores_f16_##vendor##_(                                                       \
        nk_shapes_network_simt_t *network, nk_shapes_gromov_f16_simt_t const *gromov, nk_i64_t *scores) {              \
        nk_u32_t const no_node = 0xFFFFFFFFu, columns = network->columns;                                              \
        int const shift = network->gradient_shift;                                                                     \
        scores[0] = 0, scores[1] = 0;                                                                                  \
        for (nk_u32_t column = network->thread; column < columns; column += network->team)                             \
            for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc]) {          \
                nk_size_t const cell = (nk_size_t)network->arc_rows[arc] * columns + column;                           \
                nk_i64_t const flow = network->arc_flows[arc];                                                         \
                scores[0] += flow * (gromov->gradient[cell] >> shift);                                                 \
                scores[1] += flow * (gromov->vertex_gradient[cell] >> shift);                                          \
            }                                                                                                          \
        nk_shapes_team_sum_i64_##vendor##_(network, scores, 2);                                                        \
    }                                                                                                                  \
                                                                                                                       \
    /* Moves the gradient and the dense plan a Frank-Wolfe step of @p step_fraction / 2³² toward the                 \
     *  vertex in @p network , returning the moved ⟨G, P⟩. ⟨V, G⟩ = ⟨P, Gᵥ⟩, as Dx and Dy are            \
     *  symmetric, so the score needs no sum over the cells. */                                                        \
    NUMKONG_DEVICE nk_i64_t nk_shapes_plan_step_f16_##vendor##_(                                                       \
        nk_shapes_network_simt_t const *network, nk_shapes_gromov_f16_simt_t *gromov, nk_u64_t step_fraction,          \
        nk_i64_t plan_score, nk_i64_t const *scores) {                                                                 \
        nk_u32_t const no_node = 0xFFFFFFFFu, columns = network->columns;                                              \
        nk_size_t const cells = (nk_size_t)network->rows * columns;                                                    \
        nk_u64_t const keep_fraction = (1ull << 32) - step_fraction;                                                   \
        nk_f32_t const keep = (nk_f32_t)keep_fraction * 0x1p-32f, step = (nk_f32_t)step_fraction * 0x1p-32f;           \
        for (nk_size_t cell = network->thread; cell < cells; cell += network->team)                                    \
            gromov->gradient[cell] = (nk_i64_t)(nk_shapes_mix_simt_((nk_u64_t)gromov->gradient[cell], keep_fraction) + \
                                                nk_shapes_mix_simt_((nk_u64_t)gromov->vertex_gradient[cell],           \
                                                                    step_fraction)),                                   \
            gromov->plan[cell] *= keep;                                                                                \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t column = network->thread; column < columns; column += network->team)                             \
            for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc])            \
                gromov->plan[(nk_size_t)network->arc_rows[arc] * columns + column] +=                                  \
                    step * ((nk_f32_t)network->arc_flows[arc] / (nk_f32_t)cells);                                      \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        nk_u64_t const towards = nk_shapes_mix_simt_((nk_u64_t)plan_score, keep_fraction) +                            \
                                 nk_shapes_mix_simt_((nk_u64_t)scores[0], step_fraction);                              \
        nk_u64_t const away = nk_shapes_mix_simt_((nk_u64_t)scores[0], keep_fraction) +                                \
                              nk_shapes_mix_simt_((nk_u64_t)scores[1], step_fraction);                                 \
        return (nk_i64_t)(nk_shapes_mix_simt_(towards, keep_fraction) + nk_shapes_mix_simt_(away, step_fraction));     \
    }                                                                                                                  \
                                                                                                                       \
    /* The product plan, whose gradient is the outer product of the two matrices' row sums,                            \
     *  returning its ⟨G, P⟩. */                                                                                   \
    NUMKONG_DEVICE nk_i64_t nk_shapes_product_start_f16_##vendor##_(nk_shapes_network_simt_t *network,                 \
                                                                    nk_shapes_gromov_f16_simt_t *gromov) {             \
        nk_u32_t const rows = network->rows, columns = network->columns;                                               \
        nk_f32_t const weight = 1.0f / (nk_f32_t)((nk_size_t)rows * columns);                                          \
        /* The products hold the column sums until the steps need them */                                              \
        for (nk_u32_t column = network->thread; column < columns; column += network->team) {                           \
            nk_i64_t column_sum = 0;                                                                                   \
            for (nk_u32_t other = 0; other != columns; ++other)                                                        \
                column_sum += gromov->column_distances[(nk_size_t)other * columns + column];                           \
            gromov->products[column] = column_sum;                                                                     \
        }                                                                                                              \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        nk_i64_t score[1] = {0};                                                                                       \
        for (nk_u32_t row = network->thread; row < rows; row += network->team) {                                       \
            nk_i64_t row_sum = 0;                                                                                      \
            for (nk_u32_t other = 0; other != rows; ++other)                                                           \
                row_sum += gromov->row_distances[(nk_size_t)row * rows + other];                                       \
            for (nk_u32_t column = 0; column != columns; ++column) {                                                   \
                nk_i64_t const gradient = row_sum * gromov->products[column];                                          \
                gromov->plan[(nk_size_t)row * columns + column] = weight;                                              \
                gromov->gradient[(nk_size_t)row * columns + column] = gradient;                                        \
                score[0] += gradient >> network->gradient_shift;                                                       \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sum_i64_##vendor##_(network, score, 1);                                                         \
        return score[0];                                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* Starts from the plan in @p network : its dense copy and its gradient, returning its ⟨G,                       \
     *  P⟩. */                                                                                                       \
    NUMKONG_DEVICE nk_i64_t nk_shapes_plan_start_f16_##vendor##_(nk_shapes_network_simt_t *network,                    \
                                                                 nk_shapes_gromov_f16_simt_t *gromov) {                \
        nk_u32_t const no_node = 0xFFFFFFFFu, columns = network->columns;                                              \
        nk_size_t const cells = (nk_size_t)network->rows * columns;                                                    \
        for (nk_size_t cell = network->thread; cell < cells; cell += network->team) gromov->plan[cell] = 0;            \
        nk_shapes_team_sync_##vendor##_(network);                                                                      \
        for (nk_u32_t column = network->thread; column < columns; column += network->team)                             \
            for (nk_u32_t arc = network->column_arcs[column]; arc != no_node; arc = network->arc_next[arc])            \
                gromov->plan[(nk_size_t)network->arc_rows[arc] * columns + column] =                                   \
                    (nk_f32_t)network->arc_flows[arc] / (nk_f32_t)cells;                                               \
        nk_shapes_distance_gradient_f16_##vendor##_(network, gromov, gromov->gradient);                                \
        nk_i64_t scores[2];                                                                                            \
        nk_shapes_vertex_scores_f16_##vendor##_(network, gromov, scores);                                              \
        return scores[0];                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* Frank-Wolfe from the start already in @p gromov , of ⟨G, P⟩ @p plan_score : up to 32 steps                  \
     *  toward exact transport vertices with closed-form line searches, until the gap is within the                    \
     *  pair's tolerance, as the serial solver takes them. Leaves the last ⟨G, P⟩ in @p plan_score ,               \
     *  and tells whether every path reached a column. */                                                              \
    NUMKONG_DEVICE int nk_shapes_frank_wolfe_f16_##vendor##_(nk_shapes_network_simt_t *network,                        \
                                                             nk_shapes_gromov_f16_simt_t *gromov,                      \
                                                             nk_i64_t *plan_score, unsigned *parity) {                 \
        int const simplex = network->rows != network->columns;                                                         \
        nk_shapes_network_reset_##vendor##_(network);                                                                  \
        if (simplex && network->thread == 0) {                                                                         \
            nk_shapes_tree_northwest_simt_(network);                                                                   \
            nk_shapes_tree_order_simt_(network);                                                                       \
        }                                                                                                              \
        for (int step_index = 0; step_index != 32; ++step_index) {                                                     \
            if (simplex) nk_shapes_simplex_f16_##vendor##_(network, NUMKONG_NULL, parity);                             \
            else if (!nk_shapes_transport_f16_##vendor##_(network, NUMKONG_NULL, step_index == 0, parity)) return 0;   \
            nk_shapes_distance_gradient_f16_##vendor##_(network, gromov, gromov->vertex_gradient);                     \
            nk_i64_t scores[2];                                                                                        \
            nk_shapes_vertex_scores_f16_##vendor##_(network, gromov, scores);                                          \
            nk_f32_t const slope = (nk_f32_t)(scores[0] - *plan_score);                                                \
            if (4 * slope <= gromov->gap_tolerance) break;                                                             \
            nk_f32_t const curvature = (nk_f32_t)(scores[1] - 2 * scores[0] + *plan_score);                            \
            nk_f32_t const quadratic = -2 * curvature, linear = -4 * slope;                                            \
            nk_f32_t step = quadratic + linear < 0 ? 1 : 0;                                                            \
            if (quadratic > 0) {                                                                                       \
                step = -linear / (2 * quadratic);                                                                      \
                step = step < 0 ? 0 : step > 1 ? 1 : step;                                                             \
            }                                                                                                          \
            nk_u64_t const step_fraction = (nk_u64_t)(step * 0x1p32f);                                                 \
            if (!step_fraction) break;                                                                                 \
            *plan_score = nk_shapes_plan_step_f16_##vendor##_(network, gromov, step_fraction, *plan_score, scores);    \
        }                                                                                                              \
        return 1;                                                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The orthogonal Procrustes fit of the dense plan over f16 points, in F32 with the                                \
     *  determinant's sign moved into V, as the serial fit takes it. Left in @p fit in every                           \
     *  thread. */                                                                                                     \
    NUMKONG_DEVICE void nk_shapes_plan_fit_f16_##vendor##_(                                                            \
        nk_shapes_network_simt_t *network, nk_shapes_gromov_f16_simt_t const *gromov, nk_f16_t const *row_axes,        \
        nk_size_t row_stride, nk_f16_t const *column_axes, nk_size_t column_stride, nk_f32_t *fit) {                   \
        nk_u32_t const rows = network->rows, columns = network->columns;                                               \
        nk_f32_t sums[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};                                                                \
        for (nk_u32_t column = network->thread; column < columns; column += network->team) {                           \
            nk_f32_t column_point[3];                                                                                  \
            nk_f16_to_f32_simt_(column_axes + column, &column_point[0]);                                               \
            nk_f16_to_f32_simt_(column_axes + column_stride + column, &column_point[1]);                               \
            nk_f16_to_f32_simt_(column_axes + 2 * column_stride + column, &column_point[2]);                           \
            for (nk_u32_t row = 0; row != rows; ++row) {                                                               \
                nk_f32_t const weight = gromov->plan[(nk_size_t)row * columns + column];                               \
                nk_f32_t row_point[3];                                                                                 \
                nk_f16_to_f32_simt_(row_axes + row, &row_point[0]);                                                    \
                nk_f16_to_f32_simt_(row_axes + row_stride + row, &row_point[1]);                                       \
                nk_f16_to_f32_simt_(row_axes + 2 * row_stride + row, &row_point[2]);                                   \
                for (int axes = 0; axes != 9; ++axes)                                                                  \
                    sums[axes] += weight * column_point[axes / 3] * row_point[axes % 3];                               \
            }                                                                                                          \
        }                                                                                                              \
        nk_shapes_team_sum_f32_##vendor##_(network, sums, 9);                                                          \
        nk_f32_t svd_left[9], svd_diagonal[9], svd_right[9];                                                           \
        nk_svd3x3_f32_simt_(sums, svd_left, svd_diagonal, svd_right);                                                  \
        /* The McAdams factors are proper, so det H's sign moves into V to fit over O(3) */                            \
        if (nk_det3x3_f32_simt_(sums) < 0)                                                                             \
            svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];                  \
        nk_rotation_from_svd_f32_simt_(svd_left, svd_right, fit);                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Solves the team's flips of a launch's @p items items, the block's scratch at @p shared and                      \
     *  the team's state at @p state . Wasserstein-Procrustes finishes each pair in its last flip;                     \
     *  for Gromov-Wasserstein, each flip only leaves its record and best plan. */                                     \
    NUMKONG_DEVICE void nk_wassersteinprocrustes_walk_f32_##vendor##_(                                                 \
        nk_shapes_transport_schedule_simt_t const *schedule, nk_shapes_team_simt_t const *team, nk_size_t items,       \
        void *shared, void *state, int *last) {                                                                        \
        unsigned parity = 0;                                                                                           \
        nk_u32_t const plan_arcs = 2 * schedule->class_ceiling;                                                        \
        for (nk_size_t step = team->first;; step += team->count) {                                                     \
            /* Teams of blocks walk their class in step, one-warp blocks take queue items */                           \
            nk_size_t const item = team->region ? step : nk_shapes_next_item_##vendor##_(schedule);                    \
            if (item >= items) break;                                                                                  \
            nk_size_t const slot_index = team->region && schedule->class_slots                                         \
                                             ? schedule->class_slots[item >> 3]                                        \
                                             : nk_shapes_item_slot_simt_(schedule, item >> 3);                         \
            if (slot_index >= schedule->pairs) break;                                                                  \
            nk_size_t const pair = schedule->pair_begin + slot_index;                                                  \
            unsigned char *slot = schedule->slots + slot_index * schedule->slot_stride;                                \
            int const flip = (int)(item & 7);                                                                          \
            void const *a = nk_shapes_pack_simt_(schedule->a_packed, pair / schedule->columns);                        \
            void const *b = nk_shapes_pack_simt_(schedule->b_packed, pair % schedule->columns);                        \
            int const swapped = nk_shapes_column_first_f32_simt_(a, b);                                                \
            void const *row_pack = swapped ? b : a, *column_pack = swapped ? a : b;                                    \
            /* The pair runs on the column cloud's unit, the row points moved onto it */                               \
            nk_f64_t const row_factor = nk_shapes_unit_f32_simt_(row_pack) / nk_shapes_unit_f32_simt_(column_pack);    \
            nk_u32_t const rows = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)row_pack)->points;                 \
            nk_u32_t const columns = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)column_pack)->points;           \
            nk_f64_t cost, rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                  \
            if (nk_shapes_pair_oversize_simt_(schedule, rows, columns, swapped) ||                                     \
                !nk_shapes_packs_finite_f32_simt_(row_pack, column_pack))                                              \
                cost = nk_f64_nan_();                                                                                  \
            else if (!rows || !columns) cost = rows == columns ? 0 : NUMKONG_F64_INF;                                  \
            else {                                                                                                     \
                nk_shapes_points_f32_simt_t points;                                                                    \
                nk_shapes_network_simt_t network;                                                                      \
                nk_shapes_team_carve_simt_(team, shared, state, rows, columns, sizeof(nk_f64_t), &network);            \
                nk_shapes_points_carve_f32_simt_(state, rows, columns, &points);                                       \
                nk_f64_t const radii = ((nk_shapes_packed_header_f64_t const *)row_pack)->max_radius * row_factor +    \
                                       ((nk_shapes_packed_header_f64_t const *)column_pack)->max_radius;               \
                nk_shapes_potentials_f64_simt_t potentials;                                                            \
                nk_shapes_potentials_carve_f64_simt_(                                                                  \
                    &network,                                                                                          \
                    radii * radii * (nk_f64_t)nk_shapes_transport_roundings_(nk_f32_k, rows + columns) *               \
                        nk_accumulation_error_bound(nk_f64_k),                                                         \
                    &potentials);                                                                                      \
                nk_size_t row_stride, column_stride;                                                                   \
                nk_f32_t const *row_axes = nk_shapes_packed_axes_f32_simt_(row_pack, &row_stride);                     \
                nk_f32_t const *column_axes = nk_shapes_packed_axes_f32_simt_(column_pack, &column_stride);            \
                nk_u32_t *saved_plan = schedule->gromov                                                                \
                                           ? (nk_u32_t *)(slot + schedule->plans_offset) + flip * 3 * plan_arcs        \
                                           : NUMKONG_NULL;                                                             \
                nk_shapes_load_rows_f32_simt_(&network, &points, row_axes, row_stride, rows, row_factor);              \
                nk_wassersteinprocrustes_flip_f32_##vendor##_(&network, &potentials, &points, column_axes,             \
                                                              column_stride, flip, &cost, rotation, saved_plan,        \
                                                              &parity);                                                \
            }                                                                                                          \
            if (team->rank != 0) continue;                                                                             \
            nk_shapes_record_f32_simt_(slot, nk_shapes_slot_records_simt_k, (nk_u32_t *)slot, flip, 8, cost, rotation, \
                                       last);                                                                          \
            if (*last && !schedule->gromov && threadIdx.x == 0)                                                        \
                nk_wassersteinprocrustes_finalize_f32_##vendor##_(schedule, pair,                                      \
                                                                  (nk_f64_t *)(slot + nk_shapes_slot_records_simt_k)); \
            __syncthreads();                                                                                           \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_wassersteinprocrustes_walk_f16_##vendor##_(                                                 \
        nk_shapes_transport_schedule_simt_t const *schedule, nk_shapes_team_simt_t const *team, nk_size_t items,       \
        void *shared, void *state, int *last) {                                                                        \
        unsigned parity = 0;                                                                                           \
        nk_u32_t const plan_arcs = 2 * schedule->class_ceiling;                                                        \
        for (nk_size_t step = team->first;; step += team->count) {                                                     \
            /* Teams of blocks walk their class in step, one-warp blocks take queue items */                           \
            nk_size_t const item = team->region ? step : nk_shapes_next_item_##vendor##_(schedule);                    \
            if (item >= items) break;                                                                                  \
            nk_size_t const slot_index = team->region && schedule->class_slots                                         \
                                             ? schedule->class_slots[item >> 3]                                        \
                                             : nk_shapes_item_slot_simt_(schedule, item >> 3);                         \
            if (slot_index >= schedule->pairs) break;                                                                  \
            nk_size_t const pair = schedule->pair_begin + slot_index;                                                  \
            unsigned char *slot = schedule->slots + slot_index * schedule->slot_stride;                                \
            int const flip = (int)(item & 7);                                                                          \
            void const *a = nk_shapes_pack_simt_(schedule->a_packed, pair / schedule->columns);                        \
            void const *b = nk_shapes_pack_simt_(schedule->b_packed, pair % schedule->columns);                        \
            int const swapped = nk_shapes_column_first_f16_simt_(a, b);                                                \
            void const *row_pack = swapped ? b : a, *column_pack = swapped ? a : b;                                    \
            /* The pair runs on the column cloud's unit, the row points moved onto it */                               \
            nk_f32_t const row_factor = nk_shapes_unit_f16_simt_(row_pack) / nk_shapes_unit_f16_simt_(column_pack);    \
            nk_u32_t const rows = ((nk_shapes_packed_header_f32_t const *)row_pack)->points;                           \
            nk_u32_t const columns = ((nk_shapes_packed_header_f32_t const *)column_pack)->points;                     \
            nk_f32_t cost, rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                  \
            if (nk_shapes_pair_oversize_simt_(schedule, rows, columns, swapped) ||                                     \
                !nk_shapes_packs_finite_f16_simt_(row_pack, column_pack))                                              \
                cost = nk_f32_nan_();                                                                                  \
            else if (!rows || !columns) cost = rows == columns ? 0 : NUMKONG_F32_INF;                                  \
            else {                                                                                                     \
                nk_shapes_points_f16_simt_t points;                                                                    \
                nk_shapes_network_simt_t network;                                                                      \
                nk_shapes_team_carve_simt_(team, shared, state, rows, columns, sizeof(nk_f32_t), &network);            \
                nk_shapes_points_carve_f16_simt_(state, rows, columns, &points);                                       \
                nk_f32_t const radii = ((nk_shapes_packed_header_f32_t const *)row_pack)->max_radius * row_factor +    \
                                       ((nk_shapes_packed_header_f32_t const *)column_pack)->max_radius;               \
                nk_shapes_network_fix_simt_(&network, radii * radii,                                                   \
                                            nk_shapes_transport_tolerance_f16_simt_(radii, rows + columns));           \
                nk_size_t row_stride, column_stride;                                                                   \
                nk_f16_t const *row_axes = nk_shapes_packed_axes_f16_simt_(row_pack, &row_stride);                     \
                nk_f16_t const *column_axes = nk_shapes_packed_axes_f16_simt_(column_pack, &column_stride);            \
                nk_u32_t *saved_plan = schedule->gromov                                                                \
                                           ? (nk_u32_t *)(slot + schedule->plans_offset) + flip * 3 * plan_arcs        \
                                           : NUMKONG_NULL;                                                             \
                nk_shapes_load_rows_f16_simt_(&network, &points, row_axes, row_stride, rows, row_factor);              \
                nk_wassersteinprocrustes_flip_f16_##vendor##_(&network, &points, column_axes, column_stride, flip,     \
                                                              &cost, rotation, saved_plan, &parity);                   \
            }                                                                                                          \
            if (team->rank != 0) continue;                                                                             \
            nk_shapes_record_f16_simt_(slot, nk_shapes_slot_records_simt_k, (nk_u32_t *)slot, flip, 8, cost, rotation, \
                                       last);                                                                          \
            if (*last && !schedule->gromov && threadIdx.x == 0)                                                        \
                nk_wassersteinprocrustes_finalize_f16_##vendor##_(schedule, pair,                                      \
                                                                  (nk_f32_t *)(slot + nk_shapes_slot_records_simt_k)); \
            __syncthreads();                                                                                           \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* Solves the team's starts of a launch's pairs, the block's scratch at @p shared and the team's                   \
     *  network at @p state , after the Wasserstein-Procrustes launch left every flip's record and                     \
     *  best plan in the pair's slot. */                                                                               \
    NUMKONG_DEVICE void nk_gromovwassersteins_walk_f32_##vendor##_(                                                    \
        nk_shapes_transport_schedule_simt_t const *schedule, nk_shapes_team_simt_t const *team, void *shared,          \
        void *state, int *last) {                                                                                      \
        unsigned parity = 0;                                                                                           \
        nk_u32_t const plan_arcs = 2 * schedule->class_ceiling;                                                        \
        for (nk_size_t item = team->first; item < schedule->pairs * 3; item += team->count) {                          \
            nk_size_t const slot_index = item / 3, pair = schedule->pair_begin + slot_index;                           \
            unsigned char *slot = schedule->slots + slot_index * schedule->slot_stride;                                \
            int const start = (int)(item % 3);                                                                         \
            void const *a = nk_shapes_pack_simt_(schedule->a_packed, pair / schedule->columns);                        \
            void const *b = nk_shapes_pack_simt_(schedule->b_packed, pair % schedule->columns);                        \
            int const swapped = nk_shapes_column_first_f32_simt_(a, b);                                                \
            void const *row_pack = swapped ? b : a, *column_pack = swapped ? a : b;                                    \
            /* The pair runs on the column cloud's unit, the row points moved onto it */                               \
            nk_f64_t const row_factor = nk_shapes_unit_f32_simt_(row_pack) / nk_shapes_unit_f32_simt_(column_pack);    \
            nk_u32_t const rows = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)row_pack)->points;                 \
            nk_u32_t const columns = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)column_pack)->points;           \
            nk_f64_t const *flip_records = (nk_f64_t const *)(slot + nk_shapes_slot_records_simt_k);                   \
            nk_f64_t loss, fit[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                       \
            if (nk_shapes_pair_oversize_simt_(schedule, rows, columns, swapped) ||                                     \
                !nk_shapes_packs_finite_f32_simt_(row_pack, column_pack))                                              \
                loss = nk_f64_nan_();                                                                                  \
            else if (!rows || !columns) loss = rows == columns ? 0 : NUMKONG_F64_INF;                                  \
            /* A start loads its own parity's plan; the product start loads none */                                    \
            else if (start < 2 &&                                                                                      \
                     !(flip_records[nk_gromov_start_flip_f32_simt_(flip_records, start) * nk_shapes_record_simt_k] <   \
                       NUMKONG_F64_INF))                                                                               \
                loss = NUMKONG_F64_INF;                                                                                \
            else {                                                                                                     \
                nk_shapes_network_simt_t network;                                                                      \
                nk_shapes_potentials_f64_simt_t potentials;                                                            \
                nk_shapes_gromov_f32_simt_t gromov;                                                                    \
                nk_shapes_team_carve_simt_(team, shared, state, rows, columns, 0, &network);                           \
                nk_shapes_gromov_carve_f32_simt_(slot + schedule->gromov_offset + start * schedule->gromov_stride,     \
                                                 schedule->class_ceiling, &gromov);                                    \
                nk_f64_t const radii = ((nk_shapes_packed_header_f64_t const *)row_pack)->max_radius * row_factor +    \
                                       ((nk_shapes_packed_header_f64_t const *)column_pack)->max_radius;               \
                nk_shapes_potentials_carve_f64_simt_(                                                                  \
                    &network,                                                                                          \
                    radii * radii * (nk_f64_t)nk_shapes_transport_roundings_(nk_f32_k, rows + columns) *               \
                        nk_accumulation_error_bound(nk_f64_k),                                                         \
                    &potentials);                                                                                      \
                nk_size_t row_stride, column_stride;                                                                   \
                nk_f32_t const *row_axes = nk_shapes_packed_axes_f32_simt_(row_pack, &row_stride);                     \
                nk_f32_t const *column_axes = nk_shapes_packed_axes_f32_simt_(column_pack, &column_stride);            \
                nk_shapes_distances_f32_##vendor##_(&network, row_axes, row_stride, rows, row_factor,                  \
                                                    gromov.row_distances);                                             \
                nk_shapes_distances_f32_##vendor##_(&network, column_axes, column_stride, columns, 1,                  \
                                                    gromov.column_distances);                                          \
                nk_f64_t row_reach, column_reach, plan_score;                                                          \
                nk_f64_t const row_spread = nk_shapes_distance_spread_f32_##vendor##_(                                 \
                    &network, &gromov, gromov.row_distances, rows, &row_reach);                                        \
                nk_f64_t const column_spread = nk_shapes_distance_spread_f32_##vendor##_(                              \
                    &network, &gromov, gromov.column_distances, columns, &column_reach);                               \
                if (start == 2) plan_score = nk_shapes_product_start_f32_##vendor##_(&network, &gromov);               \
                else {                                                                                                 \
                    int const flip = nk_gromov_start_flip_f32_simt_(flip_records, start);                              \
                    nk_shapes_network_load_##vendor##_(                                                                \
                        &network, (nk_u32_t const *)(slot + schedule->plans_offset) + flip * 3 * plan_arcs,            \
                        network.arcs);                                                                                 \
                    plan_score = nk_shapes_plan_start_f32_##vendor##_(&network, &gromov);                              \
                }                                                                                                      \
                plan_score = nk_shapes_frank_wolfe_f32_##vendor##_(&network, &potentials, &gromov, plan_score,         \
                                                                   nk_f64_mul_rn_##vendor##_(row_reach, column_reach), \
                                                                   &parity);                                           \
                loss = nk_shapes_gromov_loss_f32_##vendor##_(nk_f64_add_rn_##vendor##_(row_spread, column_spread),     \
                                                             plan_score);                                              \
                nk_shapes_plan_fit_f32_##vendor##_(&network, &gromov, row_axes, row_stride, column_axes,               \
                                                   column_stride, fit);                                                \
            }                                                                                                          \
            if (team->rank != 0) continue;                                                                             \
            nk_shapes_record_f32_simt_(slot, nk_shapes_slot_starts_simt_k, (nk_u32_t *)slot + 1, start, 3, loss, fit,  \
                                       last);                                                                          \
            if (*last && threadIdx.x == 0)                                                                             \
                nk_gromovwassersteins_finalize_f32_##vendor##_(schedule, pair,                                         \
                                                               (nk_f64_t *)(slot + nk_shapes_slot_starts_simt_k));     \
            __syncthreads();                                                                                           \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    NUMKONG_DEVICE void nk_gromovwassersteins_walk_f16_##vendor##_(                                                    \
        nk_shapes_transport_schedule_simt_t const *schedule, nk_shapes_team_simt_t const *team, void *shared,          \
        void *state, int *last) {                                                                                      \
        unsigned parity = 0;                                                                                           \
        nk_u32_t const plan_arcs = 2 * schedule->class_ceiling;                                                        \
        for (nk_size_t item = team->first; item < schedule->pairs * 3; item += team->count) {                          \
            nk_size_t const slot_index = item / 3, pair = schedule->pair_begin + slot_index;                           \
            unsigned char *slot = schedule->slots + slot_index * schedule->slot_stride;                                \
            int const start = (int)(item % 3);                                                                         \
            void const *a = nk_shapes_pack_simt_(schedule->a_packed, pair / schedule->columns);                        \
            void const *b = nk_shapes_pack_simt_(schedule->b_packed, pair % schedule->columns);                        \
            int const swapped = nk_shapes_column_first_f16_simt_(a, b);                                                \
            void const *row_pack = swapped ? b : a, *column_pack = swapped ? a : b;                                    \
            /* The pair runs on the column cloud's unit, the row points moved onto it */                               \
            nk_f32_t const row_factor = nk_shapes_unit_f16_simt_(row_pack) / nk_shapes_unit_f16_simt_(column_pack);    \
            nk_shapes_packed_header_f32_t const *row_header = (nk_shapes_packed_header_f32_t const *)row_pack;         \
            nk_shapes_packed_header_f32_t const *column_header = (nk_shapes_packed_header_f32_t const *)column_pack;   \
            nk_u32_t const rows = row_header->points, columns = column_header->points;                                 \
            nk_f32_t const radii = row_header->max_radius * row_factor + column_header->max_radius;                    \
            nk_f32_t const *flip_records = (nk_f32_t const *)(slot + nk_shapes_slot_records_simt_k);                   \
            nk_f32_t loss, fit[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                       \
            if (nk_shapes_pair_oversize_simt_(schedule, rows, columns, swapped) ||                                     \
                !nk_shapes_packs_finite_f16_simt_(row_pack, column_pack))                                              \
                loss = nk_f32_nan_();                                                                                  \
            else if (!rows || !columns) loss = rows == columns ? 0 : NUMKONG_F32_INF;                                  \
            /* A start loads its own parity's plan; the product start loads none */                                    \
            else if (start < 2 &&                                                                                      \
                     !(flip_records[nk_gromov_start_flip_f16_simt_(flip_records, start) * nk_shapes_record_simt_k] <   \
                       NUMKONG_F32_INF))                                                                               \
                loss = NUMKONG_F32_INF;                                                                                \
            else {                                                                                                     \
                nk_shapes_network_simt_t network;                                                                      \
                nk_shapes_gromov_f16_simt_t gromov;                                                                    \
                nk_shapes_team_carve_simt_(team, shared, state, rows, columns, 0, &network);                           \
                nk_f32_t const larger_radius = row_header->max_radius * row_factor > column_header->max_radius         \
                                                   ? row_header->max_radius * row_factor                               \
                                                   : column_header->max_radius;                                        \
                nk_shapes_gromov_carve_f16_simt_(slot + schedule->gromov_offset + start * schedule->gromov_stride,     \
                                                 schedule->class_ceiling, 2 * larger_radius,                           \
                                                 nk_shapes_transport_tolerance_f16_simt_(radii, rows + columns),       \
                                                 &network, &gromov);                                                   \
                nk_size_t row_stride, column_stride;                                                                   \
                nk_f16_t const *row_axes = nk_shapes_packed_axes_f16_simt_(row_pack, &row_stride);                     \
                nk_f16_t const *column_axes = nk_shapes_packed_axes_f16_simt_(column_pack, &column_stride);            \
                nk_shapes_distances_f16_##vendor##_(&network, row_axes, row_stride, rows,                              \
                                                    gromov.distance_scale * row_factor, gromov.row_distances);         \
                nk_shapes_distances_f16_##vendor##_(&network, column_axes, column_stride, columns,                     \
                                                    gromov.distance_scale, gromov.column_distances);                   \
                nk_i64_t const spreads =                                                                               \
                    nk_shapes_distance_spread_f16_##vendor##_(&network, gromov.row_distances, rows) +                  \
                    nk_shapes_distance_spread_f16_##vendor##_(&network, gromov.column_distances, columns);             \
                nk_i64_t plan_score;                                                                                   \
                if (start == 2) plan_score = nk_shapes_product_start_f16_##vendor##_(&network, &gromov);               \
                else {                                                                                                 \
                    int const flip = nk_gromov_start_flip_f16_simt_(flip_records, start);                              \
                    nk_shapes_network_load_##vendor##_(                                                                \
                        &network, (nk_u32_t const *)(slot + schedule->plans_offset) + flip * 3 * plan_arcs,            \
                        network.arcs);                                                                                 \
                    plan_score = nk_shapes_plan_start_f16_##vendor##_(&network, &gromov);                              \
                }                                                                                                      \
                loss = nk_shapes_frank_wolfe_f16_##vendor##_(&network, &gromov, &plan_score, &parity)                  \
                           ? nk_shapes_gromov_loss_f16_simt_(&network, &gromov, spreads, plan_score)                   \
                           : NUMKONG_F32_INF;                                                                          \
                nk_shapes_plan_fit_f16_##vendor##_(&network, &gromov, row_axes, row_stride, column_axes,               \
                                                   column_stride, fit);                                                \
            }                                                                                                          \
            if (team->rank != 0) continue;                                                                             \
            nk_shapes_record_f16_simt_(slot, nk_shapes_slot_starts_simt_k, (nk_u32_t *)slot + 1, start, 3, loss, fit,  \
                                       last);                                                                          \
            if (*last && threadIdx.x == 0)                                                                             \
                nk_gromovwassersteins_finalize_f16_##vendor##_(schedule, pair,                                         \
                                                               (nk_f32_t *)(slot + nk_shapes_slot_starts_simt_k));     \
            __syncthreads();                                                                                           \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* Solves flips rank, rank + warps, … of a pair of F16 packs on one warp, over its own                           \
     *  @p scratch of @c nk_wassersteinprocrustes_warp_scratch_bytes_f16_simt_ bytes for the larger                    \
     *  cloud. When @p records is set, lane 0 leaves each flip's cost and rotation at its record,                      \
     *  records + flip * nk_shapes_record_simt_k. Every lane returns the least cost over its flips.                    \
     *  An empty pair solves nothing and still records every one of its flips, so no warp of the                       \
     *  block leaves before a meeting. */                                                                              \
    NUMKONG_DEVICE nk_f32_t nk_wassersteinprocrustes_flips_packed_f16_##vendor##_(                                     \
        void const *a_packed, void const *b_packed, void *scratch, nk_f32_t *records, unsigned rank, unsigned warps,   \
        unsigned lane) {                                                                                               \
        int const swapped = nk_shapes_column_first_f16_simt_(a_packed, b_packed);                                      \
        void const *row_pack = swapped ? b_packed : a_packed, *column_pack = swapped ? a_packed : b_packed;            \
        /* The pair runs on the column cloud's unit, the row points moved onto it */                                   \
        nk_f32_t const row_factor = nk_shapes_unit_f16_simt_(row_pack) / nk_shapes_unit_f16_simt_(column_pack);        \
        nk_u32_t const rows = ((nk_shapes_packed_header_f32_t const *)row_pack)->points;                               \
        nk_u32_t const columns = ((nk_shapes_packed_header_f32_t const *)column_pack)->points;                         \
        int const finite = nk_shapes_packs_finite_f16_simt_(row_pack, column_pack),                                    \
                  solvable = finite && rows && columns;                                                                \
        nk_shapes_points_f16_simt_t points;                                                                            \
        nk_shapes_network_simt_t network;                                                                              \
        nk_size_t column_stride = 0;                                                                                   \
        nk_f16_t const *column_axes = NUMKONG_NULL;                                                                    \
        if (solvable) {                                                                                                \
            nk_shapes_network_carve_simt_(NUMKONG_NULL, scratch, rows, columns, rows, columns, sizeof(nk_f32_t),       \
                                          &network);                                                                   \
            nk_shapes_network_warp_simt_(&network, lane);                                                              \
            nk_shapes_points_carve_f16_simt_(scratch, rows, columns, &points);                                         \
            nk_f32_t const radii = ((nk_shapes_packed_header_f32_t const *)row_pack)->max_radius * row_factor +        \
                                   ((nk_shapes_packed_header_f32_t const *)column_pack)->max_radius;                   \
            nk_shapes_network_fix_simt_(&network, radii * radii,                                                       \
                                        nk_shapes_transport_tolerance_f16_simt_(radii, rows + columns));               \
            nk_size_t row_stride;                                                                                      \
            nk_f16_t const *row_axes = nk_shapes_packed_axes_f16_simt_(row_pack, &row_stride);                         \
            column_axes = nk_shapes_packed_axes_f16_simt_(column_pack, &column_stride);                                \
            nk_shapes_load_rows_f16_simt_(&network, &points, row_axes, row_stride, rows, row_factor);                  \
        }                                                                                                              \
        nk_f32_t best = NUMKONG_F32_INF;                                                                               \
        unsigned parity = 0;                                                                                           \
        for (unsigned flip = rank; flip < 8; flip += warps) {                                                          \
            nk_f32_t cost = !finite           ? nk_f32_nan_()                                                          \
                            : rows == columns ? 0                                                                      \
                                              : NUMKONG_F32_INF,                                                       \
                     rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                        \
            if (solvable)                                                                                              \
                nk_wassersteinprocrustes_flip_f16_##vendor##_(&network, &points, column_axes, column_stride,           \
                                                              (int)flip, &cost, rotation, NUMKONG_NULL, &parity);      \
            if (records && lane == 0) {                                                                                \
                nk_f32_t *record = records + flip * nk_shapes_record_simt_k;                                           \
                record[0] = cost;                                                                                      \
                for (int cell = 0; cell != 9; ++cell) record[1 + cell] = rotation[cell];                               \
            }                                                                                                          \
            best = cost < best ? cost : best;                                                                          \
        }                                                                                                              \
        return best;                                                                                                   \
    }                                                                                                                  \
                                                                                                                       \
    nk_define_shapes_wassersteinprocrustes_warp_simt_(f16, f32, nk_sqrt_f32_simt_, NUMKONG_F32_INF, vendor)            \
                                                                                                                       \
    /* The same flips of a pair of F32 packs, with F64 records, over its own @p scratch of                             \
     *  @c nk_wassersteinprocrustes_warp_scratch_bytes_f32_simt_ bytes for the larger cloud. */                        \
    NUMKONG_DEVICE nk_f64_t nk_wassersteinprocrustes_flips_packed_f32_##vendor##_(                                     \
        void const *a_packed, void const *b_packed, void *scratch, nk_f64_t *records, unsigned rank, unsigned warps,   \
        unsigned lane) {                                                                                               \
        int const swapped = nk_shapes_column_first_f32_simt_(a_packed, b_packed);                                      \
        void const *row_pack = swapped ? b_packed : a_packed, *column_pack = swapped ? a_packed : b_packed;            \
        /* The pair runs on the column cloud's unit, the row points moved onto it */                                   \
        nk_f64_t const row_factor = nk_shapes_unit_f32_simt_(row_pack) / nk_shapes_unit_f32_simt_(column_pack);        \
        nk_u32_t const rows = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)row_pack)->points;                     \
        nk_u32_t const columns = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)column_pack)->points;               \
        int const finite = nk_shapes_packs_finite_f32_simt_(row_pack, column_pack),                                    \
                  solvable = finite && rows && columns;                                                                \
        nk_shapes_points_f32_simt_t points;                                                                            \
        nk_shapes_network_simt_t network;                                                                              \
        nk_shapes_potentials_f64_simt_t potentials;                                                                    \
        nk_size_t column_stride = 0;                                                                                   \
        nk_f32_t const *column_axes = NUMKONG_NULL;                                                                    \
        if (solvable) {                                                                                                \
            nk_shapes_network_carve_simt_(NUMKONG_NULL, scratch, rows, columns, rows, columns, sizeof(nk_f64_t),       \
                                          &network);                                                                   \
            nk_shapes_network_warp_simt_(&network, lane);                                                              \
            nk_shapes_points_carve_f32_simt_(scratch, rows, columns, &points);                                         \
            nk_f64_t const radii = ((nk_shapes_packed_header_f64_t const *)row_pack)->max_radius * row_factor +        \
                                   ((nk_shapes_packed_header_f64_t const *)column_pack)->max_radius;                   \
            nk_shapes_potentials_carve_f64_simt_(                                                                      \
                &network,                                                                                              \
                radii * radii * (nk_f64_t)nk_shapes_transport_roundings_(nk_f32_k, rows + columns) *                   \
                    nk_accumulation_error_bound(nk_f64_k),                                                             \
                &potentials);                                                                                          \
            nk_size_t row_stride;                                                                                      \
            nk_f32_t const *row_axes = nk_shapes_packed_axes_f32_simt_(row_pack, &row_stride);                         \
            column_axes = nk_shapes_packed_axes_f32_simt_(column_pack, &column_stride);                                \
            nk_shapes_load_rows_f32_simt_(&network, &points, row_axes, row_stride, rows, row_factor);                  \
        }                                                                                                              \
        nk_f64_t best = NUMKONG_F64_INF;                                                                               \
        unsigned parity = 0;                                                                                           \
        for (unsigned flip = rank; flip < 8; flip += warps) {                                                          \
            nk_f64_t cost = !finite           ? nk_f64_nan_()                                                          \
                            : rows == columns ? 0                                                                      \
                                              : NUMKONG_F64_INF,                                                       \
                     rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                        \
            if (solvable)                                                                                              \
                nk_wassersteinprocrustes_flip_f32_##vendor##_(&network, &potentials, &points, column_axes,             \
                                                              column_stride, (int)flip, &cost, rotation, NUMKONG_NULL, \
                                                              &parity);                                                \
            if (records && lane == 0) {                                                                                \
                nk_f64_t *record = records + flip * nk_shapes_record_simt_k;                                           \
                record[0] = cost;                                                                                      \
                for (int cell = 0; cell != 9; ++cell) record[1 + cell] = rotation[cell];                               \
            }                                                                                                          \
            best = cost < best ? cost : best;                                                                          \
        }                                                                                                              \
        return best;                                                                                                   \
    }                                                                                                                  \
                                                                                                                       \
    nk_define_shapes_wassersteinprocrustes_warp_simt_(f32, f64, nk_sqrt_f64_##vendor##_, NUMKONG_F64_INF, vendor)      \
                                                                                                                       \
    /* Keeps the plan a flip left at @p flight as the best of its kind at @p kept , @p arcs arcs of                    \
     *  rows, columns and flows, every lane copying its share. */                                                      \
    NUMKONG_DEVICE void nk_shapes_keep_plan_##vendor##_(nk_u32_t *kept, nk_u32_t const *flight, nk_u32_t arcs,         \
                                                        unsigned lane) {                                               \
        for (nk_u32_t word = lane; word < 3 * arcs; word += 32) kept[word] = flight[word];                             \
        nk_warp_sync_##vendor##_();                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    /* Every start of Gromov-Wasserstein between two packs of F16 points on a whole warp: the 8                        \
     *  flips of Wasserstein-Procrustes, then Frank-Wolfe from the best proper plan, the best                          \
     *  mirrored one and the product plan. Leaves each start's loss in @p records , and with                           \
     *  @p fitted its orthogonal fit in the 9 entries after it, and tells whether the pair had                         \
     *  points to solve; else the first record holds its distance, or NaN for a row cloud above                        \
     *  @p row_points points or a column cloud above @p column_points . */                                             \
    NUMKONG_DEVICE int nk_gromovwassersteins_warp_starts_f16_##vendor##_(                                              \
        void const *a_packed, void const *b_packed, nk_u32_t row_points, nk_u32_t column_points, void *scratch,        \
        unsigned lane, int fitted, nk_f32_t *records) {                                                                \
        for (int cell = 0; cell != 3 * nk_shapes_record_simt_k; ++cell)                                                \
            records[cell] = cell % nk_shapes_record_simt_k % 4 == 1 ? 1 : 0;                                           \
        int const swapped = nk_shapes_column_first_f16_simt_(a_packed, b_packed);                                      \
        void const *row_pack = swapped ? b_packed : a_packed, *column_pack = swapped ? a_packed : b_packed;            \
        /* The pair runs on the column cloud's unit, the row points moved onto it */                                   \
        nk_f32_t const row_factor = nk_shapes_unit_f16_simt_(row_pack) / nk_shapes_unit_f16_simt_(column_pack);        \
        nk_shapes_packed_header_f32_t const *row_header = (nk_shapes_packed_header_f32_t const *)row_pack;             \
        nk_shapes_packed_header_f32_t const *column_header = (nk_shapes_packed_header_f32_t const *)column_pack;       \
        nk_u32_t const rows = row_header->points, columns = column_header->points;                                     \
        nk_u32_t const largest = rows > columns ? rows : columns, arcs = rows + columns;                               \
        nk_f32_t const radii = row_header->max_radius * row_factor + column_header->max_radius;                        \
        if ((swapped ? columns : rows) > row_points || (swapped ? rows : columns) > column_points ||                   \
            !nk_shapes_packs_finite_f16_simt_(row_pack, column_pack))                                                  \
            records[0] = nk_f32_nan_();                                                                                \
        else if (!rows || !columns) records[0] = rows == columns ? 0 : NUMKONG_F32_INF;                                \
        else {                                                                                                         \
            nk_shapes_points_f16_simt_t points;                                                                        \
            nk_shapes_network_simt_t network;                                                                          \
            nk_shapes_gromov_f16_simt_t gromov;                                                                        \
            nk_shapes_network_carve_simt_(NUMKONG_NULL, scratch, rows, columns, rows, columns, sizeof(nk_f32_t),       \
                                          &network);                                                                   \
            nk_shapes_network_warp_simt_(&network, lane);                                                              \
            nk_shapes_points_carve_f16_simt_(scratch, rows, columns, &points);                                         \
            nk_u32_t *kept_plans = (nk_u32_t *)nk_advance_bytes_(                                                      \
                scratch, nk_wassersteinprocrustes_warp_scratch_bytes_f16_simt_(largest));                              \
            nk_u32_t *flight_plan = kept_plans + 2 * 3 * arcs;                                                         \
            nk_f32_t const tolerance = nk_shapes_transport_tolerance_f16_simt_(radii, rows + columns);                 \
            nk_shapes_network_fix_simt_(&network, radii * radii, tolerance);                                           \
            nk_size_t row_stride, column_stride;                                                                       \
            nk_f16_t const *row_axes = nk_shapes_packed_axes_f16_simt_(row_pack, &row_stride);                         \
            nk_f16_t const *column_axes = nk_shapes_packed_axes_f16_simt_(column_pack, &column_stride);                \
            nk_shapes_load_rows_f16_simt_(&network, &points, row_axes, row_stride, rows, row_factor);                  \
            nk_f32_t kept_costs[2] = {NUMKONG_F32_INF, NUMKONG_F32_INF};                                               \
            unsigned parity = 0;                                                                                       \
            for (int flip = 0; flip != 8; ++flip) {                                                                    \
                int const mirrored = ((flip & 1) + ((flip >> 1) & 1) + ((flip >> 2) & 1)) & 1;                         \
                nk_f32_t cost, rotation[9];                                                                            \
                nk_wassersteinprocrustes_flip_f16_##vendor##_(&network, &points, column_axes, column_stride, flip,     \
                                                              &cost, rotation, flight_plan, &parity);                  \
                if (!(cost < kept_costs[mirrored])) continue;                                                          \
                kept_costs[mirrored] = cost;                                                                           \
                nk_shapes_keep_plan_##vendor##_(kept_plans + mirrored * 3 * arcs, flight_plan, arcs, lane);            \
            }                                                                                                          \
            /* Costs that compare with nothing, as points past the f16 range or NaN give, leave no                     \
             *  start */                                                                                               \
            if (!(kept_costs[0] < NUMKONG_F32_INF) && !(kept_costs[1] < NUMKONG_F32_INF)) {                            \
                for (int start = 0; start != 3; ++start) records[start * nk_shapes_record_simt_k] = NUMKONG_F32_INF;   \
                return 1;                                                                                              \
            }                                                                                                          \
            nk_f32_t const larger_radius = row_header->max_radius * row_factor > column_header->max_radius             \
                                               ? row_header->max_radius * row_factor                                   \
                                               : column_header->max_radius;                                            \
            nk_shapes_gromov_carve_f16_simt_(                                                                          \
                (char *)kept_plans +                                                                                   \
                    nk_size_round_up_to_multiple_(3 * 3 * 2 * largest * sizeof(nk_u32_t), sizeof(nk_i64_t)),           \
                largest, 2 * larger_radius, tolerance, &network, &gromov);                                             \
            nk_shapes_distances_f16_##vendor##_(&network, row_axes, row_stride, rows,                                  \
                                                gromov.distance_scale * row_factor, gromov.row_distances);             \
            nk_shapes_distances_f16_##vendor##_(&network, column_axes, column_stride, columns, gromov.distance_scale,  \
                                                gromov.column_distances);                                              \
            nk_i64_t const spreads = nk_shapes_distance_spread_f16_##vendor##_(&network, gromov.row_distances, rows) + \
                                     nk_shapes_distance_spread_f16_##vendor##_(&network, gromov.column_distances,      \
                                                                               columns);                               \
            for (int start = 0; start != 3; ++start) {                                                                 \
                nk_f32_t *record = records + start * nk_shapes_record_simt_k;                                          \
                nk_i64_t plan_score;                                                                                   \
                if (start != 2 && !(kept_costs[start] < NUMKONG_F32_INF)) {                                            \
                    record[0] = NUMKONG_F32_INF;                                                                       \
                    continue;                                                                                          \
                }                                                                                                      \
                if (start == 2) plan_score = nk_shapes_product_start_f16_##vendor##_(&network, &gromov);               \
                else {                                                                                                 \
                    nk_shapes_network_load_##vendor##_(&network, kept_plans + start * 3 * arcs, arcs);                 \
                    plan_score = nk_shapes_plan_start_f16_##vendor##_(&network, &gromov);                              \
                }                                                                                                      \
                record[0] = nk_shapes_frank_wolfe_f16_##vendor##_(&network, &gromov, &plan_score, &parity)             \
                                ? nk_shapes_gromov_loss_f16_simt_(&network, &gromov, spreads, plan_score)              \
                                : NUMKONG_F32_INF;                                                                     \
                if (fitted)                                                                                            \
                    nk_shapes_plan_fit_f16_##vendor##_(&network, &gromov, row_axes, row_stride, column_axes,           \
                                                       column_stride, record + 1);                                     \
            }                                                                                                          \
            return 1;                                                                                                  \
        }                                                                                                              \
        return 0;                                                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* Every start of Gromov-Wasserstein between two packs of F32 points on a whole warp: the 8                        \
     *  flips of Wasserstein-Procrustes, then Frank-Wolfe from the best proper plan, the best                          \
     *  mirrored one and the product plan. Leaves each start's loss in @p records , and with                           \
     *  @p fitted its orthogonal fit in the 9 entries after it, and tells whether the pair had                         \
     *  points to solve; else the first record holds its distance, or NaN for a row cloud above                        \
     *  @p row_points points or a column cloud above @p column_points . */                                             \
    NUMKONG_DEVICE int nk_gromovwassersteins_warp_starts_f32_##vendor##_(                                              \
        void const *a_packed, void const *b_packed, nk_u32_t row_points, nk_u32_t column_points, void *scratch,        \
        unsigned lane, int fitted, nk_f64_t *records) {                                                                \
        for (int cell = 0; cell != 3 * nk_shapes_record_simt_k; ++cell)                                                \
            records[cell] = cell % nk_shapes_record_simt_k % 4 == 1 ? 1 : 0;                                           \
        int const swapped = nk_shapes_column_first_f32_simt_(a_packed, b_packed);                                      \
        void const *row_pack = swapped ? b_packed : a_packed, *column_pack = swapped ? a_packed : b_packed;            \
        /* The pair runs on the column cloud's unit, the row points moved onto it */                                   \
        nk_f64_t const row_factor = nk_shapes_unit_f32_simt_(row_pack) / nk_shapes_unit_f32_simt_(column_pack);        \
        nk_u32_t const rows = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)row_pack)->points;                     \
        nk_u32_t const columns = (nk_u32_t)((nk_shapes_packed_header_f64_t const *)column_pack)->points;               \
        nk_u32_t const largest = rows > columns ? rows : columns, arcs = rows + columns;                               \
        if ((swapped ? columns : rows) > row_points || (swapped ? rows : columns) > column_points ||                   \
            !nk_shapes_packs_finite_f32_simt_(row_pack, column_pack)) {                                                \
            records[0] = nk_f64_nan_();                                                                                \
            return 0;                                                                                                  \
        }                                                                                                              \
        if (!rows || !columns) {                                                                                       \
            records[0] = rows == columns ? 0 : NUMKONG_F64_INF;                                                        \
            return 0;                                                                                                  \
        }                                                                                                              \
        nk_shapes_points_f32_simt_t points;                                                                            \
        nk_shapes_network_simt_t network;                                                                              \
        nk_shapes_potentials_f64_simt_t potentials;                                                                    \
        nk_shapes_gromov_f32_simt_t gromov;                                                                            \
        nk_shapes_network_carve_simt_(NUMKONG_NULL, scratch, rows, columns, rows, columns, sizeof(nk_f64_t),           \
                                      &network);                                                                       \
        nk_shapes_network_warp_simt_(&network, lane);                                                                  \
        nk_shapes_points_carve_f32_simt_(scratch, rows, columns, &points);                                             \
        nk_u32_t *kept_plans = (nk_u32_t *)nk_advance_bytes_(                                                          \
            scratch, nk_wassersteinprocrustes_warp_scratch_bytes_f32_simt_(largest));                                  \
        nk_u32_t *flight_plan = kept_plans + 2 * 3 * arcs;                                                             \
        nk_shapes_gromov_carve_f32_simt_(                                                                              \
            (char *)kept_plans +                                                                                       \
                nk_size_round_up_to_multiple_(3 * 3 * 2 * largest * sizeof(nk_u32_t), sizeof(nk_f64_t)),               \
            largest, &gromov);                                                                                         \
        nk_f64_t const radii = ((nk_shapes_packed_header_f64_t const *)row_pack)->max_radius * row_factor +            \
                               ((nk_shapes_packed_header_f64_t const *)column_pack)->max_radius;                       \
        nk_shapes_potentials_carve_f64_simt_(&network,                                                                 \
                                             radii * radii *                                                           \
                                                 (nk_f64_t)nk_shapes_transport_roundings_(nk_f32_k, rows + columns) *  \
                                                 nk_accumulation_error_bound(nk_f64_k),                                \
                                             &potentials);                                                             \
        nk_size_t row_stride, column_stride;                                                                           \
        nk_f32_t const *row_axes = nk_shapes_packed_axes_f32_simt_(row_pack, &row_stride);                             \
        nk_f32_t const *column_axes = nk_shapes_packed_axes_f32_simt_(column_pack, &column_stride);                    \
        nk_shapes_load_rows_f32_simt_(&network, &points, row_axes, row_stride, rows, row_factor);                      \
        nk_f64_t kept_costs[2] = {NUMKONG_F64_INF, NUMKONG_F64_INF};                                                   \
        unsigned parity = 0;                                                                                           \
        for (int flip = 0; flip != 8; ++flip) {                                                                        \
            int const mirrored = ((flip & 1) + ((flip >> 1) & 1) + ((flip >> 2) & 1)) & 1;                             \
            nk_f64_t cost, rotation[9];                                                                                \
            nk_wassersteinprocrustes_flip_f32_##vendor##_(&network, &potentials, &points, column_axes, column_stride,  \
                                                          flip, &cost, rotation, flight_plan, &parity);                \
            if (!(cost < kept_costs[mirrored])) continue;                                                              \
            kept_costs[mirrored] = cost;                                                                               \
            nk_shapes_keep_plan_##vendor##_(kept_plans + mirrored * 3 * arcs, flight_plan, arcs, lane);                \
        }                                                                                                              \
        /* Costs that compare with nothing, as NaN points give, leave no start */                                      \
        if (!(kept_costs[0] < NUMKONG_F64_INF) && !(kept_costs[1] < NUMKONG_F64_INF)) {                                \
            for (int start = 0; start != 3; ++start) records[start * nk_shapes_record_simt_k] = NUMKONG_F64_INF;       \
            return 1;                                                                                                  \
        }                                                                                                              \
        nk_shapes_distances_f32_##vendor##_(&network, row_axes, row_stride, rows, row_factor, gromov.row_distances);   \
        nk_shapes_distances_f32_##vendor##_(&network, column_axes, column_stride, columns, 1,                          \
                                            gromov.column_distances);                                                  \
        nk_f64_t row_reach, column_reach;                                                                              \
        nk_f64_t const row_spread = nk_shapes_distance_spread_f32_##vendor##_(&network, &gromov, gromov.row_distances, \
                                                                              rows, &row_reach);                       \
        nk_f64_t const column_spread = nk_shapes_distance_spread_f32_##vendor##_(                                      \
            &network, &gromov, gromov.column_distances, columns, &column_reach);                                       \
        nk_f64_t const spreads = nk_f64_add_rn_##vendor##_(row_spread, column_spread);                                 \
        nk_f64_t const gradient_ceiling = nk_f64_mul_rn_##vendor##_(row_reach, column_reach);                          \
        for (int start = 0; start != 3; ++start) {                                                                     \
            nk_f64_t *record = records + start * nk_shapes_record_simt_k;                                              \
            if (start != 2 && !(kept_costs[start] < NUMKONG_F64_INF)) {                                                \
                record[0] = NUMKONG_F64_INF;                                                                           \
                continue;                                                                                              \
            }                                                                                                          \
            nk_f64_t plan_score;                                                                                       \
            if (start == 2) plan_score = nk_shapes_product_start_f32_##vendor##_(&network, &gromov);                   \
            else {                                                                                                     \
                nk_shapes_network_load_##vendor##_(&network, kept_plans + start * 3 * arcs, arcs);                     \
                plan_score = nk_shapes_plan_start_f32_##vendor##_(&network, &gromov);                                  \
            }                                                                                                          \
            plan_score = nk_shapes_frank_wolfe_f32_##vendor##_(&network, &potentials, &gromov, plan_score,             \
                                                               gradient_ceiling, &parity);                             \
            record[0] = nk_shapes_gromov_loss_f32_##vendor##_(spreads, plan_score);                                    \
            if (fitted)                                                                                                \
                nk_shapes_plan_fit_f32_##vendor##_(&network, &gromov, row_axes, row_stride, column_axes,               \
                                                   column_stride, record + 1);                                         \
        }                                                                                                              \
        return 1;                                                                                                      \
    }                                                                                                                  \
                                                                                                                       \
    /* The Gromov-Wasserstein distance between two packs of F16 points on @p warps warps: 1, or                        \
     *  every warp of the block, warp @p rank solving flips rank, rank + warps, … and keeping its                    \
     *  best proper and best mirrored plans in its own @p scratch of                                                   \
     *  @c nk_gromovwassersteins_warp_scratch_bytes_f16_simt_ bytes. Frank-Wolfe then starts from                      \
     *  the best proper plan on the warp that solved it, from the best mirrored one likewise, and                      \
     *  from the product plan on warp 2 % warps. Whenever set, @p records of                                           \
     *  (8 + 3) · nk_shapes_record_simt_k floats take each flip's record, then each start's loss and                  \
     *  orthogonal fit, and several warps meet through them; one warp may pass NULL. Every lane of                     \
     *  every warp returns the pair's distance. */                                                                     \
    NUMKONG_DEVICE nk_f32_t nk_gromovwassersteins_warp_packed_f16_##vendor##_(                                         \
        void const *a_packed, void const *b_packed, void *scratch, nk_f32_t *records, unsigned rank, unsigned warps,   \
        unsigned lane) {                                                                                               \
        if (!nk_shapes_packs_finite_f16_simt_(a_packed, b_packed)) return nk_f32_nan_();                               \
        int const swapped = nk_shapes_column_first_f16_simt_(a_packed, b_packed);                                      \
        void const *row_pack = swapped ? b_packed : a_packed, *column_pack = swapped ? a_packed : b_packed;            \
        /* The pair runs on the column cloud's unit, the row points moved onto it */                                   \
        nk_f32_t const row_factor = nk_shapes_unit_f16_simt_(row_pack) / nk_shapes_unit_f16_simt_(column_pack);        \
        nk_shapes_packed_header_f32_t const *row_header = (nk_shapes_packed_header_f32_t const *)row_pack;             \
        nk_shapes_packed_header_f32_t const *column_header = (nk_shapes_packed_header_f32_t const *)column_pack;       \
        nk_u32_t const rows = row_header->points, columns = column_header->points;                                     \
        nk_u32_t const largest = rows > columns ? rows : columns, arcs = rows + columns;                               \
        nk_f32_t const radii = row_header->max_radius * row_factor + column_header->max_radius;                        \
        nk_f32_t const tolerance = nk_shapes_transport_tolerance_f16_simt_(radii, rows + columns);                     \
        int const solvable = rows && columns;                                                                          \
        nk_shapes_points_f16_simt_t points;                                                                            \
        nk_shapes_network_simt_t network;                                                                              \
        nk_u32_t *kept_plans = (nk_u32_t *)nk_advance_bytes_(                                                          \
            scratch, nk_wassersteinprocrustes_warp_scratch_bytes_f16_simt_(largest));                                  \
        nk_u32_t *flight_plan = kept_plans + 2 * 3 * arcs;                                                             \
        nk_size_t row_stride = 0, column_stride = 0;                                                                   \
        nk_f16_t const *row_axes = NUMKONG_NULL, *column_axes = NUMKONG_NULL;                                          \
        if (solvable) {                                                                                                \
            nk_shapes_network_carve_simt_(NUMKONG_NULL, scratch, rows, columns, rows, columns, sizeof(nk_f32_t),       \
                                          &network);                                                                   \
            nk_shapes_network_warp_simt_(&network, lane);                                                              \
            nk_shapes_points_carve_f16_simt_(scratch, rows, columns, &points);                                         \
            nk_shapes_network_fix_simt_(&network, radii * radii, tolerance);                                           \
            row_axes = nk_shapes_packed_axes_f16_simt_(row_pack, &row_stride);                                         \
            column_axes = nk_shapes_packed_axes_f16_simt_(column_pack, &column_stride);                                \
            nk_shapes_load_rows_f16_simt_(&network, &points, row_axes, row_stride, rows, row_factor);                  \
        }                                                                                                              \
        nk_f32_t kept_costs[2] = {NUMKONG_F32_INF, NUMKONG_F32_INF};                                                   \
        unsigned parity = 0;                                                                                           \
        for (unsigned flip = rank; flip < 8; flip += warps) {                                                          \
            int const mirrored = ((flip & 1) + ((flip >> 1) & 1) + ((flip >> 2) & 1)) & 1;                             \
            nk_f32_t cost = rows == columns ? 0 : NUMKONG_F32_INF, rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};          \
            if (solvable)                                                                                              \
                nk_wassersteinprocrustes_flip_f16_##vendor##_(&network, &points, column_axes, column_stride,           \
                                                              (int)flip, &cost, rotation, flight_plan, &parity);       \
            if (records && lane == 0) {                                                                                \
                nk_f32_t *record = records + flip * nk_shapes_record_simt_k;                                           \
                record[0] = cost;                                                                                      \
                for (int cell = 0; cell != 9; ++cell) record[1 + cell] = rotation[cell];                               \
            }                                                                                                          \
            if (!(cost < kept_costs[mirrored])) continue;                                                              \
            kept_costs[mirrored] = cost;                                                                               \
            if (solvable) nk_shapes_keep_plan_##vendor##_(kept_plans + mirrored * 3 * arcs, flight_plan, arcs, lane);  \
        }                                                                                                              \
        /* A start runs on the warp that kept its plan, tied flips going to the first one */                           \
        unsigned owners[3] = {0, 0, 2 % warps};                                                                        \
        if (warps != 1) {                                                                                              \
            nk_shapes_block_sync_##vendor##_();                                                                        \
            for (int start = 0; start != 2; ++start) {                                                                 \
                int const flip = nk_gromov_start_flip_f16_simt_(records, start);                                       \
                kept_costs[start] = records[flip * nk_shapes_record_simt_k], owners[start] = (unsigned)flip % warps;   \
            }                                                                                                          \
        }                                                                                                              \
        /* Costs that compare with nothing, as f16 overflow or NaN gives, leave no start */                            \
        int const started = solvable && (kept_costs[0] < NUMKONG_F32_INF || kept_costs[1] < NUMKONG_F32_INF);          \
        nk_shapes_gromov_f16_simt_t gromov;                                                                            \
        nk_i64_t spreads = 0;                                                                                          \
        if (started && (owners[0] == rank || owners[1] == rank || owners[2] == rank)) {                                \
            nk_f32_t const larger_radius = row_header->max_radius * row_factor > column_header->max_radius             \
                                               ? row_header->max_radius * row_factor                                   \
                                               : column_header->max_radius;                                            \
            nk_shapes_gromov_carve_f16_simt_(                                                                          \
                (nk_byte_t *)kept_plans +                                                                              \
                    nk_size_round_up_to_multiple_(3 * 3 * 2 * largest * sizeof(nk_u32_t), sizeof(nk_i64_t)),           \
                largest, 2 * larger_radius, tolerance, &network, &gromov);                                             \
            nk_shapes_distances_f16_##vendor##_(&network, row_axes, row_stride, rows,                                  \
                                                gromov.distance_scale * row_factor, gromov.row_distances);             \
            nk_shapes_distances_f16_##vendor##_(&network, column_axes, column_stride, columns, gromov.distance_scale,  \
                                                gromov.column_distances);                                              \
            spreads = nk_shapes_distance_spread_f16_##vendor##_(&network, gromov.row_distances, rows) +                \
                      nk_shapes_distance_spread_f16_##vendor##_(&network, gromov.column_distances, columns);           \
        }                                                                                                              \
        nk_f32_t losses[3];                                                                                            \
        for (int start = 0; start != 3; ++start) {                                                                     \
            if (owners[start] != rank) continue;                                                                       \
            nk_f32_t fit[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                             \
            losses[start] = solvable ? NUMKONG_F32_INF : rows == columns ? 0 : NUMKONG_F32_INF;                        \
            if (started && (start == 2 || kept_costs[start] < NUMKONG_F32_INF)) {                                      \
                nk_i64_t plan_score;                                                                                   \
                if (start == 2) plan_score = nk_shapes_product_start_f16_##vendor##_(&network, &gromov);               \
                else {                                                                                                 \
                    nk_shapes_network_load_##vendor##_(&network, kept_plans + start * 3 * arcs, arcs);                 \
                    plan_score = nk_shapes_plan_start_f16_##vendor##_(&network, &gromov);                              \
                }                                                                                                      \
                losses[start] = nk_shapes_frank_wolfe_f16_##vendor##_(&network, &gromov, &plan_score, &parity)         \
                                    ? nk_shapes_gromov_loss_f16_simt_(&network, &gromov, spreads, plan_score)          \
                                    : NUMKONG_F32_INF;                                                                 \
                if (records)                                                                                           \
                    nk_shapes_plan_fit_f16_##vendor##_(&network, &gromov, row_axes, row_stride, column_axes,           \
                                                       column_stride, fit);                                            \
            }                                                                                                          \
            if (records && lane == 0) {                                                                                \
                nk_f32_t *record = records + (8 + start) * nk_shapes_record_simt_k;                                    \
                record[0] = losses[start];                                                                             \
                for (int cell = 0; cell != 9; ++cell) record[1 + cell] = fit[cell];                                    \
            }                                                                                                          \
        }                                                                                                              \
        if (warps != 1) {                                                                                              \
            nk_shapes_block_sync_##vendor##_();                                                                        \
            for (int start = 0; start != 3; ++start) losses[start] = records[(8 + start) * nk_shapes_record_simt_k];   \
            /* No warp scores its next pair into records before every warp has read them */                            \
            nk_shapes_block_sync_##vendor##_();                                                                        \
        }                                                                                                              \
        nk_f32_t best = NUMKONG_F32_INF;                                                                               \
        for (int start = 0; start != 3; ++start) best = losses[start] < best ? losses[start] : best;                   \
        return nk_shapes_unit_f16_simt_(column_pack) * nk_sqrt_f32_simt_(best) / 2;                                    \
    }                                                                                                                  \
                                                                                                                       \
    /* The Gromov-Wasserstein distance between two packs of F32 points on @p warps warps, as the                       \
     *  F16 entry spreads its flips and starts, with F64 @p records , over its own @p scratch of                       \
     *  @c nk_gromovwassersteins_warp_scratch_bytes_f32_simt_ bytes. */                                                \
    NUMKONG_DEVICE nk_f64_t nk_gromovwassersteins_warp_packed_f32_##vendor##_(                                         \
        void const *a_packed, void const *b_packed, void *scratch, nk_f64_t *records, unsigned rank, unsigned warps,   \
        unsigned lane) {                                                                                               \
        if (!nk_shapes_packs_finite_f32_simt_(a_packed, b_packed)) return nk_f64_nan_();                               \
        int const swapped = nk_shapes_column_first_f32_simt_(a_packed, b_packed);                                      \
        void const *row_pack = swapped ? b_packed : a_packed, *column_pack = swapped ? a_packed : b_packed;            \
        /* The pair runs on the column cloud's unit, the row points moved onto it */                                   \
        nk_f64_t const row_factor = nk_shapes_unit_f32_simt_(row_pack) / nk_shapes_unit_f32_simt_(column_pack);        \
        nk_shapes_packed_header_f64_t const *row_header = (nk_shapes_packed_header_f64_t const *)row_pack;             \
        nk_shapes_packed_header_f64_t const *column_header = (nk_shapes_packed_header_f64_t const *)column_pack;       \
        nk_u32_t const rows = (nk_u32_t)row_header->points, columns = (nk_u32_t)column_header->points;                 \
        nk_u32_t const largest = rows > columns ? rows : columns, arcs = rows + columns;                               \
        int const solvable = rows && columns;                                                                          \
        nk_shapes_points_f32_simt_t points;                                                                            \
        nk_shapes_network_simt_t network;                                                                              \
        nk_shapes_potentials_f64_simt_t potentials;                                                                    \
        nk_u32_t *kept_plans = (nk_u32_t *)nk_advance_bytes_(                                                          \
            scratch, nk_wassersteinprocrustes_warp_scratch_bytes_f32_simt_(largest));                                  \
        nk_u32_t *flight_plan = kept_plans + 2 * 3 * arcs;                                                             \
        nk_size_t row_stride = 0, column_stride = 0;                                                                   \
        nk_f32_t const *row_axes = NUMKONG_NULL, *column_axes = NUMKONG_NULL;                                          \
        if (solvable) {                                                                                                \
            nk_shapes_network_carve_simt_(NUMKONG_NULL, scratch, rows, columns, rows, columns, sizeof(nk_f64_t),       \
                                          &network);                                                                   \
            nk_shapes_network_warp_simt_(&network, lane);                                                              \
            nk_shapes_points_carve_f32_simt_(scratch, rows, columns, &points);                                         \
            nk_f64_t const radii = row_header->max_radius * row_factor + column_header->max_radius;                    \
            nk_shapes_potentials_carve_f64_simt_(                                                                      \
                &network,                                                                                              \
                radii * radii * (nk_f64_t)nk_shapes_transport_roundings_(nk_f32_k, rows + columns) *                   \
                    nk_accumulation_error_bound(nk_f64_k),                                                             \
                &potentials);                                                                                          \
            row_axes = nk_shapes_packed_axes_f32_simt_(row_pack, &row_stride);                                         \
            column_axes = nk_shapes_packed_axes_f32_simt_(column_pack, &column_stride);                                \
            nk_shapes_load_rows_f32_simt_(&network, &points, row_axes, row_stride, rows, row_factor);                  \
        }                                                                                                              \
        nk_f64_t kept_costs[2] = {NUMKONG_F64_INF, NUMKONG_F64_INF};                                                   \
        unsigned parity = 0;                                                                                           \
        for (unsigned flip = rank; flip < 8; flip += warps) {                                                          \
            int const mirrored = ((flip & 1) + ((flip >> 1) & 1) + ((flip >> 2) & 1)) & 1;                             \
            nk_f64_t cost = rows == columns ? 0 : NUMKONG_F64_INF, rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};          \
            if (solvable)                                                                                              \
                nk_wassersteinprocrustes_flip_f32_##vendor##_(&network, &potentials, &points, column_axes,             \
                                                              column_stride, (int)flip, &cost, rotation, flight_plan,  \
                                                              &parity);                                                \
            if (records && lane == 0) {                                                                                \
                nk_f64_t *record = records + flip * nk_shapes_record_simt_k;                                           \
                record[0] = cost;                                                                                      \
                for (int cell = 0; cell != 9; ++cell) record[1 + cell] = rotation[cell];                               \
            }                                                                                                          \
            if (!(cost < kept_costs[mirrored])) continue;                                                              \
            kept_costs[mirrored] = cost;                                                                               \
            if (solvable) nk_shapes_keep_plan_##vendor##_(kept_plans + mirrored * 3 * arcs, flight_plan, arcs, lane);  \
        }                                                                                                              \
        unsigned owners[3] = {0, 0, 2 % warps};                                                                        \
        if (warps != 1) {                                                                                              \
            nk_shapes_block_sync_##vendor##_();                                                                        \
            for (int start = 0; start != 2; ++start) {                                                                 \
                int const flip = nk_gromov_start_flip_f32_simt_(records, start);                                       \
                kept_costs[start] = records[flip * nk_shapes_record_simt_k], owners[start] = (unsigned)flip % warps;   \
            }                                                                                                          \
        }                                                                                                              \
        /* Costs that compare with nothing, as NaN points give, leave no start */                                      \
        int const started = solvable && (kept_costs[0] < NUMKONG_F64_INF || kept_costs[1] < NUMKONG_F64_INF);          \
        nk_shapes_gromov_f32_simt_t gromov;                                                                            \
        nk_f64_t spreads = 0, ceiling = 0;                                                                             \
        if (started && (owners[0] == rank || owners[1] == rank || owners[2] == rank)) {                                \
            nk_shapes_gromov_carve_f32_simt_(                                                                          \
                (nk_byte_t *)kept_plans +                                                                              \
                    nk_size_round_up_to_multiple_(3 * 3 * 2 * largest * sizeof(nk_u32_t), sizeof(nk_f64_t)),           \
                largest, &gromov);                                                                                     \
            nk_shapes_distances_f32_##vendor##_(&network, row_axes, row_stride, rows, row_factor,                      \
                                                gromov.row_distances);                                                 \
            nk_shapes_distances_f32_##vendor##_(&network, column_axes, column_stride, columns, 1,                      \
                                                gromov.column_distances);                                              \
            nk_f64_t row_reach, column_reach;                                                                          \
            nk_f64_t const row_spread = nk_shapes_distance_spread_f32_##vendor##_(                                     \
                &network, &gromov, gromov.row_distances, rows, &row_reach);                                            \
            nk_f64_t const column_spread = nk_shapes_distance_spread_f32_##vendor##_(                                  \
                &network, &gromov, gromov.column_distances, columns, &column_reach);                                   \
            spreads = nk_f64_add_rn_##vendor##_(row_spread, column_spread),                                            \
            ceiling = nk_f64_mul_rn_##vendor##_(row_reach, column_reach);                                              \
        }                                                                                                              \
        nk_f64_t losses[3];                                                                                            \
        for (int start = 0; start != 3; ++start) {                                                                     \
            if (owners[start] != rank) continue;                                                                       \
            nk_f64_t fit[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                             \
            losses[start] = solvable ? NUMKONG_F64_INF : rows == columns ? 0 : NUMKONG_F64_INF;                        \
            if (started && (start == 2 || kept_costs[start] < NUMKONG_F64_INF)) {                                      \
                nk_f64_t plan_score;                                                                                   \
                if (start == 2) plan_score = nk_shapes_product_start_f32_##vendor##_(&network, &gromov);               \
                else {                                                                                                 \
                    nk_shapes_network_load_##vendor##_(&network, kept_plans + start * 3 * arcs, arcs);                 \
                    plan_score = nk_shapes_plan_start_f32_##vendor##_(&network, &gromov);                              \
                }                                                                                                      \
                plan_score = nk_shapes_frank_wolfe_f32_##vendor##_(&network, &potentials, &gromov, plan_score,         \
                                                                   ceiling, &parity);                                  \
                losses[start] = nk_shapes_gromov_loss_f32_##vendor##_(spreads, plan_score);                            \
                if (records)                                                                                           \
                    nk_shapes_plan_fit_f32_##vendor##_(&network, &gromov, row_axes, row_stride, column_axes,           \
                                                       column_stride, fit);                                            \
            }                                                                                                          \
            if (records && lane == 0) {                                                                                \
                nk_f64_t *record = records + (8 + start) * nk_shapes_record_simt_k;                                    \
                record[0] = losses[start];                                                                             \
                for (int cell = 0; cell != 9; ++cell) record[1 + cell] = fit[cell];                                    \
            }                                                                                                          \
        }                                                                                                              \
        if (warps != 1) {                                                                                              \
            nk_shapes_block_sync_##vendor##_();                                                                        \
            for (int start = 0; start != 3; ++start) losses[start] = records[(8 + start) * nk_shapes_record_simt_k];   \
            /* No warp scores its next pair into records before every warp has read them */                            \
            nk_shapes_block_sync_##vendor##_();                                                                        \
        }                                                                                                              \
        nk_f64_t best = NUMKONG_F64_INF;                                                                               \
        for (int start = 0; start != 3; ++start) best = losses[start] < best ? losses[start] : best;                   \
        return nk_shapes_unit_f32_simt_(column_pack) * nk_sqrt_f64_##vendor##_(best) / 2;                              \
    }

#pragma endregion Transport Stamp

#pragma region Warping Procrustes

/** The scratch one warp's Warping-Procrustes pair of f32 packs takes between chains of up to
 *  @p points points: the exchange area and warping grid, both chains as @b [points,3] @c f64, the
 *  path, and the fit. */
NUMKONG_CONSTEXPR nk_size_t nk_warpingprocrustes_warp_scratch_bytes_f32_simt_(nk_size_t points) {
    return nk_alignments_workspace_bytes_simt_(points, points) +
           2 * nk_size_round_up_to_multiple_(3 * points * sizeof(nk_f64_t), 64) +
           2 * nk_size_round_up_to_multiple_(2 * points * sizeof(nk_u32_t), 64) + 16 * sizeof(nk_f64_t);
}

/** The scratch one warp's f16 Warping-Procrustes pair takes between chains of up to @p points
 *  points, all in @c f32 : the exchange area, two carried rows, the step bytes, both chains, the
 *  path and the fit. */
NUMKONG_CONSTEXPR nk_size_t nk_warpingprocrustes_warp_scratch_bytes_f16_simt_(nk_size_t points) {
    return nk_alignments_exchange_bytes_simt_() +
           2 * nk_size_round_up_to_multiple_((points + 1) * sizeof(nk_f32_t), 64) +
           nk_size_round_up_to_multiple_(points * points, 64) +
           2 * nk_size_round_up_to_multiple_(3 * points * sizeof(nk_f32_t), 64) +
           2 * nk_size_round_up_to_multiple_(2 * points * sizeof(nk_u32_t), 64) + 16 * sizeof(nk_f32_t);
}

/** One f16 warping cell: the least of its three neighbours plus its @p cost , ties taken in the
 *  serial twin's order, recording the step it took in @p step . */
NUMKONG_DEVICE nk_f32_t nk_warpingprocrustes_cell_f16_simt_(nk_f32_t diagonal, nk_f32_t left, nk_f32_t up,
                                                            nk_f32_t cost, nk_u8_t *step) {
    nk_f32_t value;
    if (diagonal <= left && diagonal <= up) value = diagonal, *step = nk_alignments_diagonal_simt_k;
    else if (left <= up) value = left, *step = nk_alignments_left_simt_k;
    else value = up, *step = nk_alignments_up_simt_k;
    return value + cost;
}

/** The scratch either pair kind takes, the larger of the two. */
NUMKONG_CONSTEXPR nk_size_t nk_warpingprocrustes_warp_bytes_simt_(nk_size_t points) {
    return nk_warpingprocrustes_warp_scratch_bytes_f32_simt_(points) >
                   nk_warpingprocrustes_warp_scratch_bytes_f16_simt_(points)
               ? nk_warpingprocrustes_warp_scratch_bytes_f32_simt_(points)
               : nk_warpingprocrustes_warp_scratch_bytes_f16_simt_(points);
}

/** Widens the @p count f16 points of @p packed into @c f32 rows of @p widened , scaled by
 *  @p factor , with every lane of the warp. */
NUMKONG_DEVICE void nk_warpingprocrustes_widen_f16_simt_(void const *packed, nk_size_t count, nk_f32_t factor,
                                                         nk_f32_t *widened, unsigned lane) {
    nk_size_t axis_stride;
    nk_f16_t const *axes = nk_shapes_packed_axes_f16_simt_(packed, &axis_stride);
    for (nk_size_t index = lane; index < 3 * count; index += nk_alignments_lanes_simt_k) {
        nk_f32_t value;
        nk_f16_to_f32_simt_(axes + (index % 3) * axis_stride + index / 3, &value);
        widened[index] = value * factor;
    }
}

/** Widens the @p count f32 points of @p packed into @c f64 rows of @p widened , scaled by
 *  @p factor , with every lane of the warp. */
NUMKONG_DEVICE void nk_warpingprocrustes_widen_f32_simt_(void const *packed, nk_size_t count, nk_f64_t factor,
                                                         nk_f64_t *widened, unsigned lane) {
    nk_size_t axis_stride;
    nk_f32_t const *axes = nk_shapes_packed_axes_f32_simt_(packed, &axis_stride);
    for (nk_size_t index = lane; index < 3 * count; index += nk_alignments_lanes_simt_k)
        widened[index] = (nk_f64_t)axes[(index % 3) * axis_stride + index / 3] * factor;
}

/** One batched Warping-Procrustes launch: every pair of the batches, one warp each over its
 *  slot. */
typedef struct nk_warpingprocrustes_schedule_simt_t {
    nk_shapes_packs_t a_packed, b_packed;
    nk_size_t rows, columns;
    void *results, *workspace;
    nk_f32_t *rotations;
    nk_size_t results_stride, slot_bytes, points;
} nk_warpingprocrustes_schedule_simt_t;

/** Generates the scoring of the @p input_type pairs of a schedule that warp @p slot of @p slots
 *  reaches, one at a time, with @p math_type distances, for @p vendor . */
#define nk_define_shapes_warpingprocrustes_slot_simt_(input_type, math_type, vendor)                                   \
    NUMKONG_DEVICE void nk_warpingprocrustes_slot_##input_type##_##vendor##_(                                          \
        nk_warpingprocrustes_schedule_simt_t const *schedule, nk_size_t slot, nk_size_t slots, unsigned lane) {        \
        nk_size_t const pairs = schedule->rows * schedule->columns;                                                    \
        void *scratch = (nk_byte_t *)schedule->workspace + slot * schedule->slot_bytes;                                \
        for (nk_size_t pair = slot; pair < pairs; pair += slots) {                                                     \
            nk_size_t const row = pair / schedule->columns, column = pair % schedule->columns;                         \
            nk_f32_t *rotation = schedule->rotations ? schedule->rotations + pair * 9 : NUMKONG_NULL;                  \
            nk_##math_type##_t const distance = nk_warpingprocrustes_flips_packed_##input_type##_##vendor##_(          \
                nk_shapes_pack_simt_(schedule->a_packed, row), nk_shapes_pack_simt_(schedule->b_packed, column),       \
                scratch, schedule->points, lane, rotation);                                                            \
            nk_##math_type##_t *results_row = (nk_##math_type##_t *)nk_advance_bytes_(schedule->results,               \
                                                                                      row * schedule->results_stride); \
            if (lane == 0) results_row[column] = distance;                                                             \
        }                                                                                                              \
    }

/** Generates the Warping-Procrustes warps, fits and slots over the barrier, rounding and SVD of @p
 *  vendor , @c cuda or @c rocm . */
#define nk_define_shapes_warpingprocrustes_simt_(vendor)                                                               \
    /* Sums @p count values of every lane in @c f32 through the exchange @p shared , lane after                        \
     *  lane, handing the totals to every lane in @p sums . */                                                         \
    NUMKONG_DEVICE void nk_warpingprocrustes_reduce_f32_##vendor##_(nk_f32_t *shared, nk_f32_t const *values,          \
                                                                    int count, unsigned lane, nk_f32_t *sums) {        \
        unsigned const lanes = nk_alignments_lanes_simt_k;                                                             \
        for (int entry = 0; entry != count; ++entry) shared[entry * lanes + lane] = values[entry];                     \
        nk_warp_sync_##vendor##_();                                                                                    \
        if (lane == 0)                                                                                                 \
            for (int entry = 0; entry != count; ++entry) {                                                             \
                nk_f32_t sum = 0;                                                                                      \
                for (unsigned other = 0; other != lanes; ++other) sum += shared[entry * lanes + other];                \
                shared[entry * lanes] = sum;                                                                           \
            }                                                                                                          \
        nk_warp_sync_##vendor##_();                                                                                    \
        for (int entry = 0; entry != count; ++entry) sums[entry] = shared[entry * lanes];                              \
        nk_warp_sync_##vendor##_();                                                                                    \
    }                                                                                                                  \
                                                                                                                       \
    /* One round's f16 warping over chain costs by a wavefront of lanes one column apart, each cost                    \
     *  the squared distance from a row point to the column point moved by @p fit then @p shift ,                      \
     *  leaving the step bytes in @p steps . */                                                                        \
    NUMKONG_DEVICE void nk_warpingprocrustes_warping_f16_##vendor##_(                                                  \
        nk_f32_t const *row_points, nk_f32_t const *column_points, nk_size_t rows, nk_size_t columns,                  \
        nk_f32_t const *fit, nk_f32_t const *shift, nk_f32_t *shared, nk_f32_t *carries, nk_size_t carry_stride,       \
        nk_u8_t *steps, unsigned lane) {                                                                               \
        unsigned const lanes = nk_alignments_lanes_simt_k;                                                             \
        nk_f32_t const infinity = NUMKONG_F32_INF;                                                                     \
        for (nk_size_t index = lane; index <= columns; index += lanes) carries[index] = index ? infinity : 0;          \
        nk_warp_sync_##vendor##_();                                                                                    \
        for (nk_size_t band = 0; band * lanes < rows; ++band) {                                                        \
            nk_size_t const row = band * lanes + lane, read = band & 1, write = read ^ 1;                              \
            nk_f32_t x = 0, y = 0, z = 0;                                                                              \
            if (row < rows) x = row_points[row * 3], y = row_points[row * 3 + 1], z = row_points[row * 3 + 2];         \
            nk_f32_t left = infinity, up_before = infinity;                                                            \
            for (nk_size_t sweep = 0; sweep != columns + lanes; ++sweep) {                                             \
                long long const column = (long long)sweep - (long long)lane - 1;                                       \
                unsigned const parity = (unsigned)(sweep & 1);                                                         \
                /* Only live columns load neighbours, never an unwritten exchange or a dead carry */                   \
                nk_f32_t up = infinity, diagonal = up_before;                                                          \
                if (lane == 0 && column >= 0 && (nk_size_t)column < columns)                                           \
                    up = carries[read * carry_stride + (nk_size_t)column + 1],                                         \
                    diagonal = carries[read * carry_stride + (nk_size_t)column];                                       \
                else if (lane != 0 && column >= -1 && column < (long long)columns)                                     \
                    up = shared[(parity ^ 1) * lanes + lane - 1];                                                      \
                nk_f32_t value = infinity;                                                                             \
                if (row < rows && column >= 0 && (nk_size_t)column < columns) {                                        \
                    nk_f32_t const *point = column_points + (nk_size_t)column * 3;                                     \
                    nk_f32_t const moved_x = fit[0] * point[0] + fit[1] * point[1] + fit[2] * point[2] + shift[0];     \
                    nk_f32_t const moved_y = fit[3] * point[0] + fit[4] * point[1] + fit[5] * point[2] + shift[1];     \
                    nk_f32_t const moved_z = fit[6] * point[0] + fit[7] * point[1] + fit[8] * point[2] + shift[2];     \
                    nk_f32_t const delta_x = x - moved_x, delta_y = y - moved_y, delta_z = z - moved_z;                \
                    nk_u8_t step;                                                                                      \
                    value = nk_warpingprocrustes_cell_f16_simt_(                                                       \
                        diagonal, left, up, delta_x * delta_x + delta_y * delta_y + delta_z * delta_z, &step);         \
                    steps[row * columns + (nk_size_t)column] = step;                                                   \
                }                                                                                                      \
                if (lane + 1 == lanes && column >= -1 && column < (long long)columns)                                  \
                    carries[write * carry_stride + (nk_size_t)(column + 1)] = value;                                   \
                shared[parity * lanes + lane] = value;                                                                 \
                if (column >= -1) left = value;                                                                        \
                up_before = up;                                                                                        \
                nk_warp_sync_##vendor##_();                                                                            \
            }                                                                                                          \
        }                                                                                                              \
    }                                                                                                                  \
                                                                                                                       \
    /* The proper f16 fit of the column chain onto the row chain over the @p count pairs of a path                     \
     *  in @c f32 , leaving its rotation in @p fit and its shift in @p shift , and returning its                       \
     *  squared score on every lane. */                                                                                \
    NUMKONG_DEVICE nk_f32_t nk_warpingprocrustes_fit_f16_##vendor##_(                                                  \
        nk_f32_t const *row_points, nk_f32_t const *column_points, nk_u32_t const *path_rows,                          \
        nk_u32_t const *path_columns, nk_size_t count, nk_f32_t *shared, unsigned lane, nk_f32_t *fit,                 \
        nk_f32_t *shift) {                                                                                             \
        unsigned const lanes = nk_alignments_lanes_simt_k;                                                             \
        nk_f32_t partial[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, sums[9];                                                    \
        for (nk_size_t index = lane; index < count; index += lanes)                                                    \
            for (int axis = 0; axis != 3; ++axis)                                                                      \
                partial[axis] += row_points[path_rows[index] * 3 + axis],                                              \
                    partial[3 + axis] += column_points[path_columns[index] * 3 + axis];                                \
        nk_warpingprocrustes_reduce_f32_##vendor##_(shared, partial, 6, lane, sums);                                   \
        nk_f32_t row_centroid[3], column_centroid[3];                                                                  \
        for (int axis = 0; axis != 3; ++axis)                                                                          \
            row_centroid[axis] = sums[axis] / (nk_f32_t)count,                                                         \
            column_centroid[axis] = sums[3 + axis] / (nk_f32_t)count;                                                  \
        for (int cell = 0; cell != 9; ++cell) fit[cell] = cell % 4 ? 0 : 1, partial[cell] = 0;                         \
        if (count >= 3) {                                                                                              \
            for (nk_size_t index = lane; index < count; index += lanes) {                                              \
                nk_f32_t row_point[3], column_point[3];                                                                \
                for (int axis = 0; axis != 3; ++axis)                                                                  \
                    row_point[axis] = row_points[path_rows[index] * 3 + axis] - row_centroid[axis],                    \
                    column_point[axis] = column_points[path_columns[index] * 3 + axis] - column_centroid[axis];        \
                for (int cell = 0; cell != 9; ++cell) partial[cell] += column_point[cell / 3] * row_point[cell % 3];   \
            }                                                                                                          \
            nk_warpingprocrustes_reduce_f32_##vendor##_(shared, partial, 9, lane, sums);                               \
            nk_f32_t svd_left[9], svd_diagonal[9], svd_right[9];                                                       \
            nk_svd3x3_f32_simt_(sums, svd_left, svd_diagonal, svd_right);                                              \
            nk_rotation_from_svd_f32_simt_(svd_left, svd_right, fit);                                                  \
            if (nk_det3x3_f32_simt_(fit) < 0) {                                                                        \
                svd_right[2] = -svd_right[2], svd_right[5] = -svd_right[5], svd_right[8] = -svd_right[8];              \
                nk_rotation_from_svd_f32_simt_(svd_left, svd_right, fit);                                              \
            }                                                                                                          \
        }                                                                                                              \
        for (int axis = 0; axis != 3; ++axis)                                                                          \
            shift[axis] = row_centroid[axis] -                                                                         \
                          (fit[axis * 3] * column_centroid[0] + fit[axis * 3 + 1] * column_centroid[1] +               \
                           fit[axis * 3 + 2] * column_centroid[2]);                                                    \
        nk_f32_t squares = 0;                                                                                          \
        for (nk_size_t index = lane; index < count; index += lanes) {                                                  \
            nk_f32_t const *row_point = row_points + path_rows[index] * 3;                                             \
            nk_f32_t const *column_point = column_points + path_columns[index] * 3;                                    \
            for (int axis = 0; axis != 3; ++axis) {                                                                    \
                nk_f32_t const delta = row_point[axis] -                                                               \
                                       (fit[axis * 3] * column_point[0] + fit[axis * 3 + 1] * column_point[1] +        \
                                        fit[axis * 3 + 2] * column_point[2] + shift[axis]);                            \
                squares += delta * delta;                                                                              \
            }                                                                                                          \
        }                                                                                                              \
        nk_warpingprocrustes_reduce_f32_##vendor##_(shared, &squares, 1, lane, sums);                                  \
        return sums[0];                                                                                                \
    }                                                                                                                  \
                                                                                                                       \
    /* One warp's Warping-Procrustes between two chains of f16 points in @c f32 , the reduction type                   \
     *  of @c f16 , as @c nk_warpingprocrustes_pair_f32_serial_ scores them: a warping wavefront                       \
     *  over chain costs, then a proper fit over its path, from each of the 4 proper flips for 3                       \
     *  rounds. Returns the least squared score on every lane and leaves its rotation of the column                    \
     *  chain in @p rotation . */                                                                                      \
    NUMKONG_DEVICE nk_f32_t nk_warpingprocrustes_pair_f16_##vendor##_(                                                 \
        nk_f32_t const *row_points, nk_f32_t const *column_points, nk_size_t rows, nk_size_t columns, void *scratch,   \
        nk_size_t points, unsigned lane, nk_f32_t *rotation) {                                                         \
        nk_f32_t *shared = (nk_f32_t *)scratch;                                                                        \
        nk_byte_t *cursor = (nk_byte_t *)scratch + nk_alignments_exchange_bytes_simt_();                               \
        nk_size_t const carry_stride = nk_size_round_up_to_multiple_((points + 1) * sizeof(nk_f32_t), 64) /            \
                                       sizeof(nk_f32_t);                                                               \
        nk_size_t const path_bytes = nk_size_round_up_to_multiple_(2 * points * sizeof(nk_u32_t), 64);                 \
        nk_f32_t *carries = (nk_f32_t *)cursor;                                                                        \
        nk_u8_t *steps = (nk_u8_t *)(carries + 2 * carry_stride);                                                      \
        nk_byte_t *paths = cursor + 2 * carry_stride * sizeof(nk_f32_t) +                                              \
                           nk_size_round_up_to_multiple_(points * points, 64) +                                        \
                           2 * nk_size_round_up_to_multiple_(3 * points * sizeof(nk_f32_t), 64);                       \
        nk_u32_t *path_rows = (nk_u32_t *)paths, *path_columns = (nk_u32_t *)(paths + path_bytes);                     \
        nk_size_t *path_count = (nk_size_t *)(paths + 2 * path_bytes);                                                 \
        int const flips[4] = {0, 3, 5, 6};                                                                             \
        nk_f32_t best = NUMKONG_F32_INF;                                                                               \
        for (int cell = 0; cell != 9; ++cell) rotation[cell] = cell % 4 ? 0 : 1;                                       \
        for (int flip = 0; flip != 4; ++flip) {                                                                        \
            nk_f32_t fit[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, shift[3] = {0, 0, 0};                                       \
            fit[0] = (flips[flip] & 1) ? -1 : 1, fit[4] = (flips[flip] & 2) ? -1 : 1,                                  \
            fit[8] = (flips[flip] & 4) ? -1 : 1;                                                                       \
            for (int round = 0; round != 3; ++round) {                                                                 \
                nk_warpingprocrustes_warping_f16_##vendor##_(row_points, column_points, rows, columns, fit, shift,     \
                                                             shared, carries, carry_stride, steps, lane);              \
                if (lane == 0)                                                                                         \
                    *path_count = nk_warping_trace_simt_(steps, columns, rows - 1, columns - 1, path_rows,             \
                                                         path_columns);                                                \
                nk_warp_sync_##vendor##_();                                                                            \
                nk_f32_t const score = nk_warpingprocrustes_fit_f16_##vendor##_(                                       \
                    row_points, column_points, path_rows, path_columns, *path_count, shared, lane, fit, shift);        \
                int const improves = score < best;                                                                     \
                for (int cell = 0; cell != 9; ++cell) rotation[cell] = improves ? fit[cell] : rotation[cell];          \
                best = improves ? score : best;                                                                        \
            }                                                                                                          \
        }                                                                                                              \
        return best;                                                                                                   \
    }                                                                                                                  \
                                                                                                                       \
    /* One warp's Warping-Procrustes between two chains of f32 points in @c f64 , as @c                                \
     *  nk_warpingprocrustes_pair_f64_serial_ scores them, through the warping program over chain                      \
     *  costs and the superposition of its path, from each of the 4 proper flips for 3 rounds.                         \
     *  Returns the least squared score on every lane and leaves its rotation of the column chain in                   \
     *  @p rotation . */                                                                                               \
    NUMKONG_DEVICE nk_f64_t nk_warpingprocrustes_pair_f32_##vendor##_(                                                 \
        nk_f64_t const *row_points, nk_f64_t const *column_points, nk_size_t rows, nk_size_t columns, void *scratch,   \
        nk_size_t points, unsigned lane, nk_f64_t *rotation) {                                                         \
        nk_byte_t *cursor = (nk_byte_t *)scratch + nk_alignments_workspace_bytes_simt_(points, points);                \
        nk_size_t const chain_bytes = nk_size_round_up_to_multiple_(3 * points * sizeof(nk_f64_t), 64);                \
        nk_size_t const path_bytes = nk_size_round_up_to_multiple_(2 * points * sizeof(nk_u32_t), 64);                 \
        nk_u32_t *path_rows = (nk_u32_t *)(cursor + 2 * chain_bytes);                                                  \
        nk_u32_t *path_columns = (nk_u32_t *)(cursor + 2 * chain_bytes + path_bytes);                                  \
        nk_f64_t *outputs = (nk_f64_t *)(cursor + 2 * chain_bytes + 2 * path_bytes);                                   \
        nk_alignments_problem_simt_t program;                                                                          \
        program.matrix = NUMKONG_NULL, program.rows = rows, program.columns = columns, program.stride = 0;             \
        program.band_begins = program.band_ends = NUMKONG_NULL, program.path_rows = path_rows;                         \
        program.path_columns = path_columns, program.path_count = (nk_size_t *)(outputs + 13);                         \
        program.workspace = scratch, program.gap_open = program.gap_extend = 0, program.warping = 1, program.wide = 1; \
        program.row_points = row_points, program.column_points = column_points, program.chains = 1;                    \
        program.compensated = 0;                                                                                       \
        nk_superposition_problem_simt_t fit;                                                                           \
        fit.a_points = column_points, fit.b_points = row_points, fit.a_count = columns, fit.b_count = rows;            \
        fit.pairs_a = path_columns, fit.pairs_b = path_rows, fit.rotation = outputs, fit.translation = outputs + 9;    \
        fit.rmsd = outputs + 12, fit.wide = 1, fit.compensated = 0;                                                    \
        int const flips[4] = {0, 3, 5, 6};                                                                             \
        nk_f64_t best = NUMKONG_F64_INF;                                                                               \
        for (int cell = 0; cell != 9; ++cell) rotation[cell] = cell % 4 ? 0 : 1;                                       \
        for (int flip = 0; flip != 4; ++flip) {                                                                        \
            for (int cell = 0; cell != 12; ++cell) program.fit[cell] = 0;                                              \
            program.fit[0] = (flips[flip] & 1) ? -1 : 1, program.fit[4] = (flips[flip] & 2) ? -1 : 1;                  \
            program.fit[8] = (flips[flip] & 4) ? -1 : 1;                                                               \
            for (int round = 0; round != 3; ++round) {                                                                 \
                nk_alignments_warp_##vendor##_(&program, lane);                                                        \
                fit.pairs = *program.path_count;                                                                       \
                nk_superposition_warp_##vendor##_(&fit, scratch, lane);                                                \
                nk_warp_sync_##vendor##_();                                                                            \
                for (int cell = 0; cell != 12; ++cell) program.fit[cell] = outputs[cell];                              \
                nk_f64_t const score = outputs[12] * outputs[12] * (nk_f64_t)fit.pairs;                                \
                int const improves = score < best;                                                                     \
                for (int cell = 0; cell != 9; ++cell) rotation[cell] = improves ? outputs[cell] : rotation[cell];      \
                best = improves ? score : best;                                                                        \
                nk_warp_sync_##vendor##_();                                                                            \
            }                                                                                                          \
        }                                                                                                              \
        return best;                                                                                                   \
    }                                                                                                                  \
                                                                                                                       \
    /* One warp's Warping-Procrustes between two packs of f16 points in @c f32 , as @c                                 \
     *  nk_warpingprocrustes_packed_serial_ scores a pair, over the scratch of @p points points.                       \
     *  Returns the distance on every lane, and lane 0 writes the 9 entries of @p rotation unless                      \
     *  null. A pack above @p points scores NaN, as the host cannot read its size. */                                  \
    NUMKONG_DEVICE nk_f32_t nk_warpingprocrustes_flips_packed_f16_##vendor##_(                                         \
        void const *a_packed, void const *b_packed, void *scratch, nk_size_t points, unsigned lane,                    \
        nk_f32_t *rotation) {                                                                                          \
        nk_shapes_packed_header_f32_t const *a_header = (nk_shapes_packed_header_f32_t const *)a_packed;               \
        nk_shapes_packed_header_f32_t const *b_header = (nk_shapes_packed_header_f32_t const *)b_packed;               \
        nk_size_t const a_points = a_header->points, b_points = b_header->points;                                      \
        if (!nk_shapes_packs_finite_f16_simt_(a_packed, b_packed) || a_points > points || b_points > points) {         \
            if (lane == 0 && rotation)                                                                                 \
                for (int cell = 0; cell != 9; ++cell) rotation[cell] = nk_f32_nan_();                                  \
            return nk_f32_nan_();                                                                                      \
        }                                                                                                              \
        int const swapped = nk_shapes_column_first_f16_simt_(a_packed, b_packed);                                      \
        nk_shapes_packed_header_f32_t const *row_header = swapped ? b_header : a_header;                               \
        nk_shapes_packed_header_f32_t const *column_header = swapped ? a_header : b_header;                            \
        nk_size_t const rows = swapped ? b_points : a_points, columns = swapped ? a_points : b_points;                 \
        nk_f32_t const row_unit = nk_shapes_unit_f16_simt_(row_header);                                                \
        nk_f32_t const column_unit = nk_shapes_unit_f16_simt_(column_header);                                          \
        nk_f32_t const unit = row_unit > column_unit ? row_unit : column_unit;                                         \
        nk_f32_t inner[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                               \
        nk_f32_t distance = rows == columns ? 0 : NUMKONG_F32_INF;                                                     \
        if (rows && columns) {                                                                                         \
            nk_byte_t *cursor = (nk_byte_t *)scratch + nk_alignments_exchange_bytes_simt_() +                          \
                                2 * nk_size_round_up_to_multiple_((points + 1) * sizeof(nk_f32_t), 64) +               \
                                nk_size_round_up_to_multiple_(points * points, 64);                                    \
            nk_f32_t *row_points = (nk_f32_t *)cursor;                                                                 \
            nk_f32_t *column_points = (nk_f32_t *)(cursor +                                                            \
                                                   nk_size_round_up_to_multiple_(3 * points * sizeof(nk_f32_t), 64));  \
            nk_warpingprocrustes_widen_f16_simt_(row_header, rows, row_unit / unit, row_points, lane);                 \
            nk_warpingprocrustes_widen_f16_simt_(column_header, columns, column_unit / unit, column_points, lane);     \
            nk_warp_sync_##vendor##_();                                                                                \
            nk_f32_t const best = nk_warpingprocrustes_pair_f16_##vendor##_(row_points, column_points, rows, columns,  \
                                                                            scratch, points, lane, inner);             \
            distance = unit * nk_sqrt_f32_simt_(best);                                                                 \
        }                                                                                                              \
        if (lane != 0 || !rotation) return distance;                                                                   \
        nk_f32_t pair_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                       \
        if (rows && columns)                                                                                           \
            nk_shapes_rotation_f32_##vendor##_(row_header->frame, inner, column_header->frame, pair_rotation);         \
        for (int cell = 0; cell != 9; ++cell)                                                                          \
            rotation[cell] = pair_rotation[swapped ? cell % 3 * 3 + cell / 3 : cell];                                  \
        return distance;                                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    /* The same between two packs of f32 points in @c f64 . */                                                         \
    NUMKONG_DEVICE nk_f64_t nk_warpingprocrustes_flips_packed_f32_##vendor##_(                                         \
        void const *a_packed, void const *b_packed, void *scratch, nk_size_t points, unsigned lane,                    \
        nk_f32_t *rotation) {                                                                                          \
        nk_shapes_packed_header_f64_t const *a_header = (nk_shapes_packed_header_f64_t const *)a_packed;               \
        nk_shapes_packed_header_f64_t const *b_header = (nk_shapes_packed_header_f64_t const *)b_packed;               \
        nk_size_t const a_points = (nk_size_t)a_header->points, b_points = (nk_size_t)b_header->points;                \
        if (!nk_shapes_packs_finite_f32_simt_(a_packed, b_packed) || a_points > points || b_points > points) {         \
            if (lane == 0 && rotation)                                                                                 \
                for (int cell = 0; cell != 9; ++cell) rotation[cell] = nk_f32_nan_();                                  \
            return nk_f64_nan_();                                                                                      \
        }                                                                                                              \
        int const swapped = nk_shapes_column_first_f32_simt_(a_packed, b_packed);                                      \
        nk_shapes_packed_header_f64_t const *row_header = swapped ? b_header : a_header;                               \
        nk_shapes_packed_header_f64_t const *column_header = swapped ? a_header : b_header;                            \
        nk_size_t const rows = swapped ? b_points : a_points, columns = swapped ? a_points : b_points;                 \
        nk_f64_t const row_unit = nk_shapes_unit_f32_simt_(row_header);                                                \
        nk_f64_t const column_unit = nk_shapes_unit_f32_simt_(column_header);                                          \
        nk_f64_t const unit = row_unit > column_unit ? row_unit : column_unit;                                         \
        nk_f64_t inner[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                               \
        nk_f64_t distance = rows == columns ? 0 : NUMKONG_F64_INF;                                                     \
        if (rows && columns) {                                                                                         \
            nk_byte_t *cursor = (nk_byte_t *)scratch + nk_alignments_workspace_bytes_simt_(points, points);            \
            nk_f64_t *row_points = (nk_f64_t *)cursor;                                                                 \
            nk_f64_t *column_points = (nk_f64_t *)(cursor +                                                            \
                                                   nk_size_round_up_to_multiple_(3 * points * sizeof(nk_f64_t), 64));  \
            nk_warpingprocrustes_widen_f32_simt_(row_header, rows, row_unit / unit, row_points, lane);                 \
            nk_warpingprocrustes_widen_f32_simt_(column_header, columns, column_unit / unit, column_points, lane);     \
            nk_warp_sync_##vendor##_();                                                                                \
            nk_f64_t const best = nk_warpingprocrustes_pair_f32_##vendor##_(row_points, column_points, rows, columns,  \
                                                                            scratch, points, lane, inner);             \
            distance = unit * nk_sqrt_f64_##vendor##_(best);                                                           \
        }                                                                                                              \
        if (lane != 0 || !rotation) return distance;                                                                   \
        nk_f64_t pair_rotation[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};                                                       \
        if (rows && columns)                                                                                           \
            nk_shapes_rotation_f64_##vendor##_(row_header->frame, inner, column_header->frame, pair_rotation);         \
        for (int cell = 0; cell != 9; ++cell)                                                                          \
            rotation[cell] = (nk_f32_t)pair_rotation[swapped ? cell % 3 * 3 + cell / 3 : cell];                        \
        return distance;                                                                                               \
    }                                                                                                                  \
                                                                                                                       \
    nk_define_shapes_warpingprocrustes_slot_simt_(f16, f32, vendor)                                                    \
    nk_define_shapes_warpingprocrustes_slot_simt_(f32, f64, vendor)

#pragma endregion Warping Procrustes

#if defined(__cplusplus)
} // extern "C"
#endif

#endif // NUMKONG_ARCH_CUDA_ || NUMKONG_ARCH_ROCM_
#endif // NUMKONG_SHAPES_SIMT_CUH
