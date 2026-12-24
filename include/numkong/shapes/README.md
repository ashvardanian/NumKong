# Many-to-Many Shape Distances in NumKong

NumKong compares 3D point clouds of any size, with no correspondence between their points, scoring every cloud of one list against every cloud of another.
The uses are shape search over molecules and conformers, protein structures, and scanned or sampled surfaces.
Warping-Procrustes compares ordered chains instead, like protein backbones or trajectories, and finds their correspondence itself by warping one chain onto the other.

Every kind is invariant to rotation and translation, the unordered kinds to reflection too, and between normalized packs to scale as well.

Chamfer charges every point the distance to its nearest partner in the other cloud, in both directions, and Hausdorff keeps the worst of those charges:

$$
\text{Chamfer}(A, B) = \frac{1}{2} \left( \frac{1}{n} \sum_i \min_j \|a_i - b_j\| + \frac{1}{m} \sum_j \min_i \|a_i - b_j\| \right)
$$

$$
\text{Hausdorff}(A, B) = \max\left( \max_i \min_j \|a_i - b_j\|, \max_j \min_i \|a_i - b_j\| \right)
$$

Both are taken over the 8 sign flips of the two clouds' principal axes, keeping the best.
Wasserstein-Procrustes pairs points by an exact optimal transport plan $P$ between uniform weights and superposes them by a rotation or reflection $R$, alternating the two while this cost falls:

$$
\text{cost}(P, R) = \sqrt{\sum_{ij} P_{ij} \|a_i - R b_j\|^2}
$$

The alternation descends from each of the 8 flips to a local optimum, and the kernel reports the best of the 8, not a proven minimum over all $P$ and $R \in O(3)$.
On equal sizes that minimum is at most the Kabsch RMSD of a known correspondence, and equals it when that correspondence is an optimal plan.
Gromov-Wasserstein compares the clouds' own distance matrices, so it needs no superposition at all:

$$
\text{GW}(A, B) = \frac{1}{2} \min_P \sqrt{\sum_{ijkl} \left( \|a_i - a_k\| - \|b_j - b_l\| \right)^2 P_{ij} P_{kl}}
$$

Reformulating as Python pseudocode over clouds already centered and rotated onto their principal axes:

```python
import numpy as np
from itertools import product
from scipy.optimize import linprog
from scipy.spatial.distance import cdist

flips = [np.array(signs) for signs in product([1, -1], repeat=3)]

def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    return min(0.5 * (d.min(1).mean() + d.min(0).mean()) for d in (cdist(a, b * s) for s in flips))

def hausdorff(a: np.ndarray, b: np.ndarray) -> float:
    return min(max(d.min(1).max(), d.min(0).max()) for d in (cdist(a, b * s) for s in flips))

def transport(cost: np.ndarray) -> np.ndarray:
    n, m = cost.shape
    rows = np.kron(np.eye(n), np.ones(m)); columns = np.kron(np.ones(n), np.eye(m))
    plan = linprog(cost.ravel(), A_eq=np.vstack([rows, columns]),
                   b_eq=np.concatenate([np.full(n, 1 / n), np.full(m, 1 / m)])).x
    return plan.reshape(n, m)

def wasserstein_procrustes(a: np.ndarray, b: np.ndarray) -> float:
    best = np.inf
    for s in flips:
        rotation, value = np.diag(s), np.inf
        while True:
            plan = transport(cdist(a, b @ rotation.T, "sqeuclidean"))
            new = (plan * cdist(a, b @ rotation.T, "sqeuclidean")).sum()
            if not new < value: break
            value = new
            u, _, vt = np.linalg.svd(b.T @ plan.T @ a)
            sign = np.sign(np.linalg.det(vt.T @ u.T)) * np.prod(s)
            rotation = vt.T @ np.diag([1, 1, sign]) @ u.T
        best = min(best, value)
    return np.sqrt(best)
```

## Input & Output Types

| Input Type | Math Type | Distance Type | Pack Constants |
| :--------- | :-------- | :------------ | :------------- |
| `f64`      | `f64`     | `f64`         | `f64`          |
| `f32`      | `f64`     | `f64`         | `f64`          |
| `f16`      | `f32`     | `f32`         | `f32`          |

Rotations are `f32` for every input type, row-major 3 × 3, taking each column cloud onto each row cloud through the centroids of the packs.
`f64` inputs sum the pack's moments, Chamfer's roots, each plan's cost and cross-covariance, and every Gromov-Wasserstein reduction with TwoProd and TwoSum, as the one-to-one `f64` kernels do.
The transport solver keeps its duals and Gromov-Wasserstein its line search in `f64` for every input type, since a near-tie between two plans otherwise lands the search in a different local optimum.

## Guarantees

Every capability reduces each input type the same way, so the bounds below hold on all of them, between clouds of n and m points with largest norms rₐ and rᵦ:

| Kernel                 | Inputs | Bound                       | Helper                                 | Relative to          |
| :--------------------- | :----- | :-------------------------- | :------------------------------------- | :------------------- |
| Chamfer                | `f64`  | 16 · 2⁻⁵¹                   | `nk_chamfers_error_bound`              | the distance         |
| Chamfer                | `f32`  | (n + m + 16) · 2⁻⁵¹         | `nk_chamfers_error_bound`              | the distance         |
| Chamfer                | `f16`  | (n + m + 16) · 2⁻²²         | `nk_chamfers_error_bound`              | the distance         |
| Hausdorff              | `f64`  | 8 · 2⁻⁵¹                    | `nk_hausdorffs_error_bound`            | the distance         |
| Hausdorff              | `f32`  | 8 · 2⁻⁵¹                    | `nk_hausdorffs_error_bound`            | the distance         |
| Hausdorff              | `f16`  | 8 · 2⁻²²                    | `nk_hausdorffs_error_bound`            | the distance         |
| Wasserstein-Procrustes | `f64`  | 56 · 2⁻⁵¹                   | `nk_wassersteinprocrustes_error_bound` | (rₐ + rᵦ)², squared  |
| Wasserstein-Procrustes | `f32`  | (3 · (n + m) + 40) · 2⁻⁵¹   | `nk_wassersteinprocrustes_error_bound` | (rₐ + rᵦ)², squared  |
| Wasserstein-Procrustes | `f16`  | (n + m + 40) · 2⁻²²         | `nk_wassersteinprocrustes_error_bound` | (rₐ + rᵦ)², squared  |
| Gromov-Wasserstein     | `f64`  | 384 · 2⁻⁵¹                  | `nk_gromovwassersteins_error_bound`    | (rₐ + rᵦ)², the loss |
| Gromov-Wasserstein     | `f32`  | (16 · (n + m) + 288) · 2⁻⁵¹ | `nk_gromovwassersteins_error_bound`    | (rₐ + rᵦ)², the loss |
| Gromov-Wasserstein     | `f16`  | (4 · (n + m) + 288) · 2⁻²²  | `nk_gromovwassersteins_error_bound`    | (rₐ + rᵦ)², the loss |
| Warping-Procrustes     | `f64`  | 40 · 2⁻⁵¹                   | `nk_warpingprocrustes_error_bound`     | (rₐ + rᵦ)², squared  |
| Warping-Procrustes     | `f32`  | (n + m + 40) · 2⁻⁵¹         | `nk_warpingprocrustes_error_bound`     | (rₐ + rᵦ)², squared  |
| Warping-Procrustes     | `f16`  | (n + m + 40) · 2⁻²²         | `nk_warpingprocrustes_error_bound`     | (rₐ + rᵦ)², squared  |
| Superposed RMSD        | `f64`  | (n + 16) · 2⁻⁵¹             | `nk_rmsds_error_bound`                 | n × spread², squared |
| Superposed RMSD        | `f32`  | (n + 16) · 2⁻⁵¹             | `nk_rmsds_error_bound`                 | n × spread², squared |
| Superposed RMSD        | `f16`  | (n + 16) · 2⁻²²             | `nk_rmsds_error_bound`                 | n × spread², squared |

The squared bounds become the distance's through its root, as either the bound's own root or its ratio to the distance, whichever is smaller.
Packing moves each point by up to `nk_shapes_pack_error_bound` of its cloud's radius, which the bounds leave out, as kernels on the same packs move no points.
A rotation entry holds within `nk_shapes_rotation_error_bound`.
`f64` inputs keep the transport potentials and reduced costs compensated, and every solve ends on a sweep from potentials walked afresh from its plan, so the pricing tolerance in the transport bounds is 16 · 2⁻⁵¹ for `f64` and 2 · (n + m) · 2⁻⁵¹ otherwise, as the transport state is `f64` for every input, which the `f16` rows leave out as far below their `f32` sums.

## Superposed RMSD

RMSD is the one kind that needs a given correspondence, as between the frames of one molecular dynamics trajectory, where every frame holds the same atoms in the same order.
Clustering such a trajectory takes the RMSD of every pair of frames after the best rotation, which with $G = \sum_i \|x_i\|^2$ over a centered frame and $M = \sum_i a_i b_i^T$ is:

$$
\text{RMSD}(A, B) = \sqrt{\frac{1}{n} \min_{R \in SO(3)} \sum_i \|a_i - R b_i\|^2} = \sqrt{\frac{G_a + G_b - 2 \lambda}{n}}
$$

Here $\lambda$ is the largest eigenvalue of Theobald's 4 × 4 quaternion key matrix built from $M$, or $\sigma_1 + \sigma_2 \pm \sigma_3$ over the singular values of $M$.
`nk_rmsds_packed_*` reads the packs of `nk_shapes_pack_*`, which keep the point order, as no proper rotation of either frame onto its principal axes changes the RMSD, and refuses packs of different sizes.
Between normalized packs it is the scale-free RMSD.
Each kernel sums every frame's $G$ from its packed points, once per tile of 64 frames on the CPU, 32 on Blackwell and 21 on `apple10`, and the norms bound the RMSD from below: RMSD ≥ $|\sqrt{G_a / n} - \sqrt{G_b / n}|$.

| Input Type | Math Type | Distance Type | Packed Points | Sum of Squares                             |
| :--------- | :-------- | :------------ | :------------ | :----------------------------------------- |
| `f64`      | `f64`     | `f64`         | `f64`         | TwoProd $M$, Kabsch, compensated residuals |
| `f32`      | `f64`     | `f64`         | `f32`         | Kabsch rotation, compensated residual pass |
| `f16`      | `f32`     | `f32`         | `f16`         | $G_a + G_b - 2\lambda$, clamped at zero    |

These are the rules of the one-to-one Kabsch kernels the shapes family replaced, while the [alignments family](../alignments/README.md) fits one pair of chains through `nk_superposition_*`.
Folding into $G_a + G_b - 2 \lambda$ cancels to $\sqrt{\varepsilon}$ of the math type once two frames align, which stays below the rounding of `f16` points but not of `f32` or `f64` ones, so those sum $\|a_i - R b_i\|^2$ directly with TwoProd and TwoSum.
`nk_shapes_pack_f64` writes `f64` packs with the layout of `f32` ones and `f64` points.
Packing rounds each rotated point once, which moves an RMSD by at most $\sqrt{3} \, u \, (r_a + r_b)$ for the unit roundoff $u$ of the input type and the largest radii $r$ of the packs.

## Ordered Chains

Warping-Procrustes compares ordered chains, whose points follow one another but need not match one to one, like two protein backbones of different lengths.
`nk_warpingprocrustes_packed_*` reads the packs of `nk_shapes_pack_*`, which keep the point order, and takes each pair in its canonical order, so the result is symmetric.
It starts from the 4 proper axis flips of the packed frames, and each start runs 3 rounds of an anchored warping path over the squared residuals $\|a_i - (R b_j + t)\|^2$ and a proper rigid fit over that path:

$$
\text{WP}(A, B) = \min_{R \in SO(3),\, t,\, W} \sqrt{\sum_{(i, j) \in W} \|a_i - (R b_j + t)\|^2}
$$

Here $W$ is a warping path from the first pair of points to the last, and the kernel reports the best of its 12 rounds, not a proven minimum.
Two empty chains are at zero and an empty and a non-empty one at infinity.
The [alignments family](../alignments/README.md) runs the same warping and superposition one pair at a time over the caller's own matrices.

## Packing

A pack is opaque and, like the transport workspace and every NumKong buffer, starts on an `nk_default_alignment_k` boundary.
Packing centers the cloud, rotates it onto the eigenvectors of its covariance in descending eigenvalue order, and rounds the result once into the input type.
The pack keeps the centroid, the frame as a unit quaternion, the scale, the descending spreads of the packed points, and their largest norm, which `nk_shapes_packed_poses_*` reads from the host block.
Every capability reads every pack, since the layout is shared, while each capability packs in its own arithmetic and rounds its own way.
A pack owner holds two blocks: a host block with the sizes and poses host code reads, and a device block that kernels read, with its own copy of everything kernels need.
A verb reads only the host block on the host and hands the device block to the kernel untouched, so a warmed GPU verb is a pure enqueue that never faults a pack page.
A GPU pack queues the poses back into the host block behind its launch, so the readers take no stream and see them once that stream is done.
Every verb takes a range of row clouds and scores it against every column cloud, so concurrent calls over disjoint row ranges of one result matrix are safe.

Eigenvalues within $\tau$ of each other, relative to the largest, leave their eigenvectors to rounding, so packing settles them by higher moments, with $\tau = 2^{-16}$ for `f32` and `f64` inputs and $2^{-7}$ for `f16`, whose own rounding moves the moments by more.
A tied plane around the third axis $c$ turns until the first harmonic of $w = x \cdot a + i \, x \cdot b$ to clear $\tau$ lies along $a$, and three tied axes first point $c$ at a point.
Clouds without ties keep the frame their eigenvectors give, and a copy of a tied cloud packs into the same frame up to the 8 flips, but for about 1 random tied `f16` cloud in 100, whose weakest harmonic lands within rounding of $\tau$.

```
if every eigenvalue ties: c = the point direction u maximizing Σ(x·u)³, or Σ(x·u)⁴ if no cubic clears τ Σ|x|³
                          a, b = any proper completion of c, at a cost of n² for the n points
else:                     a, b = the tied eigenvectors, c = the third one
h = x·c, oriented = |Σh³| > τ Σ|x|³, and if Σh³ < 0 then c, b = −c, −b
for m in 1 … 8, the sum Σwᵐ, then its twin Σh·wᵐ while oriented or m is odd:
    if |sum| > τ Σ|w|ᵐ, or τ Σ|x|ᵐ⁺¹ for a twin:
        turn a, b by an mᵗʰ root of the sum's phase, the root picked by the next sum of order not a multiple of m
        stop
```

Normalized packing also divides the centered cloud by its RMS distance from the centroid, $s = \sqrt{\operatorname{tr} C}$ over its covariance $C$, before rounding, and keeps $s$ as the scale, which stays 1 for an empty cloud, a single point or coincident points.
`nk_shapes_unpack_*` restores every input point as $x = s \, Q^T x' + \bar{x}$, rounded once into the input type, so an absolute pack returns its inputs within one storage rounding and a normalized pack its cloud at the original scale.
`nk_shapes_unpack_f16_to_f32_*` restores an `f16` pack in `f32` instead, rounded once from the pack's `f32` arithmetic, so points past the `f16` range come back finite.
A rotation between normalized packs takes column cloud $b$ onto row cloud $a$ as $a_i \approx (s_a / s_b) \, R \, (b_j - \bar{b}) + \bar{a}$.
Every kind compares the packed coordinates, so it sees only shape between normalized packs, and mixing absolute and normalized packs in one call is the caller's choice.

The spreads and largest radius that `nk_shapes_packed_poses_*` reads bound the expensive kinds from below, the way vector norms bound dot products:

- Hausdorff ≥ $|r_a - r_b|$ over the largest radii
- Wasserstein-Procrustes ≥ $\sqrt{\sum_k (\sqrt{\lambda_{a,k}} - \sqrt{\lambda_{b,k}})^2}$ over the descending spreads, from Gelbrich's bound between second moments

On 200 pools of real molecules the first skips 65% of random candidates and 16% of near neighbors before any transport, with no violation.

## Optimizations

### Principal Frames and 8 Flips

Hausdorff and Chamfer take a `limit` in their output type, by pointer in the public kernels and by value in device bodies.
A distance up to the limit is exact, and past it a pair may stop early and report a lower bound that also lies past the limit, so infinity scores every pair.
On walks of real conformers candidates cluster just past the radius, so Hausdorff, which one far point settles, gains the most, and Chamfer, which averages both directions, gains the least.
SIMD capabilities score Chamfer's two directions in one sweep, keeping the shorter cloud's running minima in a workspace that `nk_chamfers_packed_workspace_*` sizes, since $\|a - S b\| = \|b - S a\|$ for every sign pattern $S$.

Two clouds rotated onto their own principal axes differ by at most a sign per axis, so Hausdorff and Chamfer compare them under the 8 sign patterns instead of searching rotations.
4 patterns are rotations and 4 are reflections, and all 8 are kept, so mirror images score as equals and the determinant of the returned rotation tells them apart.
Each squared distance takes the difference form $(a - b)^2$ or $(a + b)^2$ per axis, never $\|a\|^2 + \|b\|^2 - 2 a \cdot b$, which cancels for the near neighbors that set the minima.
Wasserstein-Procrustes starts from the same 8 frames, since its alternation only descends to the nearest local optimum.

### Quaternion Characteristic Polynomial

`f16` RMSD finds $\lambda$ by Newton's method on the key matrix's quartic from $(G_a + G_b) / 2$, an upper bound it falls from monotonically, with $M$ divided by that bound so the quartic terms stay in `f32` range.
Near a repeated largest root, as thin, planar-degenerate or linear frames have, Newton stops $\sqrt{\varepsilon}$ short, so two Rayleigh quotients of adjugate columns of $K - \lambda I$ refine it, each squaring the error of its eigenvector.
Exactly linear frames, like 2 points, still lose accuracy, as their two largest roots coincide.

### Blackwell Products

On `blackwell`, `f16` RMSD is one product $C = A \times B^T$ over the atoms: 32 row frames stack their x, y and z rows as tensor-memory lanes 0-31, 32-63 and 64-95, and 32 column frames their axes as columns, so every pair's $M$ is a 3 × 3 block of $C$, drained by three warps and solved per pair in `f32`.
Hausdorff and Chamfer stay on warps, one pair per warp, each lane walking its outer points through the inner points two per step in packed F32 arithmetic.
A product keeps about 25 bits of its largest term, too few to rank near-coincident points, and a round trip costs more than the scan it would save at conformer sizes.

### Apple GPUs

On `metal`, a simdgroup scores each `f16` pair of Hausdorff or Chamfer, its 32 lanes splitting each direction's points, with every square formed in the serial order, so only the sums over points run in another order.
The simdgroup bodies, `nk_hausdorff_simdgroup_packed_f16_metal_` and `nk_chamfer_simdgroup_packed_f16_metal_`, take two packs and a limit past which they may stop early, so a kernel compiled after `shapes/metal.metal` scores one query against many candidates, as a graph walk does.
On `apple10`, `matmul2d` takes the RMSD product of `blackwell` at the sizes Metal's 32 KiB of threadgroup memory allows, stacking 21 frames per side into 63 of 64 operand rows.
Hausdorff and Chamfer fold the norms into the depth, $[a, \|a\|^2_{hi}, \|a\|^2_{lo}, 1, 1] \cdot [-2 S b, 1, 1, \|b\|^2_{hi}, \|b\|^2_{lo}]$, and one product compares 64 outer with 64 inner points under one flip, the flips taking turns.
That expansion lies within $\delta = 2^{-19} (\|a\|^2 + r_b^2)$ of the exact square, so it only locates the nearest point, as below.
Each thread keeps, per flip, the least expanded value, the group of 8 inner points holding it, and the least value of every other group, one integer minimum per product element.
The nearest point lies in that group unless another group's least comes within $2 \delta$, in which case the thread rescans every inner point.

```
for each flip:
    if others ≤ least + 2δ: exact = min over all inner points of ‖a − S b‖²
    else:                   exact = min over the 8 points of the least group
```

Apple GPUs have no `f64`, so the `f16` transport kernels on `metal` keep their potentials and gradients in 64-bit fixed point, where sums are exact and a negative reduced cost is never rounding, and `apple10` falls to them.
A simdgroup solves each flip of a pair by the serial network simplex in its own slot of the workspace, its lanes pricing the arcs and moving each pivot's subtree, and its first lane finding the cycle.
The batched kernels spread a pair's 8 flips over the simdgroups of every threadgroup, and for Wasserstein-Procrustes the last flip to arrive at the pair's counter finishes it with the least flip.
Gromov-Wasserstein runs its three Frank-Wolfe starts as the items of a second dispatch, each from its flip's plan, and the last start to arrive finishes the pair.
The simdgroup entries a graph walk calls, `nk_wassersteinprocrustes_simdgroup_packed_f16_metal_` and `nk_gromovwassersteins_simdgroup_packed_f16_metal_`, run one pair on one simdgroup, or on every simdgroup of the threadgroup, which then meet in threadgroup memory.
Each side's device block, holding its head and then its packs, the outputs and the workspace are unified memory, and the launcher binds each device block whole, so the kernels find every pack at the offset its head entry holds.
The head reaches the device block by a staged copy that the pack encodes into its own command buffer ahead of its one dispatch.

### Exact Transport by Network Simplex

Uniform weights become integer masses, $m$ units per row point and $n$ per column point, so plans stay exact.
The solver starts from the northwest-corner staircase, prices arcs in blocks of $\sqrt{nm}$, picks the leaving arc by Cunningham's strongly feasible rule against cycling, and keeps parent, child and sibling links so a pivot only revisits the moved subtree.
A block holding an improving arc enters its first arc within the tolerance of the block's least, so every math type and capability orders tied arcs alike, and Gromov-Wasserstein lands in one local optimum on symmetric clouds.
Arc costs come from the coordinates on the fly, so Wasserstein-Procrustes needs $\Theta(n + m)$ workspace.
Each alternation round warm-starts from the previous basis, which stays primal feasible under the new rotation.

### Transport on CUDA

On `cuda` and `rocm`, each queued flip runs on 32 lanes with the serial math types, a whole warp, while clouds past one block's reach still take teams of blocks, and the last of a pair's 8 flips to finish picks the best one in the serial order.
The batched kernels give each flip to a one-warp block, and the warp entries a graph walk calls, `nk_wassersteinprocrustes_warp_packed_f16_cuda_` and `nk_gromovwassersteins_warp_packed_f16_cuda_`, run one pair on one warp, or on every warp of the block, which then meet in shared memory, so a pair scores alike either way.
Clouds of equal size make an assignment problem, which successive shortest paths solve: Dijkstra over the reduced costs closes one column per step, each thread scanning its columns, and the potentials stay in `f64` like the serial duals.
For `f16`, each later round warm-starts from potentials that leave the last plan tight under the new rotation, and returns only the rows a cheaper column now undercuts.
For `f32`, every solve takes the serial assignment step for step, pricing every row from zero potentials and then a path from each row left free, so tied clouds land in the serial optimum.
Clouds of unequal size make staircases of small flows, where one simplex pivot ships what takes shortest paths dozens of steps, so they run the serial network simplex, the block pricing spread over the team.
`f32` Wasserstein-Procrustes starts it from the serial staircase over both clouds in x order, and the other solves from the northwest corner.
For `f16`, a team of any width also keeps the tree in preorder, so its first thread finds each pivot's cycle and leaving arc and the whole team moves the subtree as one span, while `f32` teams pivot on one thread.
Gromov-Wasserstein starts from each flip's plan on the warp that solved it, with the same solvers on the costs $-G$ and the vertex gradient as a sparse product by $D_y$, then a dense one by $D_x$: clouds up to 192 points take a block per pair, 8 warps while the pairs leave the device idle and one warp once they fill it, and larger ones run a block per start after the flips.
A plan never outgrows $n + m$ arcs, so ties of any kind, as in lattices, repeated points or symmetric shapes, solve like any other input: the simplex keeps a spanning tree, and shortest paths ship whole rows between equal clouds.
The two solvers share one region of a warp's state, as a pair runs only one of them.
The workspace holds pair slots, each a counter and the records of its flips and starts, plus the dense matrices of Gromov-Wasserstein, then the warps' states, and a call walks its pairs in chunks of as many pairs as it holds slots.
No call waits on the device: Wasserstein-Procrustes lists each chunk's pairs on the device by the class of their larger cloud, then one launch takes their flips from a queue word, the largest clouds first, with each warp's state in the workspace, or in shared memory where that keeps as many warps resident.
Clouds past one block's shared memory take teams of blocks over the workspace instead.
A launch sizes its states for the larger of `row_points` and `column_points`, refuses a workspace short of that, and takes as many pair slots as the workspace holds beside them, down to one.
Each side's device block, holding its head and then its packs, the outputs and the workspace are device memory, so the host cannot check a pack against its side's size, and a pair above it gets a NaN.

### Canonical Pair Order

The transport kinds order each pair by points, spreads, radius and bytes before solving, so swapping the two sides solves the same problem, returning its distance within the bounds above and the transposed rotation.
Hausdorff and Chamfer are symmetric by construction.

### Gromov-Wasserstein Starts

From the product plan alone, Gromov-Wasserstein lands more than 1% worse than its best start in 70% of molecule pairs.
It starts from the best proper and the best mirrored Wasserstein-Procrustes plans as well, then takes a fixed budget of Frank-Wolfe steps with exact transport plans and closed-form line searches.
Its workspace holds the dense plan, its gradient and a vertex's gradient, each $n \times m$, and the distances within each cloud, $n^2 + m^2$, so it needs $\Theta(n^2 + m^2 + nm)$.

## Performance

The tables below follow the [benchmark methodology](../../../bench/README.md#methodology).
The input size is controlled by the `NUMKONG_SHAPE_POINTS` environment variable and set to 32, 256, and 2048 points per cloud: the heavy atoms of a drug-like molecule, the Cα atoms of a small protein, and the points sampled from a scanned surface.
Hausdorff and Chamfer work grows with the product of the two clouds' sizes, so each column costs 64 times the previous one per pair, and the transport kinds grow faster still.
The throughput is measured in pairs/s, the cloud pairs scored per second that the `distances` counter reports, over a tile of 8 × 8 clouds on the CPU and of 256 × 256 on GPUs, which a smaller tile leaves idle.
The Apple M5 rows ran for about 3 seconds each rather than 20, and at 2048 points the GPU rows timed a single tile.
These rows score every pair with an infinite `limit`, so they show none of what a finite one saves.
Its `?` cells are transport kernels that cannot finish a tile in minutes, and rows no machine here has run yet: the Xeon and WASM ones, and `blackwell`, `cuda` and `rocm`.

### Intel Xeon 6 with B300

Rows ran single-threaded on one pinned core of an Intel Xeon 6787P, a Granite Rapids part.

#### Native

| Kernel                                        |       32 points |      256 points |     2048 points |
| :-------------------------------------------- | --------------: | --------------: | --------------: |
| __f64__                                       | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ |
| `nk_rmsds_packed_f64_serial`                  |               ? |               ? |               ? |
| `nk_rmsds_packed_f64_skylake`                 |               ? |               ? |               ? |
| `nk_hausdorffs_packed_f64_serial`             |               ? |               ? |               ? |
| `nk_hausdorffs_packed_f64_skylake`            |               ? |               ? |               ? |
| `nk_chamfers_packed_f64_serial`               |               ? |               ? |               ? |
| `nk_chamfers_packed_f64_skylake`              |               ? |               ? |               ? |
| `nk_wassersteinprocrustes_packed_f64_serial`  |               ? |               ? |               ? |
| `nk_wassersteinprocrustes_packed_f64_skylake` |               ? |               ? |               ? |
| `nk_gromovwassersteins_packed_f64_serial`     |               ? |               ? |               ? |
| `nk_gromovwassersteins_packed_f64_skylake`    |               ? |               ? |               ? |
| __f32__                                       | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ |
| `nk_rmsds_packed_f32_serial`                  |               ? |               ? |               ? |
| `nk_rmsds_packed_f32_skylake`                 |               ? |               ? |               ? |
| `nk_hausdorffs_packed_f32_serial`             |               ? |               ? |               ? |
| `nk_hausdorffs_packed_f32_haswell`            |               ? |               ? |               ? |
| `nk_hausdorffs_packed_f32_skylake`            |               ? |               ? |               ? |
| `nk_chamfers_packed_f32_serial`               |               ? |               ? |               ? |
| `nk_chamfers_packed_f32_haswell`              |               ? |               ? |               ? |
| `nk_chamfers_packed_f32_skylake`              |               ? |               ? |               ? |
| `nk_wassersteinprocrustes_packed_f32_serial`  |               ? |               ? |               ? |
| `nk_wassersteinprocrustes_packed_f32_haswell` |               ? |               ? |               ? |
| `nk_wassersteinprocrustes_packed_f32_skylake` |               ? |               ? |               ? |
| `nk_gromovwassersteins_packed_f32_serial`     |               ? |               ? |               ? |
| `nk_gromovwassersteins_packed_f32_haswell`    |               ? |               ? |               ? |
| `nk_gromovwassersteins_packed_f32_skylake`    |               ? |               ? |               ? |
| __f16__                                       | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ |
| `nk_rmsds_packed_f16_serial`                  |               ? |               ? |               ? |
| `nk_rmsds_packed_f16_skylake`                 |               ? |               ? |               ? |
| `nk_hausdorffs_packed_f16_serial`             |               ? |               ? |               ? |
| `nk_hausdorffs_packed_f16_haswell`            |               ? |               ? |               ? |
| `nk_hausdorffs_packed_f16_skylake`            |               ? |               ? |               ? |
| `nk_chamfers_packed_f16_serial`               |               ? |               ? |               ? |
| `nk_chamfers_packed_f16_haswell`              |               ? |               ? |               ? |
| `nk_chamfers_packed_f16_skylake`              |               ? |               ? |               ? |
| `nk_wassersteinprocrustes_packed_f16_serial`  |               ? |               ? |               ? |
| `nk_wassersteinprocrustes_packed_f16_haswell` |               ? |               ? |               ? |
| `nk_wassersteinprocrustes_packed_f16_skylake` |               ? |               ? |               ? |
| `nk_gromovwassersteins_packed_f16_serial`     |               ? |               ? |               ? |
| `nk_gromovwassersteins_packed_f16_haswell`    |               ? |               ? |               ? |
| `nk_gromovwassersteins_packed_f16_skylake`    |               ? |               ? |               ? |

#### WASM

Measured with wasmtime 49.0.2, Cranelift.

| Kernel                                            |       32 points |      256 points |     2048 points |
| :------------------------------------------------ | --------------: | --------------: | --------------: |
| __f64__                                           | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ |
| `nk_rmsds_packed_f64_serial`                      |               ? |               ? |               ? |
| `nk_hausdorffs_packed_f64_serial`                 |               ? |               ? |               ? |
| `nk_chamfers_packed_f64_serial`                   |               ? |               ? |               ? |
| `nk_wassersteinprocrustes_packed_f64_serial`      |               ? |               ? |               ? |
| `nk_gromovwassersteins_packed_f64_serial`         |               ? |               ? |               ? |
| __f32__                                           | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ |
| `nk_rmsds_packed_f32_serial`                      |               ? |               ? |               ? |
| `nk_hausdorffs_packed_f32_serial`                 |               ? |               ? |               ? |
| `nk_hausdorffs_packed_f32_v128relaxed`            |               ? |               ? |               ? |
| `nk_chamfers_packed_f32_serial`                   |               ? |               ? |               ? |
| `nk_chamfers_packed_f32_v128relaxed`              |               ? |               ? |               ? |
| `nk_wassersteinprocrustes_packed_f32_serial`      |               ? |               ? |               ? |
| `nk_wassersteinprocrustes_packed_f32_v128relaxed` |               ? |               ? |               ? |
| `nk_gromovwassersteins_packed_f32_serial`         |               ? |               ? |               ? |
| `nk_gromovwassersteins_packed_f32_v128relaxed`    |               ? |               ? |               ? |
| __f16__                                           | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ |
| `nk_rmsds_packed_f16_serial`                      |               ? |               ? |               ? |
| `nk_hausdorffs_packed_f16_serial`                 |               ? |               ? |               ? |
| `nk_hausdorffs_packed_f16_v128relaxed`            |               ? |               ? |               ? |
| `nk_chamfers_packed_f16_serial`                   |               ? |               ? |               ? |
| `nk_chamfers_packed_f16_v128relaxed`              |               ? |               ? |               ? |
| `nk_wassersteinprocrustes_packed_f16_serial`      |               ? |               ? |               ? |
| `nk_wassersteinprocrustes_packed_f16_v128relaxed` |               ? |               ? |               ? |
| `nk_gromovwassersteins_packed_f16_serial`         |               ? |               ? |               ? |
| `nk_gromovwassersteins_packed_f16_v128relaxed`    |               ? |               ? |               ? |

#### CUDA

Rows run on one `1g.34gb` MIG slice of a B300 with 18 SMs.

| Kernel                                     |       32 points |      256 points |     2048 points |
| :----------------------------------------- | --------------: | --------------: | --------------: |
| __f32__                                    | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ |
| `nk_wassersteinprocrustes_packed_f32_cuda` |               ? |               ? |               ? |
| `nk_gromovwassersteins_packed_f32_cuda`    |               ? |               ? |               ? |
| __f16__                                    | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ |
| `nk_rmsds_packed_f16_blackwell`            |               ? |               ? |               ? |
| `nk_hausdorffs_packed_f16_blackwell`       |               ? |               ? |               ? |
| `nk_chamfers_packed_f16_blackwell`         |               ? |               ? |               ? |
| `nk_wassersteinprocrustes_packed_f16_cuda` |               ? |               ? |               ? |
| `nk_gromovwassersteins_packed_f16_cuda`    |               ? |               ? |               ? |

### Apple M5

Rows ran single-threaded on one core of an Apple M5 Pro, and the `metal` and `apple10` rows on its 20-core GPU.

#### Native

| Kernel                                       |       32 points |      256 points |     2048 points |
| :------------------------------------------- | --------------: | --------------: | --------------: |
| __f64__                                      | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ |
| `nk_rmsds_packed_f64_serial`                 |         713 k/s |         142 k/s |        19.5 k/s |
| `nk_rmsds_packed_f64_neon`                   |        1.40 M/s |         622 k/s |         115 k/s |
| `nk_hausdorffs_packed_f64_serial`            |        83.8 k/s |        1.68 k/s |          26.9/s |
| `nk_chamfers_packed_f64_serial`              |        71.5 k/s |        1.40 k/s |          22.1/s |
| `nk_wassersteinprocrustes_packed_f64_serial` |        2.99 k/s |          15.4/s |               ? |
| `nk_gromovwassersteins_packed_f64_serial`    |           750/s |          1.48/s |               ? |
| __f32__                                      | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ |
| `nk_rmsds_packed_f32_serial`                 |        1.12 M/s |         341 k/s |        52.4 k/s |
| `nk_rmsds_packed_f32_neon`                   |        1.62 M/s |         973 k/s |         231 k/s |
| `nk_hausdorffs_packed_f32_serial`            |         115 k/s |        2.12 k/s |          33.8/s |
| `nk_hausdorffs_packed_f32_neon`              |         519 k/s |        8.41 k/s |           132/s |
| `nk_chamfers_packed_f32_serial`              |         116 k/s |        2.12 k/s |          33.8/s |
| `nk_chamfers_packed_f32_neon`                |         737 k/s |        12.9 k/s |           137/s |
| `nk_wassersteinprocrustes_packed_f32_serial` |        3.05 k/s |          15.1/s |               ? |
| `nk_wassersteinprocrustes_packed_f32_neon`   |        3.71 k/s |          29.3/s |               ? |
| `nk_gromovwassersteins_packed_f32_serial`    |        1.10 k/s |          3.25/s |               ? |
| `nk_gromovwassersteins_packed_f32_neon`      |        1.56 k/s |          5.17/s |               ? |
| __f16__                                      | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ | ░░░░░░░░░░░░░░░ |
| `nk_rmsds_packed_f16_serial`                 |        2.26 M/s |         412 k/s |        55.5 k/s |
| `nk_rmsds_packed_f16_neon`                   |        6.56 M/s |        2.94 M/s |         546 k/s |
| `nk_rmsds_packed_f16_neonfhm`                |        7.33 M/s |        3.30 M/s |         534 k/s |
| `nk_rmsds_packed_f16_metal`                  |        86.2 M/s |        72.0 M/s |        32.0 M/s |
| `nk_rmsds_packed_f16_apple10`                |         876 M/s |         683 M/s |         170 M/s |
| `nk_hausdorffs_packed_f16_serial`            |        96.6 k/s |        1.72 k/s |          28.6/s |
| `nk_hausdorffs_packed_f16_neon`              |         990 k/s |        16.7 k/s |           264/s |
| `nk_hausdorffs_packed_f16_neonfhm`           |         990 k/s |        16.7 k/s |           261/s |
| `nk_hausdorffs_packed_f16_metal`             |        34.7 M/s |        1.02 M/s |        38.8 k/s |
| `nk_hausdorffs_packed_f16_apple10`           |        1.87 M/s |         110 k/s |        1.61 k/s |
| `nk_chamfers_packed_f16_serial`              |        96.5 k/s |        1.75 k/s |          27.3/s |
| `nk_chamfers_packed_f16_neon`                |        1.45 M/s |        25.6 k/s |           407/s |
| `nk_chamfers_packed_f16_neonfhm`             |        1.45 M/s |        25.9 k/s |           410/s |
| `nk_chamfers_packed_f16_metal`               |        39.8 M/s |        1.01 M/s |        16.4 k/s |
| `nk_chamfers_packed_f16_apple10`             |        1.79 M/s |         109 k/s |        1.69 k/s |
| `nk_wassersteinprocrustes_packed_f16_serial` |        3.20 k/s |          15.3/s |               ? |
| `nk_wassersteinprocrustes_packed_f16_neon`   |        3.81 k/s |          28.4/s |               ? |
| `nk_wassersteinprocrustes_packed_f16_metal`  |        19.2 k/s |           170/s |               ? |
| `nk_gromovwassersteins_packed_f16_serial`    |        1.22 k/s |          3.45/s |               ? |
| `nk_gromovwassersteins_packed_f16_neon`      |        1.57 k/s |          5.16/s |               ? |
| `nk_gromovwassersteins_packed_f16_metal`     |        13.4 k/s |          23.3/s |               ? |
