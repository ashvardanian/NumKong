# Alignments in NumKong

NumKong aligns, warps and superposes ordered chains, such as protein backbones, curves or poses, whose points are compared through a correspondence the kernels find and fit.
Every call is one-to-one, takes the caller's workspace and stream, and reads strides in bytes.

Alignment is semiglobal with affine gaps, by Gotoh's three states, over a similarity matrix $S$ with a cost $o$ to open a gap and $e$ to extend it:

$$
E_{ij} = \max(H_{i,j-1} - o, E_{i,j-1} - e), \quad F_{ij} = \max(H_{i-1,j} - o, F_{i-1,j} - e), \quad H_{ij} = \max(H_{i-1,j-1} + S_{ij}, E_{ij}, F_{ij})
$$

Leading gaps are free, as $H$ is zero before the first row and column, and so are trailing ones, as the score is the best $H$ of the last row or column, or zero.
Warping is the dynamic time warping of a cost matrix $C$, anchored at its first and last cells:

$$
D_{ij} = C_{ij} + \min(D_{i-1,j-1}, D_{i,j-1}, D_{i-1,j})
$$

Superposition is the proper rigid fit of paired points $a_k$ onto $b_k$, by Kabsch's method over NumKong's Jacobi 3 × 3 SVD:

$$
U \Sigma V^T = \text{svd}\left( \sum_k (a_k - \bar{a})(b_k - \bar{b})^T \right), \quad R = V \, \text{diag}(1, 1, \det(V U^T)) \, U^T, \quad t = \bar{b} - R \bar{a}
$$

Reformulating as Python pseudocode, without bands or paths:

```python
import numpy as np

def alignment(s: np.ndarray, gap_open: float, gap_extend: float) -> float:
    rows, columns = s.shape
    h = np.zeros((rows + 1, columns + 1))
    e = np.full((rows + 1, columns + 1), -np.inf)
    f = np.full((rows + 1, columns + 1), -np.inf)
    for i in range(1, rows + 1):
        for j in range(1, columns + 1):
            e[i, j] = max(h[i, j - 1] - gap_open, e[i, j - 1] - gap_extend)
            f[i, j] = max(h[i - 1, j] - gap_open, f[i - 1, j] - gap_extend)
            h[i, j] = max(h[i - 1, j - 1] + s[i - 1, j - 1], e[i, j], f[i, j])
    return max(0.0, h[rows, 1:].max(), h[1:, columns].max())

def warping(c: np.ndarray) -> float:
    rows, columns = c.shape
    d = np.full((rows + 1, columns + 1), np.inf)
    d[0, 0] = 0
    for i in range(1, rows + 1):
        for j in range(1, columns + 1):
            d[i, j] = c[i - 1, j - 1] + min(d[i - 1, j - 1], d[i, j - 1], d[i - 1, j])
    return d[rows, columns]

def superposition(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a_mean, b_mean = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - a_mean).T @ (b - b_mean))
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1, 1, sign]) @ u.T
    return rotation, b_mean - rotation @ a_mean
```

## Input & Output Types

| Input Type | Reduction         | Output Type |
| :--------- | :---------------- | :---------- |
| `f64`      | compensated `f64` | `f64`       |
| `f32`      | `f64`             | `f64`       |

Inputs scale by the power of two that brings their largest magnitude into [1, 2), and results scale back.
A NaN in the inputs gives NaN before any empty side, unreachable last cell or short chain of pairs.
Bands, when given, are `rows` long, and row `i` visits columns `[band_begins[i], band_ends[i])`, while null bands visit every column.
Paths list `(row, column)` pairs in order and need room for `rows + columns` of them, so the matched pairs of an alignment feed a superposition directly.

## Hardware Coverage

Serial, Haswell, Skylake, NEON, RVV, POWER9 VSX and `v128relaxed` kernels cover all three operations for both input types.
On CUDA, ROCm and Metal devices one warp or simdgroup runs each call, and Metal takes `f32` inputs alone and reduces them in `f32`, as Apple GPUs have no `f64`.
A device cannot hand a band or pair index back to the host to refuse it, so NaN stands in for one it finds invalid.
[Warping-Procrustes](../shapes/README.md#ordered-chains) in the shapes family alternates warping and superposition between every pair of packed chains, many to many.
