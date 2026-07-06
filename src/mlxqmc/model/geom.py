"""Geometry helpers replicating oneqmc.geom conventions exactly.

All eps values sit *inside* the sqrt: norm(x) = sqrt(sum x^2 + eps). This is
load-bearing both for parity and for behavior at coalescence points.
"""
import mlx.core as mx


def norm(x: mx.array, axis: int = -1, keepdims: bool = False, eps: float = 1e-26) -> mx.array:
    return mx.sqrt((x * x).sum(axis=axis, keepdims=keepdims) + eps)


def pairwise_diffs(x: mx.array, y: mx.array, eps: float = 1e-26) -> mx.array:
    """diffs[..., i, j, :3] = x_i - y_j; [..., 3] = |x_i - y_j| (eps inside sqrt)."""
    diffs = x[..., :, None, :] - y[..., None, :, :]
    dists = norm(diffs, axis=-1, keepdims=True, eps=eps)
    return mx.concatenate([diffs, dists], axis=-1)


def pairwise_self_distance_full(x: mx.array, eps: float = 1e-10) -> mx.array:
    """Full (E, E) distance matrix, matching masked_pairwise_self_distance(full=True)."""
    diffs = x[..., :, None, :] - x[..., None, :, :]
    return norm(diffs, axis=-1, eps=eps)


def triu_self_distance(x: mx.array, eps: float = 1e-26) -> mx.array:
    """Upper-triangle (i<j) pairwise distances as a flat vector.

    Matches masked_pairwise_self_distance(full=False): distance() with the
    given eps inside the sqrt.
    """
    n = x.shape[-2]
    diffs = x[..., :, None, :] - x[..., None, :, :]
    d = norm(diffs, axis=-1, eps=eps)
    rows, cols = zip(*[(i, j) for i in range(n) for j in range(i + 1, n)])
    return d[..., mx.array(rows), mx.array(cols)]
