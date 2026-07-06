"""Small building blocks matching haiku modules used by Orbformer."""
import mlx.core as mx


def layer_norm(x: mx.array, eps: float) -> mx.array:
    """Parameter-free LayerNorm over the last axis, haiku semantics:
    (x - mean) / sqrt(var + eps). Orbformer uses eps=1e-2 (param_free_ln)
    and eps=1.0 (no_upscale_ln)."""
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) * mx.rsqrt(var + eps)


def linear(params: dict, path: str, x: mx.array) -> mx.array:
    """hk.Linear: y = x @ w (+ b if present in the checkpoint)."""
    y = x @ params[f"{path}/w"]
    b = params.get(f"{path}/b")
    if b is not None:
        y = y + b
    return y


def softplus(x: mx.array) -> mx.array:
    # jax.nn.softplus: log1p(exp(x)) with overflow guard via logaddexp(x, 0)
    return mx.logaddexp(x, 0.0)


def log_sigmoid(x: mx.array) -> mx.array:
    return -softplus(-x)
