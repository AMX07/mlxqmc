# MLX Capability Report

Environment: MLX **0.31.2**, Apple Silicon (arm64), macOS 26.5.1 (Darwin 25.5.0),
Python 3.12 (`.venv-mlx`). Default device: `gpu` (Metal available).

Probe script: [scripts/probe_mlx.py](scripts/probe_mlx.py).
Gate A spikes: [scripts/spike_gate_a.py](scripts/spike_gate_a.py).

## mx.linalg availability (probed, batch of 8 4×4 matrices)

| Op | Exists | GPU stream | CPU stream |
|---|---|---|---|
| `slogdet` | **no** | — | — |
| `det` | **no** | — | — |
| `inv` | yes | not supported | OK |
| `solve` | yes | not supported | OK |
| `solve_triangular` | yes | not supported | OK |
| `cholesky` | yes | not supported | OK |
| `qr` | yes | not supported | OK |
| `svd` | yes | not supported | OK |
| `eigh` | yes | not supported | OK |
| `lu` | yes | not supported | OK |
| `lu_factor` | yes | not supported | OK |

Every `mx.linalg` decomposition raises
`"This op is not yet supported on the GPU. Explicitly pass a CPU stream"` on the
GPU stream and works on the CPU stream. **There is no native det/slogdet at
all** — we build slogdet from `lu_factor` (CPU stream) with pivot-parity
bookkeeping (see spike 3).

## Transforms

| Transform | Available |
|---|---|
| `mx.vmap` | yes |
| `mx.grad` / `mx.value_and_grad` | yes |
| `mx.jvp` | yes |
| `mx.vjp` | yes |
| `mx.custom_function` | yes |
| `mx.compile` | yes |
| `mx.fast.metal_kernel` | yes |

`vmap(grad(f))` composes correctly; nested `grad`/`jvp`-of-`grad` composes
correctly (verified numerically below).

## Batched slogdet benchmark (1,024 matrices, fp32, LU on CPU stream)

Route: `mx.linalg.lu_factor` (CPU stream) → log|diag U| sum + diag-sign product
× pivot-permutation parity (computed vectorized on host from the pivot vector).
Verified against `numpy.linalg.slogdet` in fp64.

| n | Wall clock | max \|Δ logdet\| vs fp64 | Signs |
|---|---|---|---|
| 16×16 | 2.1–2.6 ms | 1.9e-4 | exact (1024/1024) |
| 48×48 | 8.2–8.3 ms | 3.2e-3 | exact (1024/1024) |

GPU-stream `lu_factor` does not exist, so there is no GPU comparison — the CPU
fallback is the v0 path. Cost is negligible at our batch sizes (< 10 ms per
1,024 determinants).

## Gate A spike results — **GO**

1. **Per-sample gradients** (3-layer tanh MLP, batch 256, `mx.vmap(mx.grad(f))`
   over parameter pytree): works directly, per-sample grad tensors have the
   expected `(256, …)` shapes. Max relative error vs central finite differences
   3.5e-3 (fp32 FD noise floor). 0.7 ms/iteration.
2. **Second derivatives** (Laplacian of logsumexp-of-tanh-MLP via
   `mx.jvp(mx.grad(f))` per basis vector): matches an fp64 numpy
   finite-difference oracle to rel ≤ 6e-6 at d ∈ {3, 12, 30}. Wall clock ~1.4 ms
   (d=3) → ~5.8 ms (d=30): scales linearly in d as expected (one jvp-of-grad per
   coordinate). Note: fp32 finite differences are *not* usable as a second
   derivative oracle (ε² amplifies rounding noise to ~1e-2 relative); the fp64
   oracle is required.
3. **slogdet route**: LU/CPU-stream route above; correct signs and logdets.

Consequences for the port:
- Determinants, and anything needing `inv`/`solve`, run on the CPU stream;
  everything else on GPU. MLX unified memory makes the hop cheap at our sizes.
- Backward AD through slogdet needs a `mx.custom_function` with an explicit
  vjp (∂ log|det A| = A⁻ᵀ), since `lu_factor` has no gradient and the parity
  step is not differentiable (it is piecewise constant, so this is exact).
- fp32-only confirmed: fixture comparisons must be reported against the JAX
  fp32-vs-fp64 noise floor.
