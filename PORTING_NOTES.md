# Porting Notes — oneqmc (JAX) → mlxqmc (MLX)

Running log of MLX gaps, workarounds, CPU fallbacks, discrepancies between
SPEC.md and the oneqmc source, and perf observations.

## Architecture facts pinned down from the oneqmc source

- **The x-independent cache is exactly `mol_params`.** `OrbformerBase.__call__`
  supports `return_finetune_params=True`, returning a dict of 7 tensors
  (H2 shapes shown): `exponents (1, n_nuc, 8)`,
  `se_envelope_{up,down}_feature_selector (max_elec, n_nuc, 8, 16)`,
  `final_linear_{up,down} (256, 16*max_elec)`, `jastrow_alphas (2,)`,
  `nuc_feats (n_nuc, 64)`. The forward pass accepts precomputed mol_params via
  `inputs["orbformer_se"]` — the exact v0 cache boundary. In v0 mlxqmc consumes
  these as constants; in P5a they become trainable leaves.
- LAC checkpoint: plain pickle `(400000, (None, params, None))` — sampler and
  optimizer state are already stripped. 88 param leaves, haiku path naming
  (e.g. `orbformer_se/elec_transformer/e_encoder`).
- LAC config: `orbformer-se` ansatz, `n_determinants=16`,
  `n_envelopes_per_nucleus=8`, `flash_attn=true` (we use the equivalent
  non-flash einsum path on CPU/MLX), `edge_feats=true`,
  dims `max_charge=9, max_species=9` fixed by checkpoint; `max_nuc/max_up/max_down`
  are free (set per molecule at eval — parameters don't depend on them).
- Distance featurization (`featurize_real_space_vector` with
  `sigmoid_shifts=[2,4]`, `exp_scales=[1,3]`, plus a per-nucleus learned 6×3
  projection of xyz): features are
  `[exp(-r), 3exp(-3r), σ(2-r)/2, σ(4-r)/4, xyz·exp, xyz·σ, proj_xyz·σ, proj_xyz·exp]`
  concatenated → 44 dims. Note `norm(x)` uses `sqrt(sum x² + 1e-26)` — the eps
  is *inside* the sqrt; replicate exactly for parity and for correct behavior
  at coalescence points.
- Attention bias (edge features): from full e-e distance matrix `d`,
  `bias = -|Linear_h(d)| + log_sigmoid(8 - d)` per head, where `Linear_h` is a
  per-head no-bias scale initialized to logspace(-2,3,base 2). Added to
  `q·k/sqrt(dk)` logits before masked softmax. Masked positions get −1e20.
- Attention: `softmax(q·k/√dk + bias)`, output gated by
  `sigmoid(receiver_gate)` per head, then concat heads, then a final no-bias
  linear (final_linear_layer=True), residual add. FFN: LayerNorm-free
  `PsiformerDense` = param_free LN → Linear → tanh, residual add.
- LayerNorms: **all layer norms are parameter-free** with nonstandard eps:
  `param_free_ln` (eps=1e-2), `no_upscale_ln` (eps=1.0). MLX's fast layernorm
  has eps inside sqrt(var+eps) — haiku's LayerNorm also computes
  (x-μ)/sqrt(σ²+eps). Match eps values exactly.
- Envelopes: `einsum("ojkd,idjk->dio", coef, mask*exp(-ζ_jk · r_ij))`,
  ζ = 0.1 + softplus(embedded exponent), per (nucleus, envelope-index).
- Jastrow: cusp-type double exponential, `softplus(alpha)`,
  −α_par/4 Σ_same exp(−r/α_par) − α_anti/2 Σ_anti exp(−r/α_anti).
- Determinants: `slater_mask` pads inactive electrons with identity;
  `jnp.linalg.slogdet` per det, then `logsumexp(logdets, b=signs, return_sign)`.
  `sign_psi` has stop_gradient applied.
- Log ψ = slater_sum + jastrow (jastrow added in log domain).
- Local energy (physics.py): `E_kin = −½(Σᵢ∇ᵢ²logψ + |∇logψ|²)`; potentials
  computed with masked `rsqrt(d²+1e-12)` forms.
- Electron numbers from mol spec: `n_up = (Z_tot − charge + spin)/2`,
  `n_down = (Z_tot − charge − spin)/2`.

## Environment / fixture pipeline

- oneqmc is not pip-installable (pyproject has only lint config); used
  `PYTHONPATH=thirdparty/oneqmc/src` with deps installed manually into
  `.venv-jax` (jax 0.4.34 CPU, dm-haiku 0.0.16, folx 0.2.19, flax 0.10.4,
  qcelemental, tensorboard, pyscf, joblib, distrax…). Import chain pulls in
  heavy unused deps (tensorboard, pyscf) because `oneqmc/__init__` imports
  `train.py`; accepted rather than vendoring.
- Checkpoint loads in fp64 by tree-mapping `jnp.asarray(x, float64)` before
  `net.apply` under `jax_enable_x64`.
- Per-electron Laplacian fixture computed with dense `jacfwd(grad(f))` diagonal
  (folx returns only the total Laplacian); cross-checked
  `sum_i lap_i == folx total` per config in the generator.

## MLX gaps and workarounds

- **TF32 matmuls are ON by default on Apple M5 GPUs (MLX 0.31.2).** fp32
  matmul on the GPU stream had ~1e-3 *relative* error (10-bit mantissa)
  vs numpy fp32's ~1e-6: a (2,64)@(64,256) matmul showed max abs gap 1.7e-2
  (GPU) vs 5.9e-6 (CPU stream / numpy). This silently destroyed forward
  parity (electron_feats max gap 0.10). Fix: `MLX_ENABLE_TF32=0`, set in
  `mlxqmc/__init__.py` before MLX loads. After the fix, MLX fp32 forward
  gaps sit *at* the JAX-fp32-vs-fp64 noise floor (e.g. h2 electron_feats
  max 4.0e-5 vs floor 4.5e-5; h2 log|psi| max 2.3e-6 vs floor 2.5e-6).
  Discovered by bisecting a single Linear layer; probe: found
  `MLX_ENABLE_TF32` among env vars in libmlx.dylib strings.
- Individual near-degenerate determinants (logdet close to its siblings but
  matrix ill-conditioned) show fp32 logdet gaps up to ~0.1 on CH4 while
  log|psi| stays at ~1e-4: cancellation inside those dets is intrinsic to
  fp32, and their softmax weight makes the error irrelevant. Parity for
  per-det logdets is therefore asserted contribution-weighted
  (gap_i * softmax_weight_i), with the raw distribution reported.

- See [capability_report.md](capability_report.md): no det/slogdet; all linalg
  decompositions CPU-stream-only. slogdet = lu_factor(CPU) + pivot parity.
- fp32 finite differences cannot validate second derivatives (ε² amplifies
  rounding); all derivative oracles compare against fp64 (numpy or JAX-CPU).
