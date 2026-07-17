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

## Phase 6: native port of the x-independent modules

- `mlxqmc.model.molparams` ports NucleiGNN + OrbitalGenerator + the
  parameter-assembly glue natively (forward-only — no electron-position
  derivatives ever flow through these). `compute_mol_params(params, mol)`
  is a drop-in replacement for the JAX-generated cache; eval/training
  scripts accept `--xyz file` and need no JAX at all.
- Parity: every mol_params tensor matches the fp64 JAX reference at or
  below the JAX-fp32 noise floor on all three fixture molecules AND on two
  novel geometries with no fixture (stretched H2, distorted CH4) —
  max gaps ~1e-6 relative (tests/test_molparams_native.py,
  tests/test_molparams_novel_geometries.py).
- **oneqmc bug replicated on purpose**: message_passing.py:61 calls
  `edge_part.at[diag].set(0.0)` *without assigning the result* — a no-op
  under JAX immutability, so despite the "We will set self-edges to 0"
  comment, self-edges stay live. The trained checkpoint has this behavior
  baked in, so the MLX port must (and does) keep self-edges live too;
  fixture parity confirms it.
- OrbitalGenerator uses a bespoke OrbLayerNorm: variance over the feature
  axis, max-pooled over the *nuclei* axis, eps=1.0 (prevents upweighting
  orbital components living on many nuclei). NucleiGNN uses plain
  no_upscale_ln (eps=1.0) with a final LN after the blocks; its dense
  blocks carry biases while the OrbitalGenerator's do not.
- Orbital slots use the spd one-hot layout: nucleus with charge Z fills
  rows at cumulative offset with slots Z(Z-1)/2 .. Z(Z+1)/2-1 of a
  45-dim vocabulary (max_charge 9). Neutral molecules, identity orbital
  permutation (all-active v0 restriction).

## Phase 4 (sampling) discrepancies

- SPEC said "~50% acceptance"; oneqmc's `MetropolisSampler` default is
  `target_acceptance = 0.57` with the adaptation law
  `tau *= max(acceptance, 0.05) / 0.57` per step. Source wins; replicated
  exactly (this is also what made same-seed MLX/JAX chains couple
  step-for-step, since both frameworks draw threefry streams).
- oneqmc's training-time determinant-entropy stats, walker age / max_age
  resurrection, and blockwise sampling are not replicated (not needed for
  single-molecule eval; `max_age=None` is the default anyway).

## Phase 5 (training) conventions and discrepancies

- **Clipping**: SPEC said "median ± 5×MAD". oneqmc's
  `MedianAbsDeviationClipAndMask` actually clips to median ±
  width·**mean**(|E − median|) — mean absolute deviation from the median,
  not the median absolute deviation, despite the class name. We follow the
  source (width 5.0 per the LAC config).
- oneqmc's training loss adds a determinant-balance penalty
  (`det_penalty_weight` 1e-3) via a custom JVP; skipped here for
  single-molecule fine-tuning (the penalty exists to keep determinants
  balanced across a *chemical dataset* during pretraining).
- Adam baseline trains transformer + mol_params jointly; SPRING trains the
  mol_params leaves only (P ≈ 17.5k for H2): its per-sample score matrix
  must be materialized, and the 3M-parameter transformer would need ~6 GB
  per step. Per-sample scores use a plain backward-pass loop (3.4 ms/sample
  on H2) since mx.vmap cannot cross the custom det-block nodes. The
  steps-to-target comparison (SPRING vs Adam) is run on the *same*
  mol-params trainable set for fairness.
- The SPRING N×N kernel solve runs in numpy fp64 (N ≤ 512; negligible cost,
  conditioning matters at mu=0.99).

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
- **MLX `custom_function.jvp` rules are ignored (0.31.2).** `mx.jvp` of a
  function containing a custom node fails on the raw primitive ("Not
  implemented for LUF"/"Inverse"), even though the `.jvp` rule is registered.
  `.vjp` rules compose correctly with themselves, so the nested-AD oracle
  uses reverse-over-reverse (`grad(grad(f)[i])[i]`), and the production
  Laplacian is the forward-Laplacian library (no `mx.jvp` needed).
- **MLX gather has no forward-mode rule for its backward scatter**
  ("[scatter] JVP not yet implemented"), so `triu_indices`-style gathers in
  the Jastrow were replaced by full pairwise matrices with constant
  strict-upper-triangle masks.
- **Metal flushes subnormals to zero.** `sqrt(d² + 1e-26)` at d=0 has a
  second-derivative factor −0.25/(v·(d²+eps)) ≈ −2.5e38 whose denominator
  (1e-39) flushes to 0 → inf → `0·inf = NaN` in masked terms. All diagonal /
  coincident-point denominators are masked *before* the division (add eye to
  d² or to r), which is exact because the corresponding coefficients are 0.
- **Determinant block runs in fp64 on the CPU stream.** Near-singular dets
  (cond ~1e6 on CH4 stress configs) have legitimately huge logdet-jacobians
  (~1e5 entries, softmax weight ~3e-5 → O(3) contributions to ∇log|ψ|).
  With the det block in fp32, MLX ended at ~5e-3 relative gradient error
  (JAX-fp32: 4.5e-4; the gap is different-but-equally-valid fp32 rounding
  amplified by the condition number — one Newton refinement of the inverse
  does not fix it because the noise enters via the fp32 logsumexp/trace
  chain). Running slogdet + signed-logsumexp in fp64 on the CPU stream
  (native LAPACK dgetrf — Metal has no fp64, but this block was CPU-only
  anyway) brings end-to-end gradient error to <1e-4. Cost is negligible
  (n_det tiny E×E matrices). Note: this is a CPU fallback, not fp64
  emulation on GPU (which stays out of scope).
- **MLX places `astype` backward (and custom vjp rule bodies) on the
  caller's default stream**, not the primal's stream — fp64 cotangents then
  hit the GPU and raise. Fixes: `to_f64`/`to_f32` custom casts with
  stream-pinned vjps, and `with mx.stream(mx.cpu)` inside every
  slogdet/inv rule body.
- `mx.custom_function` passes a *bare array* (not a tuple) for primals /
  tangents / cotangents of single-argument functions.
- Perf: FL forward (value+grad+laplacian) on CH4 is ~3.3 ms compiled
  (~60x faster than the reverse-over-reverse oracle at ~199 ms).
  `mx.compile` works through custom functions and the CPU-stream fp64 block.
