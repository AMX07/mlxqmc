# mlxqmc — Orbformer on Apple MLX

## Mission

Build `mlxqmc`: a minimal MLX implementation of the Orbformer neural wavefunction
(github.com/microsoft/oneqmc, MIT) that (1) reproduces the JAX reference's
log-wavefunction, gradients, Laplacian, and VMC energy evaluation on Apple Silicon,
then (2) trains small molecules (H₂, LiH) from the LAC checkpoint or from scratch
using a MinSR/SPRING natural-gradient optimizer. Milestone 4 ("Orbformer energy
evaluation on Apple Silicon") is a shippable artifact on its own — treat it as the
primary target and everything after as stretch.

## Context (read before writing code)

- Orbformer is a variational wavefunction ansatz: it maps electron positions
  x ∈ R^(E×3) plus a molecule specification M (nuclei positions R, charges Z, spins)
  to log|Ψ| and sign(Ψ). Training minimizes the energy ⟨Ψ|H|Ψ⟩/⟨Ψ|Ψ⟩ by variational
  Monte Carlo (VMC): sample x ~ |Ψ|² with MCMC, estimate local energies, descend.
  There are no labels.
- Reference code: `github.com/microsoft/oneqmc` (JAX). Pretrained checkpoint ships at
  `checkpoints/lac/lac.chkpt`. Checkpoints are pickle files: set
  `ORBFORMER_PICKLE_LOADING=1` to load, and never load any checkpoint other than the
  official one from the Microsoft repo.
- LAC covers elements H, Li, B, C, N, O, F only. Do not touch anything heavier.
- Forward-Laplacian reference: `github.com/microsoft/folx` (JAX). Read its README and
  the LapNet paper (arXiv:2307.08214) before Phase 3c.
- Architecture split that defines the scope cut:
  - x-independent (depends only on molecule M): Orbital Generator, Nuclei MPNN.
    No derivatives w.r.t. electron positions ever flow through these.
  - x-dependent (needs the full derivative machinery): Electron Transformer,
    exponential envelopes, Jastrow factor, determinant assembly.
- Hardware/framework facts: MLX is fp32-first; Metal has no fp64. Some `mx.linalg`
  ops may run CPU-only or not exist — probe, don't assume. JAX on CPU supports fp64
  (`jax.config.update("jax_enable_x64", True)`), which is how we get high-precision
  golden fixtures without any NVIDIA hardware.

## Ground rules (non-negotiable)

1. **Parity-test discipline.** Every module gets a golden test against JAX fixtures
   before you build on top of it. Never proceed past a red parity test. If a gap
   persists after testing three distinct hypotheses, stop and write `BLOCKED.md`
   with the minimal repro.
2. **Log-domain math everywhere.** Never form Ψ or det directly. Represent the
   wavefunction as (sign, log|Ψ|). Combine determinants with signed logsumexp over
   per-determinant slogdet results.
3. **fp32 in MLX; fp64 fixtures from JAX-CPU where feasible.** Report parity gaps as
   distributions (max, mean, percentiles), not bare pass/fail.
4. Keep `PORTING_NOTES.md` updated continuously: every MLX gap, workaround, CPU
   fallback, and perf observation. This file is a deliverable.
5. One milestone = one git tag (`m1-spike` … `m6-spring`), green tests at every tag.
6. Prefer boring, correct, readable code. No premature optimization. No custom Metal
   kernels before Phase 6.
7. Suggested layout:

```
mlxqmc/
  src/mlxqmc/{model,laplacian,sampler,optim,io}/
  tests/          # pytest, golden fixtures under tests/fixtures/*.npz
  scripts/        # fixture generation (JAX), eval, train
  capability_report.md  PORTING_NOTES.md  BLOCKED.md (only if stuck)
```

## Phase 0 — Environment + golden fixtures (JAX side)

Goal: a fixture-generation pipeline using oneqmc on CPU. No CUDA anywhere.

Steps:

- Create a Python venv (uv or pip). Install `mlx`, `pytest`, `numpy`. In a second
  venv (or the same if deps allow), install CPU JAX + oneqmc requirements. If the
  full oneqmc environment fights, vendor the minimal model-definition modules
  read-only into `thirdparty/oneqmc_vendored/` (MIT — preserve the license header)
  and load the checkpoint with those.
- Write `scripts/gen_fixtures.py`. For each molecule in {H₂ at R=1.401 a₀, LiH, CH₄}:
  - Load the LAC checkpoint (`ORBFORMER_PICKLE_LOADING=1`).
  - Fix a seed; draw ~64 electron configurations per molecule (any reasonable
    distribution near the nuclei; store them).
  - Dump to `.npz`: electron configs; molecule spec; flattened weights with a
    `name_map.json` (JAX pytree path → mlxqmc parameter name); per-module
    intermediate outputs (orbital-generator output, transformer output, envelope
    values, Jastrow, per-determinant slogdets); final (sign, log|Ψ|); ∇ₓ log|Ψ|;
    per-electron Laplacian ∇ᵢ² log|Ψ| via folx; local energies. Where fp64 runs,
    dump fp64; also dump the fp32 versions for an apples-to-apples noise floor.
- Cache the x-independent path: for each fixture molecule, save orbital-generator
  and nuclei-MPNN outputs as constants. The MLX port consumes these as inputs in
  v0 — the x-independent modules are NOT ported yet.
- Probe MLX and write `capability_report.md`: MLX version; for each of
  {`mx.linalg.slogdet`/`det`, `lu`/`lu_factor`, `solve`, `solve_triangular`,
  `cholesky`, `qr`, `svd`, `inv`, `eigh`} record: exists? runs on GPU stream or
  CPU-only? crashes? Also record `mx.vmap`, `mx.grad`, `mx.jvp`, `mx.vjp`,
  `mx.fast.metal_kernel` availability. Benchmark batched 16×16 and 48×48
  slogdet-equivalent (1,024 matrices), GPU vs CPU stream.

Acceptance: fixtures exist for all three molecules; `capability_report.md` complete.

## Gate A — feasibility spikes (do this before any porting)

Three spike scripts, ~20 minutes each. Results go in `capability_report.md`.

1. **Per-sample gradients**: 3-layer MLP in MLX, batch 256. Compute per-sample
   parameter gradients via `mx.vmap(mx.grad(...))` (or the loop fallback if
   vmap-of-grad fails). Verify against finite differences.
2. **Second derivatives**: for f(x) = logsumexp of an MLP with tanh, compute the
   exact Laplacian via nested AD (grad-of-grad diagonal or E hvp's). Verify against
   finite differences. Note wall-clock scaling with input dimension.
3. **slogdet path**: using whatever `capability_report.md` found, produce
   (sign, logabsdet) for batches of 16×16 and 48×48 matrices — native op, LU with
   pivot-sign bookkeeping, or CPU-stream fallback. Verify against numpy. Record
   which path won and its cost.

Go/no-go: proceed only if (1) per-sample grads work by some route, (2) nested second
derivatives are correct (slow is fine — this is the test oracle, not the training
path), (3) a correct slogdet route exists (CPU fallback acceptable for v0). If any
spike fails irrecoverably, STOP: write `BLOCKED.md` with repros and a recommendation.
Do not start Phase 1.

## Phase 1 — checkpoint conversion

- `scripts/convert_checkpoint.py`: unpickle the LAC checkpoint in the JAX env,
  flatten the pytree, save `weights.npz` + `name_map.json`. Loader on the MLX side
  builds the parameter dict as `mx.array`s.
- Acceptance: round-trip test — every tensor matches source bit-for-bit (as fp32);
  counts and shapes logged.

## Phase 2 — x-dependent forward pass in MLX

Port, in order, testing each against fixture intermediates before the next:

1. Featurization of electron–nucleus and electron–electron distances (match
   oneqmc's conventions exactly — read the source, don't guess).
2. Electron Transformer (attention with its distance-based bias — replicate the
   exact bias/mask form from oneqmc).
3. Exponential envelopes.
4. Jastrow factor.
5. Determinant assembly: build orbital matrices from cached orbital-generator
   outputs × transformer features, per-determinant slogdet, signed logsumexp over
   determinants.

Acceptance: on all fixture configs, |Δ log|Ψ|| ≤ 1e-4 vs fp64 fixtures and within
~2× the JAX-fp32-vs-fp64 noise floor; signs match exactly. Per-module intermediates
within 1e-4 relative (max-norm).

## Phase 3 — derivatives

- **3a. Slow-path oracle**: ∇ₓ log|Ψ| via `mx.grad`; Laplacian via nested AD.
  Correct, slow, used only for testing. Acceptance: gradient rel-err ≤ 1e-3,
  per-electron Laplacian rel-err ≤ 1e-2 (report the distribution; Laplacians
  amplify noise).
- **3b. Closed-form Laplacians** for envelopes and Jastrow (~50–100 LOC):
  differentiate the analytic forms by hand; unit-test against nested AD on random
  inputs at 1e-5.
- **3c. Forward-Laplacian mini-library** (~2–3k LOC): each op propagates
  (value, jacobian, laplacian) triples. Rules needed (enumerate from the Phase 2
  graph; expect ~15–20): linear/affine, elementwise activations used by oneqmc,
  layernorm variant, add/mul/concat, the distance featurization, softmax-attention
  with bias, slogdet, signed logsumexp. Property-test every rule against nested AD
  on random tensors; then end-to-end ∇²log|Ψ| parity vs folx fixtures at the 3a
  tolerances but ≥50× faster than 3a on CH₄.

Acceptance: end-to-end forward-Laplacian matches fixtures; speedup documented.

## Phase 4 — sampler + local energy + EVAL MILESTONE

- Metropolis (all-electron Gaussian proposals) with per-molecule step-size
  adaptation to ~50% acceptance; add MALA using ∇log|Ψ|² if easy. Burn-in +
  decorrelation steps mirroring oneqmc defaults.
- Local energy in atomic units:
  `E_L = −½ Σᵢ (∇ᵢ² log|Ψ| + |∇ᵢ log|Ψ||²) + Σ_{i<j} 1/r_ij − Σ_{i,I} Z_I/r_iI + Σ_{I<J} Z_I Z_J / R_IJ`.
  Unit-test the potential terms against hand computations; test kinetic term on a
  known analytic wavefunction (e.g. hydrogen 1s: E_L ≡ −0.5 Ha everywhere).
- Run eval-only energy for CH₄ from the converted LAC checkpoint (cached orbital
  features). Compare to the same eval run in the JAX reference on CPU (small sample
  budget is fine — compare with error bars).
- Acceptance: CH₄ energies agree within combined 2σ statistical error; energy
  variance same order of magnitude. Deliverable: README section "Orbformer energy
  evaluation on Apple Silicon" with numbers, plots, wall-clock.

## Phase 5 — training

- **5a. Adam baseline** (plumbing proof): train H₂ at R=1.401 a₀. Treat the cached
  per-geometry orbital-generator outputs as trainable leaf arrays (exact for a
  fixed geometry) alongside the x-dependent parameters. Standard VMC gradient
  `g = 2·E[(E_L − Ē)·∇θ log|Ψ|]` with per-batch E_L clipping (median ± 5×MAD,
  matching oneqmc's convention — check the source). Target: within 2 mHa of
  −1.1745 Ha. Slow is acceptable.
- **5b. MinSR/SPRING** (~100–150 LOC in `optim/spring.py`): references — MinSR:
  Chen & Heyl (arXiv:2302.01941); SPRING: Goldshlager, Abrahamsen & Lin
  (arXiv:2401.10190). Fetch and follow the papers' equations exactly. Sketch:
  build the centered per-sample score matrix Ō (N×P) via per-sample grads from
  Gate A spike 1; solve the N×N system (ŌŌᵀ/N + λI)·k = residual; update
  δθ = Ōᵀk with norm constraint; SPRING seeds each solve with the momentum-carried
  previous update (μ ≈ 0.99 per paper). Damping λ ~1e-3, tune per paper. Test
  oracle: on a tiny net (P < 2,000), form the explicit P×P Fisher S = ŌᵀŌ/N and
  verify the MinSR update matches the direct (S+λI)⁻¹ solve to 1e-4.
- Acceptance: SPRING reaches the 5a energy target on H₂ in ≤⅓ the steps Adam
  needs, and trains LiH stably. Produce a steps-vs-energy comparison plot.

## Phase 6 — stretch (only if 0–5 are green)

- Batched small-matrix slogdet Metal kernel via `mx.fast.metal_kernel` (≤64×64,
  one threadgroup per matrix), parity-tested, benchmarked against the Phase 0
  baseline.
- Native MLX port of Orbital Generator + Nuclei MPNN (forward-only — no Laplacian
  rules needed), removing the fixture-cache dependency.

## Out of scope — do not attempt

Fused attention-Laplacian kernels; any K-FAC port; pretraining; molecules with
Z > 9; multi-device; fp64 emulation; performance work before Phase 6; loading
third-party checkpoints.

## Escalation

Stop and write `BLOCKED.md` (minimal repro + hypotheses tested + recommendation)
when: Gate A fails; a parity gap survives three hypotheses; you suspect an MLX bug
(include a 10-line repro); the oneqmc environment cannot be built or vendored.

## Definition of done

Tags m1–m5 green (m6 optional); `capability_report.md` and `PORTING_NOTES.md`
current; README with eval-parity numbers, H₂/LiH training curves, and honest
limitations. Where this document conflicts with what you find in the oneqmc source,
the source wins — note the discrepancy in `PORTING_NOTES.md`.
