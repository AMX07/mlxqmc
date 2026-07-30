# mlxqmc — Orbformer on Apple MLX

A minimal [MLX](https://github.com/ml-explore/mlx) implementation of the
[Orbformer](https://github.com/microsoft/oneqmc) neural wavefunction
(Microsoft, MIT license) that reproduces the JAX reference's
log-wavefunction, gradients, Laplacians, and VMC energy evaluation on Apple
Silicon, from the official pretrained LAC checkpoint.

See [SPEC.md](SPEC.md) for the project brief,
[PORTING_NOTES.md](PORTING_NOTES.md) for every MLX gap and workaround found
along the way, and [capability_report.md](capability_report.md) for the MLX
capability probe and Gate-A feasibility spikes.

## Orbformer energy evaluation on Apple Silicon

VMC energy of the LAC checkpoint (no fine-tuning), Metropolis sampling from
|Ψ|², local energies via a purpose-built forward-Laplacian engine. MLX runs
on an Apple M5 Max GPU (fp32, with the determinant block in fp64 on the CPU
stream); the reference is oneqmc itself on CPU JAX (fp32) with folx, run
with the *identical* sampling recipe and budget (256 walkers, 300 burn-in
steps, 100 samples × 10 decorrelation steps; independent RNG seeds).

| CH₄ (10 e⁻) | Energy (Ha) | std err | Var(E_L) | sampling wall clock |
|---|---|---|---|---|
| **mlxqmc (M5 Max)** | −40.5147 | 0.0029 | 0.044 | **19.0 s** |
| oneqmc (JAX CPU, fp32) | −40.5088 | 0.0018 | 0.047 | 108.5 s |

Agreement: ΔE = 5.9 mHa = **1.7σ combined** (acceptance: ≤ 2σ); the E_L
variances match to 7%. As a sharper check, running both frameworks with the
*same* seed makes the two Metropolis chains couple (MLX and JAX use the same
threefry streams), and the H₂ energies then agree to 4×10⁻¹⁰ Ha over 25,600
correlated samples — step-for-step parity of sampler + local energy.

Additional MLX evaluations with the same recipe:

| Molecule | Energy (Ha) | std err | total wall clock |
|---|---|---|---|
| H₂ (R = 1.401 a₀) | −1.1697 | 0.0022 | 1.2 s |
| LiH | −8.0691 | 0.0021 | 10.2 s |

(Reference values: H₂ exact −1.1745, LiH exact ≈ −8.070; the LAC checkpoint
is a *pretrained shared* model, so a few mHa above exact before per-molecule
fine-tuning is expected — that gap is what Phase 5 training closes.)

Reproduce:

```bash
.venv-mlx/bin/python scripts/eval_energy.py --mol ch4 --walkers 256 \
    --burn-in 300 --samples 100 --decorr 10
PYTHONPATH=thirdparty/oneqmc/src ORBFORMER_PICKLE_LOADING=1 \
  .venv-jax/bin/python scripts/eval_reference_jax.py --mol ch4 --walkers 256 \
    --burn-in 300 --samples 100 --decorr 10 --seed 1
.venv-mlx/bin/python -m pytest tests/test_eval_milestone.py -s
```

## What is ported (v0 scope)

- **x-dependent path** (everything that needs derivatives w.r.t. electron
  positions): electron transformer (4 blocks, distance-biased attention),
  exponential envelopes, Jastrow factor, determinant assembly with
  slogdet + signed logsumexp — parity-tested per module against fp64 JAX
  fixtures ([tests/](tests/)).
- **x-independent modules** (Orbital Generator, Nuclei MPNN) are ported
  natively as well (`mlxqmc.model.molparams`, forward-only): mol_params
  match the fp64 JAX reference at the fp32 noise floor on the fixture
  molecules *and* on novel geometries with no fixture. Any molecule in LAC
  coverage runs end-to-end without JAX:

  ```bash
  .venv-mlx/bin/python scripts/eval_energy.py --xyz my_molecule.xyz
  .venv-mlx/bin/python scripts/train_vmc.py  --xyz my_molecule.xyz --optimizer spring
  ```
- **Derivatives**: a forward-Laplacian mini-library (`mlxqmc.laplacian.fl`)
  propagates (value, jacobian, laplacian) triples through the network,
  property-tested rule by rule against nested AD and end-to-end against
  folx fixtures (grad rel ≤ 9e-5, laplacian rel ≤ 2e-4 on CH₄); ~55× faster
  than the reverse-over-reverse oracle.
- **Sampler**: batched all-electron Metropolis with oneqmc's step-size
  adaptation (target acceptance 0.57).

## Training (Phase 5): Adam baseline and MinSR/SPRING

Single-molecule VMC fine-tuning from the LAC checkpoint
(`scripts/train_vmc.py`), gradient `g = 2E[(E_clip − Ē)·∇θ log|Ψ|]` with
oneqmc's clipping (median ± 5·mean|E − median|).

**Adam baseline (P5a)** — trains the electron transformer + the cached
per-geometry `mol_params` as leaf arrays. H₂ (512 walkers, 800 steps, 68 s):

> E = **−1.17432 ± 0.00030 Ha** — within 0.2 mHa of the −1.1745 target.

**SPRING (P5b)** — MinSR/SPRING natural gradient
([`optim/spring.py`](src/mlxqmc/optim/spring.py), verified against an
explicit P×P Fisher solve to 1e-4, momentum recursion tested). Trains the
mol_params leaves (P ≈ 17.5k; the per-sample score matrix must be
materialized, see PORTING_NOTES). Because the LAC start is already within
~5 mHa for H₂, the optimizer race uses a perturbed initialization
(`--perturb-init 0.5`, E₀ ≈ −1.105 Ha) with both optimizers on the same
trainable set, seed, and sampling budget:

| optimizer | steps to sustained ±2 mHa | final energy (Ha) |
|---|---|---|
| Adam (lr 1e-3) | 649 | −1.17315 ± 0.00144 |
| **SPRING** (lr 0.02, μ=0.99, λ=1e-3) | **139** | **−1.17474 ± 0.00056** |

SPRING/Adam steps ratio **0.21** (acceptance: ≤ 1/3).
![H2 training curves](h2_training_curves.png)

LiH stability: 300 SPRING steps from the LAC start train smoothly to
**−8.07000 ± 0.00138 Ha** (exact ≈ −8.0702) with no divergences.
![LiH training curve](lih_training_curve.png)

## Numerical findings (highlights — full list in PORTING_NOTES.md)

- **MLX enables TF32 matmuls by default on M5-class GPUs** (~1e-3 relative
  error). `MLX_ENABLE_TF32=0` restores true fp32; without it, forward
  parity is destroyed. mlxqmc sets this at import.
- MLX has no `det`/`slogdet`; all linalg decompositions are CPU-stream-only.
  slogdet is built from `lu_factor` + pivot parity with custom vjp
  (`∂log|det A| = A⁻ᵀ`).
- `custom_function` `.jvp` and `.vmap` rules are silently ignored in MLX
  0.31.2 — only `.vjp` works. Hence: nested-AD oracle via
  reverse-over-reverse, and native batching instead of `mx.vmap`.
- Near-singular determinants (cond ~1e6) make fp32 det-block arithmetic the
  accuracy bottleneck; the det block runs in fp64 on the CPU stream (tiny
  matrices, negligible cost), after which MLX local energies are *more*
  accurate than the JAX fp32 reference against fp64 ground truth.

## Layout

```
src/mlxqmc/{model,laplacian,sampler,optim,io}/
tests/               # pytest; golden fixtures in tests/fixtures/*.npz
scripts/             # fixture generation (JAX), conversion, eval, training
thirdparty/oneqmc/   # reference clone (not vendored; MIT)
weights/             # converted LAC checkpoint (weights.npz + name_map.json)
```

Environments: `.venv-mlx` (MLX side) and `.venv-jax` (CPU JAX + oneqmc for
fixtures/reference). Fixtures: `scripts/gen_fixtures.py --dtype 64|32`.

## Install & quickstart (MLX side only — no JAX needed)

```bash
git clone https://github.com/AMX07/mlxqmc && cd mlxqmc
python3 -m venv .venv-mlx && .venv-mlx/bin/pip install -e . pytest matplotlib
.venv-mlx/bin/python -m pytest tests/ -q               # correctness suite, ~7 s
.venv-mlx/bin/python -m pytest tests/ -q -m benchmark  # timing-sensitive perf checks
.venv-mlx/bin/python scripts/eval_energy.py --xyz your_molecule.xyz
```

The converted LAC weights and golden test fixtures ship in the repo (MIT,
see NOTICE), so evaluation, training, and the full test suite run without
the JAX environment. The `.venv-jax` setup (see `scripts/gen_fixtures.py`)
is only needed to regenerate fixtures from the oneqmc reference.
Requires Apple Silicon; pinned against MLX 0.31.x behavior (see
PORTING_NOTES.md for version-specific workarounds).

## License & attribution

MIT (see [LICENSE](LICENSE)). The model architecture and the pretrained
LAC checkpoint are from Microsoft's
[oneqmc](https://github.com/microsoft/oneqmc) (MIT); `weights/` and the
test fixtures are converted/derived from that checkpoint — see
[NOTICE](NOTICE). This project is independent and not affiliated with
Microsoft. An upstream bug found during the port is reported as
[microsoft/oneqmc#11](https://github.com/microsoft/oneqmc/issues/11).

## Limitations (honest)

- Single molecule per run; neutral, spin-balanced systems with all
  electrons active (no masking/padding); elements H–F only (LAC
  coverage), no ECPs.
- fp32 forward (fp64 only in the determinant block); statistical agreement
  validated at small sample budgets (~10⁴–10⁵ local energies).
- The determinant-balance penalty and multi-molecule machinery of oneqmc
  training are not replicated (single-geometry fine-tuning only).
