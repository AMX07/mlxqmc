"""VMC energy evaluation on Apple Silicon (MLX) — the P4 milestone.

Metropolis sampling from |psi|^2 with the converted LAC checkpoint and cached
mol_params, then local-energy estimation with the forward-Laplacian model.

Run: .venv-mlx/bin/python scripts/eval_energy.py --mol ch4 \
       --walkers 256 --burn-in 300 --samples 100 --decorr 10
"""
import argparse
import json
import time

import mlx.core as mx
import numpy as np

from mlxqmc.io import load_weights
from mlxqmc.model import Molecule
from mlxqmc.sampler import MetropolisSampler, init_walkers, local_energy_batched

parser = argparse.ArgumentParser()
parser.add_argument("--mol", default="ch4", choices=["h2", "lih", "ch4"],
                    help="fixture molecule (cached JAX mol_params)")
parser.add_argument("--xyz", default=None,
                    help="evaluate an arbitrary molecule from an .xyz file "
                         "using natively computed mol_params (no JAX)")
parser.add_argument("--unit", default="angstrom", choices=["angstrom", "bohr"])
parser.add_argument("--walkers", type=int, default=256)
parser.add_argument("--burn-in", type=int, default=300)
parser.add_argument("--samples", type=int, default=100)
parser.add_argument("--decorr", type=int, default=10)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default=None)
args = parser.parse_args()

params = load_weights("weights")
if args.xyz:
    from mlxqmc.io.geometry import load_xyz
    from mlxqmc.model.molparams import compute_mol_params

    mol = load_xyz(args.xyz, unit=args.unit)
    mol_params = compute_mol_params(params, mol)
    args.mol = args.xyz.rsplit("/", 1)[-1].removesuffix(".xyz")
else:
    fix = np.load(f"tests/fixtures/{args.mol}_f64.npz")
    mol = Molecule(coords=mx.array(fix["nuc_coords"].astype(np.float32)),
                   charges=mx.array(fix["nuc_charges"].astype(np.float32)),
                   n_up=int(fix["n_up"]), n_down=int(fix["n_down"]))
    mol_params = {k.split("/", 1)[1]: mx.array(fix[k].astype(np.float32))
                  for k in fix.files if k.startswith("mol_params/")}

sampler = MetropolisSampler(params, mol, mol_params, seed=args.seed)
r = init_walkers(mol, args.walkers, seed=args.seed)

t0 = time.time()
print(f"burn-in: {args.burn_in} steps ...", flush=True)
log_prob = sampler.log_prob(r)
for i in range(args.burn_in):
    r, log_prob, acc = sampler.step(r, log_prob)
    if (i + 1) % 100 == 0:
        print(f"  step {i+1}: acceptance {acc:.3f}, tau {sampler.tau:.3f}", flush=True)
t_burn = time.time() - t0

print(f"sampling: {args.samples} x {args.decorr} decorr steps ...", flush=True)
e_means, e_all = [], []
t0 = time.time()
for it, (r, log_prob, acc) in enumerate(
        sampler.run(r, args.samples, decorr=args.decorr)):
    e_loc, _ = local_energy_batched(params, mol, mol_params, r)
    e_np = np.asarray(e_loc, dtype=np.float64)
    e_all.append(e_np)
    e_means.append(e_np.mean())
    if (it + 1) % 20 == 0:
        print(f"  sample {it+1}: E={np.mean(e_means):.5f} "
              f"(batch {e_np.mean():.4f}, acc {acc:.3f})", flush=True)
t_sample = time.time() - t0

e_all = np.stack(e_all)                       # (samples, walkers)
e_means = np.asarray(e_means)                 # per-iteration batch means
energy = e_means.mean()

# error bar with blocking over the outer-iteration time series
n_block = 10
blocks = e_means[: len(e_means) // n_block * n_block].reshape(n_block, -1).mean(1)
stderr = blocks.std(ddof=1) / np.sqrt(n_block)
variance = e_all.var()

result = {
    "mol": args.mol, "framework": "mlx",
    "energy": float(energy), "stderr": float(stderr),
    "variance": float(variance),
    "n_walkers": args.walkers, "n_samples": args.samples,
    "decorr": args.decorr, "burn_in": args.burn_in,
    "tau_final": sampler.tau,
    "wall_clock_burn_s": t_burn, "wall_clock_sample_s": t_sample,
}
print(json.dumps(result, indent=2))
out = args.out or f"results_{args.mol}_mlx.json"
with open(out, "w") as f:
    json.dump(result, f, indent=2)
np.save(out.replace(".json", "_eloc.npy"), e_all)
