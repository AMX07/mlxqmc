"""Reference VMC energy evaluation with oneqmc on CPU JAX (fp32), mirroring
scripts/eval_energy.py exactly: same walker init, same Metropolis recipe
(0.57 target acceptance, same tau law), same budget; local energy via
oneqmc's folx ForwardLaplacianOperator.

Run: PYTHONPATH=thirdparty/oneqmc/src ORBFORMER_PICKLE_LOADING=1 \
       .venv-jax/bin/python scripts/eval_reference_jax.py --mol ch4 ...
"""
import argparse
import json
import os
import pickle
import time
from functools import partial

parser = argparse.ArgumentParser()
parser.add_argument("--mol", default="ch4", choices=["h2", "lih", "ch4"])
parser.add_argument("--walkers", type=int, default=256)
parser.add_argument("--burn-in", type=int, default=300)
parser.add_argument("--samples", type=int, default=100)
parser.add_argument("--decorr", type=int, default=10)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default=None)
args = parser.parse_args()

import jax

jax.config.update("jax_platform_name", "cpu")

import haiku as hk
import jax.numpy as jnp
import numpy as np

from oneqmc.laplacian.folx_laplacian import ForwardLaplacianOperator
from oneqmc.molecule import Molecule
from oneqmc.physics import local_energy
from oneqmc.types import ElectronConfiguration, ModelDimensions, ParallelElectrons
from oneqmc.wf.orbformer import OrbformerSE

assert os.environ.get("ORBFORMER_PICKLE_LOADING") == "1"
with open("thirdparty/oneqmc/checkpoints/lac/lac.chkpt", "rb") as f:
    _, (_, PARAMS, _) = pickle.load(f)

fix = np.load(f"tests/fixtures/{args.mol}_f64.npz")
mol = Molecule.make(coords=fix["nuc_coords"], charges=fix["nuc_charges"],
                    charge=0, spin=0, unit="bohr")
mol_conf = mol.to_mol_conf(mol.n_nuc)
n_up, n_down = int(fix["n_up"]), int(fix["n_down"])
dims = ModelDimensions(max_nuc=int(mol.n_nuc), max_up=n_up, max_down=n_down,
                       max_charge=9, max_species=9)

ansatz = partial(OrbformerSE, parameter_mode="chem-pretrain", use_edge_feats=True,
                 flash_attn=False, n_envelopes_per_nucleus=8, n_determinants=16)


@hk.without_apply_rng
@hk.transform
def net(rs, inputs, **kwargs):
    return ansatz(dims)(rs, inputs, **kwargs)


INPUTS = {"mol": mol_conf}


def make_elec(r):  # r (E, 3)
    up = ParallelElectrons(r[:n_up], jnp.array(n_up))
    down = ParallelElectrons(r[n_up:], jnp.array(n_down))
    return ElectronConfiguration(up, down)


@jax.jit
def log_prob_batch(r):  # (B, E, 3)
    def one(ri):
        return net.apply(PARAMS, make_elec(ri), INPUTS).log
    return 2.0 * jax.vmap(one)(r)


loc_ene = local_energy(lambda e, i: net.apply(PARAMS, e, i),
                       laplacian_operator=ForwardLaplacianOperator(0.6))


@jax.jit
def e_loc_batch(r):
    def one(ri):
        return loc_ene(None, make_elec(ri), INPUTS)[0]
    return jax.vmap(one)(r)


# walker init — identical recipe/seed as mlxqmc.sampler.init_walkers
rng = np.random.default_rng(args.seed)
charges = fix["nuc_charges"].astype(int)
coords = fix["nuc_coords"]
owners = np.concatenate([[k] * z for k, z in enumerate(charges)])
order = np.concatenate([owners[0::2], owners[1::2]])
r = jnp.asarray((coords[order][None] + 0.8 * rng.standard_normal(
    (args.walkers, len(order), 3))).astype(np.float32))

key = jax.random.PRNGKey(args.seed)
tau = 1.0
log_prob = log_prob_batch(r)

t0 = time.time()
print(f"burn-in: {args.burn_in} steps ...", flush=True)
for i in range(args.burn_in + args.samples * args.decorr):
    key, k1, k2 = jax.random.split(key, 3)
    r_new = r + tau * jax.random.normal(k1, r.shape)
    lp_new = log_prob_batch(r_new)
    accept = (lp_new - log_prob) > jnp.log(
        jax.random.uniform(k2, (r.shape[0],)))
    r = jnp.where(accept[:, None, None], r_new, r)
    log_prob = jnp.where(accept, lp_new, log_prob)
    acc = float(accept.mean())
    tau = tau * max(acc, 0.05) / 0.57
    if i == args.burn_in - 1:
        t_burn = time.time() - t0
        print(f"  burn-in done: acceptance {acc:.3f}, tau {tau:.3f}", flush=True)
        t0 = time.time()
        e_means, e_all = [], []
    if i >= args.burn_in and (i - args.burn_in + 1) % args.decorr == 0:
        e_np = np.asarray(e_loc_batch(r), dtype=np.float64)
        e_all.append(e_np)
        e_means.append(e_np.mean())
        if len(e_means) % 20 == 0:
            print(f"  sample {len(e_means)}: E={np.mean(e_means):.5f}", flush=True)
t_sample = time.time() - t0

e_all = np.stack(e_all)
e_means = np.asarray(e_means)
energy = e_means.mean()
n_block = 10
blocks = e_means[: len(e_means) // n_block * n_block].reshape(n_block, -1).mean(1)
stderr = blocks.std(ddof=1) / np.sqrt(n_block)

result = {
    "mol": args.mol, "framework": "jax-cpu-fp32",
    "energy": float(energy), "stderr": float(stderr),
    "variance": float(e_all.var()),
    "n_walkers": args.walkers, "n_samples": args.samples,
    "decorr": args.decorr, "burn_in": args.burn_in, "tau_final": tau,
    "wall_clock_burn_s": t_burn, "wall_clock_sample_s": t_sample,
}
print(json.dumps(result, indent=2))
out = args.out or f"results_{args.mol}_jax.json"
with open(out, "w") as f:
    json.dump(result, f, indent=2)
