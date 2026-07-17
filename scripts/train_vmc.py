"""P5: single-molecule VMC fine-tuning from the LAC checkpoint.

Optimizers: adam (baseline) or spring (MinSR/SPRING natural gradient).
Trainable sets: all (transformer + mol_params) or mol (mol_params only —
required for spring, whose per-sample score matrix must fit in memory).

Run:
  .venv-mlx/bin/python scripts/train_vmc.py --mol h2 --optimizer adam --train-set mol
  .venv-mlx/bin/python scripts/train_vmc.py --mol h2 --optimizer spring
"""
import argparse
import json
import time

import mlx.core as mx
import numpy as np

from mlxqmc.io import load_weights
from mlxqmc.model import Molecule
from mlxqmc.model.batched import log_psi_batched
from mlxqmc.optim.spring import Spring
from mlxqmc.optim.trainer import VMCTrainer
from mlxqmc.sampler import init_walkers

parser = argparse.ArgumentParser()
parser.add_argument("--mol", default="h2", choices=["h2", "lih"],
                    help="fixture molecule (cached JAX mol_params)")
parser.add_argument("--xyz", default=None,
                    help="train an arbitrary molecule from an .xyz file using "
                         "natively computed mol_params (no JAX)")
parser.add_argument("--unit", default="angstrom", choices=["angstrom", "bohr"])
parser.add_argument("--optimizer", default="adam", choices=["adam", "spring"])
parser.add_argument("--train-set", default="mol", choices=["all", "mol"])
parser.add_argument("--steps", type=int, default=800)
parser.add_argument("--walkers", type=int, default=256)
parser.add_argument("--decorr", type=int, default=10)
parser.add_argument("--lr", type=float, default=None)
parser.add_argument("--spring-mu", type=float, default=0.99)
parser.add_argument("--spring-damping", type=float, default=1e-3)
parser.add_argument("--burn-in", type=int, default=200)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--perturb-init", type=float, default=0.0,
                    help="relative Gaussian noise added to mol_params at init; "
                         "makes the optimizer race meaningful (the LAC start "
                         "is already within ~5 mHa for H2)")
parser.add_argument("--out", default=None)
args = parser.parse_args()
lr = args.lr or (1e-3 if args.optimizer == "adam" else 0.02)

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

if args.perturb_init > 0:
    prng = np.random.default_rng(1234)  # shared across optimizers
    for k, v in mol_params.items():
        if k == "exponents":
            continue  # keep envelope decay rates physical
        v_np = np.asarray(v)
        scale = np.abs(v_np).mean() * args.perturb_init
        mol_params[k] = mx.array(
            (v_np + scale * prng.standard_normal(v_np.shape)).astype(np.float32))

trainer = VMCTrainer(mol, params, mol_params, n_walkers=args.walkers,
                     decorr=args.decorr, seed=args.seed)
if args.train_set == "mol":
    trainer.frozen_net = {**trainer.frozen_net, **trainer.train_net}
    trainer.train_net = {}
r = init_walkers(mol, args.walkers, seed=args.seed)

print(f"{args.mol} / {args.optimizer} / train-set={args.train_set} / lr={lr}")
save_decorr = trainer.decorr
trainer.decorr = args.burn_in
r, _, acc = trainer.decorrelate(r)
trainer.decorr = save_decorr
print(f"equilibrated: acceptance {acc:.3f}, tau {trainer.tau:.3f}", flush=True)

# ---------------------------------------------------------------------------
if args.optimizer == "adam":
    adam_m, adam_v, adam_t = {}, {}, 0
    b1, b2, eps_a = 0.9, 0.999, 1e-8

    def apply_update(grads_net, grads_mol):
        global adam_t
        adam_t += 1
        lr_t = lr * np.sqrt(1 - b2 ** adam_t) / (1 - b1 ** adam_t)
        for tree, grads, tag in [(trainer.train_net, grads_net, "net:"),
                                 (trainer.mol_params, grads_mol, "mol:")]:
            for k, g in grads.items():
                adam_m[tag + k] = b1 * adam_m.get(tag + k, 0.0) + (1 - b1) * g
                adam_v[tag + k] = b2 * adam_v.get(tag + k, 0.0) + (1 - b2) * g * g
                tree[k] = tree[k] - lr_t * adam_m[tag + k] / (
                    mx.sqrt(adam_v[tag + k]) + eps_a)

    def train_step(r):
        return trainer.step(r, apply_update)

else:
    spring = Spring(lam=args.spring_damping, mu=args.spring_mu, lr=lr)

    def per_sample_scores(r):
        """Centered per-sample d log|psi| / d mol_params, dict of (N, ...)."""
        net = {**trainer.train_net, **trainer.frozen_net}

        def one(mp, ri):
            _, log = log_psi_batched(net, mol, mp, ri[None])
            return log[0]

        grad_one = mx.grad(one)
        rows = {k: [] for k in trainer.mol_params}
        for i in range(r.shape[0]):
            g = grad_one(trainer.mol_params, r[i])
            mx.eval(*g.values())
            for k in rows:
                rows[k].append(g[k])
        o = {k: mx.stack(v) for k, v in rows.items()}
        return {k: v - v.mean(axis=0) for k, v in o.items()}

    def train_step(r):
        r, log_prob, acc = trainer.decorrelate(r)
        e_loc = trainer.local_energies(r)
        from mlxqmc.optim.vmc import clip_local_energies
        e_clip = clip_local_energies(e_loc, trainer.clip_width)
        o_bar = per_sample_scores(r)
        updates = spring.update(o_bar, e_clip)
        for k, u in updates.items():
            trainer.mol_params[k] = trainer.mol_params[k] + u
        mx.eval(*trainer.mol_params.values())
        e_np = np.asarray(e_loc, dtype=np.float64)
        return r, {"E": e_np.mean(), "E_var": e_np.var(), "acc": acc,
                   "tau": trainer.tau}

# ---------------------------------------------------------------------------
history = []
t0 = time.time()
for it in range(args.steps):
    r, stats = train_step(r)
    history.append(stats["E"])
    if (it + 1) % 25 == 0:
        recent = np.mean(history[-25:])
        print(f"step {it+1:5d}: E(recent25)={recent:.5f}  "
              f"E_var={stats['E_var']:.4f}  acc={stats['acc']:.2f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

print("final eval ...", flush=True)
e_means = []
for _ in range(60):
    r, _, _ = trainer.decorrelate(r)
    e = trainer.local_energies(r)
    e_means.append(float(np.asarray(e, dtype=np.float64).mean()))
energy = float(np.mean(e_means))
stderr = float(np.std(e_means, ddof=1) / np.sqrt(len(e_means) / 6))

result = {"mol": args.mol, "optimizer": args.optimizer,
          "train_set": args.train_set, "steps": args.steps, "lr": lr,
          "energy": energy, "stderr": stderr, "history": history,
          "wall_clock_s": time.time() - t0}
print(f"FINAL: E = {energy:.5f} +/- {stderr:.5f} Ha")
out = args.out or f"train_{args.mol}_{args.optimizer}_{args.train_set}.json"
with open(out, "w") as f:
    json.dump(result, f)
