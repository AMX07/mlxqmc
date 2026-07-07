"""P5a: Adam VMC fine-tuning of H2 from the LAC checkpoint.

Target: within 2 mHa of -1.1745 Ha.

Run: .venv-mlx/bin/python scripts/train_h2_adam.py --steps 800
"""
import argparse
import json
import time

import mlx.core as mx
import numpy as np

from mlxqmc.io import load_weights
from mlxqmc.model import Molecule
from mlxqmc.optim.trainer import VMCTrainer
from mlxqmc.sampler import init_walkers

parser = argparse.ArgumentParser()
parser.add_argument("--mol", default="h2", choices=["h2", "lih"])
parser.add_argument("--steps", type=int, default=800)
parser.add_argument("--walkers", type=int, default=512)
parser.add_argument("--decorr", type=int, default=10)
parser.add_argument("--lr", type=float, default=1e-3)
parser.add_argument("--burn-in", type=int, default=200)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default=None)
args = parser.parse_args()

fix = np.load(f"tests/fixtures/{args.mol}_f64.npz")
params = load_weights("weights")
mol = Molecule(coords=mx.array(fix["nuc_coords"].astype(np.float32)),
               charges=mx.array(fix["nuc_charges"].astype(np.float32)),
               n_up=int(fix["n_up"]), n_down=int(fix["n_down"]))
mol_params = {k.split("/", 1)[1]: mx.array(fix[k].astype(np.float32))
              for k in fix.files if k.startswith("mol_params/")}

trainer = VMCTrainer(mol, params, mol_params, n_walkers=args.walkers,
                     decorr=args.decorr, seed=args.seed)
r = init_walkers(mol, args.walkers, seed=args.seed)

print("equilibrating ...", flush=True)
save_decorr = trainer.decorr
trainer.decorr = args.burn_in
r, _, acc = trainer.decorrelate(r)
trainer.decorr = save_decorr
print(f"  acceptance {acc:.3f}, tau {trainer.tau:.3f}", flush=True)

# Adam state over both trainable trees
adam_m = {}
adam_v = {}
adam_t = 0
b1, b2, eps = 0.9, 0.999, 1e-8


def adam_update(grads_net, grads_mol):
    global adam_t
    adam_t += 1
    lr_t = args.lr * np.sqrt(1 - b2 ** adam_t) / (1 - b1 ** adam_t)
    for tree, grads in [(trainer.train_net, grads_net),
                        (trainer.mol_params, grads_mol)]:
        for k, g in grads.items():
            mk = ("mol:" if tree is trainer.mol_params else "net:") + k
            adam_m[mk] = b1 * adam_m.get(mk, 0.0) + (1 - b1) * g
            adam_v[mk] = b2 * adam_v.get(mk, 0.0) + (1 - b2) * g * g
            tree[k] = tree[k] - lr_t * adam_m[mk] / (mx.sqrt(adam_v[mk]) + eps)


history = []
t0 = time.time()
for it in range(args.steps):
    r, stats = trainer.step(r, adam_update)
    history.append(stats["E"])
    if (it + 1) % 50 == 0:
        recent = np.mean(history[-50:])
        print(f"step {it+1:5d}: E(recent50)={recent:.5f}  "
              f"E_var={stats['E_var']:.4f}  acc={stats['acc']:.2f}  "
              f"({time.time()-t0:.0f}s)", flush=True)

# final eval with a bigger budget, frozen parameters
print("final eval ...", flush=True)
e_means = []
for _ in range(60):
    r, _, _ = trainer.decorrelate(r)
    e = trainer.local_energies(r)
    e_means.append(float(np.asarray(e, dtype=np.float64).mean()))
energy = float(np.mean(e_means))
stderr = float(np.std(e_means, ddof=1) / np.sqrt(len(e_means) / 6))  # ~6 blocks

result = {"mol": args.mol, "optimizer": "adam", "steps": args.steps,
          "lr": args.lr, "energy": energy, "stderr": stderr,
          "history": history, "wall_clock_s": time.time() - t0}
print(f"FINAL: E = {energy:.5f} +/- {stderr:.5f} Ha "
      f"(target -1.1745 +/- 0.002 for H2)")
out = args.out or f"train_{args.mol}_adam.json"
with open(out, "w") as f:
    json.dump(result, f)
