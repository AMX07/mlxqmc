"""Smoke test: load LAC checkpoint, evaluate log|Psi| for H2 on CPU (fp64).

Run with: PYTHONPATH=thirdparty/oneqmc/src ORBFORMER_PICKLE_LOADING=1 .venv-jax/bin/python scripts/smoke_forward.py
"""
import os
import pickle
from functools import partial

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)

from oneqmc.molecule import Molecule
from oneqmc.types import (
    ElectronConfiguration,
    ModelDimensions,
    ParallelElectrons,
)
from oneqmc.wf.orbformer import OrbformerSE

CHKPT = "thirdparty/oneqmc/checkpoints/lac/lac.chkpt"

assert os.environ.get("ORBFORMER_PICKLE_LOADING") == "1"
with open(CHKPT, "rb") as f:
    init_step, (smpl, params, opt) = pickle.load(f)
print("checkpoint step:", init_step)

# H2 at R = 1.401 a0
mol = Molecule.make(
    coords=np.array([[0.0, 0.0, 0.0], [1.401, 0.0, 0.0]]),
    charges=np.array([1, 1]),
    charge=0,
    spin=0,
    unit="bohr",
)
mol_conf = mol.to_mol_conf(mol.n_nuc)
dims = ModelDimensions(
    max_nuc=mol.n_nuc, max_up=int(mol.n_up), max_down=int(mol.n_down),
    max_charge=9, max_species=9,
)
print("dims:", dims)

ansatz = partial(
    OrbformerSE,
    parameter_mode="chem-pretrain",
    use_edge_feats=True,
    flash_attn=False,
    n_envelopes_per_nucleus=8,
    n_determinants=16,
)


@hk.without_apply_rng
@hk.transform
def net(rs, inputs, **kwargs):
    return ansatz(dims)(rs, inputs, **kwargs)


# Electrons: 1 up, 1 down near the nuclei
rng = np.random.default_rng(0)
up = ParallelElectrons(jnp.asarray(rng.normal(scale=1.0, size=(1, 3)) + [0.7, 0, 0]), jnp.array(1))
down = ParallelElectrons(jnp.asarray(rng.normal(scale=1.0, size=(1, 3)) + [0.7, 0, 0]), jnp.array(1))
elec = ElectronConfiguration(up, down)

# cast params to fp64
params64 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64) if hasattr(x, "dtype") and jnp.issubdtype(np.asarray(x).dtype, np.floating) else x, params)

psi = net.apply(params64, elec, {"mol": mol_conf})
print("sign:", psi.sign, "log|psi|:", psi.log)

# Also check finetune params extraction
mol_params = net.apply(params64, None, {"mol": mol_conf}, return_finetune_params=True)
for k, v in mol_params["orbformer_se"].items():
    print("mol_param", k, getattr(v, "shape", None), getattr(v, "dtype", None))
