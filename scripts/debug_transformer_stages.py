"""Dump stage-by-stage electron-transformer intermediates from JAX (fp64)
for config 0 of the H2 fixture, to bisect MLX parity gaps.

Run: PYTHONPATH=thirdparty/oneqmc/src ORBFORMER_PICKLE_LOADING=1 \
       .venv-jax/bin/python scripts/debug_transformer_stages.py
"""
import os
import pickle
from functools import partial

import jax

jax.config.update("jax_platform_name", "cpu")
jax.config.update("jax_enable_x64", True)

import haiku as hk
import jax.numpy as jnp
import numpy as np

from oneqmc.types import ElectronConfiguration, ModelDimensions, Nuclei, ParallelElectrons
from oneqmc.wf.nn.masked.basic import PsiformerDense, param_free_ln
from oneqmc.wf.orbformer.electrons import ElectronTransformer

fix = np.load("tests/fixtures/h2_f64.npz")
r = jnp.asarray(fix["electrons"][0])
n_up, n_down = int(fix["n_up"]), int(fix["n_down"])
nuc_coords = jnp.asarray(fix["nuc_coords"])
nuc_charges = jnp.asarray(fix["nuc_charges"], dtype=jnp.float64)
nuc_feats_cached = jnp.asarray(fix["mol_params/nuc_feats"])

with open("thirdparty/oneqmc/checkpoints/lac/lac.chkpt", "rb") as f:
    _, (_, PARAMS, _) = pickle.load(f)
PARAMS = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=jnp.float64), PARAMS)
# Strip the orbformer_se/ prefix: we transform ElectronTransformer standalone.
ET_PARAMS = {
    k.removeprefix("orbformer_se/"): v for k, v in PARAMS.items()
    if k.startswith("orbformer_se/elec_transformer")
}

dims = ModelDimensions(max_nuc=2, max_up=n_up, max_down=n_down, max_charge=9, max_species=9)

nuclei = Nuclei(
    coords=nuc_coords, charges=nuc_charges,
    species=nuc_charges, n_active=jnp.array(2),
)
up = ParallelElectrons(r[:n_up], jnp.array(n_up))
down = ParallelElectrons(r[n_up:], jnp.array(n_down))
elec = ElectronConfiguration(up, down)
spins = jnp.array([1.0] * n_up + [-1.0] * n_down)


def make_et():
    return ElectronTransformer(
        dims, 4, 8, 32,
        num_featurization_heads=16,
        dense_cstr=partial(PsiformerDense, layer_norm_cstr=param_free_ln),
        layer_norm_cstr=param_free_ln,
        use_edge_feats=True,
        flash_attn=False,
    )


@hk.without_apply_rng
@hk.transform
def en_feats_fn(elec, nuclei, nuc_feats, spins):
    return make_et()(elec, nuclei, nuc_feats, spins, return_en_feats=True)


@hk.without_apply_rng
@hk.transform
def full_fn(elec, nuclei, nuc_feats, spins):
    return make_et()(elec, nuclei, nuc_feats, spins)


out = {}
out["en_feats"] = en_feats_fn.apply(ET_PARAMS, elec, nuclei, nuc_feats_cached, spins)
out["final"] = full_fn.apply(ET_PARAMS, elec, nuclei, nuc_feats_cached, spins)
ref_final = fix["electron_feats"][0]
print("standalone vs fixture electron_feats max gap:",
      np.abs(np.asarray(out["final"]) - ref_final).max())
np.savez("tests/fixtures/h2_debug_stages.npz",
         **{k: np.asarray(v) for k, v in out.items()},
         r=np.asarray(r), spins=np.asarray(spins))
print("wrote tests/fixtures/h2_debug_stages.npz")
print("en_feats shape", out["en_feats"].shape, "max", float(jnp.abs(out['en_feats']).max()))
print("final max", float(jnp.abs(out['final']).max()))
