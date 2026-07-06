"""Generate golden fixtures from the oneqmc JAX reference on CPU.

For each molecule in {H2 @ 1.401 a0, LiH, CH4} dump an .npz with:
  - electron configs (64 per molecule), molecule spec
  - mol_params: the x-independent cache (orbital generator + nuclei MPNN outputs)
  - per-module intermediates: en_feats (featurization), electron transformer
    output, envelope values, jastrow, raw mos, per-determinant slogdets
  - final (sign, log|psi|), det log-softmax
  - grad_x log|psi|; per-electron Laplacian (nested AD); folx total Laplacian
  - local energy terms (kinetic, potentials)

Run twice (fp64 fixture + fp32 noise floor):
  PYTHONPATH=thirdparty/oneqmc/src ORBFORMER_PICKLE_LOADING=1 \
    .venv-jax/bin/python scripts/gen_fixtures.py --dtype 64
  ... --dtype 32
"""
import argparse
import json
import os
import pickle
import sys
from functools import partial

parser = argparse.ArgumentParser()
parser.add_argument("--dtype", choices=["32", "64"], default="64")
parser.add_argument("--n-configs", type=int, default=64)
parser.add_argument("--out-dir", default="tests/fixtures")
args = parser.parse_args()

import jax

jax.config.update("jax_platform_name", "cpu")
if args.dtype == "64":
    jax.config.update("jax_enable_x64", True)

import haiku as hk
import jax.numpy as jnp
import numpy as np

from oneqmc.geom import masked_pairwise_diffs
from oneqmc.laplacian.folx_laplacian import ForwardLaplacianOperator
from oneqmc.molecule import Molecule
from oneqmc.physics import (
    electronic_potential,
    local_energy,
    loop_laplacian,
    nuclear_energy,
    nuclear_potential,
)
from oneqmc.types import ElectronConfiguration, ModelDimensions, ParallelElectrons
from oneqmc.util.logsumexp import custom_logsumexp
from oneqmc.wf.orbformer import OrbformerSE
from oneqmc.wf.orbformer.jastrow import masked_jastrow_factor
from oneqmc.wf.orbformer.orbformer_se import evaluate_se_envelope

CHKPT = "thirdparty/oneqmc/checkpoints/lac/lac.chkpt"
DTYPE = jnp.float64 if args.dtype == "64" else jnp.float32

assert os.environ.get("ORBFORMER_PICKLE_LOADING") == "1"
with open(CHKPT, "rb") as f:
    _, (_, PARAMS, _) = pickle.load(f)
PARAMS = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype=DTYPE), PARAMS)

MOLECULES = {
    "h2": dict(
        coords=np.array([[0.0, 0.0, 0.0], [1.401, 0.0, 0.0]]),
        charges=np.array([1, 1]),
    ),
    "lih": dict(
        # Equilibrium bond length ~3.015 a0
        coords=np.array([[0.0, 0.0, 0.0], [3.015, 0.0, 0.0]]),
        charges=np.array([3, 1]),
    ),
    "ch4": dict(
        # Equilibrium geometry, r(CH) ~ 2.054 a0 in tetrahedral arrangement
        coords=2.054 / np.sqrt(3.0) * np.array(
            [[0.0, 0.0, 0.0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]
        ),
        charges=np.array([6, 1, 1, 1, 1]),
    ),
}


def make_ansatz(dims, include_jastrow_in_mos):
    ansatz = partial(
        OrbformerSE,
        parameter_mode="chem-pretrain",
        use_edge_feats=True,
        flash_attn=False,
        n_envelopes_per_nucleus=8,
        n_determinants=16,
        return_mos_includes_jastrow=include_jastrow_in_mos,
    )

    @hk.without_apply_rng
    @hk.transform
    def net(rs, inputs, **kwargs):
        return ansatz(dims)(rs, inputs, **kwargs)

    return net


def draw_electrons(mol_spec, n_configs, seed):
    """Place electrons around nuclei: nucleus index repeated by charge,
    alternating up/down, position = nucleus + 0.8*randn."""
    rng = np.random.default_rng(seed)
    coords, charges = mol_spec["coords"], mol_spec["charges"]
    owners = np.concatenate([[k] * z for k, z in enumerate(charges)])
    up_idx = owners[0::2]
    down_idx = owners[1::2]
    n_up, n_down = len(up_idx), len(down_idx)
    order = np.concatenate([up_idx, down_idx])
    r = coords[order][None] + 0.8 * rng.standard_normal((n_configs, len(order), 3))
    return r.astype(np.float64), n_up, n_down


def main():
    os.makedirs(args.out_dir, exist_ok=True)
    suffix = f"_f{args.dtype}"

    for name, spec in MOLECULES.items():
        print(f"=== {name} (fp{args.dtype}) ===", flush=True)
        mol = Molecule.make(
            coords=spec["coords"], charges=spec["charges"], charge=0, spin=0, unit="bohr"
        )
        mol_conf = mol.to_mol_conf(mol.n_nuc)
        dims = ModelDimensions(
            max_nuc=int(mol.n_nuc), max_up=int(mol.n_up), max_down=int(mol.n_down),
            max_charge=9, max_species=9,
        )
        net = make_ansatz(dims, include_jastrow_in_mos=True)
        net_raw_mos = make_ansatz(dims, include_jastrow_in_mos=False)

        elec_np, n_up, n_down = draw_electrons(spec, args.n_configs, seed=12345)
        assert n_up == int(mol.n_up) and n_down == int(mol.n_down), (n_up, n_down)

        def make_elec(r):
            r = jnp.asarray(r, dtype=DTYPE)
            up = ParallelElectrons(r[:n_up], jnp.array(n_up))
            down = ParallelElectrons(r[n_up:], jnp.array(n_down))
            return ElectronConfiguration(up, down)

        inputs = {"mol": mol_conf}

        # --- x-independent cache ---
        mol_params = net.apply(PARAMS, None, inputs, return_finetune_params=True)[
            "orbformer_se"
        ]

        # --- per-config functions ---
        def fwd(r):
            psi, det_dist = net.apply(
                PARAMS, make_elec(r), inputs, return_det_dist=True
            )
            return psi.sign, psi.log, det_dist

        def log_psi_flat(r_flat, elec_template):
            elec = elec_template.update(r_flat.reshape(-1, 3))
            return net.apply(PARAMS, elec, inputs).log

        def elec_feats_fn(r):
            return net.apply(PARAMS, make_elec(r), inputs, return_electron_feats=True)

        def raw_mos_fn(r):
            up, down = net_raw_mos.apply(PARAMS, make_elec(r), inputs, return_mos=True)
            return up, down

        def envelopes_fn(r):
            elec = make_elec(r)
            diffs, diffs_mask = masked_pairwise_diffs(
                elec.coords, mol_conf.nuclei.coords, elec.mask, mol_conf.nuclei.mask,
                squared=False,
            )
            up_env = evaluate_se_envelope(
                diffs[:n_up, None, :, None, 0:3],
                diffs_mask[:n_up, None, :, None],
                mol_params["se_envelope_up_feature_selector"],
                mol_params["exponents"],
            )
            down_env = evaluate_se_envelope(
                diffs[n_up:, None, :, None, 0:3],
                diffs_mask[n_up:, None, :, None],
                mol_params["se_envelope_down_feature_selector"],
                mol_params["exponents"],
            )
            return up_env, down_env

        def jastrow_fn(r):
            elec = make_elec(r)
            spins = jnp.array([1.0] * n_up + [-1.0] * n_down)
            return masked_jastrow_factor(elec, spins[:, None], mol_params["jastrow_alphas"])

        def slogdets_fn(r):
            up, down = raw_mos_fn(r)
            mos = jnp.concatenate([up, down], axis=-2)
            sign, logdet = jnp.linalg.slogdet(mos)
            return sign, logdet

        def grad_fn(r):
            elec = make_elec(r)
            return jax.grad(lambda rf: log_psi_flat(rf, elec))(r.reshape(-1))

        def per_elec_lap_fn(r):
            elec = make_elec(r)
            f = lambda rf: log_psi_flat(rf, elec)
            hess_diag = jnp.diagonal(jax.jacfwd(jax.grad(f))(r.reshape(-1)))
            return hess_diag.reshape(-1, 3).sum(-1)

        folx_op = ForwardLaplacianOperator(sparsity_threshold=0.6)

        def folx_lap_fn(r):
            elec = make_elec(r)
            f = lambda rf: log_psi_flat(rf, elec)
            lap, grad = folx_op(f)(None, r.reshape(-1))
            return lap, grad

        loc_ene_folx = local_energy(
            lambda e, i: net.apply(PARAMS, e, i), laplacian_operator=folx_op
        )
        loc_ene_loop = local_energy(
            lambda e, i: net.apply(PARAMS, e, i), laplacian_operator=loop_laplacian
        )

        # jit single-config functions, then loop configs
        fwd_j = jax.jit(fwd)
        elec_feats_j = jax.jit(elec_feats_fn)
        raw_mos_j = jax.jit(raw_mos_fn)
        envelopes_j = jax.jit(envelopes_fn)
        jastrow_j = jax.jit(jastrow_fn)
        slogdets_j = jax.jit(slogdets_fn)
        grad_j = jax.jit(grad_fn)
        per_elec_lap_j = jax.jit(per_elec_lap_fn)
        folx_lap_j = jax.jit(folx_lap_fn)

        out = {k: [] for k in [
            "sign", "log_psi", "det_log_softmax", "electron_feats",
            "mos_up", "mos_down", "env_up", "env_down", "jastrow",
            "det_signs", "det_logdets", "grad_log_psi", "per_elec_lap",
            "folx_lap", "folx_grad", "E_loc", "E_kin", "V_el", "V_nuc",
            "E_loc_loop",
        ]}

        E_nuc = float(nuclear_energy(mol_conf))
        for i, r in enumerate(elec_np):
            r = jnp.asarray(r, dtype=DTYPE)
            sign, logp, det_dist = fwd_j(r)
            out["sign"].append(sign)
            out["log_psi"].append(logp)
            out["det_log_softmax"].append(det_dist)
            out["electron_feats"].append(elec_feats_j(r))
            mu, md = raw_mos_j(r)
            out["mos_up"].append(mu)
            out["mos_down"].append(md)
            eu, ed = envelopes_j(r)
            out["env_up"].append(eu)
            out["env_down"].append(ed)
            out["jastrow"].append(jastrow_j(r))
            ds, dl = slogdets_j(r)
            out["det_signs"].append(ds)
            out["det_logdets"].append(dl)
            out["grad_log_psi"].append(grad_j(r))
            out["per_elec_lap"].append(per_elec_lap_j(r))
            fl, fg = folx_lap_j(r)
            out["folx_lap"].append(fl)
            out["folx_grad"].append(fg)
            el, stats = loc_ene_folx(None, make_elec(r), inputs)
            out["E_loc"].append(el)
            out["E_kin"].append(stats["hamil/E_kin"])
            out["V_el"].append(stats["hamil/V_el"])
            out["V_nuc"].append(stats["hamil/V_nuc"])
            el2, _ = loc_ene_loop(None, make_elec(r), inputs)
            out["E_loc_loop"].append(el2)
            if (i + 1) % 16 == 0:
                print(f"  config {i+1}/{len(elec_np)}", flush=True)

        arrays = {k: np.stack([np.asarray(v) for v in vals]) for k, vals in out.items()}
        # consistency: sum of per-electron laplacian == folx total laplacian
        gap = np.abs(arrays["per_elec_lap"].sum(-1) - arrays["folx_lap"]).max()
        print(f"  max |sum(per_elec_lap) - folx_lap| = {gap:.3e}")
        # consistency: loop vs folx local energy
        gap2 = np.abs(arrays["E_loc"] - arrays["E_loc_loop"]).max()
        print(f"  max |E_loc(folx) - E_loc(loop)| = {gap2:.3e}")

        arrays["electrons"] = elec_np
        arrays["nuc_coords"] = np.asarray(spec["coords"], dtype=np.float64)
        arrays["nuc_charges"] = np.asarray(spec["charges"])
        arrays["n_up"] = np.array(n_up)
        arrays["n_down"] = np.array(n_down)
        arrays["E_nuc"] = np.array(E_nuc)
        for k, v in mol_params.items():
            arrays[f"mol_params/{k}"] = np.asarray(v)

        path = os.path.join(args.out_dir, f"{name}{suffix}.npz")
        np.savez_compressed(path, **arrays)
        print(f"  wrote {path}: log_psi[0]={arrays['log_psi'][0]:.6f}, "
              f"E_loc mean={arrays['E_loc'].mean():.4f} +/- {arrays['E_loc'].std():.4f}")


if __name__ == "__main__":
    main()
