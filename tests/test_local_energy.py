"""P4 local energy tests.

1. Potential terms vs hand computation on a tiny config.
2. Kinetic term on hydrogen 1s (log|psi| = -|r|): E_L = -0.5 Ha everywhere.
3. Full E_L vs the fp64 fixtures for all three molecules.
"""
import mlx.core as mx
import numpy as np

import mlxqmc.laplacian.fl as fl
from mlxqmc.model.wavefunction import Molecule
from mlxqmc.sampler import local_energy_batched, potential_terms
from mlxqmc.sampler.local_energy import nuclear_energy


def test_potentials_hand_computed():
    # 2 electrons at (0,0,0) and (0,0,2); nuclei Z=1 at (0,0,0), Z=2 at (0,0,1)
    mol = Molecule(coords=mx.array([[0., 0., 0.], [0., 0., 1.]]),
                   charges=mx.array([1., 2.]), n_up=1, n_down=1)
    r = mx.array([[[0., 0., 0.], [0., 0., 2.]]])
    v_el, v_nuc = potential_terms(mol, r)
    assert abs(float(v_el[0]) - 1.0 / 2.0) < 1e-5
    # V_nuc: e1: -1/eps(=at nucleus, rsqrt(0+1e-12)=1e6) -2/1 ; e2: -1/2 - 2/1
    want_vnuc = -(1.0 * 1e6) - 2.0 / 1.0 - 1.0 / 2.0 - 2.0 / 1.0
    assert abs(float(v_nuc[0]) - want_vnuc) / abs(want_vnuc) < 1e-3
    # nuclear repulsion: 1*2/1
    assert abs(nuclear_energy(mol) - 2.0) < 1e-6


def test_hydrogen_1s_kinetic():
    """psi = exp(-|r|) for H at origin: E_L = -0.5 Ha at every point."""
    mol = Molecule(coords=mx.array([[0., 0., 0.]]), charges=mx.array([1.]),
                   n_up=1, n_down=0)
    rng = np.random.default_rng(0)
    r = mx.array(rng.standard_normal((32, 1, 3)).astype(np.float32) * 1.5)

    def fl_fn(rc):
        rin = fl.fl_input_batched(rc.reshape(rc.shape[0], -1))
        d2 = fl.fsum(fl.mul(rin, rin), axis=-1)
        log_psi = fl.neg(fl.sqrt_shifted(d2, 0.0))
        return log_psi.l, log_psi.j

    e_loc, stats = local_energy_batched(None, mol, None, r, fl_fn=fl_fn)
    e_loc = np.asarray(e_loc)
    assert np.abs(e_loc + 0.5).max() < 5e-4, e_loc


def test_local_energy_vs_fixtures(case, params):
    r = mx.array(case.electrons)
    e_loc, stats = local_energy_batched(params, case.mol, case.mol_params, r)
    want = case.data["E_loc"]
    gap = np.abs(np.asarray(e_loc) - want)
    floor32 = case.noise_floor("E_loc")
    scale = np.abs(want - want.mean()).max()
    print(f"{case.name}/E_loc: max={gap.max():.3e} mean={gap.mean():.3e} "
          f"p99={np.percentile(gap, 99):.3e} "
          f"[jax fp32 floor {floor32:.3e}, spread {scale:.1f}]")
    # match the JAX fp32 self-noise level (2x), with an absolute floor
    assert gap.max() <= max(2 * floor32, 1e-3)
    for key, fkey in [("E_kin", "E_kin"), ("V_el", "V_el"), ("V_nuc", "V_nuc")]:
        g = np.abs(np.asarray(stats[key]) - case.data[fkey]).max()
        f = case.noise_floor(fkey) or 0.0
        assert g <= max(2 * f, 1e-3), (key, g, f)
