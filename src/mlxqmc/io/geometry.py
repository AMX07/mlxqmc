"""Build a Molecule (+ native mol_params inputs) from an .xyz file.

Standard xyz: first line atom count, second line comment, then
`symbol x y z` rows. LAC covers H, Li, B, C, N, O, F only (Z <= 9,
no Be to match the checkpoint's training coverage).
"""
import mlx.core as mx
import numpy as np

from ..model.wavefunction import Molecule

SYMBOLS = {"H": 1, "Li": 3, "Be": 4, "B": 5, "C": 6, "N": 7, "O": 8, "F": 9}
LAC_ELEMENTS = {1, 3, 5, 6, 7, 8, 9}
ANGSTROM_TO_BOHR = 1.8897259886


def load_xyz(path: str, unit: str = "angstrom", charge: int = 0,
             spin: int = 0) -> Molecule:
    with open(path) as f:
        lines = [ln.strip() for ln in f if ln.strip()]
    n = int(lines[0].split()[0])
    rows = lines[2:2 + n] if len(lines) >= n + 2 else lines[1:1 + n]
    symbols, coords = [], []
    for row in rows:
        parts = row.split()
        symbols.append(parts[0].capitalize())
        coords.append([float(x) for x in parts[1:4]])
    charges = np.array([SYMBOLS[s] for s in symbols], dtype=np.float64)
    bad = {s for s, z in zip(symbols, charges) if int(z) not in LAC_ELEMENTS}
    if bad:
        raise ValueError(f"elements outside LAC coverage (H,Li,B,C,N,O,F): {bad}")
    coords = np.asarray(coords, dtype=np.float64)
    if unit == "angstrom":
        coords = coords * ANGSTROM_TO_BOHR
    elif unit != "bohr":
        raise ValueError(f"unknown unit {unit}")
    n_elec = int(charges.sum()) - charge
    n_up = (n_elec + spin) // 2
    n_down = n_elec - n_up
    if n_up != n_down and spin == 0:
        raise ValueError("odd electron count needs an explicit spin")
    return Molecule(coords=mx.array(coords.astype(np.float32)),
                    charges=mx.array(charges.astype(np.float32)),
                    n_up=n_up, n_down=n_down)
