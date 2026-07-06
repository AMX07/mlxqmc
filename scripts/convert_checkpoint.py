"""Convert the LAC checkpoint to weights.npz + name_map.json.

Flattens the haiku params pytree {module_path: {param_name: array}} to
flat keys "module_path/param_name". mlxqmc uses these keys directly as
parameter names, so name_map.json is an identity map (kept explicit for
the record, per SPEC).

Run: PYTHONPATH=thirdparty/oneqmc/src ORBFORMER_PICKLE_LOADING=1 \
       .venv-jax/bin/python scripts/convert_checkpoint.py
"""
import json
import os
import pickle

import numpy as np

CHKPT = "thirdparty/oneqmc/checkpoints/lac/lac.chkpt"
OUT_DIR = "weights"

assert os.environ.get("ORBFORMER_PICKLE_LOADING") == "1"
with open(CHKPT, "rb") as f:
    init_step, (smpl, params, opt) = pickle.load(f)

flat = {}
for module_path, leaves in params.items():
    for param_name, arr in leaves.items():
        key = f"{module_path}/{param_name}"
        arr = np.asarray(arr)
        assert key not in flat, key
        flat[key] = arr

os.makedirs(OUT_DIR, exist_ok=True)
np.savez(os.path.join(OUT_DIR, "weights.npz"), **flat)
with open(os.path.join(OUT_DIR, "name_map.json"), "w") as f:
    json.dump({k: k for k in sorted(flat)}, f, indent=1)

n_params = sum(v.size for v in flat.values())
print(f"wrote {len(flat)} tensors, {n_params:,} parameters, "
      f"dtypes: {sorted({str(v.dtype) for v in flat.values()})}")
for k in sorted(flat):
    print(f"  {k:100s} {str(flat[k].shape):15s} {flat[k].dtype}")
