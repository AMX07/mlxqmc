import os

# On M5-class GPUs MLX defaults to TF32 matmuls (10-bit mantissa, ~1e-3
# relative error). That is far too coarse for QMC: Laplacians and local
# energies amplify forward noise. Force full fp32 before MLX initializes.
# (Must run before the first mx import anywhere in the process; if your
# application imports mlx first, set MLX_ENABLE_TF32=0 in the environment.)
os.environ.setdefault("MLX_ENABLE_TF32", "0")
