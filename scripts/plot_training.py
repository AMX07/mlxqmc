"""Steps-vs-energy comparison plot + steps-to-target analysis (P5).

Reads train_h2_{adam,spring}_mol.json produced by scripts/train_vmc.py.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TARGET = -1.1745
BAND = 0.002
WINDOW = 25


def smooth(x, w=WINDOW):
    x = np.asarray(x)
    return np.array([x[max(0, i - w + 1): i + 1].mean() for i in range(len(x))])


def steps_to_target(history):
    """First step from which the smoothed energy stays within the band."""
    s = smooth(history)
    inside = np.abs(s - TARGET) <= BAND
    for i in range(len(s)):
        if inside[i:].all():
            return i + 1
    return None


import sys

suffix = sys.argv[1] if len(sys.argv) > 1 else "perturbed"
runs = {}
for name in ["adam", "spring"]:
    with open(f"train_h2_{name}_{suffix}.json") as f:
        runs[name] = json.load(f)

fig, ax = plt.subplots(figsize=(8, 5))
colors = {"adam": "tab:blue", "spring": "tab:red"}
for name, run in runs.items():
    h = np.asarray(run["history"])
    n = steps_to_target(h)
    ax.plot(smooth(h), color=colors[name], lw=1.8,
            label=f"{name} (final {run['energy']:.5f} Ha"
                  + (f", target @ step {n}" if n else ", target not sustained")
                  + ")")
    ax.plot(h, color=colors[name], alpha=0.15, lw=0.6)
    if n:
        ax.axvline(n, color=colors[name], ls=":", alpha=0.6)
ax.axhspan(TARGET - BAND, TARGET + BAND, color="green", alpha=0.12,
           label=f"target {TARGET} ± {BAND*1e3:.0f} mHa")
ax.set_xlabel("training step")
ax.set_ylabel("E (Ha), 25-step moving average")
ax.set_ylim(-1.182, -1.10)
ax.set_title("H$_2$ VMC training, perturbed init: Adam vs SPRING (mol_params)")
ax.legend()
fig.tight_layout()
fig.savefig("h2_training_curves.png", dpi=150)

for name, run in runs.items():
    n = steps_to_target(run["history"])
    print(f"{name}: steps-to-target={n}, final E={run['energy']:.5f} "
          f"+/- {run['stderr']:.5f}, wall={run['wall_clock_s']:.0f}s")
if all(steps_to_target(r["history"]) for r in runs.values()):
    ratio = steps_to_target(runs['spring']['history']) / steps_to_target(runs['adam']['history'])
    print(f"SPRING/Adam steps ratio: {ratio:.2f} (acceptance: <= 1/3)")
