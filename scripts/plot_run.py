"""Imagined and true return vs d for one run (any setting).  Usage: python scripts/plot_run.py RUN_DIR [true|model]
Neural runs use the common schema (J_true, J_model, d_true, d_model); Experiment 0 runs use its original names."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

run_dir, dyn = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "true"
df = pd.read_csv(run_dir / "metrics.csv")
if "J_true" not in df:                                             # Experiment 0 column names
    df = df.rename(columns=dict(true_return="J_true", imagined_return="J_model", d_real="d_true", d_imag="d_model",
                                ceiling_return="ceiling"))
x = f"d_{dyn}"
fig, ax = plt.subplots(figsize=(5, 3.5))
ax.plot(df[x], df.J_model, label="imagined return")
ax.plot(df[x], df.J_true, label="true return")
ax.axhline(df.J_true[0], ls=":", c="gray", label="π₀")
if "ceiling" in df and pd.notna(df.ceiling[0]):
    ax.axhline(df.ceiling[0], ls="--", c="k", label="ceiling")
ax.set(xlabel=f"{x} (√ trajectory KL to π₀, {dyn} dynamics)", ylabel="return", title=run_dir.name)
ax.legend()
fig.tight_layout()
fig.savefig(run_dir / f"curve_{x}.png", dpi=150)
print(run_dir / f"curve_{x}.png")
