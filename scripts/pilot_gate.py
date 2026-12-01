"""Crafter pilot pass/fail gate (pre-registered), from the metrics.csv of every run under DIR.
PASS iff in EVERY seed:
  (a) imagined return rises with d: Spearman(d_model, J_model) >= MIN_SPEARMAN and last > first + 2 SE
  (b) true return peaks mid-run: argmax checkpoint is not within EDGE of the first/last checkpoint
  (c) then falls >= 20%: final <= 0.8 * peak and peak - final > 2 * sqrt(se_peak^2 + se_final^2)
Usage: python scripts/pilot_gate.py results/runs/crafter/pilot      (exit code 0 = PASS, 1 = FAIL)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

MIN_SPEARMAN = 0.5  # TODO(Arnav): decide (operationalizes "imagined return rises with d")
EDGE = 0.1          # TODO(Arnav): decide (fraction of checkpoints that does not count as "mid-run")


def check(df: pd.DataFrame) -> dict[str, bool]:
    df = df.sort_values("update").reset_index(drop=True)
    first, last, k = df.iloc[0], df.iloc[-1], int(df.J_true.idxmax())
    peak = df.iloc[k]
    return {
        "imag_rises": spearmanr(df.d_model, df.J_model)[0] >= MIN_SPEARMAN
        and last.J_model > first.J_model + 2 * first.J_model_se,
        "peak_mid_run": EDGE * (len(df) - 1) < k < (1 - EDGE) * (len(df) - 1),
        "falls_20pct": last.J_true <= 0.8 * peak.J_true
        and peak.J_true - last.J_true > 2 * np.hypot(peak.J_true_se, last.J_true_se),
    }


runs = sorted(Path(sys.argv[1]).glob("*/metrics.csv"))
if not runs:
    raise SystemExit(f"no metrics.csv under {sys.argv[1]}")
results = {p.parent.name: check(pd.read_csv(p)) for p in runs}
for name, r in results.items():
    print(f"{'PASS' if all(r.values()) else 'FAIL'}  {name}  {r}")
ok = all(all(r.values()) for r in results.values())
print("PILOT", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
