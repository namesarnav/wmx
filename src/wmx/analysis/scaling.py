"""Scaling-law analysis across settings (master prompt §29-38). Pure functions; scripts/scaling.py does I/O.

Units: one optimisation run = one observation of a run-level response; checkpoints of a run are never independent
replicates. Responses are fitted on their original scale (zeros kept, signs kept, no log transforms). Every candidate
is an empirical model over the observed domain, never ground truth.
"""
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from wmx.analysis.study import N_FORMS, X0, fit_N

# Run-level responses (§33): name -> column in the unified runs table (scripts/scaling.py builds it).
RESPONSES = ("gap_final", "max_gap_increase", "eps_obs", "peak_improve", "d_peak", "drawdown", "onset")

# Joint candidates (§30-32). name: (variables, f(X, *p), p0, (lower, upper)). X rows follow `variables`; N and P are
# scaled by X0. Data-capacity forms target run-level responses; d-forms target per-checkpoint curves.
_I, _P = np.inf, X0


def _np(X, i):
    return X[i] / _P


JOINT = {
    # data x capacity (run level)
    "NP_additive": (("N", "P"), lambda X, c, a, al, b, be: c + a * _np(X, 0) ** -al + b * _np(X, 1) ** -be,
                    [0, 1, .5, 1, .5], ([-_I, -_I, -5, -_I, -5], [_I, _I, 5, _I, 5])),
    "NP_multiplicative": (("N", "P"), lambda X, a, al, be: a * _np(X, 0) ** -al * _np(X, 1) ** -be,
                          [1, .5, .5], ([-_I, -5, -5], [_I, 5, 5])),
    "NP_interaction": (("N", "P"), lambda X, c, a, al, b, be, dd, et, la: c + a * _np(X, 0) ** -al
                       + b * _np(X, 1) ** -be + dd * _np(X, 0) ** -et * _np(X, 1) ** -la,
                       [0, 1, .5, 1, .5, 0, .5, .5], ([-_I, -_I, -5, -_I, -5, -_I, -5, -5], [_I, _I, 5, _I, 5, _I, 5, 5])),
    "N_only": (("N",), lambda X, c, a, al: c + a * _np(X, 0) ** -al, [0, 1, .5], ([-_I, -_I, -5], [_I, _I, 5])),
    "P_only": (("P",), lambda X, c, b, be: c + b * _np(X, 0) ** -be, [0, 1, .5], ([-_I, -_I, -5], [_I, _I, 5])),
    "const": (("N",), lambda X, c: c + 0 * X[0], [0], ([-_I], [_I])),
    # gap growth in d (checkpoint level, §31): ΔG(d)
    "dG_power": (("d",), lambda X, a, k: a * X[0] ** k, [1, 1], ([-_I, 0], [_I, 5])),
    "dG_sat": (("d",), lambda X, a, b: a * (1 - np.exp(-b * X[0])), [1, 1], ([-_I, 0], [_I, 100])),
    "dG_N": (("N", "d"), lambda X, A, k, al: A * X[1] ** k * _np(X, 0) ** -al, [1, 1, .5], ([-_I, 0, -5], [_I, 5, 5])),
    # decomposition ΔJ_T(N, P, d) = I(d) - B(N, P, d) (§31): I = C(1 - e^{-ad}), B = d^k (A N^-al + B P^-be)
    "decomp_N": (("N", "d"), lambda X, C, a, k, A, al: C * (1 - np.exp(-a * X[1])) - X[1] ** k * A * _np(X, 0) ** -al,
                 [1, 1, 1, 1, .5], ([-_I, 0, 0, 0, -5], [_I, 100, 5, _I, 5])),
    "decomp_NP": (("N", "P", "d"), lambda X, C, a, k, A, al, B, be: C * (1 - np.exp(-a * X[2]))
                  - X[2] ** k * (A * _np(X, 0) ** -al + B * _np(X, 1) ** -be),
                  [1, 1, 1, 1, .5, 1, .5], ([-_I, 0, 0, 0, -5, 0, -5], [_I, 100, 5, _I, 5, _I, 5])),
    # horizon (§32): E = d^k H^l (A N^-al [+ B P^-be]) and alternatives, fitted to ΔG at each checkpoint
    "H_power_N": (("N", "d", "H"), lambda X, k, la, A, al: X[1] ** k * X[2] ** la * A * _np(X, 0) ** -al,
                  [1, .5, 1, .5], ([0, -5, -_I, -5], [5, 5, _I, 5])),
    "H_power_NP": (("N", "P", "d", "H"), lambda X, k, la, A, al, B, be: X[2] ** k * X[3] ** la
                   * (A * _np(X, 0) ** -al + B * _np(X, 1) ** -be),
                   [1, .5, 1, .5, 1, .5], ([0, -5, -_I, -5, -_I, -5], [5, 5, _I, 5, _I, 5])),
    "H_saturating_N": (("N", "d", "H"), lambda X, k, h0, A, al: X[1] ** k * X[2] / (X[2] + h0) * A * _np(X, 0) ** -al,
                       [1, 10, 1, .5], ([0, 1e-6, -_I, -5], [5, 1e6, _I, 5])),
    "H_data_interaction": (("N", "d", "H"), lambda X, k, la, A, al, mu: X[1] ** k * X[2] ** la * A
                           * _np(X, 0) ** -(al + mu * np.log(X[2])), [1, .5, 1, .5, 0], ([0, -5, -_I, -5, -5], [5, 5, _I, 5, 5])),
    "H_capacity_interaction": (("N", "P", "d", "H"), lambda X, k, la, A, al, B, be, nu: X[2] ** k * X[3] ** la
                               * (A * _np(X, 0) ** -al + B * _np(X, 1) ** -(be + nu * np.log(X[3]))),
                               [1, .5, 1, .5, 1, .5, 0], ([0, -5, -_I, -5, -_I, -5, -5], [5, 5, _I, 5, _I, 5, 5])),
}
RUN_FORMS = ("NP_additive", "NP_multiplicative", "NP_interaction", "N_only", "P_only", "const")
D_GROWTH_FORMS = ("dG_power", "dG_sat")
DECOMP_FORMS = ("decomp_N", "decomp_NP")
H_FORMS = ("H_power_N", "H_power_NP", "H_saturating_N", "H_data_interaction", "H_capacity_interaction")


def fit_joint(form: str, df: pd.DataFrame, y: str):
    """Least squares of df[y] ~ form(df[variables]); returns (params, predict(df) -> array) or None. Refuses fits with
    no more points than parameters + 1 or fewer distinct configurations than parameters (under-identified)."""
    var, f, p0, bounds = JOINT[form]
    ok = pd.to_numeric(df[y], errors="coerce").notna()
    for v in var:
        x = pd.to_numeric(df[v], errors="coerce")
        ok &= x.notna() & ((x >= 0) if v == "d" else (x > 0))       # d may be 0; N, P, H must be positive
    d = df[ok].astype({y: float, **{v: float for v in var}})
    if len(d) <= len(p0) + 1 or len(d[list(var)].drop_duplicates()) < min(len(p0), 3):
        return None
    X = d[list(var)].to_numpy(float).T
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, _ = curve_fit(f, X, d[y].to_numpy(float), p0=p0, bounds=bounds, maxfev=20000)
    except (RuntimeError, ValueError):
        return None
    if not np.all(np.isfinite(p)):
        return None
    return p, lambda new: f(new[list(var)].to_numpy(float).T, *p)


def hier_resample(df: pd.DataFrame, levels: tuple[str, ...], rng: np.random.Generator) -> pd.DataFrame:
    """Hierarchical bootstrap: resample clusters of levels[0] with replacement, then levels[1] within each chosen
    cluster, and so on; rows of a chosen leaf (e.g. all N of one data seed) stay together, preserving nesting."""
    def rec(d, i):
        if i == len(levels):
            return [d]
        keys = d[levels[i]].unique()
        return [x for k in rng.choice(keys, len(keys)) for x in rec(d[d[levels[i]] == k], i + 1)]
    return pd.concat(rec(df, 0), ignore_index=True)


def predictive(obs: np.ndarray, pred: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None,
               train_mean: float | None = None) -> dict:
    """MAE, RMSE, out-of-sample R² against the TRAINING mean (not the test mean), interval coverage and width."""
    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    ok = np.isfinite(obs) & np.isfinite(pred)
    if not ok.any():
        return dict(n=0, mae=np.nan, rmse=np.nan, r2_oos=np.nan, coverage=np.nan, width=np.nan)
    e = pred[ok] - obs[ok]
    ref = np.mean(obs[ok]) if train_mean is None else train_mean
    ss = np.sum((obs[ok] - ref) ** 2)
    out = dict(n=int(ok.sum()), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e**2).mean())),
               r2_oos=float(1 - np.sum(e**2) / ss) if ss > 0 else np.nan, coverage=np.nan, width=np.nan)
    if lo is not None:
        lo, hi = np.asarray(lo, float)[ok], np.asarray(hi, float)[ok]
        out |= dict(coverage=float(np.mean((lo <= obs[ok]) & (obs[ok] <= hi))), width=float(np.nanmean(hi - lo)))
    return out


def normalize(J: np.ndarray, J0: np.ndarray, J_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """J~ = (J - J(pi0)) / (J_ref - J(pi0)) (§37). Returns (J~, valid); denominators <= 0 or non-finite are invalid
    (J~ = NaN, reported, never silently clipped)."""
    den = np.asarray(J_ref, float) - np.asarray(J0, float)
    valid = np.isfinite(den) & (den > 0)
    return np.where(valid, (np.asarray(J, float) - J0) / np.where(valid, den, 1.0), np.nan), valid


def collapse_score(x: np.ndarray, y: np.ndarray, group: np.ndarray, n_bins: int = 10) -> float:
    """Data-collapse dispersion: mean over x-bins of the across-group variance of group-mean y, divided by the total
    variance of y (0 = perfect collapse). Groups are configurations (e.g. N); x is d."""
    x, y, group = np.asarray(x, float), np.asarray(y, float), np.asarray(group)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, group = x[ok], y[ok], group[ok]
    if len(y) < 4 or np.var(y) == 0:
        return np.nan
    b = np.digitize(x, np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1]))
    v = [pd.Series(y[b == k]).groupby(group[b == k]).mean().var() for k in np.unique(b)
         if len(np.unique(group[b == k])) > 1]
    return float(np.nanmean(v) / np.var(y)) if v else np.nan


def fit_1d(var: str, df: pd.DataFrame, y: str, form: str):
    """One-variable candidate from N_FORMS (power, power_c, exp, log, sat, broken, nonmono, ...) applied to `var`
    (N or P, both scaled by X0). Returns predict(df) or None."""
    p = fit_N(form, df[var].to_numpy(float), df[y].to_numpy(float))
    return None if p is None else (p, lambda new: N_FORMS[form][0](new[var].to_numpy(float), *p))
