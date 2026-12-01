"""Within-run optimisation forms (docs/METHODOLOGY.md, A3). Pure NumPy; no results-file I/O.

Both forms are linear in (alpha, beta), so they are fitted exactly by least squares:
  RL (imagination actor-critic):   R(d) = d (alpha - beta log d) = alpha d - beta d log d
  BoN (sampling-based planning):   R(d) = d (alpha - beta d)     = alpha d - beta d^2
Peaks (beta > 0):
  RL:  dR/dd = alpha - beta (log d + 1) = 0  ->  d* = exp(alpha / beta - 1),  R(d*) = beta d*
  BoN: dR/dd = alpha - 2 beta d = 0          ->  d* = alpha / (2 beta),        R(d*) = alpha^2 / (4 beta)
"""
import numpy as np

FORMS = ("rl", "bon")


def design(d: np.ndarray, form: str) -> np.ndarray:
    """(n,) -> (n, 2) regressors [d, -d log d] (rl) or [d, -d^2] (bon); d log d = 0 at d = 0."""
    dlogd = np.where(d > 0, d * np.log(np.where(d > 0, d, 1.0)), 0.0)
    return np.stack([d, -dlogd if form == "rl" else -(d**2)], 1)


def form_peak(form: str, alpha: float, beta: float) -> tuple[float, float]:
    """(d*, R(d*)); (inf, inf) if beta <= 0 (no interior peak)."""
    if beta <= 0:
        return np.inf, np.inf
    if form == "rl":
        d = float(np.exp(alpha / beta - 1))
        return d, beta * d
    return alpha / (2 * beta), alpha**2 / (4 * beta)


def fit_form(d: np.ndarray, y: np.ndarray, form: str) -> dict[str, float]:
    """Least-squares (alpha, beta) of y ~ R(d) through the origin; r2 = 1 - SS_res / SS_tot (SS_tot about mean y).
    d, y: (n,). Returns alpha, beta, r2, d_star, peak."""
    X = design(np.asarray(d, float), form)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res, tot = ((y - X @ coef) ** 2).sum(), ((y - y.mean()) ** 2).sum()
    d_star, peak = form_peak(form, *coef)
    return dict(alpha=float(coef[0]), beta=float(coef[1]), r2=float(1 - res / tot) if tot > 0 else np.nan,
                d_star=d_star, peak=peak)


def form_curve(form: str, d: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    return design(np.asarray(d, float), form) @ np.array([alpha, beta])

