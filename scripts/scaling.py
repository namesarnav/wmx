"""Scaling-law analysis across settings (master prompt §29-38, §53, §55). Reads analysis tables only; trains nothing.
  python scripts/scaling.py fit DIR [DIR ...] [--out OUT]   fits, held-out levels 1-4 and 6, normalisation, collapse
  python scripts/scaling.py reference [--out OUT]          J_ref per env from the true-simulator SAC runs
  python scripts/scaling.py plot [--out OUT]               paper figures 1-5, 7-9 (figure 6: study e2 / m1 / m2)
  python scripts/scaling.py tables [--out OUT]             LaTeX tables (fits, prediction, normalised, compute, status)
  python scripts/scaling.py compute [--out OUT]            runtime / compute report from every run.json and train.json
  python scripts/scaling.py status [--out OUT]             completion status of every sweep (done/failed/started/todo)
DIR holds runs.csv + checkpoints.(csv|parquet) from scripts/study.py (tabular) or scripts/neural_report.py (neural),
e.g. results/analysis/study/e3 results/analysis/continuous/hopper results/analysis/crafter.
Held-out runs (config field held_out, fixed in the sweep files before any result) never enter fitting, form selection
or normalisation estimates. Form selection: leave-one-configuration-out CV on training configurations only.
Default OUT: results/analysis/scaling. Settings: configs/study/analysis.yaml (n_boot_fit, fit_frac, decline_frac).
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).parent))
from sweep import expand, state  # noqa: E402
from wmx.analysis.scaling import (D_GROWTH_FORMS, DECOMP_FORMS, H_FORMS, JOINT, RESPONSES, X0, collapse_score,  # noqa: E402
                                  fit_1d, fit_joint, hier_resample, normalize, predictive)
from wmx.analysis.study import N_FORMS, extrapolate_run  # noqa: E402

P = yaml.safe_load(Path("configs/study/analysis.yaml").read_text())
KEYS = ["env", "arch", "N", "P", "H", "seed", "held_out"]
OUT = Path("results/analysis/scaling")
RNG = np.random.default_rng(0)


# ------------------------------------------------------------------ loading
def pick(df: pd.DataFrame, *cols) -> pd.Series:
    out = pd.Series(np.nan, index=df.index)
    for c in cols:
        if c in df:
            out = out.where(out.notna(), pd.to_numeric(df[c], errors="coerce"))
    return out


def load(dirs: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Unified run table (one row per run, RESPONSES + KEYS; env = "<analysis dir>/<environment>", so runs from
    different analysis dirs are never pooled) and checkpoint table (step, d_true, J_true, J_model,
    improve_true, gap_increase + KEYS). Tabular runs: only the learned-model condition."""
    R, C = [], []
    for d in map(Path, dirs):
        r = pd.read_csv(d / "runs.csv")
        ck = pd.read_parquet(d / "checkpoints.parquet") if (d / "checkpoints.parquet").exists() else \
            pd.read_csv(d / "checkpoints.csv")
        if "condition" in r:
            r = r[r.condition == "learned"]
        u = pd.DataFrame(dict(run=r.run, source=d.name, env=d.name + "/" + r.env.astype(str), env_id=r.env.astype(str),
                              arch=r["arch"].astype(str) if "arch" in r else "tabular",
                              N=pick(r, "N"), P=pick(r, "P_exact"), seed=r.seed,
                              held_out=r.held_out.fillna(False).astype(bool) if "held_out" in r else False,
                              h_eff=1 / (1 - pick(r, "gamma")), J0_true=pick(r, "J0_true"),
                              ceiling=pick(r, "ceiling"), J_peak=pick(r, "J_peak"),
                              gap_final=pick(r, "gap_final", "final_gap"), max_gap_increase=pick(r, "max_gap_increase"),
                              eps_obs=pick(r, "eps_obs"), peak_improve=pick(r, "peak_improve"),
                              d_peak=pick(r, "d_peak").where(pick(r, "d_peak").notna(), pick(r, "d_at_max").where(
                                  r.get("peak_status", pd.Series("", index=r.index)) == "identified")),
                              drawdown=pick(r, "drawdown_post", "drawdown"),
                              onset=pick(r, "onset_update", "first_decline_step"),
                              val_loss=pick(r, "val_nll", "val_cell_ce", "val_wm_loss")))
        u["H"] = pick(r, "H").where(pick(r, "H").notna(), u.h_eff)          # rollout horizon, else 1/(1-gamma)
        R.append(u)
        ck = ck.assign(step=pick(ck, "update", "step"))
        C.append(ck[[c for c in ("run", "step", "d_true", "d_model", "J_true", "J_model", "improve_true", "gap")
                     if c in ck]])
    R, C = pd.concat(R, ignore_index=True), pd.concat(C, ignore_index=True)
    C = C[C.run.isin(R.run)].sort_values(["run", "step"])
    C["gap_increase"] = C.gap - C.groupby("run").gap.transform("first")
    C["improve_model"] = C.J_model - C.groupby("run").J_model.transform("first")
    return R, C.merge(R[["run", *KEYS, "J0_true", "J_peak"]], on="run")


# ------------------------------------------------------------------ run-level forms, CV selection, held-out levels
def candidates(tr: pd.DataFrame) -> list[str]:
    vary = [v for v in ("N", "P") if tr[v].nunique() > 1]
    c = ["const"] + [f"{v}_only" for v in vary] + (["NP_additive", "NP_multiplicative", "NP_interaction"]
                                                  if len(vary) == 2 else [])
    return c + [f"{v}:{f}" for v in vary for f in N_FORMS if f != "const"]


def fit_any(form: str, df: pd.DataFrame, y: str):
    if ":" in form:
        v, f = form.split(":")
        return fit_1d(v, df, y, f)
    return fit_joint(form, df, y)


def config(df: pd.DataFrame) -> pd.Series:
    return df[["N", "P", "H"]].astype(str).agg("|".join, axis=1)


def cv_error(form: str, tr: pd.DataFrame, y: str) -> float:
    """Leave-one-configuration-out mean absolute error of the configuration mean (training configurations only)."""
    cfg, errs = config(tr), []
    for c in cfg.unique():
        r = fit_any(form, tr[cfg != c], y)
        if r is None:
            return np.nan
        errs.append(abs(float(np.mean(r[1](tr[cfg == c]))) - tr.loc[cfg == c, y].mean()))
    return float(np.mean(errs)) if errs else np.nan


def level_of(test: pd.Series, tr: pd.DataFrame) -> str:
    n_out, p_out = test.N > tr.N.max(), pd.notna(test.P) and test.P > tr.P.max()
    return "L1 data extrapolation" if n_out and not p_out else "L2 capacity extrapolation" if p_out and not n_out \
        else "L3 joint configuration"


def heldout_group(g: pd.DataFrame, y: str) -> tuple[list[dict], list[dict], list[dict]]:
    tr, te = g[~g.held_out & g[y].notna()], g[g.held_out & g[y].notna()]
    cv, preds, summ = [], [], []
    if tr.N.nunique() + tr.P.nunique() < 3:
        return cv, preds, summ
    for form in candidates(tr):
        cv.append(dict(form=form, cv_mae=cv_error(form, tr, y), n_train=len(tr), n_configs=config(tr).nunique()))
    cvd = pd.DataFrame(cv).dropna(subset=["cv_mae"])
    chosen = cvd.loc[cvd.cv_mae.idxmin(), "form"] if len(cvd) else None
    for c in cv:
        c["chosen"] = c["form"] == chosen
    if te.empty:
        return cv, preds, summ
    cells = te.groupby(config(te))
    obs = cells[y].mean()
    for form in [c["form"] for c in cv if np.isfinite(c["cv_mae"])]:
        r = fit_any(form, tr, y)
        if r is None:
            continue
        rep = cells.head(1).set_index(config(cells.head(1)))
        boots = []
        for _ in range(P["n_boot_fit"]):
            b = fit_any(form, hier_resample(tr, ("env", "seed"), RNG), y)
            if b is not None:
                boots.append(b[1](rep))
        lo, hi = (np.percentile(boots, [2.5, 97.5], 0) if len(boots) > 1 else (np.full(len(rep), np.nan),) * 2)
        pr = r[1](rep)
        for i, k in enumerate(rep.index):
            preds.append(dict(form=form, chosen=form == chosen, config=k, level=level_of(rep.loc[k], tr), pred=pr[i],
                              lo=lo[i], hi=hi[i], obs=obs[k], n_seeds=int(cells.size()[k]), boot_ok=len(boots)))
        summ.append(dict(model=form, chosen=form == chosen, **predictive(obs[rep.index], pr, lo, hi, tr[y].mean())))
    # baselines (§36): constant = training mean; validation-loss regression (a model property known before the policy)
    summ.append(dict(model="baseline_constant", chosen=False,
                     **predictive(obs, np.full(len(obs), tr[y].mean()), train_mean=tr[y].mean())))
    v = tr[["val_loss", y]].dropna()
    if len(v) > 2 and v.val_loss.nunique() > 1:
        b, a = np.polyfit(v.val_loss, v[y], 1)
        summ.append(dict(model="baseline_validation_loss", chosen=False,
                         **predictive(obs, a + b * cells.val_loss.mean().to_numpy(), train_mean=tr[y].mean())))
    return cv, preds, summ


def exponents(g: pd.DataFrame, y: str) -> list[dict]:
    """power_c exponent in N (and P) with a hierarchical-bootstrap CI, training runs only."""
    tr, rows = g[~g.held_out & g[y].notna()], []
    for v in ("N", "P"):
        if tr[v].nunique() < 4:
            continue
        r = fit_1d(v, tr, y, "power_c")
        if r is None:
            continue
        boots = [b[0][1] for b in (fit_1d(v, hier_resample(tr, ("env", "seed"), RNG), y, "power_c")
                                   for _ in range(P["n_boot_fit"])) if b is not None]
        lo, hi = np.percentile(boots, [2.5, 97.5]) if len(boots) > 1 else (np.nan, np.nan)
        rows.append(dict(var=v, exponent=r[0][1], lo=lo, hi=hi, n_boot_ok=len(boots), n_train=len(tr)))
    return rows


# ------------------------------------------------------------------ checkpoint-level forms, optimisation extrapolation
def curve_forms(ck: pd.DataFrame) -> list[dict]:
    """ΔG(d), decomposition and horizon forms pooled over training runs; scored on held-out runs when there are any."""
    tr, te, rows = ck[~ck.held_out], ck[ck.held_out], []
    plan = [(f, "gap_increase") for f in D_GROWTH_FORMS + ("dG_N",) + H_FORMS] + [(f, "improve_true") for f in DECOMP_FORMS]
    for form, y in plan:
        var = [v for v in JOINT[form][0] if v != "d"]
        if any(tr[v].nunique() < 2 for v in var):
            continue                                            # a variable that does not vary is not identified
        r = fit_joint(form, tr.rename(columns={"d_true": "d"}), y)
        if r is None:
            rows.append(dict(form=form, response=y, ok=False))
            continue
        ins = predictive(tr[y], r[1](tr.rename(columns={"d_true": "d"})))
        out = predictive(te[y], r[1](te.rename(columns={"d_true": "d"})), train_mean=tr[y].mean()) if len(te) else {}
        rows.append(dict(form=form, response=y, ok=True, params=json.dumps([float(x) for x in r[0]]),
                         **{f"in_{k}": v for k, v in ins.items()}, **{f"heldout_{k}": v for k, v in out.items()}))
    return rows


def level4(ck: pd.DataFrame) -> list[dict]:
    """Optimisation extrapolation: each run's d-forms fitted on its first fit_frac of checkpoints, scored on the rest."""
    rows = []
    for run, c in ck.groupby("run"):
        if len(c) >= 6:
            rows += [dict(run=run, **r) for r in extrapolate_run(c.reset_index(drop=True), P["fit_frac"])]
    return rows


# ------------------------------------------------------------------ level 6: architecture generalisation
def _shared(tr: pd.DataFrame, y: str, archs: list[str]):
    """c_arch + a_arch (N/X0)^-alpha with ONE alpha shared across architectures."""
    k = {a: i for i, a in enumerate(archs)}
    f = lambda X, al, *ca: np.array(ca[0::2])[X[1].astype(int)] + np.array(ca[1::2])[X[1].astype(int)] * (X[0] / X0) ** -al
    X = np.vstack([tr.N.to_numpy(float), tr.arch.map(k).to_numpy(float)])
    try:
        p, _ = curve_fit(f, X, tr[y].to_numpy(float), p0=[0.5] + [0.0, 1.0] * len(archs), maxfev=20000)
    except (RuntimeError, ValueError):
        return None
    return lambda d: f(np.vstack([d.N.to_numpy(float), d.arch.map(k).to_numpy(float)]), *p)


def level6(R: pd.DataFrame, y: str) -> list[dict]:
    rows = []
    for env, g in R[R[y].notna()].groupby("env"):
        archs = sorted(g.arch.unique())
        if len(archs) < 2:
            continue
        sh = _shared(g[~g.held_out], y, archs)
        for a in archs:
            tgt = g[g.arch == a]
            test = tgt[tgt.held_out] if tgt.held_out.any() else tgt
            zs = fit_joint("N_only", g[(g.arch != a) & ~g.held_out], y)
            sp = fit_joint("N_only", tgt[~tgt.held_out], y)
            for name, fn in (("zero_shot (other architectures only)", zs and zs[1]),
                             ("shared_exponent (arch-specific coefficients)", sh),
                             ("architecture_specific", sp and sp[1] if tgt.held_out.any() else None)):
                if fn is not None:
                    rows.append(dict(env=env, arch=a, model=name, test="held-out runs" if tgt.held_out.any() else
                                     "all runs (no held-out runs)", **predictive(test[y], fn(test))))
    return rows


# ------------------------------------------------------------------ normalisation and collapse
def reference(out: Path) -> None:
    """J_ref per env = mean over seeds of the FINAL evaluation of the true-simulator SAC runs (an independently trained
    reference policy, not an optimum; the retrospective best checkpoint is deliberately not used)."""
    rows = []
    for f in Path("results/baselines").rglob("metrics.csv"):
        if (f.parent / "done").exists():
            c = yaml.safe_load((f.parent / "config.yaml").read_text())
            rows.append(dict(env=c["env_id"], seed=c["seed"], J_final=pd.read_csv(f).true_return.iloc[-1]))
    t = pd.DataFrame(rows, columns=["env", "seed", "J_final"])
    t.groupby("env").J_final.agg(J_ref="mean", n_seeds="count").reset_index().to_csv(out / "reference.csv", index=False)
    print(t.groupby("env").J_final.mean())


def normalized(R: pd.DataFrame, out: Path) -> pd.DataFrame:
    ref = pd.read_csv(out / "reference.csv").set_index("env").J_ref if (out / "reference.csv").exists() else pd.Series()
    J_ref = R.ceiling.where(R.ceiling.notna(), R.env_id.map(ref))          # env = source/env_id: one group per source
    n = R[["run", "env", "arch", "N", "P", "H", "seed", "held_out"]].assign(J_ref=J_ref, J_ref_source=np.where(
        R.ceiling.notna(), "ceiling (optimum or reward bound)", np.where(J_ref.notna(), "SAC reference", "none")))
    for y in ("peak_improve", "eps_obs", "max_gap_increase", "drawdown"):
        n[f"{y}_norm"], n["valid"] = normalize(R.J0_true + R[y], R.J0_true, J_ref)
    return n


def collapse(ck: pd.DataFrame) -> list[dict]:
    """Predictive collapse N^alpha ΔG(d) with alpha from TRAINING runs (dG_N fit), scored on training and held-out
    runs; descriptive peak-normalised improvement (uses each run's own peak: descriptive only)."""
    rows = []
    for (env, arch), c in ck.groupby(["env", "arch"]):
        tr = c[~c.held_out]
        if tr.N.nunique() < 2:
            continue
        r = fit_joint("dG_N", tr.rename(columns={"d_true": "d"}), "gap_increase")
        al = r[0][2] if r is not None else np.nan
        for part, s in (("training", c[~c.held_out]), ("held-out", c[c.held_out])):
            if s.empty:
                continue
            rows.append(dict(env=env, arch=arch, runs=part, alpha=al, kind="predictive N^alpha ΔG(d)",
                             raw_score=collapse_score(s.d_true, s.gap_increase, s.N),
                             collapsed_score=collapse_score(s.d_true, (s.N / X0) ** al * s.gap_increase, s.N)))
        den = (c.J_peak - c.J0_true).where(lambda x: x > 0)
        rows.append(dict(env=env, arch=arch, runs="all", kind="descriptive ΔJ_T/(J_peak - J_0)",
                         raw_score=collapse_score(c.d_true, c.improve_true, c.N),
                         collapsed_score=collapse_score(c.d_true, c.improve_true / den, c.N)))
    return rows


# ------------------------------------------------------------------ commands
def fit(dirs: list[str], out: Path) -> None:
    R, C = load(dirs)
    R.to_csv(out / "runs_unified.csv", index=False)
    cv, pr, sm, ex = [], [], [], []
    for (env, arch), g in R.groupby(["env", "arch"]):
        for y in RESPONSES:
            tag = dict(env=env, arch=arch, response=y)
            c, p, s = heldout_group(g, y)
            cv += [tag | r for r in c]
            pr += [tag | r for r in p]
            sm += [tag | r for r in s]
            ex += [tag | r for r in exponents(g, y)]
            if y == "onset":
                sm.append(tag | dict(model="censoring", n=len(g), n_censored=int(g.onset.isna().sum())))
    for name, rows in (("cv_selection", cv), ("heldout_predictions", pr), ("predictive_summary", sm),
                       ("exponents", ex), ("curve_forms", sum((
                           [dict(env=e, arch=a, **r) for r in curve_forms(c)] for (e, a), c in C.groupby(["env", "arch"])),
                           [])), ("level4_optimization", level4(C)),
                       ("level6_architecture", sum((level6(R, y) for y in RESPONSES if y != "onset"), [])),
                       ("collapse", collapse(C))):
        pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)
        print(out / f"{name}.csv", len(rows))
    normalized(R, out).to_csv(out / "normalized.csv", index=False)
    (out / "inputs.json").write_text(json.dumps(dict(dirs=dirs, settings=P), indent=1, default=str))


def _read(out: Path, name: str) -> pd.DataFrame | None:
    f = out / f"{name}.csv"
    return pd.read_csv(f) if f.exists() and f.stat().st_size > 1 else None


def _save(fig, out: Path, name: str, note: str) -> None:
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300)
    (out / f"{name}.json").write_text(json.dumps(dict(note=note, inputs=str(out)), indent=1))
    plt.close(fig)
    print(out / f"{name}.png")


def _missing(ax, what: str) -> None:
    ax.text(0.5, 0.5, f"MISSING: {what}\n(run scripts/scaling.py fit first)", ha="center", va="center", fontsize=8,
            transform=ax.transAxes)
    ax.set_axis_off()


def plot(out: Path) -> None:
    R = _read(out, "runs_unified")
    groups = [] if R is None else sorted(R.groupby(["env", "arch"]).groups)
    # Fig 1: fundamental curves (true and imagined improvement vs d), one panel per (env, arch)
    fig, axs = plt.subplots(1, max(len(groups), 1), figsize=(3.4 * max(len(groups), 1), 3), squeeze=False)
    if R is None:
        _missing(axs[0, 0], "runs_unified.csv")
    for ax, (env, arch) in zip(axs[0], groups):
        g = R[(R.env == env) & (R.arch == arch)]
        ax.scatter(g.N, g.peak_improve, s=8, label="peak true improvement")
        ax.scatter(g.N, g.max_gap_increase, s=8, marker="x", label="max gap growth ΔG")
        ax.set(xscale="log", xlabel="N", title=f"{env} / {arch}")
    axs[0, 0].legend(fontsize=6)
    _save(fig, out, "fig1_overview", "observed per-run values; seeds shown individually")
    # Fig 2/3/5: responses vs N, P, H (observed seed points + training/held-out marked)
    for num, var, name in ((2, "N", "data"), (3, "P", "capacity"), (5, "H", "horizon")):
        fig, axs = plt.subplots(len(RESPONSES), max(len(groups), 1), figsize=(3.2 * max(len(groups), 1),
                                2.4 * len(RESPONSES)), squeeze=False)
        for j, (env, arch) in enumerate(groups):
            g = R[(R.env == env) & (R.arch == arch)]
            for i, y in enumerate(RESPONSES):
                ax = axs[i, j]
                if g[var].nunique() < 2:
                    _missing(ax, f"{var} does not vary for {env}/{arch}")
                    continue
                for ho, h in g.groupby("held_out"):
                    ax.scatter(h[var], h[y], s=6, c="tab:red" if ho else "tab:gray",
                               label="held-out" if ho else "training")
                m = g[~g.held_out].groupby(var)[y].mean()
                ax.plot(m.index, m.values, "k-", lw=1)
                ax.set(xscale="log", xlabel=var, ylabel=y, title=f"{env}/{arch}")
        if R is None:
            _missing(axs[0, 0], "runs_unified.csv")
        _save(fig, out, f"fig{num}_{name}_scaling",
              "points: runs (gray training, red held-out); line: training-seed mean")
    # Fig 4: optimisation scaling: fitted ΔG(d) forms (parameters from curve_forms.csv)
    cf, fig = _read(out, "curve_forms"), plt.figure(figsize=(4, 3))
    ax = fig.gca()
    if cf is None or cf.empty:
        _missing(ax, "curve_forms.csv")
    else:
        for _, r in cf[cf.ok & cf.form.isin(D_GROWTH_FORMS)].iterrows():
            d = np.linspace(0, 3, 100)
            ax.plot(d, JOINT[r.form][1](d[None], *json.loads(r.params)), label=f"{r.env}/{r.arch} {r.form}")
        ax.set(xlabel="d", ylabel="fitted gap growth ΔG(d)")
        ax.legend(fontsize=5)
    _save(fig, out, "fig4_optimization", "fitted candidate ΔG(d) curves on training runs (not ground truth)")
    # Fig 7: held-out predictions (chosen form) predicted vs observed
    hp, fig = _read(out, "heldout_predictions"), plt.figure(figsize=(4, 4))
    ax = fig.gca()
    if hp is None or hp.empty:
        _missing(ax, "heldout_predictions.csv (no held-out runs yet)")
    else:
        h = hp[hp.chosen]
        for k, (lv, g) in enumerate(h.groupby("level")):
            ax.errorbar(g.obs, g.pred, yerr=np.clip([g.pred - g.lo, g.hi - g.pred], 0, None), fmt="o", ms=3,
                        capsize=2, label=lv, color=f"C{k}")
        lim = [np.nanmin([h.obs, h.pred]), np.nanmax([h.obs, h.pred])]
        ax.plot(lim, lim, ":", c="gray")
        ax.set(xlabel="observed (held-out configuration mean)", ylabel="predicted (CV-chosen form)")
        ax.legend(fontsize=6)
    _save(fig, out, "fig7_heldout", "held-out configurations only; intervals: hierarchical bootstrap refits")
    # Fig 8: exponents with intervals per (env, arch)
    ex, fig = _read(out, "exponents"), plt.figure(figsize=(6, 3.5))
    ax = fig.gca()
    if ex is None or ex.empty:
        _missing(ax, "exponents.csv")
    else:
        ex["label"] = ex.env + "/" + ex.arch + " " + ex.response + " (" + ex["var"] + ")"
        ax.errorbar(ex.exponent, range(len(ex)), xerr=np.clip([ex.exponent - ex.lo, ex.hi - ex.exponent], 0, None),
                    fmt="o", capsize=2)
        ax.set(yticks=range(len(ex)), yticklabels=ex.label, xlabel="power_c exponent (95% hierarchical bootstrap)")
        ax.tick_params(axis="y", labelsize=5)
    _save(fig, out, "fig8_cross_architecture", "overlapping intervals do not establish a shared exponent; see "
          "level6_architecture.csv for held-out shared vs specific comparisons")
    # Fig 9: failure regimes: residuals of the chosen forms + censoring / non-exploiting counts
    fig, axs = plt.subplots(1, 2, figsize=(8, 3))
    if hp is None or hp.empty or R is None:
        _missing(axs[0], "heldout_predictions.csv")
    else:
        h = hp[hp.chosen]
        axs[0].scatter(range(len(h)), h.pred - h.obs, s=8)
        axs[0].axhline(0, c="gray", ls=":")
        axs[0].set(xlabel="held-out configuration", ylabel="residual (pred - obs)")
    if R is None:
        _missing(axs[1], "runs_unified.csv")
    else:
        t = R.groupby(["env", "arch"]).agg(no_exploitation=("eps_obs", lambda x: float((x <= 0).mean())),
                                           onset_censored=("onset", lambda x: float(x.isna().mean())))
        t.plot.bar(ax=axs[1], fontsize=6)
        axs[1].set(ylabel="share of runs")
    _save(fig, out, "fig9_failure_regimes", "non-exploiting runs are kept in every fit; censored onsets are counted")


def tables(out: Path) -> None:
    for name in ("predictive_summary", "exponents", "cv_selection", "level6_architecture", "collapse", "normalized",
                 "compute", "status"):
        t = _read(out, name)
        if t is not None:
            (out / f"{name}.tex").write_text(t.to_latex(index=False, float_format="%.4g", na_rep="--"))
            print(out / f"{name}.tex")
    rows = []
    for f in sorted(Path("configs").glob("*/base.yaml")):
        c = yaml.safe_load(f.read_text())
        rows.append(dict(config=str(f.parent.name), task=c.get("task"), env=c.get("env_id", c.get("map", "")),
                         arch=c.get("arch", c.get("size", "")), N=c.get("N"), P=c.get("P", ""), H=c.get("H", ""),
                         gamma=c.get("gamma"), budget=c.get("iters", c.get("updates", c.get("steps", c.get("ac_steps"))))))
    t = pd.DataFrame(rows)
    t.to_csv(out / "configurations.csv", index=False)
    (out / "configurations.tex").write_text(t.to_latex(index=False, na_rep="--"))


def compute(out: Path) -> None:
    rows = []
    for f in Path("results/runs").rglob("run.json"):
        j = json.loads(f.read_text())
        m = j.get("model", {}) if isinstance(j.get("model"), dict) else {}
        rows.append(dict(sweep=str(f.parent.parent), run=f.parent.name, total_s=j.get("total_s"),
                         wm_train_s=m.get("train_s"), policy_s=j.get("sac_s", j.get("ppo_s", j.get("optimise_s"))),
                         eval_s=j.get("eval_s", j.get("evaluate_s")), data_s=j.get("data_s", j.get("setup_s")),
                         synthetic_per_s=j.get("synthetic_per_s"), peak_gpu_mb=j.get("peak_gpu_mb"),
                         params=m.get("params_member", m.get("params"))))
    t = pd.DataFrame(rows)
    t.to_csv(out / "compute_runs.csv", index=False)
    if len(t):
        t.groupby("sweep").agg(n_runs=("run", "count"), **{f"{c}_{a}": (c, a) for c in ("total_s", "wm_train_s",
                               "policy_s", "eval_s") for a in ("mean", "sum")}, peak_gpu_mb=("peak_gpu_mb", "max")) \
            .reset_index().to_csv(out / "compute.csv", index=False)
    print(out / "compute.csv", "(measured values only; nothing is estimated)")


def status(out: Path) -> None:
    rows = []
    for f in sorted(Path("configs").glob("*/*.yaml")):
        try:
            runs = expand(f)
        except (ValueError, KeyError, TypeError, OSError, AttributeError):
            continue                                            # base configs and non-sweep files
        st = [state(d) for d, _ in runs]
        rows.append(dict(sweep=str(f), runs=len(st), **{k: st.count(k) for k in ("done", "failed", "started", "todo")}))
    pd.DataFrame(rows).to_csv(out / "status.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("fit", "reference", "plot", "tables", "compute", "status"))
    p.add_argument("dirs", nargs="*")
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.command == "fit":
        return fit(a.dirs, a.out)
    globals()[a.command](a.out)


if __name__ == "__main__":
    main()
