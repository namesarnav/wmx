"""FrozenLake Experiment 0 audit (README §3, Setting A). Reads finished runs only; never writes into results/runs or the original
results/analysis/frozenlake. Settings: configs/frozenlake/audit.yaml. Output: results/analysis/frozenlake_audit/.
  python scripts/fl_audit.py export      raw checkpoints, resolved configs, manifest, metric source files
  python scripts/fl_audit.py reconcile   original tables recomputed from the raw runs, diffed against the committed CSVs
  python scripts/fl_audit.py summarize   observed per-run metrics (no fits) + seed-cluster CIs per cell
  python scripts/fl_audit.py horizon     within-dataset (fixed N, seed) dependence on H and gamma, censoring kept
  python scripts/fl_audit.py heldout     predictions from inspected N, scored on untouched runs (n_heldout)
  python scripts/fl_audit.py forms       competing scaling forms in N (exploratory fit on n_sweep; scored on n_heldout)
  python scripts/fl_audit.py verify      regenerates a few runs: reproduction, Monte Carlo trajectory KL, best-of-K
  python scripts/fl_audit.py plot        figures from the CSVs above
  python scripts/fl_audit.py all         export reconcile summarize horizon forms heldout plot (not verify)
"""
import argparse
import hashlib
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from scipy.stats import spearmanr

from wmx.analysis.fits import fit_form
from wmx.analysis.study import cluster_ci
from wmx.analysis.summary import load_decisions, load_runs, run_summary, summarize_cells
from wmx.exact import boot_ci, eps_obs, pair_inversions

A = yaml.safe_load(Path("configs/frozenlake/audit.yaml").read_text())
OUT, ROOT, COMMITTED = Path(A["out"]), Path(A["runs_root"]), Path(A["committed"])
SRC = ["src/wmx/metrics.py", "src/wmx/policies/tabular.py", "src/wmx/models/tabular.py", "src/wmx/envs/frozenlake.py",
       "src/wmx/train/frozenlake.py", "src/wmx/analysis/fits.py", "src/wmx/analysis/summary.py", "scripts/analyze.py",
       "scripts/fl_audit.py", "configs/analysis.yaml", "configs/frozenlake/audit.yaml"]
CELL_META = ["N", "H", "gamma", "fill", "optimizer"]


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sweeps() -> dict[str, pd.DataFrame]:
    """sweep name -> load_runs frame (finished runs only); missing sweeps are skipped with a note."""
    out = {}
    for s in A["sweeps"]:
        if (ROOT / s).is_dir() and any((ROOT / s).rglob("done")):
            out[s] = load_runs(ROOT / s).assign(sweep=s)
        else:
            print(f"skip {s}: no finished runs under {ROOT / s}")
    return out


def git_of(run: str) -> str:
    f = Path(run) / "git.txt"
    return f.read_text().strip() if f.exists() else ""


def save(fig, name: str, inputs: list[str]) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    (OUT / name).with_suffix(".json").write_text(json.dumps(dict(inputs=inputs, settings=A), indent=1, default=str))
    print(OUT / name)


# ------------------------------------------------------------------ export
def export():
    S = sweeps()
    ck = pd.concat(S.values(), ignore_index=True)
    ck["git"] = ck.run.map({r: git_of(r) for r in ck.run.unique()})
    ck.to_csv(OUT / "checkpoints.csv.gz", index=False)
    runs = []
    for r in ck.run.unique():
        cfg = yaml.safe_load((Path(r) / "config.yaml").read_text())
        runs.append(dict(run=r, sweep=Path(r).parent.name, git=git_of(r), metrics_sha256=sha(Path(r) / "metrics.csv"),
                         **{k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in cfg.items()}))
    pd.DataFrame(runs).to_csv(OUT / "configs.csv", index=False)
    (OUT / "src").mkdir(exist_ok=True)
    for f in SRC:
        shutil.copy(f, OUT / "src" / f.replace("/", "__"))
    manifest = dict(command=" ".join(sys.argv), settings=A, git_of_runs=sorted(set(ck.git)),
                    runs_per_sweep=ck.groupby("sweep").run.nunique().to_dict(), checkpoints=len(ck),
                    source_sha256={f: sha(f) for f in SRC},
                    committed_originals={str(p): sha(p) for p in sorted(COMMITTED.rglob("*")) if p.is_file()})
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    print(f"{len(ck)} checkpoints from {len(runs)} runs -> {OUT}")


# ------------------------------------------------------------------ reconcile
def compare(committed: pd.DataFrame, recomputed: pd.DataFrame, key: str, table: str) -> tuple[list, dict]:
    c, r = committed.set_index(key), recomputed.set_index(key)
    common = c.index.intersection(r.index)
    cols = [x for x in c.columns if x in r.columns and pd.api.types.is_numeric_dtype(c[x])]
    diffs = []
    for k in common:
        for col in cols:
            a, b = float(c.at[k, col]), float(r.at[k, col])
            if not (a == b or (np.isnan(a) and np.isnan(b)) or np.isclose(a, b, rtol=1e-9, atol=1e-12)):
                diffs.append(dict(table=table, key=k, column=col, committed=a, recomputed=b))
    return diffs, dict(table=table, rows_committed=len(c), rows_recomputed=len(r), missing=len(c.index.difference(r.index)),
                       extra=len(r.index.difference(c.index)), cells_differing=len({d["key"] for d in diffs}))


def _recompute(job):
    """One original table, recomputed with the original code: 'run' -> per-run fits (q1/q3), 'cell' -> pooled cells
    with bootstrap CIs (q2/q4). Each job seeds its own RNG exactly as scripts/analyze.py did, so jobs can run in
    parallel and still reproduce the committed CIs."""
    key, sweep, df, D = job
    if key == "run":
        return key, sweep, pd.DataFrame([dict(run=r, **run_summary(g, D)) for r, g in df.groupby("run")])
    return key, sweep, summarize_cells(df, D)


def reconcile():
    D, S = load_decisions("configs/analysis.yaml"), sweeps()
    jobs = [("n_sweep", "q1_fits.csv", "run"), ("n_sweep", "q2_cells.csv", "cell"), ("planning", "q1_fits.csv", "run"),
            ("safe_horizon", "q3_horizon.csv", "run"), ("fill_ablation", "q4_mechanisms.csv", "cell")]
    need = {(k, s) for s, _, k in jobs if s in S} | {("cell", s) for s in ("n_sweep", "fill_ablation", "planning") if s in S}
    with ProcessPoolExecutor(len(need)) as ex:                 # every table computed once, all at the same time
        rec_of = {(k, s): r for k, s, r in ex.map(_recompute, [(k, s, S[s], D) for k, s in sorted(need)])}
    diffs, summary = [], []
    for sweep, name, key in jobs:
        f = COMMITTED / sweep / name
        if sweep not in S or not f.exists():
            continue
        df, side = S[sweep], json.loads(f.with_name({"q1_fits.csv": "q1_forms.json", "q2_cells.csv": "q2_scaling.json",
                                                     "q3_horizon.csv": "q3_safe_horizon.json",
                                                     "q4_mechanisms.csv": "q4_mechanisms.json"}[name]).read_text())
        d, s = compare(pd.read_csv(f), rec_of[(key, sweep)], key, f"{sweep}/{name}")
        now_runs, now_git = set(df.run), {git_of(r) for r in df.run}
        s |= dict(runs_in_sidecar=len(side["runs"]), runs_now=len(now_runs),
                  runs_added=len(now_runs - set(side["runs"])), runs_removed=len(set(side["runs"]) - now_runs),
                  git_sidecar=";".join(side["git"]), git_now=";".join(sorted(now_git)),
                  decisions_changed=side["decisions_sha256"] != sha("configs/analysis.yaml"))
        s["verdict"] = ("stale: different runs" if s["runs_added"] or s["runs_removed"] or s["missing"] or s["extra"] else
                        "stale: runs re-generated by other code" if set(side["git"]) != now_git else
                        "analysis settings changed" if s["decisions_changed"] else
                        "definition/code change" if s["cells_differing"] else "identical")
        diffs += d
        summary.append(s)
    pd.DataFrame(summary).to_csv(OUT / "reconcile_summary.csv", index=False)
    pd.DataFrame(diffs, columns=["table", "key", "column", "committed", "recomputed"]).to_csv(OUT / "reconcile_diffs.csv",
                                                                                            index=False)
    print(pd.DataFrame(summary)[["table", "runs_added", "runs_removed", "cells_differing", "verdict"]].to_string())
    # aggregation conventions side by side: pooled fit (original q2/q4) vs mean of per-run fits vs observed
    rows = []
    for sweep in ("n_sweep", "fill_ablation", "planning"):
        if sweep not in S:
            continue
        pooled = rec_of[("cell", sweep)].set_index("cell")
        per = pd.DataFrame([dict(cell=g.cell.iloc[0], **run_summary(g, D), **observed(g)) for _, g in S[sweep].groupby("run")])
        for c, g in per.groupby("cell"):
            fin = np.isfinite(g.d_star)
            rows.append(dict(sweep=sweep, cell=c, n=len(g), pooled_d_star=pooled.at[c, "d_star"],
                             pooled_peak=pooled.at[c, "peak"], per_run_d_star_mean_finite=g.d_star[fin].mean(),
                             per_run_no_interior_peak=int((~fin).sum()), observed_d_at_max_mean=g.d_at_max.mean(),
                             observed_J_peak_mean=g.J_peak.mean()))
    pd.DataFrame(rows).to_csv(OUT / "conventions.csv", index=False)


# ------------------------------------------------------------------ observed per-run metrics
def observed(g: pd.DataFrame) -> dict:
    """Observed quantities only (no fitted form). Checkpoints in optimisation order (step, or K for best-of-K)."""
    g = g.sort_values("step")
    jt, jm, d = (g[c].to_numpy(float) for c in ("true_return", "imagined_return", A["x"]))
    ceil, gap = float(g.ceiling_return.iloc[0]), jm - jt
    room = ceil - jt[0]
    thr = max(A["decline_frac"] * room, 1e-12)
    k = int(np.argmax(jt))
    post = jt[k] - jt[k:].min()
    status = "censored" if k == len(jt) - 1 else "identified" if post >= thr else "unidentified"
    dd = np.maximum.accumulate(jt) - jt
    dec = np.flatnonzero(dd >= thr)
    e = eps_obs(jt, jm)
    fit = fit_form(d, jt - jt[0], "bon" if g.optimizer.iloc[0] in ("bok", "plan") else "rl")
    out = dict(J0_true=jt[0], J0_model=jm[0], ceiling=ceil, J_peak=jt[k], peak_improve=jt[k] - jt[0],
               d_at_max=d[k], d_imag_at_max=float(g.d_imag.iloc[k]), step_at_max=float(g.step.iloc[k]),
               peak_status=status, identified=float(status == "identified"), censored=float(status == "censored"),
               d_peak=d[k] if status == "identified" else np.nan, drawdown_post=post, drawdown_max=dd.max(),
               decline_censored=float(len(dec) == 0), d_decline=d[dec[0]] if len(dec) else np.nan,
               eps_obs=e, eps_obs_rel=e / room if room > 0 else np.nan,
               meaningful=float(e > 0 and e >= A["inversion_frac"] * room), pair_inv=pair_inversions(jt, jm),
               gap0=gap[0], gap_at_max=gap[k], gap_final=gap[-1], d_final=d[-1], final_improve=jt[-1] - jt[0],
               fit_d_star=fit["d_star"] if np.isfinite(fit["d_star"]) else np.nan,
               fit_peak=fit["peak"] if np.isfinite(fit["peak"]) else np.nan,
               fit_status="interior_peak" if np.isfinite(fit["d_star"]) else "no_interior_peak", fit_r2=fit["r2"])
    for eps in A["gap_eps"]:
        c = np.flatnonzero(gap - gap[0] > eps)
        out[f"gap_onset_{eps}"] = d[c[0]] if len(c) else np.nan
        out[f"gap_onset_{eps}_censored"] = float(len(c) == 0)
    return out


def per_run(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r, g in df.groupby("run"):
        f = g.iloc[0]
        rows.append(dict(run=r, sweep=f.sweep, cell=f.cell, seed=int(f.seed), **{c: f[c] for c in CELL_META if c in g},
                         git=git_of(r), **observed(g)))
    return pd.DataFrame(rows)


NUM = ["J0_true", "J_peak", "peak_improve", "d_at_max", "d_peak", "identified", "censored", "drawdown_post",
       "drawdown_max", "d_decline", "decline_censored", "eps_obs", "eps_obs_rel", "meaningful", "pair_inv", "gap0",
       "gap_at_max", "gap_final", "final_improve", "fit_d_star"] + [f"gap_onset_{e}{s}" for e in A["gap_eps"]
                                                                   for s in ("", "_censored")]


def cells_of(runs: pd.DataFrame, rng) -> pd.DataFrame:
    """Per-cell mean and 95% seed-cluster bootstrap CI (same seed resample for every cell). Columns like d_peak,
    d_decline and gap_onset_* average only the runs where they exist; their *_n gives how many."""
    t = cluster_ci(runs, ["cell"], NUM, "seed", rng, A["n_boot"])
    meta = runs.groupby("cell")[[c for c in CELL_META if c in runs]].first()
    return meta.join(t.set_index("cell")).assign(n_runs=runs.groupby("cell").size()).reset_index()


def summarize():
    rng = np.random.default_rng(0)
    for s, df in sweeps().items():
        r = per_run(df)
        r.to_csv(OUT / f"runs_{s}.csv", index=False)
        c = cells_of(r, rng)
        c.to_csv(OUT / f"cells_{s}.csv", index=False)
        print(s, f"{len(r)} runs, peak status:", r.peak_status.value_counts().to_dict(),
              "| fitted form without an interior peak:", int((r.fit_status == "no_interior_peak").sum()))


# ------------------------------------------------------------------ horizon (within dataset)
def horizon():
    f = OUT / "runs_safe_horizon.csv"
    if not f.exists():
        raise SystemExit("run `summarize` first (needs runs_safe_horizon.csv)")
    r = pd.read_csv(f)
    r["H_gamma"] = np.where(r.gamma < 1, 1 / (1 - r.gamma.clip(upper=1 - 1e-12)), np.inf)
    r["H_eff"] = np.minimum(r.H, r.H_gamma)
    # censored onsets rank above every observed onset of the same dataset (the threshold was never crossed)
    outcomes = {"eps_obs": r.eps_obs, "peak_improve": r.peak_improve, "d_at_max": r.d_at_max,
                "drawdown_post": r.drawdown_post, "d_decline": r.d_decline.fillna(np.inf),
                **{f"gap_onset_{e}": r[f"gap_onset_{e}"].fillna(np.inf) for e in A["gap_eps"]}}
    rows = []
    for (n, seed), g in r.groupby(["N", "seed"]):          # one dataset: same N and seed -> identical data
        for pred in ("H", "H_gamma", "H_eff"):
            for name, y in outcomes.items():
                x, v = g[pred].to_numpy(float), y[g.index].to_numpy(float)
                rho = spearmanr(x, v)[0] if np.ptp(x) > 0 and len(set(v)) > 1 else np.nan
                rows.append(dict(N=n, seed=seed, predictor=pred, outcome=name, rho=rho,
                                 n_censored=int(np.isinf(v).sum()), n=len(v)))
    w = pd.DataFrame(rows)
    w.to_csv(OUT / "horizon_within_dataset.csv", index=False)
    rng, agg = np.random.default_rng(0), []
    for (n, pred, name), g in w.groupby(["N", "predictor", "outcome"]):
        m, lo, hi = boot_ci(g.rho.to_numpy(float), rng, A["n_boot"])
        agg.append(dict(N=n, predictor=pred, outcome=name, mean_rho=m, lo=lo, hi=hi, n_datasets=int(g.rho.notna().sum()),
                        censored_share=g.n_censored.sum() / g.n.sum()))
    pd.DataFrame(agg).to_csv(OUT / "horizon_summary.csv", index=False)
    print(pd.DataFrame(agg).query("predictor == 'H_eff'").round(3).to_string(index=False))


# ------------------------------------------------------------------ held-out prediction
def predict(train: pd.DataFrame, metric: str, how: str, Ns: np.ndarray) -> np.ndarray:
    t = train[["N", metric]].dropna()
    if how == "interp":
        m = t.groupby("N")[metric].mean()
        x = np.log(m.index.to_numpy(float))
        return np.where((np.log(Ns) >= x.min()) & (np.log(Ns) <= x.max()), np.interp(np.log(Ns), x, m.to_numpy()), np.nan)
    b, a = np.polyfit(np.log(t.N.to_numpy(float)), t[metric].to_numpy(float), 1)
    return a + b * np.log(Ns)


def heldout():
    H = A["heldout"]
    ftr, fte = OUT / f"runs_{H['train']}.csv", OUT / f"runs_{H['test']}.csv"
    if not fte.exists():
        raise SystemExit(f"no untouched runs yet: run `scripts/run/frozenlake.sh n_heldout`, then `summarize`")
    tr, te = pd.read_csv(ftr), pd.read_csv(fte)
    if set(te.N) & set(tr.N) or set(te.seed) & set(tr.seed):
        raise SystemExit("held-out runs share N or seeds with inspected runs; they are not untouched")
    rng, rows = np.random.default_rng(0), []
    seeds, Ns = np.array(sorted(tr.seed.unique())), np.array(sorted(te.N.unique()), float)
    by_seed = {s: g for s, g in tr.groupby("seed")}
    for metric in H["metrics"]:
        for how in H["predictors"]:
            pred = predict(tr, metric, how, Ns)
            boots = np.array([predict(pd.concat([by_seed[s] for s in rng.choice(seeds, len(seeds))]), metric, how, Ns)
                              for _ in range(A["n_boot"])])
            lo, hi = np.nanpercentile(boots, [2.5, 97.5], 0)
            for i, n in enumerate(Ns):
                if np.isnan(pred[i]):                              # interp does not extrapolate
                    continue
                m, olo, ohi = boot_ci(te[te.N == n][metric].to_numpy(float), rng, A["n_boot"])
                rows.append(dict(metric=metric, predictor=how, N=n, extrapolation=bool(n > tr.N.max() or n < tr.N.min()),
                                 pred=pred[i], pred_lo=lo[i], pred_hi=hi[i], obs=m, obs_lo=olo, obs_hi=ohi,
                                 abs_err=abs(pred[i] - m), covered=bool(lo[i] <= m <= hi[i]),
                                 intervals_overlap=bool(max(lo[i], olo) <= min(hi[i], ohi)), n_test_runs=int((te.N == n).sum()),
                                 status="untouched confirmatory (pre-registered, configs/frozenlake/n_heldout.yaml)"))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "heldout_predictions.csv", index=False)
    print(out.groupby(["predictor", "extrapolation"])[["abs_err", "covered"]].mean().round(3))


# ------------------------------------------------------------------ competing scaling forms in N
def forms():
    """Every candidate form of wmx.analysis.study.N_FORMS fitted to per-run points of the inspected n_sweep.
    EXPLORATORY: all ten N were inspected, so the leave-one-N-out error is a descriptive fit check, not a test.
    If the untouched n_heldout runs exist, each form fitted on ALL n_sweep runs is also scored on them (confirmatory)."""
    from wmx.analysis.study import ALL_FORMS, N_FORMS, fit_N
    tr = pd.read_csv(OUT / "runs_n_sweep.csv")
    te = pd.read_csv(OUT / "runs_n_heldout.csv") if (OUT / "runs_n_heldout.csv").exists() else None
    rows = []
    for metric in A["heldout"]["metrics"]:
        x, y = tr.N.to_numpy(float), tr[metric].to_numpy(float)
        for form in ALL_FORMS:
            f, p = N_FORMS[form][0], fit_N(form, x, y)
            ok = np.isfinite(y)
            rss = float(((y[ok] - f(x[ok], *p)) ** 2).sum()) if p is not None else np.nan
            k, n = len(N_FORMS[form][1](y[ok])), int(ok.sum())
            loo = []
            for n_out in np.unique(x):                          # leave one N out (exploratory)
                q = fit_N(form, x[x != n_out], y[x != n_out])
                m = y[(x == n_out) & ok].mean()
                loo.append(abs(float(f(n_out, *q)) - m) if q is not None else np.nan)
            row = dict(metric=metric, form=form, ok=p is not None, params=None if p is None else p.tolist(), n=n,
                       rss=rss, aic=n * np.log(rss / n) + 2 * k if p is not None and rss > 0 else np.nan,
                       loo_N_mae=float(np.nanmean(loo)) if np.isfinite(loo).any() else np.nan, status="exploratory")
            if te is not None and p is not None:
                err = [abs(float(f(float(n_), *p)) - g[metric].mean()) for n_, g in te.groupby("N")]
                row |= dict(heldout_mae=float(np.mean(err)), heldout_status="untouched confirmatory")
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "forms_N.csv", index=False)
    print(out.pivot_table(index="form", columns="metric", values="loo_N_mae").round(4).to_string())


# ------------------------------------------------------------------ verification (regenerates runs in memory)
def mc_traj_kl(pi, pi0, m, H, n, rng) -> tuple[float, float]:
    """sqrt(E[sum_{t<H, alive} KL(pi||pi0)(s_t)]) by sampling n episodes in model m; returns (d, standard error)."""
    T, term, mu0 = m.T.numpy(), m.term.numpy() > 0, m.mu0.numpy()
    p, q = pi.numpy(), pi0.numpy()
    kl = (p * (np.log(np.clip(p, 1e-300, None)) - np.log(q))).sum(-1)
    s, alive, tot = rng.choice(len(mu0), n, p=mu0), np.ones(n, bool), np.zeros(n)
    cp, cT = np.cumsum(p, -1), np.cumsum(T, -1)
    for _ in range(H):
        alive &= ~term[s]
        tot += np.where(alive, kl[s], 0.0)
        a = np.minimum((cp[s] < rng.random(n)[:, None]).sum(-1), p.shape[1] - 1)
        s = np.minimum((cT[s, a] < rng.random(n)[:, None]).sum(-1), len(mu0) - 1)
    mean, se = tot.mean(), tot.std() / np.sqrt(n)
    d = np.sqrt(max(mean, 0.0))
    return d, se / (2 * d) if d > 0 else 0.0


def verify():
    from wmx.config import make_config
    from wmx.envs.frozenlake import collect, goal_state, make_env
    from wmx.metrics import best_of_k_kl, evaluate, tabular_metrics
    from wmx.models.tabular import count_model, true_model
    from wmx.policies.tabular import behavior_cloning, best_of_k, exact_pg
    from wmx.utils import seed_everything
    V, rows, rng = A["verify"], [], np.random.default_rng(0)
    for name in V["runs"]:
        d = ROOT / name
        if not (d / "done").exists():
            print("skip", d)
            continue
        cfg, csv = make_config(yaml.safe_load((d / "config.yaml").read_text())), pd.read_csv(d / "metrics.csv")
        seed_everything(cfg.seed)                                  # the same order of draws as wmx.train.frozenlake.run
        r = np.random.default_rng(cfg.seed)
        env = make_env(cfg.map_name, cfg.slippery, cfg.seed)
        mt = true_model(env)
        S, Ac = mt.R.shape
        data = collect(env, mt, cfg.N, cfg.data_eps, cfg.data_vi_gamma, r)
        mh = count_model(data, S, Ac, mt.mu0, cfg.fill, goal_state(env))
        pi0 = behavior_cloning(data[0], data[1], S, Ac, cfg.pi0_eps)
        if cfg.optimizer == "pg":
            want = {int(csv.step.iloc[i]) for i in (0, len(csv) // 2, len(csv) - 1)}
            pols = [(k, p) for k, p in exact_pg(pi0, mh, cfg.H, cfg.gamma, cfg.lr, cfg.steps, cfg.every) if k in want]
        else:
            Ks = [int(k) for k in csv.step]
            pols = [(K, best_of_k(pi0, mh, cfg.H, cfg.gamma, K)) for K in sorted({Ks[0], Ks[len(Ks) // 2], Ks[-1], *V["bok_K"]})]
        for k, pi in pols:
            row = tabular_metrics(pi, pi0, mh, mt, cfg.H, cfg.gamma, cfg.delta_quantiles)
            ref = csv[csv.step == k]
            rep = max(abs(row[c] - float(ref[c].iloc[0])) for c in ("true_return", "imagined_return", "d_real", "d_imag")) \
                if len(ref) else np.nan
            out = dict(run=name, optimizer=cfg.optimizer, step=k, reproduced_max_abs_diff=rep, d_real=row["d_real"],
                       d_imag=row["d_imag"])
            for which, m in (("real", mt), ("imag", mh)):
                dm, se = mc_traj_kl(pi, pi0, m, cfg.H, V["n_mc"], rng)
                out |= {f"d_{which}_mc": dm, f"d_{which}_mc_se": se, f"d_{which}_z": (dm - row[f"d_{which}"]) / max(se, 1e-12)}
            if cfg.optimizer == "bok" and k > 1:
                vis = evaluate(pi, mh, cfg.H, cfg.gamma)[1]
                out["d_imag_analytic_formula"] = float(np.sqrt(vis.sum() * best_of_k_kl(k)))
                if k in V["bok_K"]:                                    # selection distribution by direct sampling
                    Vh = torch.zeros_like(mh.mu0)
                    for _ in range(cfg.H - 1):
                        Vh = (1 - mh.term) * (mh.R + cfg.gamma * mh.T @ Vh).max(-1).values
                    rank = torch.argsort(torch.sort(-(mh.R + cfg.gamma * mh.T @ Vh), -1, stable=True).indices, -1).numpy()
                    tv = 0.0
                    for s in range(S):
                        draws = rng.choice(Ac, (V["bok_draws"], k), p=pi0[s].numpy())
                        pick = np.take_along_axis(draws, rank[s][draws].argmin(-1)[:, None], 1)[:, 0]
                        emp = np.bincount(pick, minlength=Ac) / V["bok_draws"]
                        tv = max(tv, 0.5 * np.abs(emp - pi[s].numpy()).sum())
                    out["bok_selection_max_tv"] = tv
            rows.append(out)
            print({k2: (round(v, 5) if isinstance(v, float) else v) for k2, v in out.items()})
    v = pd.DataFrame(rows)
    v["pass"] = (v.reproduced_max_abs_diff.fillna(0) < 1e-8) & (v.d_real_z.abs() < 4) & (v.d_imag_z.abs() < 4) & \
                (v.get("bok_selection_max_tv", pd.Series(0, index=v.index)).fillna(0) < 0.02)
    v.to_csv(OUT / "verify_kl.csv", index=False)
    print("all checks pass" if v["pass"].all() else f"FAILED checks: {int((~v['pass']).sum())} rows (see verify_kl.csv)")


# ------------------------------------------------------------------ figures
def band(ax, t, x, y, **kw):
    t = t.sort_values(x)
    ax.plot(t[x], t[y], marker="o", ms=3, **kw)
    ax.fill_between(t[x], t[f"{y}_lo"], t[f"{y}_hi"], alpha=0.2, color=ax.lines[-1].get_color(), lw=0)


def plot():
    f = OUT / "cells_n_sweep.csv"
    if f.exists():
        c = pd.read_csv(f)
        ho = pd.read_csv(OUT / "cells_n_heldout.csv") if (OUT / "cells_n_heldout.csv").exists() else None
        ys = ["J_peak", "peak_improve", "eps_obs", "d_at_max", "drawdown_post", "identified"]
        fig, axs = plt.subplots(2, 3, figsize=(12, 6.4))
        for ax, y in zip(axs.flat, ys):
            band(ax, c, "N", y, label="inspected (n_sweep)")
            if ho is not None:
                ax.errorbar(ho.N, ho[y], yerr=np.clip([ho[y] - ho[f"{y}_lo"], ho[f"{y}_hi"] - ho[y]], 0, None),
                            fmt="s", color="tab:red", capsize=3, label="untouched (n_heldout)")
            ax.set(xscale="log", xlabel="N", title=y)
        axs[0, 0].legend(fontsize=7)
        save(fig, "fig1_observed_vs_N.png", [str(f)])
    ck = OUT / "checkpoints.csv.gz"
    if ck.exists():
        k = pd.read_csv(ck)
        k = k[k.sweep == "n_sweep"]
        Ns = sorted(k.N.unique())
        fig, axs = plt.subplots(2, (len(Ns) + 1) // 2, figsize=(3.2 * ((len(Ns) + 1) // 2), 6.4), squeeze=False,
                                sharey=True)
        for ax, n in zip(axs.flat, Ns):
            m = k[k.N == n].groupby("step")[[A["x"], "true_return", "imagined_return"]].mean()
            ax.plot(m[A["x"]], m.true_return, label="true")
            ax.plot(m[A["x"]], m.imagined_return, ls="--", label="imagined")
            ax.set(title=f"N={int(n):,} (seed mean)", xlabel=A["x"])
        axs[0, 0].legend(fontsize=7)
        save(fig, "fig2_curves_n_sweep.png", [str(ck)])
    f = OUT / "horizon_summary.csv"
    if f.exists():
        h = pd.read_csv(f)
        outs = sorted(h.outcome.unique())
        fig, axs = plt.subplots(1, len(outs), figsize=(3 * len(outs), 3.2), squeeze=False, sharey=True)
        for ax, o in zip(axs[0], outs):
            for p, g in h[h.outcome == o].groupby("predictor"):
                g = g.sort_values("N")
                ax.errorbar(g.N, g.mean_rho, yerr=np.clip([g.mean_rho - g.lo, g.hi - g.mean_rho], 0, None), marker="o",
                            capsize=2, label=p)
            ax.axhline(0, c="gray", lw=0.5)
            ax.set(xscale="log", xlabel="N", title=o, ylim=(-1.05, 1.05))
        axs[0, 0].set_ylabel("within-dataset Spearman ρ (mean over seeds)")
        axs[0, 0].legend(fontsize=7)
        save(fig, "fig3_horizon_within_dataset.png", [str(f)])
    f = OUT / "heldout_predictions.csv"
    if f.exists():
        h = pd.read_csv(f)
        ms = list(dict.fromkeys(h.metric))
        fig, axs = plt.subplots(1, len(ms), figsize=(3.2 * len(ms), 3.2), squeeze=False)
        for ax, mtr in zip(axs[0], ms):
            for j, (p, g) in enumerate(h[h.metric == mtr].groupby("predictor")):
                ax.errorbar(g.obs, g.pred, yerr=np.clip([g.pred - g.pred_lo, g.pred_hi - g.pred], 0, None),
                            xerr=np.clip([g.obs - g.obs_lo, g.obs_hi - g.obs], 0, None), fmt="os"[j % 2], capsize=2, label=p)
            lim = [np.nanmin([h[h.metric == mtr][c].min() for c in ("obs", "pred")]),
                   np.nanmax([h[h.metric == mtr][c].max() for c in ("obs", "pred")])]
            ax.plot(lim, lim, ls=":", c="gray")
            ax.set(title=mtr, xlabel="observed (untouched)", ylabel="predicted")
        axs[0, 0].legend(fontsize=7)
        save(fig, "fig4_heldout.png", [str(f)])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("export", "reconcile", "summarize", "horizon", "heldout", "forms", "verify", "plot",
                                       "all"))
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if OUT.resolve() == COMMITTED.resolve():
        raise SystemExit("audit output must not be the original analysis directory")
    if a.command == "all":
        for fn in (export, reconcile, summarize, horizon, forms):
            fn()
        try:
            heldout()
        except SystemExit as e:
            print(e)
        return plot()
    globals()[a.command]()


if __name__ == "__main__":
    main()
