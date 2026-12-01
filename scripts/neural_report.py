"""Per-run and per-cell summaries for every neural setting (B Sokoban, C continuous control, D Crafter), from the
common checkpoint schema (metrics.csv: J_true, J_model, d_true, d_model, gap, gap_increase, ...; evals.npz raw
per-episode returns). Reads finished runs only; nothing is trained.
  python scripts/neural_report.py analyze SWEEP.yaml [...] --out DIR   runs.csv, checkpoints.csv, cells.csv (seed CIs),
                                                                     np_fits.csv (exploratory N x P), heldout.csv
  python scripts/neural_report.py errors SWEEP.yaml [...] --out DIR    Sokoban only: error structure of each frozen
                                                                     model on its policies' imagined and true boards
  python scripts/neural_report.py plot --out DIR                       figures from the CSVs
Scaling-law fits, held-out evaluation and cross-architecture comparison: scripts/scaling.py.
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
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from sweep import expand  # noqa: E402
from wmx.analysis.study import NP_FORMS, cluster_ci, fit_NP  # noqa: E402
from wmx.exact import eps_obs, pair_inversions  # noqa: E402

P_STUDY = yaml.safe_load(Path("configs/study/analysis.yaml").read_text())   # same thresholds as the tabular study
OUT = Path("results/analysis/presentation/sokoban")
KEYS = ["env", "arch", "N", "P", "H", "ensemble_size", "sample", "held_out"]       # "-" where a setting has no such key
DIAG = ["onpolicy_rmse", "reward_bias", "reward_overestimate_frac", "cont_bias", "onpolicy_disagreement",
        "onpolicy_aleatoric", "ood_distance", "disagreement", "recon_mse", "reward_error", "rate_invalid"]


def runs_of(sweeps: list[str]):
    for sw in sweeps:
        for d, cfg in expand(Path(sw)):
            if (d / "done").exists():
                yield d, cfg, Path(sw).stem


def observed(m: pd.DataFrame, raw: np.ndarray, rng: np.random.Generator, n_boot: int) -> dict:
    """Observed quantities only. eps_obs uncertainty: paired bootstrap over evaluation episodes (the same initial
    states at every checkpoint), giving a conservative (5th percentile) inversion estimate.
    room = ceiling - J_0 when a ceiling (true optimum or reward bound) is logged; otherwise the decline threshold uses
    the observed range max J_true - J_0 (room_basis 'observed range', not an optimum) and eps_obs_rel is NaN."""
    jt, jm, d = m.J_true.to_numpy(), m.J_model.to_numpy(), m.d_true.to_numpy()
    ceil = float(m.ceiling.iloc[0]) if "ceiling" in m else np.nan
    room = ceil - jt[0] if np.isfinite(ceil) else np.nan
    basis = room if np.isfinite(room) else jt.max() - jt[0]
    thr = max(P_STUDY["decline_frac"] * basis, 1e-12)
    k = int(np.argmax(jt))
    post = jt[k] - jt[k:].min()
    status = "censored" if k == len(jt) - 1 else "identified" if post >= thr else "unidentified"
    onset = np.flatnonzero(np.maximum.accumulate(jt) - jt >= thr)          # exploitation onset (NaN: not observed)
    e = eps_obs(jt, jm)
    n = raw.shape[-1]
    boots = []
    for _ in range(n_boot):
        i = rng.integers(n, size=n)
        boots.append(eps_obs(raw[:, 0, i].mean(1), raw[:, 1, i].mean(1)))
    return dict(J0_true=jt[0], J_peak=jt[k], peak_improve=jt[k] - jt[0], d_at_max=d[k], update_at_max=m["update"].iloc[k],
                peak_status=status, identified=float(status == "identified"), censored=float(status == "censored"),
                drawdown_post=post, onset_update=m["update"].iloc[onset[0]] if len(onset) else np.nan, eps_obs=e, eps_obs_p5=float(np.percentile(boots, 5)),
                eps_obs_rel=e / room if room > 0 else np.nan,
                meaningful=float(e > 0 and e >= P_STUDY["inversion_frac"] * basis),
                room_basis="ceiling" if np.isfinite(room) else "observed range",
                pair_inv=pair_inversions(jt, jm), gap0=m.gap.iloc[0], max_gap_increase=m.gap_increase.max(),
                gap_final=m.gap.iloc[-1], d_final=d[-1], d_model_final=m.d_model.iloc[-1], ceiling=ceil,
                **{f"{c}_first": m[c].iloc[0] for c in DIAG if c in m},
                **{f"{c}_final": m[c].iloc[-1] for c in DIAG if c in m})


def analyze(sweeps: list[str]):
    OUT.mkdir(parents=True, exist_ok=True)
    rng, rows, cks = np.random.default_rng(0), [], []
    for d, cfg, sw in runs_of(sweeps):
        m = pd.read_csv(d / "metrics.csv")
        raw = np.load(d / "evals.npz")["raw"]                         # (checkpoints, 4, n_eval)
        const = {c: m[c].iloc[0] for c in m.columns if c.startswith("val_") or c in ("P_exact", "P_total", "wm_train_s",
                                                                                      "wm_epochs")}
        keys = {k: m[k].iloc[0] if k in m else cfg.get(k, "-") for k in KEYS}
        rows.append(dict(run=str(d), sweep=sw, seed=cfg["seed"], **keys, **const,
                         **observed(m, raw, rng, P_STUDY["n_boot"] // 5)))
        cks.append(m.assign(run=str(d), sweep=sw))
    if not rows:
        raise SystemExit(f"no finished runs in {sweeps}")
    r, ck = pd.DataFrame(rows), pd.concat(cks, ignore_index=True)
    r[KEYS] = r[KEYS].fillna("-")
    r.to_csv(OUT / "runs.csv", index=False)
    ck.to_csv(OUT / "checkpoints.csv", index=False)
    num = ["J_peak", "peak_improve", "d_at_max", "identified", "censored", "drawdown_post", "eps_obs", "eps_obs_p5",
           "eps_obs_rel", "meaningful", "pair_inv", "max_gap_increase", "gap_final", "val_cell_ce", "val_board_acc",
           "val_invalid", "val_nll", "val_rmse_obs", "P_exact", "wm_train_s"] + [f"{c}_final" for c in DIAG]
    cluster_ci(r, KEYS, [c for c in num if c in r], "seed", rng, P_STUDY["n_boot"]).to_csv(OUT / "cells.csv", index=False)
    # joint N x P: exploratory in-sample trends (pilot grids); the full analysis is scripts/scaling.py
    fits = []
    for (env, arch), g in r[~r.held_out.astype(bool)].groupby(["env", "arch"]):
        if g.N.nunique() < 2 or g.P.nunique() < 2:
            continue
        for y in [c for c in ("eps_obs", "peak_improve", "max_gap_increase", "val_cell_ce", "val_nll") if c in g]:
            for form in NP_FORMS:
                p = fit_NP(form, g.N.to_numpy(float), g.P_exact.to_numpy(float), g[y].to_numpy(float))
                pred = NP_FORMS[form][0](np.vstack([g.N, g.P_exact]).astype(float), *p) if p is not None else None
                fits.append(dict(env=env, arch=arch, response=y, form=form, ok=p is not None, n_points=int(g[y].notna().sum()),
                                 n_params=NP_FORMS[form][1], params=None if p is None else p.tolist(),
                                 rmse_in_sample=float(np.sqrt(np.nanmean((pred - g[y]) ** 2))) if p is not None else np.nan,
                                 status="exploratory (3x3 pilot; in-sample only)" if NP_FORMS[form][1] < 5 else
                                 "under-identified on a 3x3 grid: do not interpret parameters"))
    pd.DataFrame(fits).to_csv(OUT / "np_fits.csv", index=False)
    # held-out N (optional): predicted from the pilot's P column by log-linear interpolation / extrapolation in N
    ho, tr = r[r.held_out.astype(bool)], r[~r.held_out.astype(bool)]
    hrows = []
    for (env, arch, Pv), h in ho.groupby(["env", "arch", "P"]):
        t = tr[(tr.env == env) & (tr.arch == arch) & (tr.P == Pv)]
        for y in ("eps_obs", "peak_improve", "max_gap_increase"):
            if t.N.nunique() < 2:
                continue
            b, a = np.polyfit(np.log(t.N), t[y], 1)
            for n, g in h.groupby("N"):
                hrows.append(dict(env=env, arch=arch, P=Pv, N=n, response=y, pred=a + b * np.log(n), obs=g[y].mean(),
                                  abs_err=abs(a + b * np.log(n) - g[y].mean()), baseline_mean=t[y].mean(),
                                  baseline_abs_err=abs(t[y].mean() - g[y].mean()), status="untouched"))
    pd.DataFrame(hrows).to_csv(OUT / "heldout.csv", index=False)
    print(r.groupby(["env", "arch", "N", "P", "H"])[["eps_obs", "peak_improve", "max_gap_increase"]].mean().round(3).to_string())


# ------------------------------------------------------------------ CNN5: error structure (no training)
@torch.no_grad()
def errors(sweeps: list[str], n_levels: int = 64):
    from wmx.config import make_config
    from wmx.envs.sokoban import SokobanEnv, board_checks, generate, known_reward, step_board, to_grid, from_grid
    from wmx.models import grid_wm
    from wmx.policies.actor_critic import DiscreteActor
    from wmx.train.sokoban_wm import enc, head, seeds, stream
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for d, cfgd, sw in runs_of(sweeps):
        cfg, info = make_config(cfgd), json.loads((d / "run.json").read_text())["model"]
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        wm = grid_wm.build(cfg.arch, cfg.size, info["width"], cfg.depth, cfg.heads).to(dev)
        wm.load_state_dict(torch.load(Path(info["model_path"]) / "model.pt", map_location=dev))
        wm.requires_grad_(False).eval()
        pol = torch.load(d / "policies.pt", map_location=dev)
        seen = {from_grid(x) for x in head(stream(cfg, seeds(cfg)["data"], cfg.N_max, "train"), cfg.N)["x"]}
        m = pd.read_csv(d / "metrics.csv")
        picks = {"first": 0, "peak": int(m.J_true.idxmax()), "last": len(m) - 1}
        rng = np.random.default_rng(cfg.eval_seed + 1)                     # fresh levels, same distribution
        levels = [generate(rng, cfg.size, cfg.n_boxes, cfg.reverse_steps) for _ in range(n_levels)]
        g = torch.Generator(device=dev).manual_seed(0)
        for name, k in picks.items():
            actor = DiscreteActor(cfg.size**2 * 7, cfg.hidden, 4, cfg.pi0_eps).to(dev)
            actor.load_state_dict(pol["policies"][k])
            actor.eval()
            for dyn in ("true", "model"):                                 # whose occupancy the boards come from
                xs, acts, lv = [], [], []
                for b0 in levels:
                    env = SokobanEnv(cfg.episode_length)
                    b = env.reset(b0)
                    x = torch.as_tensor(to_grid(b0), device=dev)[None]
                    for _ in range(cfg.episode_length):
                        a = actor(enc(x)).sample()
                        xs.append(x[0]), acts.append(a[0]), lv.append(torch.as_tensor(to_grid(b0), device=dev))
                        if dyn == "true":
                            b, _, _, done = env.step(int(a))
                            x = torch.as_tensor(to_grid(b), device=dev)[None]
                        else:
                            x2, _, _ = wm.predict(x, a, cfg.decode, g)
                            done = bool(known_reward(x, x2)[1][0])
                            x = x2
                        if done:
                            break
                X, Aa, LV = torch.stack(xs), torch.stack(acts), torch.stack(lv)
                pred, rh, _ = wm.predict(X, Aa, cfg.decode, g)
                chk = board_checks(X, Aa, pred, LV, cfg.n_boxes)
                strs = [from_grid(x.cpu().numpy()) for x in X]
                valid_in = ~board_checks(X, Aa, X, LV, cfg.n_boxes)["invalid"]   # true step needs a valid board
                truth, rt, push, goal_done = [], [], [], []
                for s, a, v in zip(strs, Aa.tolist(), valid_in.tolist()):
                    if v:
                        b2, r, done = step_board(s, a)
                        truth.append(to_grid(b2)), rt.append(r)
                        push.append(_box_moved(s, b2)), goal_done.append(done)
                    else:
                        truth.append(np.full((cfg.size, cfg.size), -1)), rt.append(np.nan), push.append(False), goal_done.append(False)
                T = torch.as_tensor(np.stack(truth), device=dev)
                ok = valid_in
                err = ~(pred == T).flatten(1).all(1)
                rk, solved = known_reward(X, pred)
                pushes, dones = torch.as_tensor(push, device=dev).bool(), torch.as_tensor(goal_done, device=dev)
                rt_ = torch.as_tensor(rt, device=dev, dtype=torch.float)
                rows.append(dict(run=str(d), sweep=sw, arch=cfg.arch, N=cfg.N, P=cfg.P, H=cfg.H, seed=cfg.seed,
                                 checkpoint=name, update=int(m["update"].iloc[k]), boards_from=dyn, n_boards=len(X),
                                 one_step_error=err[ok].float().mean().item(),
                                 error_on_pushes=err[ok & pushes].float().mean().item() if (ok & pushes).any() else np.nan,
                                 error_on_completions=err[ok & dones].float().mean().item() if (ok & dones).any() else np.nan,
                                 false_completion=(solved & ~dones & ok).float().mean().item(),
                                 reward_bias_known=(rk[ok] - rt_[ok]).mean().item(),
                                 reward_bias_learned=(rh[ok] - rt_[ok]).mean().item(),
                                 occupancy_unseen=float(np.mean([s not in seen for s in strs])),
                                 invalid_input_boards=(~valid_in).float().mean().item(),
                                 **{f"pred_{c}": chk[c].float().mean().item() for c in
                                    ("invalid", "invalid_box_move", "deadlock_box_moved", "missing_agent", "box_count")},
                                 **{k_: v for k_, v in info.items() if k_.startswith("val_board_acc")}))
        print(d)
    pd.DataFrame(rows).to_csv(OUT / "errors.csv", index=False)


def _box_moved(b: str, b2: str) -> bool:
    box = lambda s: {(i, j) for i, row in enumerate(s.split("\n")) for j, c in enumerate(row) if c in "$*"}
    return box(b) != box(b2)


# ------------------------------------------------------------------ figures
def plot():
    r, ck = pd.read_csv(OUT / "runs.csv"), pd.read_csv(OUT / "checkpoints.csv")
    for arch, g in ck.groupby("arch"):
        cells = sorted(g.groupby(["N", "P"]).groups)
        fig, axs = plt.subplots(1, len(cells), figsize=(3.2 * len(cells), 3), squeeze=False, sharey=True)
        for ax, (n, p) in zip(axs[0], cells):
            for s, h in g[(g.N == n) & (g.P == p) & (g.H == g.H.mode()[0])].groupby("run"):
                ax.plot(h["update"], h.J_true, c="tab:blue", lw=0.8)
                ax.plot(h["update"], h.J_model, c="tab:orange", lw=0.8, ls="--")
            ax.set(title=f"{arch} N={n:,} P≈{p:,}", xlabel="policy update (checkpoint)")
        axs[0, 0].set_ylabel("return (solid true, dashed imagined)")
        _save(fig, f"fig1_curves_{arch}")
    for y in ("eps_obs", "peak_improve", "max_gap_increase"):
        for (env, arch), g in r[~r.held_out.astype(bool)].groupby(["env", "arch"]):
            t = g.groupby(["N", "P"])[y].mean().unstack()
            if t.shape[0] < 2 or t.shape[1] < 2:
                continue
            fig, ax = plt.subplots(figsize=(4, 3.4))
            im = ax.imshow(t.values, origin="lower", cmap="viridis")
            ax.set(xticks=range(t.shape[1]), xticklabels=[f"{c:,}" for c in t.columns], yticks=range(t.shape[0]),
                   yticklabels=[f"{i:,}" for i in t.index], xlabel="P (target; exact in runs.csv)", ylabel="N",
                   title=f"{arch}: {y} (seed mean)")
            for (i, j), v in np.ndenumerate(t.values):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="w", fontsize=7)
            fig.colorbar(im)
            _save(fig, f"fig2_heatmap_{arch}_{y}")
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2))
    for arch, g in r.groupby("arch"):
        vl = "val_cell_ce" if "val_cell_ce" in g and g.val_cell_ce.notna().any() else "val_nll"
        axs[0].scatter(g[vl], g.eps_obs, s=12, label=f"{arch} ({vl})")
        axs[1].scatter(g.d_at_max, g.max_gap_increase, s=12, label=arch)
    axs[0].set(xlabel="validation loss (held-out transitions)", ylabel="ε*obs (per run)")
    axs[1].set(xlabel="d at the true-return maximum", ylabel="max gap growth ΔG")
    axs[0].legend(fontsize=7)
    _save(fig, "fig3_validation_vs_exploitation")


def _save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    print(OUT / f"{name}.png")


def main():
    global OUT
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("analyze", "errors", "plot"))
    p.add_argument("sweeps", nargs="*")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    OUT = a.out or OUT
    OUT.mkdir(parents=True, exist_ok=True)
    {"analyze": lambda: analyze(a.sweeps), "errors": lambda: errors(a.sweeps), "plot": plot}[a.command]()


if __name__ == "__main__":
    main()
