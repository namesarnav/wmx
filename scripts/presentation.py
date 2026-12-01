"""Dec 10 presentation suite: status, execution plan and figures from configs/presentation/manifest.yaml.
  python scripts/presentation.py status              done / total runs per experiment, outputs present, implemented
  python scripts/presentation.py plan TIER [--shell] commands of a tier (debug|core|extended|full) in dependency order
  python scripts/presentation.py figures             presentation figures from finished results (missing = marked)
Reads only configs and result files; never runs an experiment.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
from sweep import expand  # noqa: E402

MAN = yaml.safe_load(Path("configs/presentation/manifest.yaml").read_text())
EXP = MAN["experiments"]


def tier_ids(tier: str) -> list[str]:
    order = ["core", "extended", "full"]
    ids = MAN["tiers"][tier] if tier == "debug" else [i for t in order[:order.index(tier) + 1] for i in MAN["tiers"][t]]
    seen, out = set(), []

    def visit(i):                                   # dependencies first, each experiment once
        if i in seen:
            return
        seen.add(i)
        for d in EXP[i].get("depends", []):
            if d in ids:
                visit(d)
        out.append(i)
    for i in ids:
        visit(i)
    return out


def sweep_status(path: str) -> tuple[int, int, int]:
    runs = expand(Path(path))
    done = [d for d, _ in runs if (d / "done").exists()]
    return len(done), len(runs), sum((d / "infeasible.json").exists() for d in done)


def status():
    rows = []
    for i, e in EXP.items():
        done = total = infeasible = 0
        for s in e.get("sweeps", []):
            a, b, c = sweep_status(s)
            done, total, infeasible = done + a, total + b, infeasible + c
        outs = [Path(o).exists() for o in e.get("outputs", [])]
        rows.append(dict(id=i, tiers=",".join(t for t, ids in MAN["tiers"].items() if i in ids),
                         priority=e["priority"], resources=e["resources"], implemented=e.get("implemented", True),
                         runs_done=done if total else "", runs_total=total or "", infeasible=infeasible or "",
                         outputs=f"{sum(outs)}/{len(outs)}",
                         state=("not implemented" if not e.get("implemented", True) else
                                "complete" if all(outs) and done == total else
                                "partial" if done or any(outs) else "unstarted"),
                         resume=" && ".join(e["commands"])))
    t = pd.DataFrame(rows)
    out = Path("results/analysis/presentation")
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "status.csv", index=False)
    print(t.drop(columns="resume").to_string(index=False))
    print(f"\n-> {out / 'status.csv'} (with resume commands)")


def plan(tier: str, shell: bool):
    for i in tier_ids(tier):
        e = EXP[i]
        cmd = "SKIP: not implemented yet" if not e.get("implemented", True) else " && ".join(e["commands"])
        print(f"{i}\t{cmd}" if shell else f"[{i}] ({e['resources']}, depends: {', '.join(e['depends']) or '-'})\n  {cmd}")


# ------------------------------------------------------------------ figures (docs/PRESENTATION_FIGURE_INDEX.md)
FA, PR = Path("results/analysis/frozenlake_audit"), Path("results/analysis/presentation")
FIG = PR / "figures"
INDEX: list[dict] = []


def _read(p: Path):
    if not p.exists():
        return None
    return pd.read_csv(p) if p.suffix in (".csv", ".gz") else p


def _missing(ax, what: str, cmd: str):
    ax.text(0.5, 0.5, f"MISSING\n{what}\nrun: {cmd}", ha="center", va="center", fontsize=7, color="tab:red",
            transform=ax.transAxes, wrap=True)
    ax.set(xticks=[], yticks=[])


def _ci(ax, t, x, y, **kw):
    import numpy as np
    t = t.sort_values(x)
    if f"{y}_lo" in t:
        ax.errorbar(t[x], t[y], yerr=np.clip([t[y] - t[f"{y}_lo"], t[f"{y}_hi"] - t[y]], 0, None), capsize=2,
                    marker="o", ms=3, **kw)
    else:
        ax.plot(t[x], t[y], marker="o", ms=3, **kw)


def _save(fig, name: str, sources: list[Path], parts: dict[str, bool], note: str):
    import json
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300)
    import matplotlib.pyplot as plt
    plt.close(fig)
    meta = dict(figure=name, sources=[str(s) for s in sources], sources_present={str(s): s.exists() for s in sources},
                parts=parts, note=note)
    (FIG / f"{name}.json").write_text(json.dumps(meta, indent=1))
    INDEX.append(dict(figure=name, complete=all(parts.values()), missing=", ".join(k for k, v in parts.items() if not v),
                      note=note))
    print(FIG / f"{name}.png", "complete" if all(parts.values()) else f"MISSING: {INDEX[-1]['missing']}")


def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    ck = _read(FA / "checkpoints.csv.gz")
    nsw = ck[ck.sweep == "n_sweep"] if ck is not None else None
    # Fig 1: the phenomenon (FrozenLake, Experiment 0, exploratory)
    fig, axs = plt.subplots(1, 3, figsize=(10, 3))
    ok = nsw is not None and len(nsw)
    if ok:
        for ax, n in zip(axs, sorted(nsw.N.unique())[::4][:3]):
            g = nsw[nsw.N == n]
            for _, r in g.groupby("run"):
                ax.plot(r.d_real, r.true_return, c="tab:blue", lw=0.3, alpha=0.3)
            m = g.groupby("step")[["d_real", "true_return", "imagined_return"]].mean()
            ax.plot(m.d_real, m.true_return, c="tab:blue", lw=2, label="true (seed mean; thin: seeds)")
            ax.plot(m.d_real, m.imagined_return, c="tab:orange", lw=2, ls="--", label="imagined")
            ax.set(title=f"FrozenLake N={int(n):,} (exploratory)", xlabel="d = √KL(trajectory) to π₀ (true dynamics)",
                   ylabel="return")
        axs[0].legend(fontsize=6)
    else:
        for ax in axs:
            _missing(ax, "FrozenLake audit checkpoints", "scripts/run/frozenlake.sh audit")
    _save(fig, "fig1_phenomenon", [FA / "checkpoints.csv.gz"], {"frozenlake": bool(ok)},
          "Experiment 0 (exploratory). Observed values only.")
    # Fig 2: data scaling (FrozenLake): curves by N, inversion severity, peak and d at the peak, untouched N in red
    c, ho = _read(FA / "cells_n_sweep.csv"), _read(FA / "cells_n_heldout.csv")
    fig, axs = plt.subplots(1, 4, figsize=(13, 3))
    if nsw is not None and c is not None:
        cmap = plt.get_cmap("viridis")
        Ns = sorted(nsw.N.unique())
        for k, n in enumerate(Ns):
            m = nsw[nsw.N == n].groupby("step")[["d_real", "true_return"]].mean()
            axs[0].plot(m.d_real, m.true_return, color=cmap(k / max(len(Ns) - 1, 1)), lw=1, label=f"{int(n):,}")
        axs[0].set(title="true return vs d (seed mean)", xlabel="d")
        axs[0].legend(fontsize=5, title="N", title_fontsize=6)
        for ax, y, t in ((axs[1], "eps_obs", "ε*obs (chronological inversion)"), (axs[2], "J_peak", "observed peak true return"),
                         (axs[3], "d_peak", "d at an IDENTIFIED peak (n in table)")):
            _ci(ax, c, "N", y, label="Experiment 0 (exploratory)")
            if ho is not None:
                _ci(ax, ho, "N", y, color="tab:red", label="untouched held-out N")
            ax.set(xscale="log", xlabel="N", title=t)
        axs[1].legend(fontsize=6)
    else:
        for ax in axs:
            _missing(ax, "FrozenLake audit cells", "scripts/run/frozenlake.sh audit")
    _save(fig, "fig2_data_scaling", [FA / "cells_n_sweep.csv", FA / "cells_n_heldout.csv"],
          {"exploratory": c is not None, "heldout": ho is not None}, "95% seed-cluster bootstrap CIs.")
    # Fig 3: candidate scaling forms (FrozenLake exploratory LOO; M4 held-out N)
    f, m4 = _read(FA / "forms_N.csv"), _read(PR / "m4" / "fits_N.csv")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.2))
    if f is not None:
        t = f[f.metric == "eps_obs"].dropna(subset=["loo_N_mae"]).sort_values("loo_N_mae")
        axs[0].barh(t.form, t.loo_N_mae, label="leave-one-N-out MAE (exploratory)")
        if "heldout_mae" in t:
            axs[0].scatter(t.heldout_mae, t.form, c="tab:red", zorder=3, label="untouched held-out MAE")
        axs[0].set(title="FrozenLake ε*obs: forms in N", xlabel="mean abs error")
        axs[0].legend(fontsize=6)
    else:
        _missing(axs[0], "FrozenLake forms", "scripts/run/frozenlake.sh audit")
    if m4 is not None:
        g = m4[m4.metric == "eps_obs"]
        for k, (form, h) in enumerate(g.groupby("form")):
            axs[1].errorbar(h.test_N * (1 + 0.03 * k), h.pred, yerr=np.clip([h.pred - h.lo, h.hi - h.pred], 0, None),
                            fmt="o", ms=3, capsize=2, label=form + (" (chosen at select N)" if h.chosen.any() else ""))
        o = g.drop_duplicates("test_N")
        axs[1].scatter(o.test_N, o.obs, marker="*", s=90, c="k", zorder=3, label="observed")
        axs[1].set(xscale="log", title="procedural mazes ε*obs: held-out N", xlabel="N")
        axs[1].legend(fontsize=5)
    else:
        _missing(axs[1], "M4 fits", "scripts/run/presentation.sh m4")
    _save(fig, "fig3_scaling_forms", [FA / "forms_N.csv", PR / "m4" / "fits_N.csv"],
          {"frozenlake": f is not None, "m4": m4 is not None}, "Fitted values; observed held-out values as stars.")
    # Fig 4: mechanism (M1 matched error, M2 coverage)
    m1, m2 = _read(PR / "m1" / "cells.csv"), _read(PR / "m2" / "coverage_cells.csv")
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.2))
    if m1 is not None:
        for (sg, st), g in m1[m1.pert_support.astype(str) == "true"].groupby(["pert_sign", "pert_spread"]):
            g = g[g.pert_region == "any"]
            _ci(axs[0], g, "pert_delta", "eps_obs", label=f"{sg}, {st}")
        crit = m1[(m1.pert_support.astype(str) == "true") & (m1.pert_sign == "optimistic")
                  & (m1.pert_spread == "concentrated")]
        for reg, g in crit.groupby("pert_region"):
            _ci(axs[1], g, "pert_delta", "eps_obs", label=reg)
        for ax, t in ((axs[0], "matched mean error: sign × spread"), (axs[1], "optimistic, concentrated: location")):
            ax.set(xscale="log", xlabel="mean transition error δ̄ (matched)", ylabel="ε*obs", title=t)
            ax.legend(fontsize=6)
    else:
        for ax in axs[:2]:
            _missing(ax, "M1 matched-error cells", "scripts/run/presentation.sh m1")
    if m2 is not None:
        _ci(axs[2], m2, "p_B", "eps_obs", label="ε*obs")
        _ci(axs[2], m2, "p_B", "peak_improve", label="peak true improvement")
        axs[2].set(xscale="log", xlabel="data share of risky route (p_B), N fixed", title="coverage intervention")
        axs[2].legend(fontsize=6)
    else:
        _missing(axs[2], "M2 coverage cells", "scripts/run/presentation.sh m2")
    _save(fig, "fig4_mechanism", [PR / "m1" / "cells.csv", PR / "m2" / "coverage_cells.csv"],
          {"m1": m1 is not None, "m2": m2 is not None},
          "Interventions on the true model (M1) and data (M2); maps: results/analysis/presentation/m2/fig*.png")
    # Fig 5: Sokoban CNN data-capacity pilot
    sk = _read(PR / "sokoban" / "runs.csv")
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.3))
    cnn = sk[(sk.arch == "cnn") & ~sk.held_out.astype(bool) & (sk.H == 10)] if sk is not None else None
    if cnn is not None and cnn.N.nunique() > 1 and cnn.P.nunique() > 1:
        t = cnn.groupby(["N", "P"]).eps_obs.mean().unstack()
        im = axs[0].imshow(t.values, origin="lower", cmap="viridis")
        axs[0].set(xticks=range(t.shape[1]), xticklabels=[f"{int(v):,}" for v in t.columns], yticks=range(t.shape[0]),
                   yticklabels=[f"{int(v):,}" for v in t.index], xlabel="P (target)", ylabel="N",
                   title="CNN ε*obs (seed mean; pilot, exploratory)")
        for (i, j), v in np.ndenumerate(t.values):
            axs[0].text(j, i, f"{v:.2f}", ha="center", va="center", color="w", fontsize=7)
        fig.colorbar(im, ax=axs[0])
        for (n, p), g in cnn.groupby(["N", "P"]):
            axs[1].scatter(np.full(len(g), np.log10(n)) + 0.05 * np.log10(p), g.eps_obs, s=10)
        axs[1].set(xlabel="log10 N (offset by P)", ylabel="ε*obs per seed", title="seed-level results")
        ok5 = True
    else:
        for ax in axs:
            _missing(ax, "Sokoban CNN pilot", "scripts/run/sokoban_cnn.sh pilot && scripts/run/sokoban_cnn.sh analyze")
        ok5 = False
    _save(fig, "fig5_sokoban_cnn", [PR / "sokoban" / "runs.csv"], {"cnn_pilot": ok5},
          "3x3 pilot: exploratory trends, no validated scaling law. Curves: results/analysis/presentation/sokoban/.")
    # Fig 6: predictive validation (untouched configurations only)
    fh, mh, sh = _read(FA / "heldout_predictions.csv"), _read(PR / "m4" / "heldout_mazes.csv"), _read(PR / "sokoban" / "heldout.csv")
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
    for ax, t, name, cmd, xcol, pcol in ((axs[0], fh, "FrozenLake untouched N", "scripts/run/frozenlake.sh n_heldout", "obs", "pred"),
                                         (axs[1], mh, "held-out mazes", "scripts/run/presentation.sh m4", "obs", "pred"),
                                         (axs[2], sh, "Sokoban held-out N", "scripts/run/sokoban_cnn.sh heldout", "obs", "pred")):
        if t is None or not len(t):
            _missing(ax, name, cmd)
            continue
        if "metric" in t:
            t = t[t.metric == "eps_obs"]
        if "response" in t:
            t = t[t.response == "eps_obs"]
        ax.scatter(t[xcol], t[pcol], s=10)
        lim = [np.nanmin([t[xcol].min(), t[pcol].min()]), np.nanmax([t[xcol].max(), t[pcol].max()])]
        ax.plot(lim, lim, ls=":", c="gray")
        ax.set(xlabel="observed ε*obs", ylabel="predicted", title=name)
    _save(fig, "fig6_predictive_validation", [FA / "heldout_predictions.csv", PR / "m4" / "heldout_mazes.csv",
                                              PR / "sokoban" / "heldout.csv"],
          {"frozenlake": fh is not None, "m4": mh is not None, "sokoban": sh is not None},
          "Held-out configurations only (configs/presentation/splits.yaml).")
    # Fig 7: CNN vs Transformer at P ~ 100k
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.2))
    ok7 = sk is not None and (sk.arch == "transformer").any() and (sk.arch == "cnn").any()
    if ok7:
        g = sk[(sk.P == 100000) & ~sk.held_out.astype(bool) & (sk.H == 10)]
        for arch, h in g.groupby("arch"):
            t = h.groupby("N")[["eps_obs", "val_board_acc"]].mean()
            axs[0].plot(t.index, t.eps_obs, marker="o", label=arch)
            axs[1].plot(t.index, t.val_board_acc, marker="o", label=arch)
        axs[0].set(xscale="log", xlabel="N", ylabel="ε*obs (seed mean)", title="exploitation, P≈100k")
        axs[1].set(xscale="log", xlabel="N", ylabel="one-step board accuracy (validation)", title="predictive accuracy")
        axs[0].legend(fontsize=6)
    else:
        for ax in axs:
            _missing(ax, "Transformer and CNN runs", "scripts/run/sokoban_cnn.sh tf_pilot")
    _save(fig, "fig7_architecture", [PR / "sokoban" / "runs.csv"], {"cnn_and_transformer": bool(ok7)}, "Optional.")
    # Fig 8: Pendulum
    pe = _read(Path("results/analysis/continuous/pendulum/checkpoints.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(8.5, 3.2))
    if pe is not None:
        for n, g in pe.groupby("N"):
            m = g.groupby("update")[["J_true", "J_model", "disagreement"]].mean()
            axs[0].plot(m.index, m.J_true, label=f"true N={n:,}")
            axs[0].plot(m.index, m.J_model, ls="--", label=f"imagined N={n:,}")
            axs[1].scatter(g.disagreement, g.gap_increase, s=6, label=f"N={n:,}")
        axs[0].set(xlabel="SAC iteration", ylabel="environment return (no entropy term)", title="Pendulum")
        axs[1].set(xlabel="ensemble disagreement on imagined states", ylabel="gap growth ΔG")
        axs[0].legend(fontsize=5)
    else:
        for ax in axs:
            _missing(ax, "Pendulum pilot", "scripts/run/continuous.sh pendulum pilot && scripts/run/continuous.sh pendulum analyze")
    _save(fig, "fig8_pendulum", [Path("results/analysis/continuous/pendulum/checkpoints.csv")], {"pendulum": pe is not None}, "Optional.")
    pd.DataFrame(INDEX).to_csv(FIG / "index.csv", index=False)
    print(f"-> {FIG / 'index.csv'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=("status", "plan", "figures"))
    p.add_argument("tier", nargs="?", choices=("debug", "core", "extended", "full"))
    p.add_argument("--shell", action="store_true", help="tab-separated id and command (used by presentation.sh)")
    a = p.parse_args()
    if a.command == "plan":
        if not a.tier:
            p.error("plan needs a tier")
        return plan(a.tier, a.shell)
    return status() if a.command == "status" else figures()


if __name__ == "__main__":
    main()
