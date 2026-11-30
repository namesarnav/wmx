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


def figures():
    raise SystemExit("presentation figures: implemented in build Stage D (see docs/PRESENTATION_RESULTS_STATUS.md)")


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
