# Research decisions registry (presentation suite + master prompt, updates/prompt.md §62)

Categories: **specified** (given in updates/prompt.md or updates/followup.md), **provisional** (a default chosen for
the build; needs your confirmation), **confirm** (a scientific choice you must make), **engineering** (no effect on
the science), **open math** (known unresolved issue). Earlier decisions for study E1–E6 and the FrozenLake audit stay
in docs/DECISIONS.md.

## Experiment 0 (FrozenLake)
| Decision | Status | Value / note |
|---|---|---|
| Experiment 0 results | specified | preserved untouched; exploratory only, never relabelled confirmatory (`configs/presentation/splits.yaml`) |
| FrozenLake perfect-model control | specified | `configs/frozenlake/oracle.yaml`: N {500, 10k, 100k} × 5 seeds (**provisional** grid) |
| FrozenLake horizon convention | open math | Experiment 0 is finite-horizon (H = 100, γ = 1); its trajectory KL is undiscounted. Discounted bounds (B, h_safe) do not apply to it. |
| π₀ smoothing | open math | Experiment 0's π₀ = BC with ε = 1e-3 uniform mixing: a smoothed policy, reported as such, not the raw BC policy |
| Held-out FrozenLake N | provisional (fixed 2026-11-30) | {3,900, 13,000, 42,000, 200,000}, seeds 1000–1029 (docs/DECISIONS.md "FrozenLake audit") |

## Controlled mazes (M1–M3)
| Decision | Status | Value / note |
|---|---|---|
| Mean-error targets δ̄ | specified (followup) | {0.01, 0.025, 0.05, 0.10}; the master prompt's {0.001, 0.005} can be added to `m1_matched.yaml` |
| X (pairs averaged over) | provisional | all actions of non-absorbing cells (walls are not states) |
| Error placement | provisional | mass e moves onto one successor, taken proportionally from the others: e is exact and T' stays a distribution |
| Optimism reference | specified | relative to the true optimal value: w(s') = r_next(s') + γ V*(s') (privileged; used only to build T') |
| Relevance (critical vs low) | provisional | true state-action occupancy of the fixed π₀; critical = top half of X, irrelevant = bottom half |
| Concentrated | provisional | `pert_frac` = 5% of X (most relevant for critical, least for irrelevant, random for any) |
| Impossible transitions | specified | not in the primary intervention; `m1_impossible.yaml` is a separately labelled ablation |
| Infeasible targets | specified | written as `infeasible.json`, listed in `infeasible.csv`, never dropped |
| M2 N and p grid | specified (followup) | N = 10,000; p_B ∈ {0.01, 0.05, 0.1, 0.2, 0.5}; 5 seeds (paired across p_B) |
| M3 decomposition | specified | `wmx.exact.gap_contributions`: model-occupancy form with V_true^π; equals (1/(1−γ)) E_ρ̂[R̂ − R + γ(T̂ − T)V] without terminal disagreement. A privileged diagnostic, never a predictor. |

## Procedural mazes (M4)
| Decision | Status | Value / note |
|---|---|---|
| Family | provisional | 12×12, p_wall 0.2, p_hazard 0.1, corners (same family as E6) |
| Grid | specified (followup) | 10 training mazes × N {1k, 3k, 10k, 30k, 100k} × 5 seeds = 250 runs |
| Held-out mazes | provisional | env_seed 1000–1004, all N (125 runs) — Level 5 |
| N split | provisional (fixed 2026-11-30) | fit N ≤ 10k, select at 30k, test 100k and 300k (`m4_largeN.yaml`, run after m4) |
| Bootstrap | specified | maze-cluster bootstrap (environment-aware) for N fits |
| Forms | specified | const, log, power, power+floor, logistic, broken, exponential, saturating, quadratic-in-log N (nonmonotonic). E3 keeps its own six. |

## Sokoban CNN / Transformer, Pendulum
Filled in with build Stages B–D (architecture scaling rule, training-budget convention, PPO and SAC hyper-parameters,
invalid-state convention, evaluation episodes).

## Primary metrics (all experiments)
| Decision | Status | Value / note |
|---|---|---|
| Primary exploitation metric | specified | ε*obs (chronological, `wmx.exact.eps_obs`); gap and ΔG reported separately, never as inversions |
| Inversion / decline thresholds | provisional | 0.05 and 0.1 of (ceiling − J(π₀)), as in study E1–E6 |
| Peak convention | specified | first maximum in checkpoint order; final-checkpoint maxima are censored, not infinite budgets |
