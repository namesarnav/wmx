# Research decisions registry (master prompt §62)

Categories: **specified** (given in updates/prompt.md or updates/followup.md), **provisional** (a default chosen for
the build; needs your confirmation), **confirm** (a scientific choice you must make), **engineering** (no effect on
the science), **open math** (known unresolved issue). Decisions taken for maze study E1–E6 are in docs/STUDY.md.

## Scope (2026-12-01)
| Decision | Status | Value / note |
|---|---|---|
| Settings | specified | two only: maze (exact tabular world model) and Sokoban (Qwen + LoRA text world model). MuJoCo, Crafter, FrozenLake Experiment 0 and the CNN / Transformer Sokoban models were removed (git tag `pre-two-settings`). |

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

## Tabular A2 estimator structure (configs/study/a2.yaml)
| Decision | Status | Value / note |
|---|---|---|
| What A2 varies | specified | estimator structure, never called capacity scaling: Dirichlet prior strength a0 × prior mean |
| Prior means | provisional | uniform over cells (the original model), local (cell + grid neighbours, from map geometry only), self (unseen pairs stay put) |
| Grid | provisional | a0 {0.01, 0.1, 1, 10} × N {500, 2k, 10k} × two-route map + one 12×12 maze × 20 seeds |
| A3 | specified | PG vs best-of-K on the same model and π₀: study `e6_opt` (optimizers at matched imagined return) |

## Sokoban with a Qwen text world model (configs/sokoban/)
| Decision | Status | Value / note |
|---|---|---|
| Levels | provisional | 6×6 incl. walls, 2 boxes, reverse-play generator (30 steps; solvable by construction), T_eval = 30 |
| Making errors happen | provisional | small N {1K, 3K, 10K}: the CNN pilot (N ≥ 10K) gave near-perfect models and no exploitation above noise. Bigger boards (e.g. 3 boxes) are the alternative — **confirm** |
| Level splits | provisional | training data, validation data and evaluation levels come from three independent generator seed streams of the same distribution |
| Behaviour policy | provisional | BFS-optimal action, uniform random w.p. 0.2; identical for every N |
| Nested data | specified | one stream of N_max = 30K per data seed; the N-dataset is its first N transitions |
| World model | provisional | Qwen2.5 base model + LoRA (rank 16, α 32, all attention and MLP projections), float32; text format `Board / Action / Next: board, Reward, Done` |
| Capacity P | **confirm** | P = the base model's parameter count (0.5B, 1.5B); the trainable LoRA count is logged as `P_lora`. Only two capacity points: a capacity trend is not identifiable from them |
| Training budget | provisional | fixed 3,000 steps × batch 32 for every N and P (epochs logged; N = 1K sees 96 epochs, N = 10K 9.6) |
| Decoding | provisional | greedy generation; temperature-1 sampling is the ablation (`decode: sample`) |
| Unparseable output | provisional | a generation that is not a well-formed board / reward / done ends the imagined episode (x' = x, counted as invalid and as `unparseable`) |
| Reward / termination | provisional | `known`: the env's reward and solved-test on the predicted board; the model's generated reward / done is the ablation |
| Invalid boards | provisional | `continue` (never repaired; rates logged per check); `terminate` is an ablation |
| Reference policy | provisional | BC on the first 10,000 transitions, ε = 0.01 uniform mixing; the same for every N and P |
| PPO | provisional | lr 3e-4, clip 0.2, 4 epochs, minibatch 250, γ 0.99, λ 0.95, no entropy bonus, H = 10, 1,000 synthetic transitions per iteration (each is one LLM generation), 200 iterations, checkpoint every 10 (VERIFY on the screening run) |
| Evaluation | provisional | 128 fixed levels (eval_seed), stochastic policy, undiscounted return over T_eval; per-episode returns stored |
| Noise floor | confirm | add a true-simulator control (model = real dynamics) so ε*obs can be compared with pure evaluation noise; not yet implemented |
| Pilot grid | provisional | N {1K, 3K, 10K} × Qwen2.5 {0.5B, 1.5B} × 3 seeds = 18 runs; exploratory only |

## Scaling analysis (scripts/scaling.py)
| Decision | Status | Value / note |
|---|---|---|
| Form selection | provisional | leave-one-configuration-out CV error on training configurations only; held-out runs never enter fitting or selection |
| Prediction intervals | provisional | 2.5–97.5% of refits on hierarchical bootstrap resamples (environment, then seed) of the training runs |
| Out-of-sample R² | specified | against the training mean |
| Decline threshold without a ceiling | provisional | decline_frac × observed range (max J_true − J_0), labelled `room_basis = observed range`; ε*obs_rel left NaN |
| Exploitation onset | provisional | first checkpoint whose running drawdown ≥ the decline threshold; NaN = censored (counted, never dropped) |
| Collapse | specified | predictive: N^α ΔG(d) with α from training runs only; peak-normalised curves are descriptive only |

## Primary metrics (all experiments)
| Decision | Status | Value / note |
|---|---|---|
| Primary exploitation metric | specified | ε*obs (chronological, `wmx.exact.eps_obs`); gap and ΔG reported separately, never as inversions |
| Inversion / decline thresholds | provisional | 0.05 and 0.1 of (ceiling − J(π₀)), as in study E1–E6 |
| Peak convention | specified | first maximum in checkpoint order; final-checkpoint maxima are censored, not infinite budgets |
