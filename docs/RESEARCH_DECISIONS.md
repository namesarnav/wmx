# Research decisions registry (master prompt §62)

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

## Sokoban CNN / Transformer (configs/sokoban_wm/)
| Decision | Status | Value / note |
|---|---|---|
| Levels | provisional | 6×6 incl. walls, 2 boxes, reverse-play generator (30 steps; solvable by construction), T_eval = 30 |
| Level splits | provisional | training data, validation data and evaluation start levels come from three independent generator seed streams of the same distribution (same-distribution evaluation, independent episodes). Unseen-layout generalisation is not part of the pilot. |
| Behaviour policy | provisional | BFS-optimal action, uniform random w.p. 0.2; identical for every N (competence does not grow with N) |
| Nested data | specified | one stream of N_max per data seed; the N-dataset is its first N transitions |
| Representation | specified | 7-class cell grid (lossless); the policy sees the flattened one-hot grid for every architecture |
| Output factorisation | specified | CNN: independent categorical cells; Transformer: autoregressive over cells after [a, x] |
| Decoding | provisional | `argmax` (deterministic) for every capacity; `sample` is an ablation |
| Reward / termination | provisional | `known`: the env's reward and solved-test on predicted boards (isolates transitions); `learned` heads are an ablation |
| Invalid boards | provisional | `continue` (never repaired; rates logged per check); `terminate` is an ablation |
| Capacity scaling rule | provisional | width only, depth 4 fixed (CNN channels / Transformer d_model, 4 heads); exact parameter counts logged |
| Training budget | provisional | fixed 20,000 steps × batch 256 for every N and P (epochs and validation loss logged: large models may be under-trained — say so) |
| Reference policy | provisional | BC on the first 10,000 transitions, ε = 0.01 uniform mixing (a smoothed policy); the same for every N, P, arch |
| PPO | provisional | lr 3e-4, clip 0.2, 4 epochs, minibatch 500, γ 0.99, λ 0.95, no entropy bonus, 4,000 synthetic transitions per iteration, 300 iterations, checkpoint every 10 (VERIFY on the screening run) |
| Rollouts | provisional | branched from dataset boards, H = 10 primary; restarts logged; truncation bootstraps, model termination does not |
| Evaluation | provisional | 256 fixed levels (eval_seed), stochastic policy, undiscounted return over T_eval; per-episode returns stored (bootstrap of ε*obs over levels) |
| Pilot grid | specified (followup) | N {10k, 50k, 100k} × P {10k, 100k, 1M} × 3 seeds; exploratory only |

## Tabular A2 estimator structure (configs/study/a2.yaml)
| Decision | Status | Value / note |
|---|---|---|
| What A2 varies | specified | estimator structure, never called capacity scaling: Dirichlet prior strength a0 × prior mean |
| Prior means | provisional | uniform over cells (the original model), local (cell + grid neighbours, from map geometry only), self (unseen pairs stay put) |
| Grid | provisional | a0 {0.01, 0.1, 1, 10} × N {500, 2k, 10k} × two-route map + one 12×12 maze × 20 seeds |
| A3 | specified | PG vs best-of-K on the same model and π₀: study `e6_opt` (optimizers at matched imagined return) |

## Setting C: Pendulum, Hopper, HalfCheetah (configs/pendulum, hopper, halfcheetah)
| Decision | Status | Value / note |
|---|---|---|
| Behaviour (Pendulum) | provisional | uniform random actions, 200-step episodes |
| Behaviour (Hopper, HalfCheetah) | confirm | a true-simulator SAC actor (`scripts/run/continuous.sh sac`, seed 0) mixed with uniform actions w.p. 0.3 per step; identical for every N. Uniform-only data is the debug setting (Hopper episodes end within tens of steps). |
| Nested data | specified | one stream of N_max = 1M per data seed; N-datasets are prefixes; validation is an independent stream |
| Termination | specified | stored separately from truncation; Hopper: learned continuation head (`term_model: learned`); Pendulum / HalfCheetah: none |
| Model | provisional | 5 Gaussian MLP members (Hopper 4 hidden layers, Pendulum 3) over normalised [Δs, r] + continuation logit; P per member, ensemble size fixed |
| Sampling | provisional | TS1 (random member + Gaussian noise); deterministic ensemble mean is the ablation (`ensemble.yaml`) |
| Training budget | provisional | fixed gradient steps for every N and P (Hopper 100k × 256, Pendulum 20k × 256); epochs logged |
| Reward | provisional | Pendulum `known` (its reward function on model states); Hopper / HalfCheetah `learned` (their reward needs the unobserved x position) |
| SAC | provisional | automatic temperature, twin + target critics, synthetic replay only, H = 5 (Hopper) / 10 (Pendulum), 1,000 iterations × 250 updates (Hopper) |
| Reference return | specified | Pendulum: reward upper bound 0; Hopper / HalfCheetah: J_ref = final evaluation of the SAC runs, averaged over seeds (`scripts/scaling.py reference`), used only for normalisation |
| Grids | specified (master prompt §16) | C1 N {5k, 10k, 30k, 100k, 300k, 1M}; C2 P {10k, 30k, 100k, 300k, 1M}; C4 H {1, 3, 5, 10, 20, 50, 100}; largest N and P held out |
| Evaluation | provisional | 16 (Hopper) / 32 (Pendulum) fixed initial states (eval_seed), stochastic policy, ordinary return without entropy; model return weighted by predicted continuation |

## Setting D: Crafter (configs/crafter)
| Decision | Status | Value / note |
|---|---|---|
| Data | provisional | one online DreamerV3 run (1.1M steps) converted to offline data; episodes taken in a seed-fixed random order, so N-datasets are nested and every N sees the same episode mixture. The behaviour is a mixture over training time (record this; it is not a single fixed policy). |
| Validation | provisional | 20k steps of other episodes (`val_N`) |
| RSSM objective | specified | the implemented loss: L_obs + L_rew + L_cont + 0.5 max(1, KL[sg(q)‖p]) + 0.1 max(1, KL[q‖sg(p)]) (DreamerV3-style KL balancing with free nats; not a claim of version compatibility) |
| Evaluation | provisional | 16 fixed Crafter worlds (eval_seed 777000+) for both the real and the imagined episodes, so returns are paired |
| Return | specified | environment reward; achievements logged separately and never substituted |
| Grids | specified (master prompt §17) | D1 N {50k, 100k, 300k, 1M}; D2 size {xs, s, m, l} (VERIFY ≈ 1M–20M parameters); D4 H {5, 10, 15, 30, 50}; joint grid kept |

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
