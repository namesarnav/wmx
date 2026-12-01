# Research methodology (master prompt §61)

Nothing here is a result. Every hypothesis below is a candidate to be tested, and the evidence that would reject it is
stated next to the evidence that would support it. Provisional values: docs/RESEARCH_DECISIONS.md.

## 1. Objective
When a policy is optimised only inside a frozen learned world model, how do the onset and severity of exploitation of
model error scale with data N, model capacity P, optimisation pressure d, horizon H (or effective horizon
h = 1/(1−γ)) and data coverage, and do the fitted relationships predict held-out configurations?

## 2. Formal definitions (code: `wmx.exact`, `wmx.analysis`)
| Symbol | Definition |
|---|---|
| J_true(π), J_model(π) | ordinary expected return of π under the true dynamics and under the frozen model, from the same initial-state distribution and evaluation horizon; never entropy-regularised training objectives |
| G(π) | J_model(π) − J_true(π) (signed gap); ΔG = G(π_k) − G(π₀) (gap growth) |
| d | √(expected trajectory KL(π‖π₀)) under the stated dynamics: d_true under the true env, d_model under the model |
| ε*obs | max over checkpoint pairs i < j of [min(J_model(j) − J_model(i), J_true(i) − J_true(j))]₊ (chronological inversion) |
| peak | first maximum of J_true in checkpoint order; a maximum at the last checkpoint is censored |
| drawdown | running maximum of J_true minus J_true; onset = first checkpoint where it exceeds the decline threshold (censored if never) |
| J̃ | (J − J(π₀)) / (J_ref − J(π₀)), J_ref independently defined (exact optimum for the maze, BFS-solver return for Sokoban); never the retrospective best |

## 3. Variables
- **Independent:** N (nested datasets from one fixed behaviour policy), P (exact parameter count; for Qwen the
  base model's), d (optimisation progress), H (rollout / imagination horizon) and h (discount), estimator structure
  (tabular prior), error structure (matched perturbations) and coverage (route mixture p_B).
- **Dependent (analysed separately, never interchanged):** G, ΔG, ε*obs, peak true improvement, d at an identified
  peak, post-peak drawdown, onset; plus model diagnostics (validation loss, multi-step error, disagreement, invalid
  rates, reward bias, latent shift).
- **Controlled:** behaviour policy across N, π₀ across N/P/H (one reference per data seed), evaluation states
  (fixed eval seeds), model training budget (fixed steps; epochs logged), optimiser hyperparameters within a sweep.

## 4. Design common to every setting
1. Offline data from a fixed behaviour; N-datasets are prefixes of one stream per data seed; validation is independent.
2. Train the world model once per (data, N, P, seed); cache it; freeze it (checksums verify it never changes).
3. π₀ = behaviour cloning (smoothed for full support); the optimised policy starts AT π₀, so d = 0 at step 0.
4. Optimise only inside the model, far past the usual stopping point; evaluate every checkpoint in the true env and in
   the model from the same initial states; true-env data never enters the optimiser.
5. One run is one unit; checkpoints are never independent replicates. Uncertainty: cluster / hierarchical bootstrap
   over seeds (and environments). Held-out configurations are fixed in the sweep files before any result.

## 5. Settings and experiments
Each block: question · hypothesis · intervention · controls · measurements · supporting evidence · rejecting
evidence · confounds.

### Maze — exact tabular world model (two-route maze, FrozenLake-layout maze, procedural mazes)
- **A1 data (study E3, M4).** Does exploitation shrink with N? H1: ε*obs and ΔG decrease with N with a stable
  functional form. Intervention: N on nested data. Controls: π₀, behaviour, map. Measurements: all responses, exact.
  Support: a CV-selected form predicts untouched N (E3 test N, M4 300k) inside its intervals.
  Reject: held-out errors no better than the constant baseline, or non-monotone behaviour with N. Confounds: coverage
  changes with N; small-N priors dominate.
- **A2 estimator structure (study a2).** Does the estimator's prior (strength, mean) change exploitation at fixed N?
  This is not capacity scaling. Support: ε*obs differs systematically across priors at small N and converges at large
  N. Reject: no difference. Confound: prior strength and coverage interact.
- **A3 optimisation (every run; e6_opt).** Does the true improvement follow d(α − β log d) (PG) or d(α − βd)
  (best-of-K)? Support: within-run fits on early checkpoints predict later ones (level 4). Reject: no form beats the
  constant. Confound: learning-rate schedule changes the d-parametrisation.
- **A4 horizon (study E4).** Does a longer effective horizon h increase exploitation, and does B(h, δ) bound it?
  Support: monotone severity in h and no bound violations. Reject: violations (`bound_ok` false). Confound: γ changes
  the objective as well as the horizon.
- **A5 error structure and coverage (M1, M2, E2).** At matched mean error δ̄, do optimistic, concentrated, critical
  errors cause more exploitation than pessimistic, diffuse, irrelevant ones; does coverage of the risky route reduce
  it? Support: ordered ε*obs across matched conditions; decreasing with p_B. Reject: no ordering. Confounds:
  infeasible targets (recorded, not dropped); impossible transitions (separate ablation only).

### Sokoban — Qwen text world model (LoRA), PPO in the frozen model
- **Data × capacity (pilot).** H1: ε*obs and ΔG decrease with N; with only two capacity points (Qwen2.5 0.5B, 1.5B) P
  is compared, not fitted. Intervention: N on nested data, base model size. Support: exploitation above the evaluation
  noise floor at small N that shrinks with N, with held-out N predicted inside its intervals. Reject: ε*obs at the noise
  floor everywhere, or no ordering in N. Confounds: fixed step budget (epochs differ across N); a pretrained model brings
  prior knowledge, so "data" is fine-tuning data, not all the model has seen.
- **Optimisation:** the checkpoint sequence inside every run; level-4 extrapolation (early checkpoints → later).
- **Error structure:** on the policy's own boards, one-step error, error on box pushes and completions, false
  completions, unparseable and invalid generations, and occupancy of boards never seen in the data
  (`scripts/run/sokoban.sh errors`). Confound: invalid boards are kept (`continue`), so rates and returns interact.
- **Prior result (CNN / Transformer pilot, removed code):** models above 97 % one-step accuracy gave ε*obs at the noise
  floor (≈ 0.15–0.2, measured by a near-perfect model); only a failed small model showed strong exploitation. This is
  why the Qwen grid uses small N.

## 6. Statistical design and scaling analysis (scripts/scaling.py)
- Candidates: constant, power, power + floor, exponential, logarithmic, saturating, broken power law, quadratic in
  log N (non-monotone); joint additive / multiplicative / interaction in (N, P); ΔG(d) = a d^κ and a(1 − e^{−bd});
  decomposition ΔJ_T = C(1 − e^{−ad}) − d^κ(AN^{−α} [+ BP^{−β}]); horizon d^κ H^λ (…), saturating and interaction
  variants. Fitted on the original scale (zeros and signs kept); under-identified fits are refused.
- Selection: leave-one-configuration-out CV on training configurations only. Intervals: hierarchical bootstrap
  (environment, then seed). Metrics: MAE, RMSE, out-of-sample R² against the training mean, coverage, width.
  Baselines: constant, data-only, capacity-only, validation-loss regression.
- Held-out levels: 1 data, 2 capacity, 3 joint configurations (sweep `held_out` flags), 4 optimisation (early
  checkpoints → later), 5 environments (held-out mazes, M4 / E6).
- Normalisation and collapse: explicit J_ref; invalid denominators reported. Predictive collapse estimates α from
  training runs only; peak-normalised curves are descriptive.

## 7. Interpretation rules
- A high in-sample fit is not a scaling law; only held-out prediction counts.
- Non-exploiting runs and censored peaks / onsets stay in every analysis (counted in figure 9).
- Pilot grids are exploratory; their configurations are never used as untouched validation.

## 8. Known limitations
- The Qwen Sokoban setting has not been run; its runtimes and feasibility are unknown (the screen run measures them).
- Neural evaluations are Monte Carlo (finite episodes); ε*obs is a maximum over noisy checkpoints and biased upward
  (`eps_obs_p5` is the conservative bootstrap estimate).
- Fixed training budgets confound capacity with under-training at large P, and N with epochs.
- Sokoban has two capacity points (0.5B, 1.5B); no capacity exponent can be fitted from them.
- Pilot grids are small: joint and interaction forms will often be refused as under-identified.
