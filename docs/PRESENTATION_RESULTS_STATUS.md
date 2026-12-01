# Presentation results status

**Nothing in the presentation suite has been executed.** No test has been run, no result exists, no runtime has
been measured. Live status: `scripts/run/presentation.sh status` (writes `results/analysis/presentation/status.csv`).
Update this file by hand when you freeze results (Dec 9).

| Experiment | Code | Results | Notes |
|---|---|---|---|
| Experiment 0 (FrozenLake) | existing | exist (exploratory, preserved) | `results/analysis/frozenlake/` untouched; audit outputs go to `frozenlake_audit/` |
| fl_audit / fl_verify | written | none | |
| fl_oracle | written | none | perfect-model control |
| fl_heldout | written | none | untouched N, fresh seeds |
| m1 matched error | written | none | infeasible targets are recorded, not dropped |
| m2 coverage | written | none | |
| m4 procedural mazes (+ held-out scale) | written | none | |
| CNN1–CNN5 | written | none | |
| Transformer | written | none | autoregressive decoding cost unmeasured |
| Pendulum | written | none | optional |
| Figures | written | none | |

## Known implementation limitations (read before presenting)
1. Untested code. Everything in Stages A–D was written without running it; expect first-run fixes.
2. Experiment 0 saved no policies, so its trajectory-KL check regenerates 6 runs in memory (deterministic seeds).
3. Experiment 0 is finite-horizon (γ = 1, H = 100): discounted bounds do not apply to it.
4. Sokoban evaluation uses 256 fixed levels and stochastic policies: J estimates carry Monte Carlo error. ε*obs is a
   maximum over noisy checkpoints, so it is biased upward; `eps_obs_p5` (paired level bootstrap, 5th percentile)
   is the conservative estimate.
5. Sokoban model capacity scales width only at a fixed training budget; P = 1M models may be under-trained at that
   budget (epochs and validation losses are logged; report this beside any capacity effect).
6. PPO value targets ignore the episode clock (the policy and critic do not see time); time-limit truncation is
   bootstrapped.
7. The 3×3 neural pilot supports exploratory trends only; additive / interaction N×P forms are flagged as
   under-identified on it.
8. Transformer prediction is autoregressive over 36 cells per step: imagination is far slower than the CNN.
9. Pendulum: uniform-random behaviour data and the reward upper bound 0 as the normalisation reference.
10. Unseen-layout generalisation for Sokoban is not part of the pilot (same-distribution evaluation only).

## Master-prompt components not built for the presentation
See `docs/IMPLEMENTATION_STATUS.md`.
