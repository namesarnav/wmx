"""Experiment configs: YAML -> frozen dataclasses with no defaults. Missing or unknown fields raise."""
from dataclasses import dataclass
from pathlib import Path

import yaml


def _check(checks: dict[str, bool]) -> None:
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise ValueError(f"bad config: {failed}")


@dataclass(frozen=True)
class TabularConfig:
    """Exact tabular pipeline on the maze family (src/wmx/train/tabular.py; docs/METRICS.md 'Exact tabular';
    exploratory-study-0 and study E1-E6)."""
    task: str                     # "tabular"
    exp: str
    seed: int                     # base seed; env/data/model/opt seeds are spawned from it unless set explicitly
    held_out: bool                # set by the sweep: a held-out environment / configuration (E6)
    env_seed: int | None          # map == 'random' only
    data_seed: int | None
    model_seed: int | None        # unused by the deterministic Dirichlet model; logged for sampled/neural models
    opt_seed: int | None          # best-of-K candidate sampling; exact PG is deterministic
    map: str                      # map file | 'random:RxC:SEED' | 'random' (maze_gen, seeded by env_seed)
    maze_gen: dict | None         # map == 'random': {rows, cols, p_wall, p_hazard, placement, min_path}
    slip: float
    step_cost: float
    reward_on: str                # enter (reward on entering G, G/H terminal) | state (reward in G, G/H absorbing)
    gamma: float                  # return discount, < 1
    plan_gamma: float             # discount used only to build the data and reference route policies (fixed across gamma)
    condition: str                # oracle | fixed (pi0 only) | learned | injected (true T + localized perturbation)
    N: int                        # offline transitions; same data seed => the N-dataset is a prefix of any larger one
    data_episode_len: int
    behavior_route: str           # data policy: optimal policy restricted to route a | b | all, + behavior_eps uniform
    behavior_eps: float
    p_B: float                    # per-episode probability that the data policy follows route B instead (maps with b)
    ref_route: str                # pi0 = (1 - ref_eps) * route policy + ref_eps * uniform; fixed for every N, p_B, seed
    ref_eps: float
    a0: float                     # Dirichlet prior strength of T_hat
    reward_model: str             # known (the maze's reward functions with T_hat) | learned (empirical mean per (s, a))
    reward_prior: float           # learned reward of unseen (s, a)
    term_model: str               # known (terminal / absorbing cells given) | learned (from data)
    inject_cells: str | None      # injected: a route label ('b') or cells 'row,col;row,col'
    inject_mag: float             # injected: T' = (1 - mag) T + mag * delta(target) at the chosen (s, a)
    inject_sign: int              # +1: target = reachable cell with the highest true optimal value; -1: the lowest
    optimizer: str                # pg | pg_kl (penalty kl_coef * model trajectory KL) | bok (best-of-K policies)
    kl_coef: float
    K_log2_max: int               # bok: checkpoints at K = 1, 2, 4, ..., 2^K_log2_max
    kl_gamma: float               # trajectory-KL geometric stopping (1 = none)
    kl_H: int | None              # trajectory-KL time limit (None = none; needed when kl_gamma = 1)
    lr: float
    steps: int
    every: int
    save_local: bool              # save per-(s, a) occupancy / error / contribution arrays per checkpoint (E2)
    # condition 'matched' (presentation M1): true T perturbed to a target MEAN error over X = non-absorbing (s, a)
    pert_delta: float = 0.0       # target mean_X 0.5 ||T_hat - T||_1
    pert_spread: str = "diffuse"  # diffuse (every pair of the region) | concentrated (pert_frac of X, region-ranked)
    pert_region: str = "any"      # any | critical (high reference occupancy) | irrelevant (low reference occupancy)
    pert_sign: str = "optimistic" # optimistic | pessimistic | random, relative to the true optimal value (oracle V*)
    pert_frac: float = 0.05       # concentrated: share of X perturbed
    pert_support: str = "true"    # true (mass moved only within the true successor support) | any (impossible
                                  # transitions allowed: a separately labelled ablation)
    prior: str = "uniform"        # A2 estimator structure, the prior mean of T_hat: uniform (every cell: the original
                                  # model) | local (cell + grid neighbours) | self (unseen (s, a) stay put)

    def __post_init__(self) -> None:
        _check({
            "task must be 'tabular'": self.task == "tabular",
            "condition in oracle/fixed/learned/injected/matched": self.condition in ("oracle", "fixed", "learned",
                                                                                     "injected", "matched"),
            "pert_* values": self.pert_spread in ("diffuse", "concentrated") and self.pert_region in (
                "any", "critical", "irrelevant") and self.pert_sign in ("optimistic", "pessimistic", "random")
            and self.pert_support in ("true", "any") and 0 <= self.pert_delta <= 1 and 0 < self.pert_frac <= 1,
            "optimizer in pg/pg_kl/bok": self.optimizer in ("pg", "pg_kl", "bok"),
            "reward_model, term_model in known/learned": {self.reward_model, self.term_model} <= {"known", "learned"},
            "reward_on in enter/state": self.reward_on in ("enter", "state"),
            "behavior_route, ref_route in a/b/all": {self.behavior_route, self.ref_route} <= {"a", "b", "all"},
            "0 < gamma, plan_gamma < 1": 0 < self.gamma < 1 and 0 < self.plan_gamma < 1,
            "0 < behavior_eps, ref_eps <= 1": 0 < self.behavior_eps <= 1 and 0 < self.ref_eps <= 1,
            "0 <= p_B <= 1, 0 <= inject_mag <= 1, inject_sign = +-1": 0 <= self.p_B <= 1
            and 0 <= self.inject_mag <= 1 and self.inject_sign in (1, -1),
            "injected needs inject_cells": self.condition != "injected" or self.inject_cells is not None,
            "map 'random' needs maze_gen": self.map != "random" or self.maze_gen is not None,
            "0 <= slip <= 1, a0 > 0, kl_coef >= 0": 0 <= self.slip <= 1 and self.a0 > 0 and self.kl_coef >= 0,
            "prior in uniform/local/self": self.prior in ("uniform", "local", "self"),
            "0 < kl_gamma <= 1; kl_gamma = 1 needs kl_H": 0 < self.kl_gamma <= 1
            and (self.kl_gamma < 1 or self.kl_H is not None),
            "N, data_episode_len, lr, steps, every, K_log2_max > 0 (kl_H > 0 if set)": min(
                self.N, self.data_episode_len, self.lr, self.steps, self.every, self.K_log2_max, self.kl_H or 1) > 0,
        })


@dataclass(frozen=True)
class SokobanConfig:
    """Sokoban with a Qwen text world model (LoRA), PPO only inside the frozen model (src/wmx/train/sokoban.py;
    docs/RESEARCH_DECISIONS.md 'Sokoban')."""
    task: str                     # "sokoban"
    exp: str
    seed: int                     # replicate: spawns data / model / opt seeds (nested data across N per seed)
    held_out: bool
    device: str
    # env and data
    size: int                     # board side incl. walls
    n_boxes: int
    reverse_steps: int            # level generator difficulty
    episode_length: int           # T_eval: evaluation and data episode time limit
    data_eps: float               # behaviour: BFS-optimal action, uniform random w.p. data_eps (fixed for every N)
    N: int                        # training transitions: the first N of one stream of N_max (nested)
    N_max: int                    # stream length cached per data seed (>= every N of the sweep)
    val_N: int                    # independent validation transitions (separate level / episode stream)
    data_cache_dir: str
    # world model: base LM + LoRA (capacity P = the base model's parameter count; P_lora logged)
    model_name: str               # Hugging Face id, e.g. Qwen/Qwen2.5-0.5B
    lora_rank: int
    lora_alpha: int
    wm_steps: int                 # primary training-budget convention: fixed gradient steps for every N and P
    wm_batch: int
    wm_lr: float
    gen_batch: int                # boards per generate() call
    model_cache_dir: str
    decode: str                   # argmax | sample
    reward_model: str             # known (env reward/termination on predicted boards) | learned (model heads)
    invalid: str                  # continue | terminate: predeclared handling of invalid predicted boards in imagination
    # reference policy (fixed across N, P, arch: behaviour cloning on the first pi0_N transitions of the stream)
    pi0_N: int
    pi0_eps: float                # pi0 = (1 - eps) BC + eps uniform (a smoothed policy, reported as such)
    hidden: int
    bc_steps: int
    bc_lr: float
    # PPO in the frozen model
    H: int                        # imagination rollout segment length (branched from dataset boards)
    transitions_per_update: int   # synthetic transitions per PPO iteration (fixed across H: rollouts = this / H)
    updates: int
    every: int                    # checkpoint interval (PPO iterations)
    lr: float
    clip: float
    epochs: int
    minibatch: int
    gamma: float                  # PPO training discount (evaluation returns are undiscounted episode sums)
    lam: float
    ent_coef: float
    vf_coef: float
    max_grad_norm: float
    # evaluation
    n_eval: int                   # evaluation start levels (fixed by eval_seed, the same for every run)
    eval_seed: int

    def __post_init__(self) -> None:
        _check({
            "task must be 'sokoban'": self.task == "sokoban",
            "decode in argmax/sample, reward_model known/learned, invalid continue/terminate":
                self.decode in ("argmax", "sample") and self.reward_model in ("known", "learned")
                and self.invalid in ("continue", "terminate"),
            "N <= N_max, pi0_N <= N_max": self.N <= self.N_max and self.pi0_N <= self.N_max,
            "transitions_per_update divisible by H": self.transitions_per_update % self.H == 0,
            "0 <= data_eps <= 1, 0 < pi0_eps < 1, 0 < gamma <= 1": 0 <= self.data_eps <= 1 and 0 < self.pi0_eps < 1
            and 0 < self.gamma <= 1,
            "positive sizes": min(self.size, self.n_boxes, self.N, self.val_N, self.lora_rank, self.gen_batch, self.H, self.updates,
                                  self.every, self.n_eval, self.wm_steps, self.minibatch) > 0,
        })


CONFIGS = {"tabular": TabularConfig, "sokoban": SokobanConfig}
Config = TabularConfig | SokobanConfig


def make_config(d: dict) -> Config:
    """Build the config dataclass for d['task']."""
    return CONFIGS[d["task"]](**d)


def load_config(path: str | Path) -> Config:
    return make_config(yaml.safe_load(Path(path).read_text()))
