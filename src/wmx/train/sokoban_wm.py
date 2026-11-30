"""Sokoban, neural world model, PPO only inside the frozen model (presentation CNN1-CNN5 / Transformer; master
prompt Setting B, §7 protocol).

  1 data      one stream of N_max transitions per data seed (BFS-optimal behaviour + data_eps random actions, fixed
              for every N); the N-dataset is its first N transitions (nested). Validation: an independent stream.
  2 pi0       behaviour cloning on the first pi0_N transitions: the SAME reference policy for every N, P and arch
  3 model     CNN / Transformer trained on the N-dataset (cached by its config), validated, then frozen (hash)
  4 PPO       branched H-step rollouts in the frozen model from dataset boards; synthetic data only
  5 evaluate  every checkpoint on the SAME fixed evaluation levels, independently in the true env and in the model
              (undiscounted episode return over T_eval = episode_length), with trajectory KL to pi0 under each dynamics
              and invalid-board diagnostics of the imagined rollouts. True returns never reach the optimiser.
Reward: known (the env's reward / termination applied to predicted boards; isolates transition error) or learned
(model heads). Invalid predicted boards are never repaired; `invalid` = continue | terminate is predeclared.
"""
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.distributions import kl_divergence
from torch.nn import functional as F

from wmx.config import SokobanWMConfig
from wmx.envs.sokoban import (SokobanEnv, board_checks, distances, from_grid, generate, greedy_action, known_reward,
                              step_board, to_grid)
from wmx.exact import eps_obs
from wmx.models import grid_wm
from wmx.policies import ppo
from wmx.policies.actor_critic import DiscreteActor
from wmx.utils import checksum, file_lock, get_device, start_run

CHECKS = ("invalid", "missing_agent", "duplicate_agent", "box_count", "box_on_wall", "wall_changed", "goal_changed",
          "invalid_box_move", "deadlock_box_moved")


def seeds(cfg: SokobanWMConfig) -> dict[str, int]:
    kids = np.random.SeedSequence(cfg.seed).spawn(4)
    return {k: int(c.generate_state(1)[0]) for k, c in zip(("data", "val", "model", "opt"), kids)}


def _key(*parts) -> str:
    return hashlib.sha1(repr(parts).encode()).hexdigest()[:12]


# ------------------------------------------------------------------ data
def collect(cfg: SokobanWMConfig, seed: int, n: int) -> dict[str, np.ndarray]:
    """n transitions of whole episodes (the last one cut at n). Fields per master prompt §6."""
    rng, env = np.random.default_rng(seed), SokobanEnv(cfg.episode_length)
    out = {k: [] for k in ("x", "a", "r", "x2", "terminated", "truncated", "episode", "t", "level")}
    ep = 0
    while len(out["a"]) < n:
        b = env.reset(generate(rng, cfg.size, cfg.n_boxes, cfg.reverse_steps))
        level, dist, done, t = to_grid(b), distances(b), False, 0
        while not done and len(out["a"]) < n:
            a = int(rng.integers(4)) if rng.random() < cfg.data_eps else greedy_action(b, dist, rng)
            b2, r, term, done = env.step(a)
            for k, v in dict(x=to_grid(b), a=a, r=r, x2=to_grid(b2), terminated=term, truncated=done and not term,
                             episode=ep, t=t, level=level).items():
                out[k].append(v)
            b, t = b2, t + 1
        ep += 1
    return {k: np.asarray(v) for k, v in out.items()}


def stream(cfg: SokobanWMConfig, seed: int, n: int, tag: str) -> dict[str, np.ndarray]:
    """Cached transition stream (dataset seed, env and behaviour settings in the file name)."""
    key = _key(tag, cfg.size, cfg.n_boxes, cfg.reverse_steps, cfg.episode_length, cfg.data_eps, seed, n)
    path = Path(cfg.data_cache_dir) / f"{tag}_seed={seed}_n={n}_{key}.npz"
    with file_lock(path):
        if not path.exists():
            d = collect(cfg, seed, n)
            meta = dict(env="sokoban", size=cfg.size, n_boxes=cfg.n_boxes, reverse_steps=cfg.reverse_steps,
                        episode_length=cfg.episode_length, dataset_seed=seed,
                        behavior=f"bfs_optimal+uniform(eps={cfg.data_eps})")
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, meta=json.dumps(meta), **d)
            tmp.rename(path)                                                    # atomic
    z = np.load(path)
    return {k: z[k] for k in z.files if k != "meta"}


def head(d: dict, n: int) -> dict:
    return {k: v[:n] for k, v in d.items()}


def tens(d: dict, device) -> dict:
    return {k: torch.as_tensor(v, device=device) for k, v in d.items()}


def enc(x: torch.Tensor) -> torch.Tensor:
    """Policy observation: one-hot cells, flattened (shared by every architecture and N)."""
    return F.one_hot(x, 7).flatten(1).float()


# ------------------------------------------------------------------ reference policy and world model
def reference(cfg: SokobanWMConfig, data: dict, seed: int, device) -> DiscreteActor:
    key = _key("pi0", cfg.size, cfg.pi0_N, cfg.pi0_eps, cfg.hidden, cfg.bc_steps, cfg.bc_lr, seed,
               cfg.n_boxes, cfg.reverse_steps, cfg.episode_length, cfg.data_eps)
    path = Path(cfg.model_cache_dir) / f"pi0_{key}.pt"
    pi0 = DiscreteActor(cfg.size**2 * 7, cfg.hidden, 4, cfg.pi0_eps).to(device)
    with file_lock(path):
        if not path.exists():
            torch.manual_seed(seed)
            x, a = enc(torch.as_tensor(data["x"][:cfg.pi0_N], device=device)), torch.as_tensor(data["a"][:cfg.pi0_N],
                                                                                              device=device)
            opt, g = torch.optim.Adam(pi0.parameters(), lr=cfg.bc_lr), torch.Generator().manual_seed(seed)
            for _ in range(cfg.bc_steps):
                i = torch.randint(len(a), (256,), generator=g).to(device)
                loss = -pi0.log_prob_data(x[i], a[i]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            torch.save(pi0.state_dict(), path)
    pi0.load_state_dict(torch.load(path, map_location=device))
    return pi0.requires_grad_(False).eval()


@torch.no_grad()
def validate(wm, val: dict, cfg: SokobanWMConfig, device, k_steps: int = 5) -> dict:
    """Independent validation: teacher-forced cell CE, decoded one-step board accuracy, reward / done errors of both
    reward conventions, invalid-board rate, and open-loop k-step board accuracy along validation episodes."""
    out, n = {k: 0.0 for k in ("cell_ce", "board_acc", "invalid", "r_err_known", "r_err_learned", "done_acc")}, 0
    g = torch.Generator(device=device).manual_seed(0)
    for i in range(0, len(val["a"]), 1024):
        b = {k: v[i:i + 1024] for k, v in val.items()}
        logits, rh, dh = wm(b["x"], b["a"], b["x2"])
        x2, _, _ = wm.predict(b["x"], b["a"], cfg.decode, g)
        rk, solved = known_reward(b["x"], x2)
        m = len(b["a"])
        out["cell_ce"] += F.cross_entropy(logits.reshape(-1, 7), b["x2"].reshape(-1), reduction="sum").item() / cfg.size**2
        out["board_acc"] += (x2 == b["x2"]).flatten(1).all(1).float().sum().item()
        out["invalid"] += board_checks(b["x"], b["a"], x2, b["level"], cfg.n_boxes)["invalid"].float().sum().item()
        out["r_err_known"] += (rk - b["r"].float()).abs().sum().item()
        out["r_err_learned"] += (rh - b["r"].float()).abs().sum().item()
        out["done_acc"] += ((dh > 0) == b["terminated"]).float().sum().item()
        n += m
    out = {f"val_{k}": v / n for k, v in out.items()}
    # open-loop multi-step accuracy from validation episode starts, following the recorded actions
    starts = torch.nonzero(val["t"] == 0).flatten()[:512]
    x = val["x"][starts]
    for k in range(k_steps):
        idx = starts + k
        ok = (idx < len(val["a"])) & (val["episode"][idx.clamp(max=len(val["a"]) - 1)] == val["episode"][starts])
        if not ok.any():
            break
        x = x[ok]
        starts, idx = starts[ok], idx[ok]
        x, _, _ = wm.predict(x, val["a"][idx], cfg.decode, g)
        out[f"val_board_acc_k{k + 1}"] = (x == val["x2"][idx]).flatten(1).all(1).float().mean().item()
    return out


def world_model(cfg: SokobanWMConfig, train: dict, val: dict, seeds_: dict, device) -> tuple[torch.nn.Module, dict]:
    """Train (or load the cached) world model for this (data seed, N, arch, P, budget, model seed); frozen on return."""
    width, p_exact = grid_wm.width_for(cfg.arch, cfg.P, cfg.size, cfg.depth, cfg.heads)
    key = _key(cfg.arch, cfg.size, cfg.n_boxes, cfg.reverse_steps, cfg.episode_length, cfg.data_eps, seeds_["data"],
               cfg.N, width, cfg.depth, cfg.heads, cfg.wm_steps, cfg.wm_batch, cfg.wm_lr, seeds_["model"])
    path = Path(cfg.model_cache_dir) / f"wm_{cfg.arch}_N={cfg.N}_P={cfg.P}_{key}"
    torch.manual_seed(seeds_["model"])
    wm = grid_wm.build(cfg.arch, cfg.size, width, cfg.depth, cfg.heads).to(device)
    with file_lock(path):
        if not (path / "done").exists():
            path.mkdir(parents=True, exist_ok=True)
            opt, g = torch.optim.AdamW(wm.parameters(), lr=cfg.wm_lr), torch.Generator().manual_seed(seeds_["model"])
            t0, log = time.perf_counter(), []
            for step in range(cfg.wm_steps):
                i = torch.randint(cfg.N, (cfg.wm_batch,), generator=g).to(device)
                loss, st = grid_wm.loss(wm, train["x"][i], train["a"][i], train["x2"][i], train["r"][i].float(),
                                        train["terminated"][i])
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step % max(cfg.wm_steps // 50, 1) == 0 or step == cfg.wm_steps - 1:
                    log.append(dict(step=step, loss=loss.item(), **st))
            wm.eval()
            info = dict(width=width, params=p_exact, train_s=time.perf_counter() - t0, train_steps=cfg.wm_steps,
                        train_transitions_seen=cfg.wm_steps * cfg.wm_batch, epochs=cfg.wm_steps * cfg.wm_batch / cfg.N,
                        **validate(wm, val, cfg, device))
            torch.save(wm.state_dict(), path / "model.pt")
            pd.DataFrame(log).to_csv(path / "train_log.csv", index=False)
            (path / "train.json").write_text(json.dumps(info, indent=1))
            (path / "done").touch()
    wm.load_state_dict(torch.load(path / "model.pt", map_location=device))
    info = json.loads((path / "train.json").read_text())
    if info["params"] != grid_wm.count(wm):
        raise RuntimeError("cached world model has a different parameter count")
    return wm.requires_grad_(False).eval(), info | dict(model_path=str(path))


# ------------------------------------------------------------------ imagination and evaluation
@torch.no_grad()
def model_step(wm, x, a, level, cfg: SokobanWMConfig, gen) -> tuple:
    x2, rh, dp = wm.predict(x, a, cfg.decode, gen)
    if cfg.reward_model == "known":
        r, done = known_reward(x, x2)
    else:
        r, done = rh, (dp > 0.5) if cfg.decode == "argmax" else torch.bernoulli(dp, generator=gen).bool()
    chk = board_checks(x, a, x2, level, cfg.n_boxes)
    if cfg.invalid == "terminate":
        done = done | chk["invalid"]
    return x2, r, done, chk


@torch.no_grad()
def rollouts(wm, actor, critic, pool: dict, cfg: SokobanWMConfig, gen, B: int) -> dict:
    """B branched imagined rollouts of H steps from dataset boards (with their episode time); a slot that ends
    (model done or time limit) restarts from a new dataset board. Returns (H, B) tensors for PPO."""
    dev, n = pool["x"].device, len(pool["a"])
    pick = lambda m: torch.randint(n, (m,), generator=gen, device=dev)
    i = pick(B)
    x, t, level = pool["x"][i], pool["t"][i].clone(), pool["level"][i]
    buf = {k: [] for k in ("obs", "act", "logp", "r", "v", "v_next", "term", "cut", "invalid")}
    restarts = 0
    for _ in range(cfg.H):
        o = enc(x)
        dist = actor(o)
        a = dist.sample()
        x2, r, done, chk = model_step(wm, x, a, level, cfg, gen)
        t = t + 1
        trunc = (t >= cfg.episode_length) & ~done
        for k, v in dict(obs=o, act=a, logp=dist.log_prob(a), r=r.float(), v=critic(o), v_next=critic(enc(x2)),
                         term=done.float(), cut=(done | trunc).float(), invalid=chk["invalid"].float()).items():
            buf[k].append(v)
        end = done | trunc
        if end.any():
            j = pick(int(end.sum()))
            x2, t, level = x2.clone(), t.clone(), level.clone()
            x2[end], t[end], level[end] = pool["x"][j], pool["t"][j], pool["level"][j]
            restarts += int(end.sum())
        x = x2
    out = {k: torch.stack(v) for k, v in buf.items()}
    out["restarts"] = restarts + B                     # every segment start is a restart from the dataset
    return out


@torch.no_grad()
def evaluate(actor, pi0, wm, levels: list[str], cfg: SokobanWMConfig, gen, device) -> dict:
    """Same start levels, same policy, T_eval = episode_length, undiscounted returns; per-episode returns and KL sums
    under the true env and under the frozen model; invalid-board rates of the imagined rollouts."""
    out = {}
    # true environment (string engine): counts real steps to prove it was stepped
    envs = [SokobanEnv(cfg.episode_length) for _ in levels]
    boards, alive = [e.reset(b) for e, b in zip(envs, levels)], np.ones(len(levels), bool)
    ret, kl = np.zeros(len(levels)), np.zeros(len(levels))
    while alive.any():
        idx = np.flatnonzero(alive)
        x = torch.as_tensor(np.stack([to_grid(boards[i]) for i in idx]), device=device)
        dist = actor(enc(x))
        a = dist.sample().cpu().numpy()
        kl[idx] += kl_divergence(dist, pi0(enc(x))).cpu().numpy()
        for j, i in enumerate(idx):
            boards[i], r, _, done = envs[i].step(int(a[j]))
            ret[i] += r
            alive[i] = not done
    out["true"] = dict(ret=ret, kl=kl, env_steps=sum(e.steps for e in envs))
    # frozen world model, lockstep from the same levels
    lv = torch.as_tensor(np.stack([to_grid(b) for b in levels]), device=device)
    x, alive = lv.clone(), torch.ones(len(levels), dtype=torch.bool, device=device)
    ret_m, kl_m = torch.zeros(len(levels), device=device), torch.zeros(len(levels), device=device)
    counts, steps = {k: 0.0 for k in CHECKS}, 0
    for _ in range(cfg.episode_length):
        idx = torch.nonzero(alive).flatten()
        if len(idx) == 0:
            break
        dist = actor(enc(x[idx]))
        a = dist.sample()
        kl_m[idx] += kl_divergence(dist, pi0(enc(x[idx])))
        x2, r, done, chk = model_step(wm, x[idx], a, lv[idx], cfg, gen)
        ret_m[idx] += r.float()
        for k in CHECKS:
            counts[k] += chk[k].float().sum().item()
        steps += len(idx)
        x[idx] = x2
        alive[idx] = ~done
    out["model"] = dict(ret=ret_m.cpu().numpy(), kl=kl_m.cpu().numpy(),
                        **{f"rate_{k}": v / max(steps, 1) for k, v in counts.items()}, imagined_steps=steps)
    return out


def ceiling(cfg: SokobanWMConfig, levels: list[str]) -> float:
    """Mean optimal true return on the evaluation levels (BFS solver): an independent reference return."""
    rets = []
    for b in levels:
        dist, env, rng = distances(b), SokobanEnv(cfg.episode_length), np.random.default_rng(0)
        b, done, r_sum = env.reset(b), False, 0.0
        while not done:
            b, r, _, done = env.step(greedy_action(b, dist, rng))
            r_sum += r
        rets.append(r_sum)
    return float(np.mean(rets))


# ------------------------------------------------------------------ run
def run(cfg: SokobanWMConfig, run_dir: Path) -> pd.DataFrame:
    start_run(cfg, run_dir)
    dev, sd, clock = get_device(cfg.device), seeds(cfg), {}
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    full = stream(cfg, sd["data"], cfg.N_max, "train")
    val = tens(stream(cfg, sd["val"], cfg.val_N, "val"), dev)
    train = tens(head(full, cfg.N), dev)
    clock["data_s"] = time.perf_counter() - t0
    pi0 = reference(cfg, full, sd["data"], dev)
    wm, info = world_model(cfg, train, val, sd, dev)
    rng = np.random.default_rng(cfg.eval_seed)
    levels = [generate(rng, cfg.size, cfg.n_boxes, cfg.reverse_steps) for _ in range(cfg.n_eval)]
    ceil = ceiling(cfg, levels)
    clock["setup_s"] = time.perf_counter() - t0

    actor = DiscreteActor(cfg.size**2 * 7, cfg.hidden, 4, cfg.pi0_eps).to(dev)
    actor.load_state_dict(pi0.state_dict())                        # policy initialised AT the reference policy
    actor.requires_grad_(True).train()
    critic = ppo.Critic(cfg.size**2 * 7, cfg.hidden).to(dev)
    opt = torch.optim.Adam([*actor.parameters(), *critic.parameters()], lr=cfg.lr)
    if {id(p) for g in opt.param_groups for p in g["params"]} & {id(p) for p in wm.parameters()}:
        raise RuntimeError("the policy optimizer contains world-model parameters")
    frozen = checksum(*wm.state_dict().values(), *pi0.state_dict().values())
    gen = torch.Generator(device=dev).manual_seed(sd["opt"])
    gen_cpu, gen_eval = torch.Generator().manual_seed(sd["opt"]), torch.Generator(device=dev).manual_seed(cfg.eval_seed)
    B = cfg.transitions_per_update // cfg.H
    rows, policies, raw, synth, grads, restarts, t_ppo, t_eval = [], [], [], 0, 0, 0, 0.0, 0.0
    for upd in range(cfg.updates + 1):
        if upd % cfg.every == 0 or upd == cfg.updates:
            t1 = time.perf_counter()
            actor.eval()
            e = evaluate(actor, pi0, wm, levels, cfg, gen_eval, dev)
            actor.train()
            t_eval += time.perf_counter() - t1
            tr, md = e["true"], e["model"]
            rows.append(dict(update=upd, grad_updates=grads, synthetic_transitions=synth, rollout_restarts=restarts,
                             J_true=tr["ret"].mean(), J_true_se=tr["ret"].std() / np.sqrt(len(levels)),
                             J_model=md["ret"].mean(), J_model_se=md["ret"].std() / np.sqrt(len(levels)),
                             d_true=float(np.sqrt(tr["kl"].mean())), d_model=float(np.sqrt(md["kl"].mean())),
                             real_env_steps=tr["env_steps"], imagined_eval_steps=md["imagined_steps"],
                             **{k: v for k, v in md.items() if k.startswith("rate_")}, wall_s=time.perf_counter() - t0))
            raw.append(np.stack([tr["ret"], md["ret"], tr["kl"], md["kl"]]))
            policies.append({k: v.detach().cpu().clone() for k, v in actor.state_dict().items()})
            if tr["env_steps"] <= 0:
                raise RuntimeError("evaluation did not step the real environment")
        if upd == cfg.updates:
            break
        t1 = time.perf_counter()
        ro = rollouts(wm, actor, critic, train, cfg, gen, B)
        adv, ret = ppo.gae(ro["r"], ro["v"], ro["v_next"], ro["term"], ro["cut"], cfg.gamma, cfg.lam)
        flat = lambda v: v.flatten(0, 1)
        st = ppo.update(actor, critic, opt, flat(ro["obs"]), flat(ro["act"]), flat(ro["logp"]), flat(adv), flat(ret),
                        cfg, gen_cpu)
        synth, grads, restarts = synth + B * cfg.H, grads + st["grad_updates"], restarts + ro["restarts"]
        t_ppo += time.perf_counter() - t1
    if checksum(*wm.state_dict().values(), *pi0.state_dict().values()) != frozen:
        raise RuntimeError("frozen world model or pi0 changed during policy optimization")

    df = pd.DataFrame(rows)
    jt, jm = df.J_true.to_numpy(), df.J_model.to_numpy()
    df["gap"], df["gap_increase"] = jm - jt, (jm - jt) - (jm[0] - jt[0])
    df["improve_true"], df["improve_model"] = jt - jt[0], jm - jm[0]
    df["eps_obs_running"] = [eps_obs(jt[:k + 1], jm[:k + 1]) for k in range(len(df))]
    df["running_max_true"] = np.maximum.accumulate(jt)
    df["drawdown"] = df.running_max_true - jt
    df = df.assign(env="sokoban", arch=cfg.arch, N=cfg.N, P=cfg.P, P_exact=info["params"], width=info["width"],
                   ensemble_size=np.nan, H=cfg.H, gamma=cfg.gamma, effective_horizon=1 / (1 - cfg.gamma)
                   if cfg.gamma < 1 else np.inf, T_eval=cfg.episode_length, seed=cfg.seed, ceiling=ceil,
                   held_out=cfg.held_out, decode=cfg.decode, reward_model=cfg.reward_model, invalid=cfg.invalid,
                   **{k: v for k, v in info.items() if k.startswith("val_")}, wm_train_s=info["train_s"],
                   wm_epochs=info["epochs"])
    clock |= dict(ppo_s=t_ppo, eval_s=t_eval, total_s=time.perf_counter() - t0,
                  peak_gpu_mb=torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else None)
    df.to_csv(run_dir / "metrics.csv", index=False)
    np.savez_compressed(run_dir / "evals.npz", raw=np.stack(raw), updates=df.update.to_numpy(),
                        rows=np.array(["ret_true", "ret_model", "kl_true", "kl_model"]))
    torch.save(dict(policies=policies, updates=df.update.tolist(), pi0=pi0.state_dict()), run_dir / "policies.pt")
    (run_dir / "run.json").write_text(json.dumps(dict(seeds=sd, model=info, levels_seed=cfg.eval_seed, **clock,
                                                      config=asdict(cfg)), indent=1, default=str))
    (run_dir / "done").touch()
    return df
