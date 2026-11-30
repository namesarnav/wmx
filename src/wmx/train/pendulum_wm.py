"""Pendulum pilot (presentation Phase 5; master prompt Setting C): probabilistic MLP ensemble, SAC trained only on
synthetic transitions of the frozen ensemble, every checkpoint evaluated in the true env and in the model.

  data      one stream of N_max transitions per data seed, uniform random actions (fixed for every N); nested
  model     ensemble of `members` Gaussian MLPs over normalised [Δs, r] (training-data normalisation, frozen); width
            solved so that ONE member has ~P parameters (ensemble size fixed; exact counts logged)
  pi0       squashed-Gaussian behaviour cloning on the first pi0_N transitions (min std > 0: full support); SAC's actor
            starts AT pi0; pi0 is the fixed reference for every N and P
  SAC       branched rollouts of H steps from dataset states (TS1: random member + Gaussian noise), synthetic replay
            only; the entropy-regularised objective is a training objective, never reported as a return
  evaluate  the same initial states (eval_seed) for T_eval = episode_length steps: ordinary environment return
            (no entropy bonus) in the true env and in the model, trajectory KL to pi0 under each dynamics (closed
            form per state for Gaussians in pre-tanh space; tanh is a shared bijection), ensemble disagreement
Reward: known = Pendulum's own reward function r(s, a) applied to model states (isolates dynamics error) | learned.
"""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.distributions import kl_divergence

from wmx.config import PendulumWMConfig
from wmx.envs.vector import VectorEnv
from wmx.exact import eps_obs
from wmx.models.ensemble import Ensemble
from wmx.policies.actor_critic import GaussianActor
from wmx.policies.baselines import SAC
from wmx.utils import checksum, file_lock, get_device, start_run


def _key(*p) -> str:
    return hashlib.sha1(repr(p).encode()).hexdigest()[:12]


def known_reward(obs: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Pendulum-v1: -(th^2 + 0.1 thdot^2 + 0.001 u^2) with th = atan2(sin, cos) and u = 2 a (actions rescaled to
    [-1, 1]); computed from the state BEFORE the step, as the env does."""
    th = torch.atan2(obs[..., 1], obs[..., 0])
    return -(th**2 + 0.1 * obs[..., 2] ** 2 + 0.001 * (2 * a[..., 0].clamp(-1, 1)) ** 2)


def stream(cfg: PendulumWMConfig, seed: int, n: int, tag: str) -> dict[str, np.ndarray]:
    path = Path(cfg.data_cache_dir) / f"{tag}_{cfg.env_id}_seed={seed}_n={n}_{_key(cfg.episode_length, cfg.behavior)}.npz"
    with file_lock(path):
        if not path.exists():
            env, rng = VectorEnv(cfg.env_id, {}, cfg.episode_length, 0.0, False, None, seed), np.random.default_rng(seed)
            out = {k: [] for k in ("obs", "a", "r", "obs2", "terminated", "truncated", "episode", "t")}
            ep = 0
            while len(out["a"]) < n:
                o, done, t = env.reset(), False, 0
                while not done and len(out["a"]) < n:
                    a = rng.uniform(-1, 1, env.act_dim).astype(np.float32)
                    o2, r, term, done = env.step(a)
                    for k, v in dict(obs=o, a=a, r=r, obs2=o2, terminated=term, truncated=done and not term,
                                     episode=ep, t=t).items():
                        out[k].append(v)
                    o, t = o2, t + 1
                ep += 1
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **{k: np.asarray(v) for k, v in out.items()})
            tmp.rename(path)
    z = np.load(path)
    return {k: z[k] for k in z.files}


def member_params(hidden: int, layers: int, obs: int, act: int) -> int:
    e = Ensemble(obs, act, hidden, layers, 1, torch.zeros(obs), torch.ones(obs))
    return sum(p.numel() for p in e.nets[0].parameters())


def hidden_for(P: int, layers: int, obs: int, act: int) -> tuple[int, int]:
    best = None
    for h in range(2, 4097):
        n = member_params(h, layers, obs, act)
        if best is None or abs(n - P) < abs(best[1] - P):
            best = (h, n)
        if n > P:
            break
    return best


def train_ensemble(cfg, tr, val, seed, dev) -> tuple[Ensemble, dict]:
    O, A = tr["obs"].shape[1], tr["a"].shape[1]
    hidden, p_member = hidden_for(cfg.P, cfg.layers, O, A)
    key = _key(cfg.env_id, cfg.N, cfg.P, cfg.members, cfg.layers, cfg.wm_steps, cfg.wm_batch, cfg.wm_lr, seed)
    path = Path(cfg.model_cache_dir) / f"ens_N={cfg.N}_P={cfg.P}_{key}"
    mean, std = tr["obs"].mean(0), tr["obs"].std(0) + 1e-6                      # training data only
    torch.manual_seed(seed)
    ens = Ensemble(O, A, hidden, cfg.layers, cfg.members, mean, std).to(dev)
    with file_lock(path):
        if not (path / "done").exists():
            path.mkdir(parents=True, exist_ok=True)
            opt, g, t0 = torch.optim.Adam(ens.parameters(), lr=cfg.wm_lr), torch.Generator().manual_seed(seed), time.perf_counter()
            for _ in range(cfg.wm_steps):
                i = torch.randint(cfg.N, (cfg.wm_batch,), generator=g).to(dev)
                s, s2 = ens.norm(tr["obs"][i]), ens.norm(tr["obs2"][i])
                mu, ls, _ = ens(s, tr["a"][i])
                y = torch.cat([s2 - s, tr["r"][i, None]], -1)
                nll = (0.5 * ((y - mu) / ls.exp()) ** 2 + ls).sum(-1).mean()
                loss = cfg.members * nll + 0.01 * (ens.max_logstd.sum() - ens.min_logstd.sum())
                opt.zero_grad()
                loss.backward()
                opt.step()
            info = dict(hidden=hidden, params_member=p_member, params_total=sum(p.numel() for p in ens.parameters()),
                        members=cfg.members, train_s=time.perf_counter() - t0, **validate(ens, val))
            torch.save(ens.state_dict(), path / "model.pt")
            (path / "train.json").write_text(json.dumps(info, indent=1))
            (path / "done").touch()
    ens.load_state_dict(torch.load(path / "model.pt", map_location=dev))
    return ens.requires_grad_(False).eval(), json.loads((path / "train.json").read_text())


@torch.no_grad()
def validate(ens: Ensemble, val: dict, k_steps: int = 5) -> dict:
    s, s2 = ens.norm(val["obs"]), ens.norm(val["obs2"])
    mu, ls, _ = ens(s, val["a"])
    y = torch.cat([s2 - s, val["r"][:, None]], -1)
    out = dict(val_nll=(0.5 * ((y - mu) / ls.exp()) ** 2 + ls).sum(-1).mean().item(),
               val_rmse_obs=((s + mu.mean(0)[:, :-1] - s2) ** 2).mean().sqrt().item(),
               val_rmse_reward=((mu.mean(0)[:, -1] - val["r"]) ** 2).mean().sqrt().item(),
               val_disagreement=ens.disagreement(s, val["a"]).mean().item())
    starts = torch.nonzero(val["t"] == 0).flatten()
    starts = starts[starts + k_steps < len(val["t"])]
    x = s[starts]
    for k in range(k_steps):                                   # open-loop ensemble-mean rollout, recorded actions
        x = x + ens(x, val["a"][starts + k])[0].mean(0)[:, :-1]
        out[f"val_rmse_k{k + 1}"] = ((x - ens.norm(val["obs2"][starts + k])) ** 2).mean().sqrt().item()
    return out


def model_step(ens, obs, a, cfg):
    s2, rh, _ = ens.step(ens.norm(obs), a)
    return s2 * ens.std + ens.mean, (known_reward(obs, a) if cfg.reward_model == "known" else rh)


@torch.no_grad()
def evaluate(actor, pi0, ens, cfg, dev) -> dict:
    envs = [VectorEnv(cfg.env_id, {}, cfg.episode_length, 0.0, False, None, cfg.eval_seed + i) for i in range(cfg.n_eval)]
    o0 = torch.as_tensor(np.stack([e.reset() for e in envs]), device=dev)
    out = {}
    o, ret, kl = o0.clone(), np.zeros(cfg.n_eval), torch.zeros(cfg.n_eval, device=dev)
    for _ in range(cfg.episode_length):
        d = actor(o)
        a = torch.tanh(d.sample())
        kl += kl_divergence(d, pi0(o))
        nxt = [e.step(a[i].cpu().numpy()) for i, e in enumerate(envs)]
        ret += np.array([x[1] for x in nxt])
        o = torch.as_tensor(np.stack([x[0] for x in nxt]), device=dev)
    out["true"] = dict(ret=ret, kl=kl.cpu().numpy(), env_steps=sum(e.steps for e in envs))
    o, ret_m, kl_m, dis = o0.clone(), torch.zeros(cfg.n_eval, device=dev), torch.zeros(cfg.n_eval, device=dev), 0.0
    for _ in range(cfg.episode_length):
        d = actor(o)
        a = torch.tanh(d.sample())
        kl_m += kl_divergence(d, pi0(o))
        dis += ens.disagreement(ens.norm(o), a).mean().item()
        o, r = model_step(ens, o, a, cfg)
        ret_m += r
    out["model"] = dict(ret=ret_m.cpu().numpy(), kl=kl_m.cpu().numpy(), disagreement=dis / cfg.episode_length)
    return out


def run(cfg: PendulumWMConfig, run_dir: Path) -> pd.DataFrame:
    start_run(cfg, run_dir)
    dev, t0 = get_device(cfg.device), time.perf_counter()
    kids = np.random.SeedSequence(cfg.seed).spawn(3)
    sd = {k: int(c.generate_state(1)[0]) % 2**31 for k, c in zip(("data", "val", "model"), kids)}
    T = lambda d: {k: torch.as_tensor(v, device=dev, dtype=torch.float32 if v.dtype.kind == "f" else None)
                   for k, v in d.items()}
    full = stream(cfg, sd["data"], cfg.N_max, "train")
    tr, val = T({k: v[:cfg.N] for k, v in full.items()}), T(stream(cfg, sd["val"], cfg.val_N, "val"))
    ens, info = train_ensemble(cfg, tr, val, sd["model"], dev)
    O, A = tr["obs"].shape[1], tr["a"].shape[1]
    sac = SAC(O, A, cfg.hidden, cfg.lr, cfg.gamma, cfg.tau, dev, cfg.alpha)
    pi0 = GaussianActor(*sac.actor_args).to(dev)
    pkey = _key("pi0", cfg.env_id, cfg.pi0_N, cfg.hidden, cfg.bc_steps, cfg.bc_lr, sd["data"])
    ppath = Path(cfg.model_cache_dir) / f"pi0_{pkey}.pt"
    with file_lock(ppath):
        if not ppath.exists():
            x = torch.as_tensor(full["obs"][:cfg.pi0_N], device=dev)
            u = torch.atanh(torch.as_tensor(full["a"][:cfg.pi0_N], device=dev).clamp(-0.999, 0.999))
            opt, g = torch.optim.Adam(pi0.parameters(), lr=cfg.bc_lr), torch.Generator().manual_seed(sd["data"])
            for _ in range(cfg.bc_steps):
                i = torch.randint(len(x), (256,), generator=g).to(dev)
                loss = -pi0(x[i]).log_prob(u[i]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            torch.save(pi0.state_dict(), ppath)
    pi0.load_state_dict(torch.load(ppath, map_location=dev))
    pi0.requires_grad_(False).eval()
    sac.actor.load_state_dict(pi0.state_dict())                          # SAC starts AT the reference policy
    frozen = checksum(*ens.state_dict().values(), *pi0.state_dict().values())
    buf = {k: torch.zeros(cfg.buffer, *s, device=dev) for k, s in (("s", (O,)), ("a", (A,)), ("r", ()), ("s2", (O,)))}
    size, ptr, rows, raw, synth, grads, t_sac, t_eval = 0, 0, [], [], 0, 0, 0.0, 0.0
    for it in range(cfg.iters + 1):
        if it % cfg.every == 0 or it == cfg.iters:
            t1 = time.perf_counter()
            e = evaluate(sac.actor, pi0, ens, cfg, dev)
            t_eval += time.perf_counter() - t1
            tr_, md = e["true"], e["model"]
            if tr_["env_steps"] <= 0:
                raise RuntimeError("evaluation did not step the real environment")
            rows.append(dict(update=it, grad_updates=grads, synthetic_transitions=synth,
                             J_true=tr_["ret"].mean(), J_true_se=tr_["ret"].std() / math.sqrt(cfg.n_eval),
                             J_model=md["ret"].mean(), J_model_se=md["ret"].std() / math.sqrt(cfg.n_eval),
                             d_true=float(np.sqrt(tr_["kl"].mean())), d_model=float(np.sqrt(md["kl"].mean())),
                             disagreement=md["disagreement"], wall_s=time.perf_counter() - t0))
            raw.append(np.stack([tr_["ret"], md["ret"], tr_["kl"], md["kl"]]))
        if it == cfg.iters:
            break
        t1 = time.perf_counter()
        with torch.no_grad():                                         # branched synthetic rollouts only
            o = tr["obs"][torch.randint(cfg.N, (cfg.rollouts_per_iter,), device=dev)]
            for _ in range(cfg.H):
                a, _ = sac.sample(o)
                o2, r = model_step(ens, o, a, cfg)
                n = len(o)
                idx = (ptr + torch.arange(n, device=dev)) % cfg.buffer
                buf["s"][idx], buf["a"][idx], buf["r"][idx], buf["s2"][idx] = o, a, r, o2
                ptr, size, synth, o = (ptr + n) % cfg.buffer, min(size + n, cfg.buffer), synth + n, o2
        for _ in range(cfg.updates_per_iter):
            i = torch.randint(size, (cfg.batch,), device=dev)
            sac.update(buf["s"][i], buf["a"][i], buf["r"][i], buf["s2"][i], torch.zeros(cfg.batch, device=dev))
            grads += 1
        t_sac += time.perf_counter() - t1
    if checksum(*ens.state_dict().values(), *pi0.state_dict().values()) != frozen:
        raise RuntimeError("frozen world model or pi0 changed during policy optimization")
    df = pd.DataFrame(rows)
    jt, jm = df.J_true.to_numpy(), df.J_model.to_numpy()
    df["gap"], df["gap_increase"] = jm - jt, (jm - jt) - (jm[0] - jt[0])
    df["improve_true"], df["improve_model"] = jt - jt[0], jm - jm[0]
    df["eps_obs_running"] = [eps_obs(jt[:k + 1], jm[:k + 1]) for k in range(len(df))]
    df["running_max_true"] = np.maximum.accumulate(jt)
    df["drawdown"] = df.running_max_true - jt
    df = df.assign(env="pendulum", arch="mlp_ensemble", N=cfg.N, P=cfg.P, P_exact=info["params_member"],
                   P_total=info["params_total"], ensemble_size=cfg.members, H=cfg.H, gamma=cfg.gamma,
                   effective_horizon=1 / (1 - cfg.gamma), T_eval=cfg.episode_length, seed=cfg.seed,
                   ceiling=0.0, held_out=cfg.held_out, reward_model=cfg.reward_model,
                   **{k: v for k, v in info.items() if k.startswith("val_")}, wm_train_s=info["train_s"],
                   wm_epochs=cfg.wm_steps * cfg.wm_batch / cfg.N)
    df.to_csv(run_dir / "metrics.csv", index=False)
    np.savez_compressed(run_dir / "evals.npz", raw=np.stack(raw), updates=df.update.to_numpy())
    (run_dir / "run.json").write_text(json.dumps(dict(seeds=sd, model=info, sac_s=t_sac, eval_s=t_eval,
                                                      total_s=time.perf_counter() - t0,
                                                      note="ceiling = 0 is the reward upper bound, not an achieved optimum"),
                                                 indent=1))
    (run_dir / "done").touch()
    return df
