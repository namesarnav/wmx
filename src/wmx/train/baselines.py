"""True-simulator SAC (task `sac`): the reference return J_ref for normalisation and the source of fixed pretrained
behaviour policies for Setting C datasets (`behavior: policy`). Writes metrics.csv (step, true_return,
true_return_se, real_env_steps) and policy.pt. These runs never touch a world model."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from wmx.config import SACConfig
from wmx.envs.vector import make_env
from wmx.policies.sac import SAC, save_actor
from wmx.utils import get_device, start_run


def rollouts(cfg, act, rng: np.random.Generator) -> dict[str, float]:
    """cfg.eval_episodes real episodes in lockstep; act maps an obs batch (n, O) to actions (n, A)."""
    envs = [make_env(cfg, int(s)) for s in rng.integers(2**31, size=cfg.eval_episodes)]
    obs = np.stack([e.reset() for e in envs])
    alive, ret = np.ones(len(envs), bool), np.zeros(len(envs))
    while alive.any():
        a = act(obs)
        for i in np.flatnonzero(alive):
            obs[i], r, _, done = envs[i].step(a[i])
            ret[i] += r
            alive[i] = not done
    steps = sum(e.steps for e in envs)
    if steps == 0:
        raise RuntimeError("evaluation did not step the real environment")
    return dict(true_return=ret.mean(), true_return_se=ret.std() / len(ret) ** 0.5, real_env_steps=steps)


def run_sac(cfg: SACConfig, run_dir: Path) -> pd.DataFrame:
    start_run(cfg, run_dir)
    rng, device = np.random.default_rng(cfg.seed), get_device(cfg.device)
    env = make_env(cfg, cfg.seed)
    O, A = env.obs_dim, env.act_dim
    agent = SAC(O, A, cfg.hidden, cfg.lr, cfg.gamma, cfg.tau, device)
    buf = {k: np.zeros((cfg.buffer, *shape), np.float32) for k, shape in
           dict(s=(O,), a=(A,), r=(), s2=(O,), term=()).items()}
    act = lambda o: torch.tanh(agent.actor(torch.as_tensor(o, device=device)).sample()).cpu().numpy()
    obs, rows = env.reset(), []
    for t in range(cfg.steps):
        a = rng.uniform(-1, 1, A).astype(np.float32) if t < cfg.start_steps else act(obs[None])[0]
        obs2, r, term, done = env.step(a)
        for k, v in dict(s=obs, a=a, r=r, s2=obs2, term=term).items():
            buf[k][t % cfg.buffer] = v
        obs = env.reset() if done else obs2
        if t >= cfg.start_steps:
            idx = rng.integers(min(t + 1, cfg.buffer), size=cfg.batch)
            agent.update(*(torch.as_tensor(buf[k][idx], device=device) for k in ("s", "a", "r", "s2", "term")))
        if (t + 1) % cfg.eval_every == 0:
            rows.append(dict(step=t + 1, **rollouts(cfg, act, rng)))
            pd.DataFrame(rows).to_csv(run_dir / "metrics.csv", index=False)
            print(rows[-1], flush=True)
    save_actor(run_dir / "policy.pt", agent.actor.cpu(), agent.actor_args)
    (run_dir / "done").touch()
    return pd.DataFrame(rows)
