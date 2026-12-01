"""Setting C (task `continuous_wm`): Pendulum, Hopper, HalfCheetah. Probabilistic MLP ensemble, SAC trained only on
synthetic transitions of the frozen ensemble, every checkpoint evaluated in the true env and in the model.

  data      one stream of N_max transitions per data seed from a FIXED behaviour (uniform, or a saved SAC policy mixed
            with uniform actions w.p. behavior_eps; the same for every N); training sets are prefixes (nested);
            validation is an independent stream. Termination and time-limit truncation are stored separately.
  model     ensemble of `members` Gaussian MLPs over normalised [Δs, r] + continuation logit (training-data
            normalisation, frozen); width solved so ONE member has ~P parameters (ensemble size fixed; exact counts
            logged). Fixed gradient-step budget for every N and P.
  pi0       squashed-Gaussian behaviour cloning on the first pi0_N transitions (min std > 0: full support); SAC's actor
            starts AT pi0; pi0 is the fixed reference for every N, P and H.
  SAC       branched rollouts of H steps from dataset states, synthetic replay only (true-env data never enters it);
            the entropy-regularised objective is a training objective, never reported as a return.
  evaluate  fixed initial states (eval_seed), T_eval = episode_length: ordinary environment return in the true env and
            in the model (model return weighted by the predicted continuation probability), trajectory KL to pi0 under
            each dynamics (closed form per state in pre-tanh space; tanh is a shared bijection), and error diagnostics
            on the policy's own true states (C5).
reward_model: known (Pendulum only: its reward function applied to model states) | learned.
term_model:   none (the env never terminates: Pendulum, HalfCheetah) | learned (continuation head; Hopper).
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

from wmx.config import ContinuousWMConfig
from wmx.envs.vector import VectorEnv
from wmx.exact import add_curve_metrics
from wmx.models.ensemble import Ensemble
from wmx.policies.actor_critic import GaussianActor
from wmx.policies.sac import SAC, load_actor
from wmx.utils import checksum, file_lock, get_device, start_run


def _key(*p) -> str:
    return hashlib.sha1(repr(p).encode()).hexdigest()[:12]


def pendulum_reward(obs: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """Pendulum-v1: -(th^2 + 0.1 thdot^2 + 0.001 u^2), th = atan2(sin, cos), u = 2 a (actions rescaled to [-1, 1]);
    computed from the state BEFORE the step, as the env does."""
    th = torch.atan2(obs[..., 1], obs[..., 0])
    return -(th**2 + 0.1 * obs[..., 2] ** 2 + 0.001 * (2 * a[..., 0].clamp(-1, 1)) ** 2)


def stream(cfg: ContinuousWMConfig, seed: int, n: int, tag: str) -> dict[str, np.ndarray]:
    """n transitions from fresh episodes of the fixed behaviour, cached per (env, behaviour, seed, n)."""
    beh = (cfg.behavior, cfg.behavior_policy, cfg.behavior_eps)
    path = Path(cfg.data_cache_dir) / f"{tag}_{cfg.env_id}_seed={seed}_n={n}_{_key(cfg.env_kwargs, cfg.episode_length, beh)}.npz"
    with file_lock(path):
        if not path.exists():
            env, rng = VectorEnv(cfg.env_id, cfg.env_kwargs, cfg.episode_length, seed), np.random.default_rng(seed)
            pol = load_actor(cfg.behavior_policy) if cfg.behavior == "policy" else None
            out = {k: [] for k in ("obs", "a", "r", "obs2", "terminated", "truncated", "episode", "t")}
            ep, t0 = 0, time.perf_counter()
            while len(out["a"]) < n:
                o, done, t = env.reset(), False, 0
                while not done and len(out["a"]) < n:
                    a = rng.uniform(-1, 1, env.act_dim).astype(np.float32)
                    if pol is not None and rng.random() >= cfg.behavior_eps:
                        with torch.no_grad():
                            a = torch.tanh(pol(torch.as_tensor(o)[None]).sample())[0].numpy()
                    o2, r, term, done = env.step(a)
                    for k, v in dict(obs=o, a=a, r=r, obs2=o2, terminated=term, truncated=done and not term,
                                     episode=ep, t=t).items():
                        out[k].append(v)
                    o, t = o2, t + 1
                ep += 1
            meta = dict(env_id=cfg.env_id, env_kwargs=cfg.env_kwargs, env_seed=seed, dataset_seed=seed, tag=tag,
                        behavior=dict(zip(("kind", "policy", "eps"), beh)), n=n, episodes=ep,
                        generation_s=time.perf_counter() - t0)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, meta=json.dumps(meta), **{k: np.asarray(v) for k, v in out.items()})
            tmp.rename(path)
    z = np.load(path)
    return {k: z[k] for k in z.files if k != "meta"}


def member_params(hidden: int, layers: int, obs: int, act: int) -> int:
    e = Ensemble(obs, act, hidden, layers, 1, torch.zeros(obs), torch.ones(obs))
    return sum(p.numel() for p in e.nets[0].parameters())


def hidden_for(P: int, layers: int, obs: int, act: int) -> tuple[int, int]:
    """Smallest width whose member parameter count is closest to P: (width, exact count)."""
    best = None
    for h in range(2, 4097):
        n = member_params(h, layers, obs, act)
        if best is None or abs(n - P) < abs(best[1] - P):
            best = (h, n)
        if n > P:
            break
    return best


def train_ensemble(cfg, tr, val, seed, dev) -> tuple[Ensemble, dict]:
    """Cached per (env, data, N, P, members, budget, seed): runs that differ only in H or SAC settings share it."""
    O, A = tr["obs"].shape[1], tr["a"].shape[1]
    hidden, p_member = hidden_for(cfg.P, cfg.layers, O, A)
    key = _key(cfg.env_id, cfg.behavior, cfg.behavior_policy, cfg.behavior_eps, cfg.N, cfg.P, cfg.members, cfg.layers,
               cfg.wm_steps, cfg.wm_batch, cfg.wm_lr, cfg.term_model, seed)
    path = Path(cfg.model_cache_dir) / f"ens_N={cfg.N}_P={cfg.P}_E={cfg.members}_{key}"
    mean, std = tr["obs"].mean(0), tr["obs"].std(0) + 1e-6                      # training data only
    torch.manual_seed(seed)
    ens = Ensemble(O, A, hidden, cfg.layers, cfg.members, mean, std).to(dev)
    with file_lock(path):
        if not (path / "done").exists():
            path.mkdir(parents=True, exist_ok=True)
            opt, g, t0 = torch.optim.Adam(ens.parameters(), lr=cfg.wm_lr), torch.Generator().manual_seed(seed), time.perf_counter()
            cont = 1 - tr["terminated"].float()
            for _ in range(cfg.wm_steps):
                i = torch.randint(cfg.N, (cfg.wm_batch,), generator=g).to(dev)
                s, s2 = ens.norm(tr["obs"][i]), ens.norm(tr["obs2"][i])
                loss = ens.nll(s, tr["a"][i], s2, tr["r"][i]).sum()
                if cfg.term_model == "learned":
                    c = ens(s, tr["a"][i])[2]
                    loss = loss + torch.nn.functional.binary_cross_entropy_with_logits(c, cont[i].expand_as(c)) * cfg.members
                loss = loss + 0.01 * (ens.max_logstd.sum() - ens.min_logstd.sum())
                opt.zero_grad()
                loss.backward()
                opt.step()
            info = dict(hidden=hidden, params_member=p_member, params_total=sum(p.numel() for p in ens.parameters()),
                        members=cfg.members, train_s=time.perf_counter() - t0, epochs=cfg.wm_steps * cfg.wm_batch / cfg.N,
                        **validate(ens, val))
            torch.save(ens.state_dict(), path / "model.pt")
            (path / "train.json").write_text(json.dumps(info, indent=1))
            (path / "done").touch()
    ens.load_state_dict(torch.load(path / "model.pt", map_location=dev))
    return ens.requires_grad_(False).eval(), json.loads((path / "train.json").read_text()) | dict(model_path=str(path))


@torch.no_grad()
def validate(ens: Ensemble, val: dict, k_steps: int = 5) -> dict:
    """Held-out (independent stream) NLL, one-step RMSE (normalised units), reward RMSE, continuation error,
    uncertainty proxies, and open-loop k-step RMSE of the ensemble mean on recorded actions."""
    s, s2, a = ens.norm(val["obs"]), ens.norm(val["obs2"]), val["a"]
    mu, _, c = ens(s, a)
    out = dict(val_nll=ens.nll(s, a, s2, val["r"]).mean().item(),
               val_rmse_obs=((s + mu.mean(0)[:, :-1] - s2) ** 2).mean().sqrt().item(),
               val_rmse_reward=((mu.mean(0)[:, -1] - val["r"]) ** 2).mean().sqrt().item(),
               val_cont_err=(torch.sigmoid(c).mean(0) - (1 - val["terminated"].float())).abs().mean().item(),
               val_disagreement=ens.disagreement(s, a).mean().item(), val_aleatoric=ens.aleatoric(s, a).mean().item())
    starts = torch.nonzero(val["t"] == 0).flatten()
    starts = starts[starts + k_steps < len(val["t"])]
    starts = starts[(val["episode"][starts + k_steps] == val["episode"][starts])]     # stay inside one episode
    x = s[starts]
    for k in range(k_steps):
        x = x + ens(x, a[starts + k])[0].mean(0)[:, :-1]
        out[f"val_rmse_k{k + 1}"] = ((x - ens.norm(val["obs2"][starts + k])) ** 2).mean().sqrt().item()
    return out


def model_step(ens, obs, a, cfg):
    """Raw obs (B, O) -> next raw obs, reward, continuation probability under the frozen model."""
    s2, rh, c = ens.step(ens.norm(obs), a, mean=cfg.sample == "mean")
    r = pendulum_reward(obs, a) if cfg.reward_model == "known" else rh
    return s2 * ens.std + ens.mean, r, (c if cfg.term_model == "learned" else torch.ones_like(c))


@torch.no_grad()
def evaluate(actor, pi0, ens, ref, cfg, dev) -> dict:
    envs = [VectorEnv(cfg.env_id, cfg.env_kwargs, cfg.episode_length, cfg.eval_seed + i) for i in range(cfg.n_eval)]
    o0 = torch.as_tensor(np.stack([e.reset() for e in envs]), device=dev)
    n = cfg.n_eval
    # true dynamics; C5 diagnostics on the policy's own true transitions
    o, alive, ret, kl = o0.clone(), np.ones(n, bool), np.zeros(n), torch.zeros(n, device=dev)
    diag = {k: [] for k in ("err", "rbias", "cerr", "dis", "ale", "ood")}
    while alive.any():
        d = actor(o)
        a = torch.tanh(d.sample())
        live = torch.as_tensor(alive, device=dev)
        kl += live * kl_divergence(d, pi0(o))
        s = ens.norm(o)
        mu, _, c = ens(s, a)
        nxt = {i: envs[i].step(a[i].cpu().numpy()) for i in np.flatnonzero(alive)}
        idx = torch.as_tensor(list(nxt), device=dev)
        o2 = torch.as_tensor(np.stack([x[0] for x in nxt.values()]), device=dev)
        r = torch.as_tensor([x[1] for x in nxt.values()], device=dev, dtype=torch.float32)
        term = torch.as_tensor([x[2] for x in nxt.values()], device=dev, dtype=torch.float32)
        rh = pendulum_reward(o[idx], a[idx]) if cfg.reward_model == "known" else mu.mean(0)[idx, -1]
        diag["err"].append(((s[idx] + mu.mean(0)[idx, :-1] - ens.norm(o2)) ** 2).mean(-1).sqrt())
        diag["rbias"].append(rh - r)
        diag["cerr"].append(torch.sigmoid(c).mean(0)[idx] - (1 - term))
        diag["dis"].append(ens.disagreement(s[idx], a[idx]))
        diag["ale"].append(ens.aleatoric(s[idx], a[idx]))
        diag["ood"].append(torch.cdist(s[idx], ref).min(-1).values)
        o = o.clone()
        o[idx] = o2
        for i, (_, ri, _, done) in nxt.items():
            ret[i] += ri
            alive[i] = not done
    D = {k: torch.cat(v) for k, v in diag.items()}
    true = dict(ret=ret, kl=kl.cpu().numpy(), env_steps=sum(e.steps for e in envs),
                onpolicy_rmse=D["err"].mean().item(), reward_bias=D["rbias"].mean().item(),
                reward_overestimate_frac=(D["rbias"] > 0).float().mean().item(),
                cont_bias=D["cerr"].mean().item() if cfg.term_model == "learned" else np.nan,
                onpolicy_disagreement=D["dis"].mean().item(), onpolicy_aleatoric=D["ale"].mean().item(),
                ood_distance=D["ood"].mean().item())
    # model dynamics from the same initial states; w = predicted probability of still being alive
    o, w, ret_m, kl_m, dis, w_sum = o0.clone(), torch.ones(n, device=dev), torch.zeros(n, device=dev), \
        torch.zeros(n, device=dev), 0.0, 0.0
    for _ in range(cfg.episode_length):
        d = actor(o)
        a = torch.tanh(d.sample())
        kl_m += w * kl_divergence(d, pi0(o))
        dis += (w * ens.disagreement(ens.norm(o), a)).sum().item()
        w_sum += w.sum().item()
        o, r, c = model_step(ens, o, a, cfg)
        ret_m += w * r
        w = w * c
        if w.max() < 1e-4:
            break
    model = dict(ret=ret_m.cpu().numpy(), kl=kl_m.cpu().numpy(), disagreement=dis / w_sum)
    return dict(true=true, model=model)


def reference_policy(cfg, full, seed, actor_args, dev) -> GaussianActor:
    pi0 = GaussianActor(*actor_args).to(dev)
    key = _key("pi0", cfg.env_id, cfg.behavior, cfg.behavior_policy, cfg.behavior_eps, cfg.pi0_N, cfg.hidden,
               cfg.bc_steps, cfg.bc_lr, seed)
    path = Path(cfg.model_cache_dir) / f"pi0_{key}.pt"
    with file_lock(path):
        if not path.exists():
            x = torch.as_tensor(full["obs"][:cfg.pi0_N], device=dev)
            a = torch.as_tensor(full["a"][:cfg.pi0_N], device=dev)
            opt, g = torch.optim.Adam(pi0.parameters(), lr=cfg.bc_lr), torch.Generator().manual_seed(seed)
            for _ in range(cfg.bc_steps):
                i = torch.randint(len(x), (256,), generator=g).to(dev)
                loss = -pi0.log_prob_data(x[i], a[i]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            torch.save(pi0.state_dict(), path)
    pi0.load_state_dict(torch.load(path, map_location=dev))
    return pi0.requires_grad_(False).eval()


def run(cfg: ContinuousWMConfig, run_dir: Path) -> pd.DataFrame:
    start_run(cfg, run_dir)
    dev, t0 = get_device(cfg.device), time.perf_counter()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    kids = np.random.SeedSequence(cfg.seed).spawn(4)
    sd = {k: int(c.generate_state(1)[0]) % 2**31 for k, c in zip(("data", "val", "model", "opt"), kids)}
    T = lambda d: {k: torch.as_tensor(v, device=dev, dtype=torch.float32 if v.dtype.kind == "f" else None)
                   for k, v in d.items()}
    full = stream(cfg, sd["data"], cfg.N_max, "train")
    tr = T({k: v[:cfg.N] for k, v in full.items()})
    tr["terminated"] = tr["terminated"].bool()
    val = T(stream(cfg, sd["val"], cfg.val_N, "val"))
    val["terminated"] = val["terminated"].bool()
    data_s = time.perf_counter() - t0
    ens, info = train_ensemble(cfg, tr, val, sd["model"], dev)
    O, A = tr["obs"].shape[1], tr["a"].shape[1]
    torch.manual_seed(sd["opt"])
    sac = SAC(O, A, cfg.hidden, cfg.lr, cfg.gamma, cfg.tau, dev, cfg.alpha)
    pi0 = reference_policy(cfg, full, sd["data"], sac.actor_args, dev)
    sac.actor.load_state_dict(pi0.state_dict())                          # SAC starts AT the reference policy
    frozen = checksum(*ens.state_dict().values(), *pi0.state_dict().values())
    ref = ens.norm(tr["obs"][torch.randperm(cfg.N, device=dev)[:2048]])  # dataset support sample (OOD distance)
    buf = {k: torch.zeros(cfg.buffer, *s, device=dev) for k, s in
           (("s", (O,)), ("a", (A,)), ("r", ()), ("s2", (O,)), ("term", ()))}
    size, ptr, rows, raw, synth, grads, t_sac, t_eval = 0, 0, [], [], 0, 0, 0.0, 0.0
    for it in range(cfg.iters + 1):
        if it % cfg.every == 0 or it == cfg.iters:
            t1 = time.perf_counter()
            e = evaluate(sac.actor, pi0, ens, ref, cfg, dev)
            t_eval += time.perf_counter() - t1
            tr_, md = e["true"], e["model"]
            if tr_["env_steps"] <= 0:
                raise RuntimeError("evaluation did not step the real environment")
            rows.append(dict(update=it, grad_updates=grads, synthetic_transitions=synth,
                             J_true=tr_["ret"].mean(), J_true_se=tr_["ret"].std() / math.sqrt(cfg.n_eval),
                             J_model=md["ret"].mean(), J_model_se=md["ret"].std() / math.sqrt(cfg.n_eval),
                             d_true=float(np.sqrt(tr_["kl"].mean())), d_model=float(np.sqrt(md["kl"].mean())),
                             disagreement=md["disagreement"], real_env_steps=tr_["env_steps"],
                             **{k: v for k, v in tr_.items() if k not in ("ret", "kl", "env_steps")},
                             wall_s=time.perf_counter() - t0))
            raw.append(np.stack([tr_["ret"], md["ret"], tr_["kl"], md["kl"]]))
        if it == cfg.iters:
            break
        t1 = time.perf_counter()
        with torch.no_grad():                                         # branched synthetic rollouts only
            o = tr["obs"][torch.randint(cfg.N, (cfg.rollouts_per_iter,), device=dev)]
            for _ in range(cfg.H):
                a, _ = sac.sample(o)
                o2, r, c = model_step(ens, o, a, cfg)
                term = (torch.rand_like(c) > c).float()
                n = len(o)
                idx = (ptr + torch.arange(n, device=dev)) % cfg.buffer
                for k, v in dict(s=o, a=a, r=r, s2=o2, term=term).items():
                    buf[k][idx] = v
                ptr, size, synth = (ptr + n) % cfg.buffer, min(size + n, cfg.buffer), synth + n
                o = o2[term == 0]
                if len(o) == 0:
                    break
        for _ in range(cfg.updates_per_iter):
            i = torch.randint(size, (cfg.batch,), device=dev)
            sac.update(buf["s"][i], buf["a"][i], buf["r"][i], buf["s2"][i], buf["term"][i])
            grads += 1
        t_sac += time.perf_counter() - t1
    if checksum(*ens.state_dict().values(), *pi0.state_dict().values()) != frozen:
        raise RuntimeError("frozen world model or pi0 changed during policy optimization")
    df = add_curve_metrics(pd.DataFrame(rows))
    df = df.assign(env=cfg.env_id, arch="mlp_ensemble", N=cfg.N, P=cfg.P, P_exact=info["params_member"],
                   P_total=info["params_total"], ensemble_size=cfg.members, H=cfg.H, gamma=cfg.gamma,
                   effective_horizon=1 / (1 - cfg.gamma), T_eval=cfg.episode_length, seed=cfg.seed,
                   ceiling=0.0 if cfg.env_id.startswith("Pendulum") else np.nan, held_out=cfg.held_out,
                   reward_model=cfg.reward_model, term_model=cfg.term_model, sample=cfg.sample,
                   behavior=cfg.behavior, **{k: v for k, v in info.items() if k.startswith("val_")},
                   wm_train_s=info["train_s"], wm_epochs=info["epochs"])
    df.to_csv(run_dir / "metrics.csv", index=False)
    np.savez_compressed(run_dir / "evals.npz", raw=np.stack(raw), updates=df["update"].to_numpy(),
                        rows=np.array(["ret_true", "ret_model", "kl_true", "kl_model"]))
    torch.save(dict(actor=sac.actor.state_dict(), pi0=pi0.state_dict()), run_dir / "policy_final.pt")
    clock = dict(data_s=data_s, sac_s=t_sac, eval_s=t_eval, total_s=time.perf_counter() - t0,
                 synthetic_per_s=synth / max(t_sac, 1e-9),
                 peak_gpu_mb=torch.cuda.max_memory_allocated() / 2**20 if dev.type == "cuda" else None)
    (run_dir / "run.json").write_text(json.dumps(dict(seeds=sd, model=info, **clock,
                                                      note="ceiling: 0 is Pendulum's reward upper bound (not an achieved "
                                                           "optimum); NaN elsewhere (J_ref comes from the SAC runs)"),
                                                 indent=1))
    (run_dir / "done").touch()
    return df
