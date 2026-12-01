"""PPO (clipped surrogate) with GAE, for policies trained only on frozen-world-model transitions.

The surrogate loss is a training objective, never a return: evaluation returns are computed separately
(train/sokoban.py). Advantages handle the two ways a step can end a trajectory differently:
  terminal   (model says done, or the invalid-state convention terminates): no bootstrap
  truncation (time limit, or the end of an H-step rollout segment): bootstrap with V(successor)
delta_t = r_t + gamma (1 - term_t) V(s'_t) - V(s_t),  A_t = delta_t + gamma lam (1 - term_t)(1 - cut_t) A_{t+1},
where s'_t is the successor BEFORE any reset and cut_t marks term or truncation (the next stored step belongs to a
new trajectory).
"""
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F


def mlp(inp: int, hidden: int, out: int, layers: int) -> nn.Sequential:
    mods: list[nn.Module] = []
    for i in range(layers):
        mods += [nn.Linear(inp if i == 0 else hidden, hidden), nn.LayerNorm(hidden), nn.SiLU()]
    return nn.Sequential(*mods, nn.Linear(hidden, out))


class DiscreteActor(nn.Module):
    """pi(.|s) = (1 - unimix) softmax(logits) + unimix / A  (> 0 everywhere, so KL to pi0 is finite). pi0 and pi share
    the class; KL(pi || pi0) per state is torch.distributions.kl_divergence(pi(s), pi0(s))."""

    def __init__(self, inp: int, hidden: int, n_actions: int, unimix: float):
        super().__init__()
        self.net, self.unimix, self.n_actions = mlp(inp, hidden, n_actions, 2), unimix, n_actions

    def forward(self, s: torch.Tensor) -> Categorical:
        return Categorical(probs=(1 - self.unimix) * self.net(s).softmax(-1) + self.unimix / self.n_actions)

    def log_prob_data(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Log-likelihood of dataset actions a (...,) int64."""
        return self(s).log_prob(a)


class Critic(nn.Module):
    def __init__(self, inp: int, hidden: int):
        super().__init__()
        self.net = mlp(inp, hidden, 1, 2)

    def forward(self, s):
        return self.net(s).squeeze(-1)


def gae(r, v, v_next, term, cut, gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """All (H, B). Returns advantages and value targets (A + V)."""
    adv, last = torch.zeros_like(r), torch.zeros_like(r[0])
    for t in reversed(range(len(r))):
        delta = r[t] + gamma * (1 - term[t]) * v_next[t] - v[t]
        last = delta + gamma * lam * (1 - cut[t]) * last
        adv[t] = last
    return adv, adv + v


def update(actor, critic, opt, obs, act, logp_old, adv, ret, cfg, gen: torch.Generator) -> dict:
    """cfg.epochs passes of minibatch SGD; returns mean losses, approximate KL to the rollout policy and the number of
    gradient updates taken."""
    n, stats, k = len(obs), dict(pg_loss=0.0, v_loss=0.0, entropy=0.0, approx_kl=0.0), 0
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    for _ in range(cfg.epochs):
        for idx in torch.randperm(n, generator=gen, device="cpu").to(obs.device).split(cfg.minibatch):
            dist = actor(obs[idx])
            lp = dist.log_prob(act[idx])
            ratio = (lp - logp_old[idx]).exp()
            pg = -torch.min(ratio * adv[idx], ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv[idx]).mean()
            vl = F.mse_loss(critic(obs[idx]), ret[idx])
            ent = dist.entropy().mean()
            loss = pg + cfg.vf_coef * vl - cfg.ent_coef * ent
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], cfg.max_grad_norm)
            opt.step()
            k += 1
            for key, v in (("pg_loss", pg), ("v_loss", vl), ("entropy", ent), ("approx_kl", (logp_old[idx] - lp).mean())):
                stats[key] += v.item()
    return {key: v / max(k, 1) for key, v in stats.items()} | dict(grad_updates=k)
