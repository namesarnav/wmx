"""SAC (Haarnoja et al. 2018) with twin critics, target critics and a squashed-Gaussian actor, plus actor save/load.
Used for the true-simulator reference policies (train/baselines.py) and for SAC inside frozen ensembles (Setting C)."""
import copy
import math

import torch
import torch.nn as nn

from wmx.models.rssm import mlp
from wmx.policies.actor_critic import Actor, DiscreteActor, GaussianActor


def polyak(net: nn.Module, target: nn.Module, tau: float) -> None:
    with torch.no_grad():
        for p, pt in zip(net.parameters(), target.parameters()):
            pt.lerp_(p, tau)


def save_actor(path, actor: Actor, args: tuple) -> None:
    """args: the constructor arguments, so load_actor can rebuild it."""
    torch.save({"kind": type(actor).__name__, "args": args, "state": actor.state_dict()}, path)


def load_actor(path) -> Actor:
    ckpt = torch.load(path, map_location="cpu")
    actor = {"DiscreteActor": DiscreteActor, "GaussianActor": GaussianActor}[ckpt["kind"]](*ckpt["args"])
    actor.load_state_dict(ckpt["state"])
    return actor.eval()


class SAC:
    """Twin soft Q, tanh-Gaussian actor, automatic temperature with target entropy -A (Haarnoja et al. 2018).
    log pi(a) = log N(u) - sum log(1 - tanh(u)^2), a = tanh(u)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int, lr: float, gamma: float, tau: float,
                 device: torch.device, alpha: float | None = None):
        """alpha: None = automatic temperature (target entropy -A); a float = fixed, explicitly configured."""
        self.fixed_alpha = alpha
        self.actor_args = (obs_dim, hidden, act_dim, math.exp(-5), math.exp(2))
        self.actor = GaussianActor(*self.actor_args).to(device)
        self.q = nn.ModuleList(mlp(obs_dim + act_dim, hidden, 1, 2) for _ in range(2)).to(device)
        self.q_targ = copy.deepcopy(self.q).requires_grad_(False)
        self.log_alpha = torch.zeros((), device=device, requires_grad=True)
        self.opt_pi, self.opt_q = torch.optim.Adam(self.actor.parameters(), lr), torch.optim.Adam(self.q.parameters(), lr)
        self.opt_alpha = torch.optim.Adam([self.log_alpha], lr)
        self.gamma, self.tau, self.target_ent = gamma, tau, -act_dim

    def sample(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.actor(s)
        u = d.rsample()
        a = torch.tanh(u)
        return a, d.log_prob(u) - torch.log(1 - a**2 + 1e-6).sum(-1)

    @staticmethod
    def qv(qs: nn.ModuleList, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return torch.stack([q(torch.cat([s, a], -1))[..., 0] for q in qs])  # (2, B)

    def update(self, s, a, r, s2, term) -> dict:
        alpha = self.log_alpha.exp().detach() if self.fixed_alpha is None else torch.tensor(self.fixed_alpha)
        with torch.no_grad():
            a2, lp2 = self.sample(s2)
            y = r + self.gamma * (1 - term) * (self.qv(self.q_targ, s2, a2).min(0).values - alpha * lp2)
        q_loss = ((self.qv(self.q, s, a) - y) ** 2).sum(0).mean()
        self.opt_q.zero_grad()
        q_loss.backward()
        self.opt_q.step()
        a_new, lp = self.sample(s)
        pi_loss = (alpha * lp - self.qv(self.q, s, a_new).min(0).values).mean()
        self.opt_pi.zero_grad()
        pi_loss.backward()
        self.opt_pi.step()
        if self.fixed_alpha is None:
            alpha_loss = -(self.log_alpha * (lp.detach() + self.target_ent)).mean()
            self.opt_alpha.zero_grad()
            alpha_loss.backward()
            self.opt_alpha.step()
        polyak(self.q, self.q_targ, self.tau)
        return dict(q_loss=q_loss.item(), pi_loss=pi_loss.item(), alpha=float(alpha), entropy=-lp.mean().item())
