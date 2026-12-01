"""Probabilistic MLP ensemble (PETS, Chua et al. 2018; MBPO, Janner et al. 2019) for Setting C.

Member i maps (s, a) to a diagonal Gaussian over [Δs, r] plus a continuation logit, where s is the observation
normalised with training-data statistics (frozen buffers). Log-std is soft-bounded between learned limits.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from wmx.models.rssm import mlp


class Ensemble(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int, layers: int, members: int, mean: torch.Tensor,
                 std: torch.Tensor):
        super().__init__()
        self.obs_dim, self.act_dim = obs_dim, act_dim
        out = obs_dim + 1                                                      # [Δs, r]
        self.nets = nn.ModuleList(mlp(obs_dim + act_dim, hidden, 2 * out + 1, layers) for _ in range(members))
        self.max_logstd, self.min_logstd = nn.Parameter(torch.full((out,), 0.5)), nn.Parameter(torch.full((out,), -10.0))
        self.register_buffer("mean", torch.as_tensor(mean).float())
        self.register_buffer("std", torch.as_tensor(std).float())

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """s (..., O) normalised, a (..., A) -> mu, logstd (E, ..., O+1), continuation logit (E, ...)."""
        o = torch.stack([net(torch.cat([s, a], -1)) for net in self.nets])
        mu, ls, c = o[..., :self.obs_dim + 1], o[..., self.obs_dim + 1:-1], o[..., -1]
        ls = self.max_logstd - F.softplus(self.max_logstd - ls)
        return mu, self.min_logstd + F.softplus(ls - self.min_logstd), c

    def norm(self, obs: torch.Tensor) -> torch.Tensor:
        return (obs - self.mean) / self.std

    def nll(self, s: torch.Tensor, a: torch.Tensor, s2: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """Gaussian NLL of [Δs, r] per member, summed over dims, mean over the batch: (E,)."""
        mu, ls, _ = self(s, a)
        y = torch.cat([s2 - s, r[..., None]], -1)
        return (0.5 * ((y - mu) / ls.exp()) ** 2 + ls).sum(-1).flatten(1).mean(1)

    def step(self, s: torch.Tensor, a: torch.Tensor, mean: bool = False) -> tuple[torch.Tensor, ...]:
        """Normalised s (B, O) -> s' (B, O), r (B,), continuation probability (B,).
        mean=False: TS1 sampling (a random member per row, then a Gaussian sample); mean=True: deterministic
        ensemble-mean prediction (a separately labelled ablation)."""
        mu, ls, c = self(s, a)
        if mean:
            y, cp = mu.mean(0), torch.sigmoid(c).mean(0)
        else:
            k, rows = torch.randint(len(self.nets), (len(s),), device=s.device), torch.arange(len(s), device=s.device)
            y, cp = mu[k, rows] + ls[k, rows].exp() * torch.randn_like(mu[0]), torch.sigmoid(c[k, rows])
        return s + y[:, :-1], y[:, -1], cp

    def disagreement(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Epistemic proxy: mean over members of ||mu_i - mean_j mu_j||_2 (B,)."""
        mu = self(s, a)[0]
        return (mu - mu.mean(0)).norm(dim=-1).mean(0)

    def aleatoric(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        """Aleatoric proxy: mean over members of ||sigma_i||_2 (B,)."""
        return self(s, a)[1].exp().norm(dim=-1).mean(0)
