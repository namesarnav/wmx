"""Action-conditioned world models over Sokoban grids (master prompt Setting B; docs/RESEARCH_DECISIONS.md).

Both predict p(x' | x, a) over the S*S cells (7 classes each, envs.sokoban.CHARS) plus a reward head and a done head
(used only when reward_model = learned; the primary condition uses the env's known reward on predicted boards).

  CNN          p(x' | x, a) = prod_i p(x'_i | x, a)   independent categorical cells (one forward pass)
  Transformer  p(x' | x, a) = prod_i p(x'_i | x, a, x'_<i)  causal decoder over x' tokens, prefixed by [a, x]

Decoding (predict): 'argmax' (deterministic: per-cell argmax for the CNN, greedy autoregression for the
Transformer) or 'sample' (per-cell / autoregressive sampling). The same protocol is used at every capacity.
Capacity: `width_for(arch, P, ...)` picks the width (CNN channels / Transformer d_model) whose EXACT trainable
parameter count is closest to the target P at fixed depth (documented scaling rule: width only).
"""
import torch
from torch import nn
from torch.nn import functional as F

N_CLS, N_ACT = 7, 4


class Block(nn.Module):
    def __init__(self, w: int):
        super().__init__()
        self.c1, self.c2 = nn.Conv2d(w, w, 3, padding=1), nn.Conv2d(w, w, 3, padding=1)
        self.n1, self.n2 = nn.GroupNorm(1, w), nn.GroupNorm(1, w)       # per-sample: no batch statistics

    def forward(self, h):
        return F.relu(h + self.n2(self.c2(F.relu(self.n1(self.c1(h))))))


class CNNWorldModel(nn.Module):
    """x (B, S, S) int grids, a (B,) -> cell logits (B, S, S, 7), reward (B,), done logit (B,).
    Input: one-hot cells (7 planes) + one-hot action broadcast (4 planes)."""

    def __init__(self, size: int, width: int, depth: int):
        super().__init__()
        self.size, self.arch = size, "cnn"
        self.stem = nn.Conv2d(N_CLS + N_ACT, width, 3, padding=1)
        self.blocks = nn.Sequential(*[Block(width) for _ in range(depth)])
        self.cells = nn.Conv2d(width, N_CLS, 1)
        self.heads = nn.Linear(width, 2)

    def forward(self, x, a, x2=None):
        S = self.size
        inp = torch.cat([F.one_hot(x, N_CLS).permute(0, 3, 1, 2).float(),
                         F.one_hot(a, N_ACT).float()[:, :, None, None].expand(-1, -1, S, S)], 1)
        h = self.blocks(F.relu(self.stem(inp)))
        r, d = self.heads(h.mean((2, 3))).unbind(-1)
        return self.cells(h).permute(0, 2, 3, 1), r, d

    @torch.no_grad()
    def predict(self, x, a, decode: str, gen: torch.Generator | None = None):
        logits, r, d = self(x, a)
        if decode == "argmax":
            nxt = logits.argmax(-1)
        else:
            p = logits.softmax(-1).flatten(0, 2)
            nxt = torch.multinomial(p, 1, generator=gen).view(x.shape)
        return nxt, r, torch.sigmoid(d)


class TransformerWorldModel(nn.Module):
    """Causal decoder over the sequence [a, x_1..x_L, x'_1..x'_L] (L = S*S): position j of the x' block predicts
    x'_{j+1} from a, the whole current board and x'_<=j (teacher forcing in training, autoregression in predict).
    Reward / done heads read the final position."""

    def __init__(self, size: int, width: int, depth: int, heads: int = 4, ff_mult: int = 4):
        super().__init__()
        self.size, self.arch, L = size, "transformer", size * size
        self.L, w = L, width
        self.tok = nn.Embedding(N_CLS + N_ACT + 1, w)                   # cell classes, actions, BOS for x'
        self.pos = nn.Embedding(2 * L + 2, w)
        layer = nn.TransformerEncoderLayer(w, heads, ff_mult * w, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm, self.cells, self.heads = nn.LayerNorm(w), nn.Linear(w, N_CLS), nn.Linear(w, 2)
        self.register_buffer("mask", nn.Transformer.generate_square_subsequent_mask(2 * L + 2), persistent=False)

    def _seq(self, x, a, x2):
        B = len(x)
        bos = torch.full((B, 1), N_CLS + N_ACT, device=x.device)
        return torch.cat([N_CLS + a[:, None], x.flatten(1), bos, x2.flatten(1)], 1)   # (B, 2L + 2)

    def _run(self, seq):
        T = seq.shape[1]
        h = self.tok(seq) + self.pos(torch.arange(T, device=seq.device))
        return self.norm(self.body(h, mask=self.mask[:T, :T], is_causal=True))

    def forward(self, x, a, x2):
        """Teacher-forced: logits for every x' cell (B, S, S, 7) and the heads."""
        h = self._run(self._seq(x, a, x2))
        L = self.L
        logits = self.cells(h[:, L + 1:2 * L + 1])                       # position of BOS..x'_{L-1} -> x'_1..x'_L
        r, d = self.heads(h[:, -1]).unbind(-1)
        return logits.view(len(x), self.size, self.size, N_CLS), r, d

    @torch.no_grad()
    def predict(self, x, a, decode: str, gen: torch.Generator | None = None):
        B, L = len(x), self.L
        x2 = torch.zeros(B, L, dtype=torch.long, device=x.device)
        for i in range(L):                                             # autoregressive, one cell at a time
            h = self._run(self._seq(x, a, x2)[:, :L + 2 + i])
            lg = self.cells(h[:, -1])
            x2[:, i] = lg.argmax(-1) if decode == "argmax" else torch.multinomial(lg.softmax(-1), 1, generator=gen)[:, 0]
        r, d = self.heads(self._run(self._seq(x, a, x2))[:, -1]).unbind(-1)
        return x2.view(B, self.size, self.size), r, torch.sigmoid(d)


def build(arch: str, size: int, width: int, depth: int, heads: int = 4) -> nn.Module:
    return CNNWorldModel(size, width, depth) if arch == "cnn" else TransformerWorldModel(size, width, depth, heads)


def count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def width_for(arch: str, P: int, size: int, depth: int, heads: int = 4) -> tuple[int, int]:
    """(width, exact parameter count) closest to P at fixed depth; Transformer widths are multiples of `heads`."""
    step = heads if arch == "transformer" else 1
    best = None
    for w in range(step, 2049, step):
        n = count(build(arch, size, w, depth, heads))
        if best is None or abs(n - P) < abs(best[1] - P):
            best = (w, n)
        if n > P:
            break
    return best


def loss(m: nn.Module, x, a, x2, r, done) -> tuple[torch.Tensor, dict]:
    """Cell cross-entropy (mean over cells) + reward MSE + done BCE; also exact-board accuracy (argmax decode)."""
    logits, rh, dh = m(x, a, x2)
    ce = F.cross_entropy(logits.reshape(-1, N_CLS), x2.reshape(-1))
    total = ce + F.mse_loss(rh, r) + F.binary_cross_entropy_with_logits(dh, done.float())
    with torch.no_grad():
        acc = (logits.argmax(-1) == x2).flatten(1).all(1).float().mean()
    return total, dict(cell_ce=ce.item(), board_acc_tf=acc.item(), reward_mse=F.mse_loss(rh, r).item())
