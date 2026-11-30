"""Sokoban neural world models (presentation Stage B/C): grids, known reward, invalid-board checks, CNN / Transformer
shapes, masking and parameter counts, PPO advantages, nested data, and a tiny end-to-end run."""
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from wmx.config import make_config
from wmx.envs.sokoban import board_checks, from_grid, generate, known_reward, step_board, to_grid
from wmx.models import grid_wm
from wmx.policies.ppo import gae


def boards(n=40, seed=0):
    rng, out = np.random.default_rng(seed), []
    for _ in range(n):
        b = generate(rng, 6, 2, 30)
        for _ in range(int(rng.integers(0, 6))):
            b, _, done = step_board(b, int(rng.integers(4)))
            if done:
                break
        out.append(b)
    return out


def cfg(tmp_path, **kw):
    d = yaml.safe_load(Path("configs/sokoban_wm/base.yaml").read_text())
    return make_config(d | dict(exp="test", device="cpu", N=300, N_max=400, val_N=100, pi0_N=200, bc_steps=20, P=3000,
                                wm_steps=20, updates=2, every=1, transitions_per_update=100, minibatch=50, n_eval=4,
                                data_cache_dir=str(tmp_path / "data"), model_cache_dir=str(tmp_path / "models")) | kw)


def test_grid_roundtrip_and_known_reward_matches_engine():
    rng = np.random.default_rng(1)
    for b in boards():
        assert from_grid(to_grid(b)) == b
        a = int(rng.integers(4))
        b2, r, done = step_board(b, a)
        rk, solved = known_reward(torch.as_tensor(to_grid(b)), torch.as_tensor(to_grid(b2)))
        assert float(rk) == pytest.approx(r) and bool(solved) == done


def test_true_transitions_pass_every_check_and_corruptions_fail():
    bs = boards()
    rng = np.random.default_rng(2)
    a = torch.as_tensor(rng.integers(4, size=len(bs)))
    x = torch.as_tensor(np.stack([to_grid(b) for b in bs]))
    x2 = torch.as_tensor(np.stack([to_grid(step_board(b, int(k))[0]) for b, k in zip(bs, a)]))
    chk = board_checks(x, a, x2, x, 2)
    for k in ("invalid", "invalid_box_move", "deadlock_box_moved"):
        assert not chk[k].any(), k
    bad = x2.clone()
    bad[:, 1, 1] = 0                                             # a wall where there was none (or duplicate wall)
    bad[:, 2, 2] = 5                                             # an extra player
    assert board_checks(x, a, bad, x, 2)["invalid"].all()


@pytest.mark.parametrize("arch", ["cnn", "transformer"])
def test_world_model_shapes_counts_and_distributions(arch):
    w, n = grid_wm.width_for(arch, 20000, 6, 2)
    m = grid_wm.build(arch, 6, w, 2)
    assert grid_wm.count(m) == n and abs(n - 20000) / 20000 < 0.5
    x = torch.as_tensor(np.stack([to_grid(b) for b in boards(8)]))
    a = torch.randint(4, (8,))
    logits, r, d = m(x, a, x)
    assert logits.shape == (8, 6, 6, 7) and r.shape == d.shape == (8,)
    assert torch.allclose(logits.softmax(-1).sum(-1), torch.ones(8, 6, 6))
    nxt, _, dp = m.predict(x, a, "argmax")
    assert nxt.shape == (8, 6, 6) and ((dp >= 0) & (dp <= 1)).all()


def test_transformer_is_causal_over_next_board_cells():
    m = grid_wm.build("transformer", 6, 32, 2)
    x = torch.as_tensor(np.stack([to_grid(b) for b in boards(4)]))
    a, y = torch.randint(4, (4,)), x.clone()
    y2 = y.clone().flatten(1)
    y2[:, 20:] = (y2[:, 20:] + 1) % 7                            # change cells 21..36 of x'
    l1, _, _ = m(x, a, y)
    l2, _, _ = m(x, a, y2.view_as(y))
    assert torch.allclose(l1.flatten(1, 2)[:, :21], l2.flatten(1, 2)[:, :21], atol=1e-5)   # cell i sees x'_<i only


def test_gae_terminal_and_truncation_semantics():
    r, v = torch.tensor([[1.0], [1.0]]), torch.zeros(2, 1)
    v_next = torch.tensor([[5.0], [5.0]])
    adv, _ = gae(r, v, v_next, torch.tensor([[1.0], [0.0]]), torch.tensor([[1.0], [1.0]]), 0.5, 1.0)
    assert adv[0, 0] == pytest.approx(1.0) and adv[1, 0] == pytest.approx(1.0 + 0.5 * 5)   # no / with bootstrap


def test_nested_streams_and_end_to_end(tmp_path):
    from wmx.train.sokoban_wm import run, stream
    c = cfg(tmp_path)
    small, big = stream(c, 7, 200, "train"), stream(c, 7, 400, "train")
    assert all(np.array_equal(small[k], big[k][:200]) for k in small)
    df = run(c, tmp_path / "run")
    assert (tmp_path / "run" / "done").exists() and len(df) == 3
    assert np.allclose(df.improve_true, df.improve_model - df.gap_increase)                 # exact identity
    assert (df.d_true.iloc[0] < 1e-6) and (df.d_model.iloc[0] < 1e-6)                        # pi = pi0 at update 0
    pol = torch.load(tmp_path / "run" / "policies.pt")
    assert len(pol["policies"]) == len(df)
