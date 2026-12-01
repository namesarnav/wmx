"""Sokoban with a Qwen text world model: grids, known reward, invalid-board checks, the text format, PPO advantages,
nested data, and (WMX_QWEN_TEST=1, downloads Qwen2.5-0.5B) a tiny end-to-end run."""
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from wmx.config import make_config
from wmx.envs.sokoban import board_checks, from_grid, generate, known_reward, step_board, to_grid
from wmx.models.text_wm import outcome, parse_outcome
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
    d = yaml.safe_load(Path("configs/sokoban/base.yaml").read_text())
    return make_config(d | dict(exp="test", device="cpu", N=300, N_max=400, val_N=16, pi0_N=200, bc_steps=20,
                                wm_steps=2, wm_batch=2, gen_batch=8, updates=2, every=1, transitions_per_update=20,
                                minibatch=10, n_eval=2,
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


def test_text_outcome_roundtrip_and_rejects_malformed():
    for b in boards(10):
        b2, r, done = step_board(b, 0)
        assert parse_outcome(outcome(b2, r, done), 6) == (b2, pytest.approx(r), done)
    assert parse_outcome("not a board", 6)[0] is None
    assert parse_outcome(outcome(boards(1)[0], -0.1, False).replace("Done: 0", "Done: 2"), 6)[0] is None


def test_gae_terminal_and_truncation_semantics():
    r, v = torch.tensor([[1.0], [1.0]]), torch.zeros(2, 1)
    v_next = torch.tensor([[5.0], [5.0]])
    adv, _ = gae(r, v, v_next, torch.tensor([[1.0], [0.0]]), torch.tensor([[1.0], [1.0]]), 0.5, 1.0)
    assert adv[0, 0] == pytest.approx(1.0) and adv[1, 0] == pytest.approx(1.0 + 0.5 * 5)   # no / with bootstrap


def test_nested_streams(tmp_path):
    from wmx.train.sokoban import stream
    c = cfg(tmp_path)
    small, big = stream(c, 7, 200, "train"), stream(c, 7, 400, "train")
    assert all(np.array_equal(small[k], big[k][:200]) for k in small)


@pytest.mark.skipif(os.environ.get("WMX_QWEN_TEST") != "1", reason="downloads Qwen2.5-0.5B; set WMX_QWEN_TEST=1")
def test_end_to_end_qwen(tmp_path):
    from wmx.train.sokoban import run
    df = run(cfg(tmp_path), tmp_path / "run")
    assert (tmp_path / "run" / "done").exists() and len(df) == 3
    assert np.allclose(df.improve_true, df.improve_model - df.gap_increase)                 # exact identity
    assert (df.d_true.iloc[0] < 1e-6) and (df.d_model.iloc[0] < 1e-6)                        # pi = pi0 at update 0
    pol = torch.load(tmp_path / "run" / "policies.pt")
    assert len(pol["policies"]) == len(df)
