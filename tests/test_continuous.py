"""Setting C: ensemble, SAC-in-the-model pipeline, configs. Pendulum only (no MuJoCo needed). CPU, seconds."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from wmx.config import make_config
from wmx.models.ensemble import Ensemble
from wmx.train.continuous_wm import hidden_for, member_params, pendulum_reward, run

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from sweep import expand  # noqa: E402

O, A = 3, 1


def test_ensemble_shapes_and_modes():
    e = Ensemble(O, A, 16, 2, 4, torch.zeros(O), torch.ones(O))
    s, a = torch.randn(7, O), torch.rand(7, A) * 2 - 1
    mu, ls, c = e(s, a)
    assert mu.shape == (4, 7, O + 1) and ls.shape == (4, 7, O + 1) and c.shape == (4, 7)
    assert (ls <= e.max_logstd + 1e-6).all() and (ls >= e.min_logstd - 1e-6).all()
    s2, r, cp = e.step(s, a, mean=True)
    torch.testing.assert_close(s2, s + mu.mean(0)[:, :-1])                  # deterministic ensemble mean
    torch.testing.assert_close(e.step(s, a, mean=True)[0], s2)
    assert e.nll(s, a, s2, r).shape == (4,) and e.disagreement(s, a).shape == (7,) and ((cp >= 0) & (cp <= 1)).all()


def test_width_matches_target_parameters():
    h, n = hidden_for(10000, 3, O, A)
    assert n == member_params(h, 3, O, A) and abs(n - 10000) <= abs(member_params(h + 1, 3, O, A) - 10000)


def test_pendulum_reward_matches_env():
    gym = pytest.importorskip("gymnasium")
    env = gym.wrappers.RescaleAction(gym.make("Pendulum-v1"), -1.0, 1.0)
    obs, _ = env.reset(seed=0)
    a = np.array([0.3], np.float32)
    _, r, *_ = env.step(a)
    assert abs(pendulum_reward(torch.as_tensor(obs)[None], torch.as_tensor(a)[None]).item() - r) < 1e-4


def test_every_setting_c_sweep_builds_configs():
    for f in [*Path("configs/pendulum").glob("*.yaml"), *Path("configs/hopper").glob("*.yaml"),
              *Path("configs/halfcheetah").glob("*.yaml")]:
        if f.name != "base.yaml":
            for _, cfg in expand(f):
                make_config(cfg)


def test_pendulum_debug_run(tmp_path):
    (_, cfg), = expand(Path("configs/pendulum/debug.yaml"))
    cfg = make_config({**cfg, "data_cache_dir": str(tmp_path / "data"), "model_cache_dir": str(tmp_path / "models"),
                       "device": "cpu"})
    df = run(cfg, tmp_path / "run")
    assert (tmp_path / "run" / "done").exists()
    assert df.d_true.iloc[0] == pytest.approx(0, abs=1e-6) and df.d_model.iloc[0] == pytest.approx(0, abs=1e-6)
    for c in ("J_true", "J_model", "gap", "gap_increase", "eps_obs_running", "drawdown", "P_exact", "val_nll",
              "onpolicy_rmse", "reward_bias", "ood_distance", "synthetic_transitions", "grad_updates"):
        assert c in df and pd.notna(df[c]).all(), c
    raw = np.load(tmp_path / "run" / "evals.npz")["raw"]
    assert raw.shape == (len(df), 4, cfg.n_eval)
