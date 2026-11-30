"""Presentation suite, Stage A: matched-error interventions (M1), forms, joint N x P fits, FrozenLake oracle control."""
from pathlib import Path

import numpy as np
import pytest
import yaml

from wmx.analysis.study import ALL_FORMS, E3_FORMS, fit_N, fit_NP, NP_FORMS
from wmx.config import make_config
from wmx.exact import model_of, optimal_policy, value
from wmx.train.tabular import Infeasible, _waterfill, make_env, matched, reference


def cfg(**kw):
    d = yaml.safe_load(Path("configs/study/base.yaml").read_text())
    return make_config(d | dict(exp="test", N=300, steps=30, every=10, condition="matched") | kw)


def test_waterfill_respects_caps_and_total():
    caps = np.array([0.0, 0.1, 0.5, 1.0])
    e = _waterfill(caps, 0.9)
    assert e.sum() == pytest.approx(0.9) and (e <= caps + 1e-12).all() and e[0] == 0.0


@pytest.mark.parametrize("spread", ["diffuse", "concentrated"])
@pytest.mark.parametrize("region", ["any", "critical", "irrelevant"])
@pytest.mark.parametrize("sign", ["optimistic", "pessimistic", "random"])
def test_matched_mean_error_is_exact_and_valid(spread, region, sign):
    c = cfg(pert_delta=0.02, pert_spread=spread, pert_region=region, pert_sign=sign, pert_frac=0.2)
    m = make_env(c, 0)
    Mt = model_of(m, m.T)
    try:
        M, info = matched(c, m, Mt, reference(m, c), 0)
    except Infeasible:
        pytest.skip("infeasible for this structure (recorded as a result by run())")
    T = M.T.numpy()
    assert np.allclose(T.sum(-1), 1) and (T >= 0).all()
    assert info["delta_mean_X"] == pytest.approx(0.02, abs=1e-9) and info["delta_max_X"] >= 0.02 - 1e-12
    assert (T[m.T == 0] == 0).all()                            # support 'true': no impossible transitions
    assert np.array_equal(T[m.absorbing], m.T[m.absorbing])     # absorbing cells untouched


def test_matched_sign_moves_optimal_value_monotonically():
    m = make_env(cfg(), 0)
    Mt = model_of(m, m.T)
    best = lambda M, g: float(value(optimal_policy(M, g), M, g))
    vals = {}
    for sign in ("optimistic", "pessimistic"):
        c = cfg(pert_delta=0.05, pert_sign=sign)
        vals[sign] = best(matched(c, m, Mt, reference(m, c), 0)[0], c.gamma)
    assert vals["optimistic"] >= best(Mt, 0.95) - 1e-9 >= vals["pessimistic"] - 2e-9


def test_matched_infeasible_target_raises():
    c = cfg(pert_delta=0.9, pert_spread="concentrated", pert_frac=0.01)
    m = make_env(c, 0)
    with pytest.raises(Infeasible):
        matched(c, m, model_of(m, m.T), reference(m, c), 0)


def test_impossible_support_ablation_can_leave_support():
    c = cfg(pert_delta=0.05, pert_support="any")
    m = make_env(c, 0)
    M, _ = matched(c, m, model_of(m, m.T), reference(m, c), 0)
    assert (M.T.numpy()[m.T == 0] > 0).any()


def test_new_forms_fit_their_own_data_and_e3_set_unchanged():
    assert E3_FORMS == ("const", "log", "power", "power_c", "logistic", "broken") and set(E3_FORMS) < set(ALL_FORMS)
    N = np.repeat([500.0, 1000, 2000, 5000, 10000, 20000, 50000], 5)
    y = 0.2 + 0.5 * np.exp(-0.3 * N / 1e3)
    p = fit_N("exp", N, y)
    assert p is not None and np.allclose([p[0], p[1], p[2]], [0.2, 0.5, 0.3], atol=1e-3)


def test_joint_np_multiplicative_recovered():
    rng = np.random.default_rng(0)
    N, P = (np.repeat(v, 3) for v in np.meshgrid([1e4, 5e4, 1e5, 3e5], [1e4, 1e5, 1e6]))
    N, P = N.ravel(), P.ravel()
    y = 2.0 * (N / 1e3) ** -0.4 * (P / 1e3) ** -0.2 * (1 + rng.normal(0, 1e-4, N.shape))
    p = fit_NP("multiplicative", N, P, y)
    assert p is not None and np.allclose(p, [2.0, 0.4, 0.2], atol=1e-2)
    assert fit_NP("additive", N[:5], P[:5], y[:5]) is None    # under-identified: refused, not fitted
    assert set(NP_FORMS) >= {"additive", "multiplicative", "data_only", "capacity_only", "const"}


def test_frozenlake_oracle_control(tmp_path):
    from wmx.train.frozenlake import run
    d = yaml.safe_load(Path("configs/frozenlake/base.yaml").read_text())
    c = make_config(d | dict(exp="test", N=300, steps=20, every=10, mc_episodes=200, model="oracle"))
    df = run(c, tmp_path / "oracle")
    assert (df.imagined_return - df.true_return).abs().max() < 1e-9
