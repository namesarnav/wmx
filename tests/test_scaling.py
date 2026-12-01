"""Scaling-analysis library: candidate fitting, hierarchical bootstrap, predictive metrics, normalisation, collapse.
Synthetic inputs with known answers only (no experimental results). CPU, seconds."""
import numpy as np
import pandas as pd
import pytest

from wmx.analysis.scaling import JOINT, collapse_score, fit_joint, hier_resample, normalize, predictive


def grid(rng, noise=0.0):
    N, Pp = np.meshgrid([1e3, 3e3, 1e4, 3e4, 1e5], [1e4, 3e4, 1e5, 3e5])
    df = pd.DataFrame(dict(N=np.repeat(N.ravel(), 3), P=np.repeat(Pp.ravel(), 3)))
    df["y"] = JOINT["NP_additive"][1](df[["N", "P"]].to_numpy(float).T, 0.1, 2.0, 0.5, 1.0, 0.3)
    df["y"] += noise * rng.normal(size=len(df))
    return df


def test_additive_np_form_recovers_parameters():
    p, f = fit_joint("NP_additive", grid(np.random.default_rng(0)), "y")
    np.testing.assert_allclose(p, [0.1, 2.0, 0.5, 1.0, 0.3], rtol=1e-3, atol=1e-4)


def test_under_identified_fits_are_refused():
    df = pd.DataFrame(dict(N=[1e3, 1e4, 1e5], P=[1e4] * 3, y=[1.0, 0.5, 0.2]))
    assert fit_joint("NP_interaction", df, "y") is None


def test_every_joint_form_evaluates_at_d_zero():
    X = {"N": 1e4, "P": 1e5, "d": 0.0, "H": 10.0}
    for name, (var, f, p0, _) in JOINT.items():
        v = f(np.array([[X[k]] for k in var]), *p0)
        assert np.all(np.isfinite(v)), name
        if name.startswith(("dG_", "decomp", "H_")):
            assert v[0] == pytest.approx(0.0), name        # no divergence, no gap growth / improvement


def test_hierarchical_resample_keeps_clusters_whole():
    df = pd.DataFrame(dict(env=np.repeat(["a", "b"], 6), seed=np.tile(np.repeat([0, 1, 2], 2), 2), N=np.tile([1, 2], 6)))
    r = hier_resample(df, ("env", "seed"), np.random.default_rng(0))
    assert len(r) == len(df) and (r.groupby(["env", "seed"]).N.count() % 2 == 0).all()


def test_predictive_uses_the_training_mean():
    m = predictive(np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.array([0.5, 1.5]), np.array([1.5, 2.5]),
                   train_mean=0.0)
    assert m["rmse"] == 0 and m["r2_oos"] == 1 and m["coverage"] == 1
    assert predictive(np.array([1.0, 2.0]), np.array([0.0, 0.0]), train_mean=0.0)["r2_oos"] == pytest.approx(0.0)


def test_normalize_flags_bad_denominators():
    v, ok = normalize(np.array([2.0, 2.0, 2.0]), np.array([1.0, 1.0, 1.0]), np.array([3.0, 1.0, np.nan]))
    assert v[0] == 0.5 and np.isnan(v[1:]).all() and list(ok) == [True, False, False]


def test_collapse_score_is_zero_for_identical_curves():
    d = np.tile(np.linspace(0, 1, 20), 3)
    g = np.repeat([1, 2, 3], 20)
    assert collapse_score(d, d**2, g) == pytest.approx(0.0, abs=1e-12)
    assert collapse_score(d, d**2 * g, g) > 0


def test_run_states_and_duplicate_detection(tmp_path):
    import sys
    from pathlib import Path
    from dataclasses import replace
    from wmx.config import load_config
    from wmx.utils import start_run
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    from sweep import state
    cfg = load_config("configs/study/base.yaml")
    d = tmp_path / "run"
    assert state(d) == "todo"
    start_run(cfg, d)
    assert state(d) == "started" and (d / "run_id").exists() and (d / "env.json").exists()
    start_run(replace(cfg, device="cpu") if hasattr(cfg, "device") else cfg, d)   # same config: resumable
    with pytest.raises(RuntimeError, match="different config"):
        start_run(replace(cfg, N=cfg.N + 1), d)
    (d / "failed").write_text("trace")
    assert state(d) == "failed"
    (d / "done").touch()
    assert state(d) == "done"
