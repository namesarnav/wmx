"""Functional-form fitting on synthetic curves with known alpha, beta; peaks."""
import numpy as np
import pytest

from wmx.analysis.fits import fit_form, form_curve, form_peak


@pytest.mark.parametrize("form", ["rl", "bon"])
def test_fit_recovers_known_coefficients(form):
    d = np.linspace(0, 3, 50)
    y = form_curve(form, d, 1.5, 0.7) + np.random.default_rng(0).normal(0, 1e-6, 50)
    fit = fit_form(d, y, form)
    assert fit["alpha"] == pytest.approx(1.5, abs=1e-4) and fit["beta"] == pytest.approx(0.7, abs=1e-4)
    assert fit["r2"] > 0.999999
    d_star, peak = form_peak(form, 1.5, 0.7)
    grid = np.linspace(1e-6, 10, 200001)
    assert d_star == pytest.approx(grid[np.argmax(form_curve(form, grid, 1.5, 0.7))], abs=1e-3)
    assert peak == pytest.approx(form_curve(form, np.array([d_star]), 1.5, 0.7)[0])


def test_wrong_form_fits_worse():
    d = np.linspace(0, 3, 50)
    y = form_curve("bon", d, 1.0, 0.5)
    assert fit_form(d, y, "bon")["r2"] > fit_form(d, y, "rl")["r2"]


def test_no_interior_peak_without_curvature():
    assert form_peak("rl", 1.0, -0.1) == (np.inf, np.inf)
