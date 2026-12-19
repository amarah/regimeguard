"""Fat-tailed shocks should preserve the covariance estimated from returns."""
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from regimeguard import risk


class FixedRandom:
    def standard_normal(self, shape):
        return -np.ones(shape)

    def chisquare(self, degrees, size):
        return np.full(size, degrees, dtype=float)


def test_student_t_shocks_are_standardized_to_unit_variance(monkeypatch):
    prices = pd.DataFrame({"A": [100.0, 90.0, 99.0]})
    monkeypatch.setattr(risk, "get_prices", lambda *args, **kwargs: prices)
    monkeypatch.setattr(risk.np.random, "default_rng", lambda seed: FixedRandom())

    result = risk.monte_carlo_cvar({"A": 1.0}, horizon_days=1, sims=2,
                                   student_t=True)

    sample_vol = prices.pct_change().dropna()["A"].std()
    expected_loss = sample_vol * np.sqrt((5 - 2) / 5)
    assert result["VaR_95"] == round(expected_loss, 4)
    assert result["CVaR_95"] == round(expected_loss, 4)


@pytest.mark.parametrize("student_t", ["false", "true", 0, 1, None])
def test_nonboolean_model_selection_fails_before_download(monkeypatch, student_t):
    download = Mock(side_effect=AssertionError("Invalid model selection reached market data"))
    monkeypatch.setattr(risk, "get_prices", download)

    with pytest.raises(ValueError, match="student_t must be a boolean"):
        risk.monte_carlo_cvar({"A": 1.0}, student_t=student_t)

    download.assert_not_called()


def test_false_selects_gaussian_shocks_without_tail_scaling(monkeypatch):
    prices = pd.DataFrame({"A": [100.0, 90.0, 99.0]})
    monkeypatch.setattr(risk, "get_prices", lambda *args, **kwargs: prices)
    random = FixedRandom()
    random.chisquare = Mock(side_effect=AssertionError("Gaussian model must not scale tails"))
    monkeypatch.setattr(risk.np.random, "default_rng", lambda seed: random)

    result = risk.monte_carlo_cvar({"A": 1.0}, horizon_days=1, sims=2,
                                   student_t=False)

    expected_loss = prices.pct_change(fill_method=None).dropna()["A"].std()
    assert result["VaR_95"] == round(expected_loss, 4)
    assert result["CVaR_95"] == round(expected_loss, 4)
    random.chisquare.assert_not_called()
