"""Unheld assets must not restrict the available portfolio price history."""
from unittest.mock import Mock

import pandas as pd
import pytest

from regimeguard import risk, stress


@pytest.mark.parametrize("extra_column", [False, True])
def test_risk_ignores_zero_weight_holdings(monkeypatch, extra_column):
    prices = pd.DataFrame({"AAPL": [100., 98., 101., 99., 103., 102.]})
    download = Mock(return_value=prices)
    monkeypatch.setattr(risk, "get_prices", download)
    expected = risk.monte_carlo_cvar({"AAPL": 1.0}, sims=100)
    download.reset_mock()
    if extra_column:
        prices["IPO"] = [None, None, None, None, 50., 51.]

    actual = risk.monte_carlo_cvar({"AAPL": 1.0, "IPO": 0.0}, sims=100)

    assert actual == expected
    download.assert_called_once_with(["AAPL"], period="3y")


@pytest.mark.parametrize("extra_column", [False, True])
def test_stress_ignores_zero_weight_holdings(monkeypatch, extra_column):
    prices = pd.DataFrame({
        "AAPL": [100., 90., 95., 85., 90., 95.],
        "SPY": [100., 95., 97., 90., 92., 94.],
    }, index=pd.date_range("2026-01-05", periods=6))
    monkeypatch.setattr(stress, "STRESS_EVENTS", {"test": ("2026-01-05", "2026-01-10")})
    download = Mock(return_value=prices)
    monkeypatch.setattr(stress, "get_prices", download)
    expected = stress.run_stress_tests({"AAPL": 0.7})
    download.reset_mock()
    if extra_column:
        prices["IPO"] = [None, None, None, None, 50., 51.]

    actual = stress.run_stress_tests({"AAPL": 0.7, "IPO": 0.0})

    assert not actual.empty
    pd.testing.assert_frame_equal(actual, expected)
    download.assert_called_once_with(["AAPL", "SPY"], period="max")


def test_zero_weight_spy_is_still_requested_as_stress_benchmark(monkeypatch):
    prices = pd.DataFrame({
        "AAPL": [100., 90., 95., 85., 90.],
        "SPY": [100., 95., 97., 90., 92.],
    }, index=pd.date_range("2026-01-05", periods=5))
    monkeypatch.setattr(stress, "STRESS_EVENTS", {"test": ("2026-01-05", "2026-01-09")})
    download = Mock(return_value=prices)
    monkeypatch.setattr(stress, "get_prices", download)

    result = stress.run_stress_tests({"AAPL": 1.0, "SPY": 0.0})

    download.assert_called_once_with(["AAPL", "SPY"], period="max")
    assert result.iloc[0]["portfolio_return"] == -0.1
    assert result.iloc[0]["spy_return"] == -0.08
