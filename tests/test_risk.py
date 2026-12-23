"""Offline unit tests — no network required."""
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest


def _fake_prices(tickers=("AAPL",), days=400, seed=42):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-01", periods=days)
    df = pd.DataFrame(
        {t: 100 * np.cumprod(1 + rng.normal(0.0004, 0.015, days))
         for t in tickers}, index=idx)
    return df


def test_kelly_bounds():
    from regimeguard.sizing import kelly_fraction
    assert kelly_fraction(0.6, 2.0) > 0
    assert kelly_fraction(0.3, 1.0) == 0
    assert kelly_fraction(0.9, 5.0) <= 0.5


def test_kelly_monotonic_in_edge():
    from regimeguard.sizing import kelly_fraction
    assert kelly_fraction(0.7, 2.0) > kelly_fraction(0.55, 2.0)


def test_black_scholes_put_bounds():
    from regimeguard.options import black_scholes_put
    p = black_scholes_put(100, 100, T=30/365, sigma=0.25)
    assert 0 < p < 10
    assert black_scholes_put(90, 100, T=30/365) > black_scholes_put(110, 100, T=30/365)


def test_mc_cvar_worse_than_var(monkeypatch):
    """Patch get_prices so no network call happens."""
    import regimeguard.risk as risk_mod

    fake = _fake_prices(("AAPL",))
    monkeypatch.setattr(risk_mod, "get_prices",
                        lambda tickers, period="3y": fake)

    res = risk_mod.monte_carlo_cvar({"AAPL": 1.0}, sims=5000)
    assert res["CVaR_95"] >= res["VaR_95"]
    assert res["prob_loss"] > 0


def test_mc_cvar_caps_daily_loss_at_total_equity(monkeypatch):
    import regimeguard.risk as risk_mod

    prices = pd.DataFrame({"AAPL": [100.0, 90.0, 99.0]})
    monkeypatch.setattr(risk_mod, "get_prices", lambda *args, **kwargs: prices)

    class ExtremeNegativeRandom:
        def standard_normal(self, shape):
            return np.full(shape, -100.0)

    monkeypatch.setattr(
        risk_mod.np.random, "default_rng", lambda *args, **kwargs: ExtremeNegativeRandom()
    )

    # The existing drawdown calculation divides by zero after full bankruptcy.
    # That separate behavior is covered by its own pending change.
    with pytest.warns(RuntimeWarning, match="invalid value encountered"):
        result = risk_mod.monte_carlo_cvar(
            {"AAPL": 1.0}, horizon_days=1, sims=2, student_t=False
        )

    assert result["CVaR_95"] == 1.0
    assert result["worst_sim"] == 1.0
    assert result["median_return"] == -1.0


def test_mc_cvar_labels_requested_confidence(monkeypatch):
    import regimeguard.risk as risk_mod

    monkeypatch.setattr(risk_mod, "get_prices",
                        lambda tickers, period="3y": _fake_prices(("AAPL",)))
    result = risk_mod.monte_carlo_cvar({"AAPL": 1.0}, sims=1000, alpha=0.99)

    assert {"VaR_99", "CVaR_99", "DaR_99"} <= result.keys()
    assert not {"VaR_95", "CVaR_95", "DaR_95"} & result.keys()


@pytest.mark.parametrize(
    "alpha", [0, 1, -0.1, 1.1, float("nan"), float("inf"), None, "0.95", True]
)
def test_mc_cvar_rejects_invalid_confidence(alpha):
    from regimeguard.risk import monte_carlo_cvar

    with pytest.raises(ValueError, match="between 0 and 1"):
        monte_carlo_cvar({"AAPL": 1.0}, alpha=alpha)


@pytest.mark.parametrize("kwargs, message", [
    ({"weights": {}}, "At least one"),
    ({"weights": {"AAPL": float("nan")}}, "finite"),
    ({"weights": {"AAPL": True}}, "finite"),
    ({"weights": {"AAPL": -1.0}}, "nonnegative"),
    ({"weights": {"AAPL": 1.0, "MSFT": -0.5}}, "nonnegative"),
    ({"weights": {"AAPL": 0.0}}, "nonzero net"),
    ({"weights": {"AAPL": 1.0}, "horizon_days": 0}, "horizon_days"),
    ({"weights": {"AAPL": 1.0}, "horizon_days": 2.5}, "horizon_days"),
    ({"weights": {"AAPL": 1.0}, "sims": 0}, "sims"),
])
def test_mc_cvar_rejects_invalid_simulation_inputs(kwargs, message):
    from regimeguard.risk import monte_carlo_cvar

    with pytest.raises(ValueError, match=message):
        monte_carlo_cvar(**kwargs)


@pytest.mark.parametrize("weights", [None, [1.0], "AAPL", (("AAPL", 1.0),)])
def test_mc_cvar_requires_a_weight_mapping(weights):
    from regimeguard.risk import monte_carlo_cvar

    with pytest.raises(ValueError, match="supplied as a mapping"):
        monte_carlo_cvar(weights)


def test_mc_cvar_requires_enough_aligned_returns(monkeypatch):
    import regimeguard.risk as risk_mod

    prices = pd.DataFrame({"AAPL": [100.0, 101.0]})
    monkeypatch.setattr(risk_mod, "get_prices", lambda *args, **kwargs: prices)

    with pytest.raises(ValueError, match="at least two aligned"):
        risk_mod.monte_carlo_cvar({"AAPL": 1.0})


def test_mc_cvar_does_not_fill_missing_prices(monkeypatch):
    """A missing quote must not become a flat daily return."""
    import regimeguard.risk as risk_mod

    index = pd.bdate_range("2025-01-01", periods=90)
    prices = pd.DataFrame({
        "AAPL": np.linspace(100, 130, len(index)),
        "MSFT": np.linspace(200, 230, len(index)),
    }, index=index)
    prices.loc[index[45], "AAPL"] = np.nan
    expected = prices.pct_change(fill_method=None).dropna()

    class Prices(pd.DataFrame):
        @property
        def _constructor(self):
            return Prices

        def pct_change(self, *args, **kwargs):
            assert kwargs.get("fill_method") is None
            result = super().pct_change(*args, **kwargs)
            pd.testing.assert_frame_equal(pd.DataFrame(result).dropna(), expected)
            return result

    monkeypatch.setattr(risk_mod, "get_prices", lambda *args, **kwargs: Prices(prices))
    result = risk_mod.monte_carlo_cvar({"AAPL": 0.5, "MSFT": 0.5}, sims=100)

    assert np.isfinite(result["VaR_95"])


def test_mc_cvar_normalizes_and_combines_weight_symbols(monkeypatch):
    import regimeguard.risk as risk_mod

    prices = _fake_prices(("AAPL",))
    download = Mock(return_value=prices)
    monkeypatch.setattr(risk_mod, "get_prices", download)

    combined = risk_mod.monte_carlo_cvar(
        {" aapl ": 0.25, "AAPL": 0.75}, sims=100
    )
    single = risk_mod.monte_carlo_cvar({"AAPL": 1.0}, sims=100)

    assert combined == single
    assert download.call_args_list[0].args == (["AAPL"],)


def test_correlation_clustering(monkeypatch):
    import regimeguard.clusters as clusters_mod

    rng = np.random.default_rng(1)
    common = rng.normal(0, 0.01, 500)
    df = pd.DataFrame({
        "AAPL": 100 * np.cumprod(1 + common),
        "MSFT": 100 * np.cumprod(1 + common * 0.98 + rng.normal(0, 0.001, 500)),
        "GLD": 100 * np.cumprod(1 + rng.normal(0, 0.01, 500)),
    }, index=pd.bdate_range("2023-01-01", periods=500))

    monkeypatch.setattr(clusters_mod, "get_prices",
                        lambda tickers, period="2y": df)

    groups = clusters_mod.correlation_clusters(["AAPL", "MSFT", "GLD"])
    flat = sorted(t for g in groups for t in g)
    assert flat == ["AAPL", "GLD", "MSFT"]
    aapl_group = next(g for g in groups if "AAPL" in g)
    assert "MSFT" in aapl_group and "GLD" not in aapl_group
