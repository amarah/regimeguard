"""Backtests should fit regimes from the history they already downloaded."""
from types import SimpleNamespace

import pandas as pd


def test_regime_fit_uses_supplied_spy_prices(monkeypatch):
    import regimeguard.backtest as backtest

    prices = pd.Series(
        [100.0, 101.0, 99.0],
        index=pd.date_range("2026-01-01", periods=3),
        name="downloaded-name",
    )
    captured = {}

    def fake_detect(frame):
        captured["prices"] = frame
        history = pd.Series(["RISK-ON", "CHOPPY"], index=frame.index[-2:])
        return pd.DataFrame(), SimpleNamespace(history=history)

    monkeypatch.setattr(backtest, "_detect_regime_from_prices", fake_detect)

    multipliers = backtest._fit_regime_series(prices)

    pd.testing.assert_frame_equal(captured["prices"], prices.to_frame("SPY"))
    pd.testing.assert_series_equal(
        multipliers,
        pd.Series([1.0, 0.6], index=prices.index[-2:]),
    )
