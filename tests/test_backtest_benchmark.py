import pandas as pd


def test_equal_weight_benchmark_does_not_rebalance_daily(monkeypatch, tmp_path):
    import regimeguard.backtest as backtest

    index = pd.bdate_range("2026-01-05", periods=3)
    prices = pd.DataFrame({
        "A": [100.0, 200.0, 200.0],
        "B": [100.0, 100.0, 200.0],
        "SPY": [100.0, 100.0, 100.0],
    }, index=index)
    monkeypatch.setattr(backtest, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(backtest, "get_prices", lambda *args, **kwargs: prices)
    monkeypatch.setattr(
        backtest,
        "_fit_regime_series",
        lambda _returns: pd.Series(1.0, index=index),
    )

    result = backtest.run_backtest(
        ["A", "B"], capital=100, hedge_drag_annual=0, use_cached=False
    )

    # The first asset doubles before the second. A true buy-and-hold portfolio
    # ends at 200; daily equal-weight rebalancing would incorrectly report 225.
    assert result["curve"]["equal_weight_bh"].tolist() == [150.0, 200.0]
    assert result["bh_metrics"]["total_return"] == 1.0
