from pathlib import Path


APP_SOURCE = (Path(__file__).parents[1] / "app.py").read_text()


def test_dashboard_shades_each_historical_regime_separately():
    assert '"regime": regime.history.reindex(prices.index)' in APP_SOURCE
    assert 'hist["SPY"].where(hist["regime"].eq(label))' in APP_SOURCE
    assert '"RISK-ON": "rgba(22, 163, 74, 0.18)"' in APP_SOURCE
    assert '"CHOPPY": "rgba(245, 158, 11, 0.18)"' in APP_SOURCE
    assert '"RISK-OFF": "rgba(220, 38, 38, 0.18)"' in APP_SOURCE
    assert "regime_code" not in APP_SOURCE
