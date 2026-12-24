"""CLI risk controls must reach the simulation and stay consistent in reports."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

import cli


@pytest.fixture
def analysis(monkeypatch):
    monkeypatch.setattr(cli, "detect_regime", Mock(return_value=(None, SimpleNamespace(
        label="CHOPPY", probability=0.8, position_multiplier=0.6,
        ann_trend=0.05, ann_vol=0.2))))
    monkeypatch.setattr(cli, "size_positions", Mock(return_value=pd.DataFrame({
        "ticker": ["AAPL"], "dollars": [1000.0]})))
    simulate = Mock(return_value={"VaR_95": 0.1, "CVaR_95": 0.2,
                                  "DaR_95": 0.3, "prob_loss": 0.4})
    monkeypatch.setattr(cli, "monte_carlo_cvar", simulate)
    monkeypatch.setattr(cli, "run_stress_tests", Mock(return_value=pd.DataFrame()))
    monkeypatch.setattr(cli, "correlation_clusters", Mock(return_value=[["AAPL"]]))
    notify = Mock(return_value=["discord"])
    monkeypatch.setattr(cli, "notify_all", notify)
    return simulate, notify


@pytest.mark.parametrize("flags,horizon,sims", [
    ([], 10, 20_000),
    (["--horizon-days", "21", "--sims", "5000"], 21, 5000),
    (["--horizon-days", "1"], 1, 20_000),
    (["--sims", "1000"], 10, 1000),
])
def test_text_and_notifications_use_requested_settings(monkeypatch, capsys, analysis, flags, horizon, sims):
    simulate, notify = analysis
    monkeypatch.setattr("sys.argv", ["regimeguard", "--tickers", "AAPL", "--notify", *flags])

    cli.main()

    simulate.assert_called_once_with({"AAPL": 1.0}, horizon_days=horizon, sims=sims)
    output = capsys.readouterr().out
    assert f"{horizon}-trading-day horizon" in output
    assert f"{sims:,} paths" in output
    assert f"P(loss over {horizon}d)" in output
    assert f"CVaR({horizon}d): 20.00%" in notify.call_args.args[0]


@pytest.mark.parametrize("allocated", [True, False])
def test_json_records_requested_parameters_even_without_allocation(monkeypatch, capsys, analysis, allocated):
    simulate, notify = analysis
    if not allocated:
        monkeypatch.setattr(cli, "size_positions", Mock(return_value=pd.DataFrame()))
    monkeypatch.setattr("sys.argv", ["regimeguard", "--tickers", "AAPL", "--json",
                                    "--horizon-days", "21", "--sims", "5000"])

    cli.main()

    result = json.loads(capsys.readouterr().out)
    assert result["risk_parameters"] == {"horizon_days": 21, "sims": 5000}
    if allocated:
        simulate.assert_called_once_with({"AAPL": 1.0}, horizon_days=21, sims=5000)
        assert result["risk"]["CVaR_95"] == 0.2
    else:
        simulate.assert_not_called()
        assert result["risk"] == {}
    notify.assert_not_called()


@pytest.mark.parametrize("flag", ["--horizon-days", "--sims"])
@pytest.mark.parametrize("value", ["0", "-1", "1.5", "nan", "inf", "bad"])
def test_invalid_controls_fail_before_market_work(monkeypatch, capsys, flag, value):
    market = Mock()
    monkeypatch.setattr(cli, "detect_regime", market)
    monkeypatch.setattr("sys.argv", ["regimeguard", "--tickers", "AAPL", flag, value])

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 2
    assert f"argument {flag}: must be a positive integer" in capsys.readouterr().err
    market.assert_not_called()
