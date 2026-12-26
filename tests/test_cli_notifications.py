"""Unavailable risk must not be reported as a simulated zero loss."""
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

import cli


@pytest.mark.parametrize("allocation, cvar, expected", [
    (None, None, "not estimated (no allocated positions)"),
    (0, None, "not estimated (no allocated positions)"),
    (100, 0.0, "0.00%"),
    (100, 0.2, "20.00%"),
])
def test_notification_distinguishes_missing_risk_from_zero(
        monkeypatch, capsys, allocation, cvar, expected):
    monkeypatch.setattr("sys.argv", ["regimeguard", "--tickers", "A", "--notify"])
    monkeypatch.setattr(cli, "detect_regime", lambda: (None, SimpleNamespace(
        label="CHOPPY", probability=0.8, position_multiplier=0.6,
        ann_trend=0.05, ann_vol=0.2)))
    sizes = pd.DataFrame() if allocation is None else pd.DataFrame({
        "ticker": ["A"], "dollars": [allocation]})
    monkeypatch.setattr(cli, "size_positions", lambda *args: sizes)
    simulation = Mock(return_value={"VaR_95": 0, "CVaR_95": cvar,
                                    "DaR_95": 0, "prob_loss": 0})
    monkeypatch.setattr(cli, "monte_carlo_cvar", simulation)
    monkeypatch.setattr(cli, "run_stress_tests", lambda *args: pd.DataFrame())
    monkeypatch.setattr(cli, "correlation_clusters", lambda *args: [["A"]])
    notify = Mock(return_value=["discord"])
    monkeypatch.setattr(cli, "notify_all", notify)

    cli.main()

    notify.assert_called_once()
    assert notify.call_args.args[0].startswith('RegimeGuard 🧭\nRegime: CHOPPY (80%)\n')
    assert '*' not in notify.call_args.args[0]
    assert f"CVaR(10d): {expected}" in notify.call_args.args[0]
    if allocation:
        simulation.assert_called_once_with({"A": 1.0})
    else:
        simulation.assert_not_called()
        assert "not estimated (no allocated positions)" in capsys.readouterr().out
