"""Expected analysis failures should be readable CLI errors, including in JSON mode."""
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

import cli


@pytest.mark.parametrize("json_output", [False, True])
@pytest.mark.parametrize("operation", ["detect_regime", "size_positions", "monte_carlo_cvar"])
def test_analysis_value_errors_exit_cleanly(monkeypatch, capsys, json_output, operation):
    monkeypatch.setattr("sys.argv", ["regimeguard", "--tickers", "AAPL"]
                        + (["--json"] if json_output else []))
    monkeypatch.setattr(cli, "detect_regime", Mock(return_value=(None, SimpleNamespace(
        position_multiplier=1.0))))
    monkeypatch.setattr(cli, "size_positions", Mock(return_value=pd.DataFrame({
        "ticker": ["AAPL"], "dollars": [1000.0]})))
    monkeypatch.setattr(cli, operation, Mock(side_effect=ValueError("No usable price history.")))
    stress = Mock(side_effect=AssertionError("Do not continue after failure"))
    monkeypatch.setattr(cli, "run_stress_tests", stress)

    with pytest.raises(SystemExit) as error:
        cli.main()

    assert error.value.code == 1
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == "regimeguard: No usable price history.\n"
    stress.assert_not_called()


def test_unexpected_programming_errors_are_not_hidden(monkeypatch):
    monkeypatch.setattr("sys.argv", ["regimeguard", "--tickers", "AAPL"])
    monkeypatch.setattr(cli, "detect_regime", Mock(side_effect=TypeError("broken internal call")))

    with pytest.raises(TypeError, match="broken internal call"):
        cli.main()
