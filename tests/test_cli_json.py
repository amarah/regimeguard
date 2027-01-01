import json
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

import cli


@pytest.mark.parametrize('capital', ['0', '-1', 'nan', 'inf', 'bad'])
def test_cli_rejects_invalid_capital_before_market_work(monkeypatch, capital):
    regime = Mock()
    monkeypatch.setattr(cli, 'detect_regime', regime)
    monkeypatch.setattr('sys.argv', [
        'regimeguard', '--tickers', 'AAPL', '--capital', capital,
    ])

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 2
    regime.assert_not_called()


@pytest.mark.parametrize(
    'flag', ['--notify', '--hedge', '--collar', '--spreads', '--skew', '--backtest'],
)
def test_json_rejects_options_it_cannot_report(monkeypatch, capsys, flag):
    regime = Mock()
    monkeypatch.setattr(cli, 'detect_regime', regime)
    monkeypatch.setattr('sys.argv', [
        'regimeguard', '--tickers', 'AAPL', '--json', flag,
    ])

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 2
    assert flag in capsys.readouterr().err
    regime.assert_not_called()


@pytest.mark.parametrize('json_output', [True, False])
def test_json_skips_unused_analyses(monkeypatch, capsys, json_output):
    monkeypatch.setattr('sys.argv', ['regimeguard', '--tickers', 'A'] + (['--json'] if json_output else []))
    monkeypatch.setattr(cli, 'detect_regime', lambda: (None, SimpleNamespace(
        label='CHOPPY', probability=0.8, position_multiplier=0.6, ann_trend=0.05, ann_vol=0.2)))
    monkeypatch.setattr(cli, 'size_positions', lambda *args: pd.DataFrame(
        {'ticker': ['A'], 'dollars': [100.0]}))
    risk = {'VaR_95': 0.1, 'CVaR_95': 0.2, 'DaR_95': 0.3, 'prob_loss': 0.4}
    monkeypatch.setattr(cli, 'monte_carlo_cvar', lambda weights: risk)
    stress = Mock(return_value=pd.DataFrame())
    clusters = Mock(return_value=[['A', 'HEDGE'], ['FLAT']])
    monkeypatch.setattr(cli, 'run_stress_tests', stress)
    monkeypatch.setattr(cli, 'correlation_clusters', clusters)
    cli.main()
    output = capsys.readouterr().out
    if json_output:
        result = json.loads(output)
        assert result['regime'] == 'CHOPPY'
        assert result['positions'] == [{'ticker': 'A', 'dollars': 100.0}]
        assert result['risk'] == risk
        stress.assert_not_called()
        clusters.assert_not_called()
    else:
        assert 'EXPOSURE CLUSTERS' in output
        assert 'A + HEDGE → ⚠️ LINKED' in output
        assert 'FLAT → no linked peer' in output
        assert 'constant returns have undefined correlations' in output
        assert '✓ unique' not in output
        assert 'REDUNDANT' not in output
        assert 'Crisis replay: not available (no event has usable aligned price history).' in output
        stress.assert_called_once_with({'A': 1.0})
        clusters.assert_called_once_with(['A'])
