"""Exercise the dashboard with synthetic prices and no live analysis calls."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from regimeguard import clusters, data, regimes, risk, sizing, stress
from regimeguard.clusters import correlation_clusters


@pytest.fixture
def dashboard(monkeypatch):
    dates = pd.date_range('2026-01-01', periods=3)
    prices = pd.DataFrame({'A': [100., 101., 99.],
                           'SPY': [100., 102., 101.]}, index=dates)
    regime = SimpleNamespace(
        label='CHOPPY', probability=0.8, ann_trend=0.05, ann_vol=0.2,
        position_multiplier=0.6,
        history=pd.Series('CHOPPY', index=dates),
    )
    monkeypatch.setattr(data, 'get_prices', Mock(return_value=prices))
    monkeypatch.setattr(regimes, 'detect_regime', Mock(return_value=(None, regime)))
    monkeypatch.setattr(clusters, 'correlation_clusters', Mock(return_value=[['A']]))
    simulation = Mock(return_value={'CVaR_95': 0., 'DaR_95': 0., 'prob_loss': 0.})
    replay = Mock(return_value=pd.DataFrame({'scenario': ['synthetic']}))
    monkeypatch.setattr(risk, 'monte_carlo_cvar', simulation)
    monkeypatch.setattr(stress, 'run_stress_tests', replay)
    # Any accidental market-data access should fail rather than leave the test.
    monkeypatch.setattr(data.yf, 'download', Mock(side_effect=AssertionError('Live download')))
    st.cache_data.clear()
    yield simulation, replay
    st.cache_data.clear()


@pytest.mark.parametrize('allocation', [None, 0., 100.])
def test_dashboard_distinguishes_no_allocation_from_zero_risk(
        monkeypatch, dashboard, allocation):
    sizes = (pd.DataFrame() if allocation is None else
             pd.DataFrame({'ticker': ['A'], 'dollars': [allocation]}))
    monkeypatch.setattr(sizing, 'size_positions', Mock(return_value=sizes))
    simulation, replay = dashboard

    app = AppTest.from_file(
        Path(__file__).parents[1] / 'app.py', default_timeout=10,
    ).run()
    app.text_input[0].set_value('A')
    app.button[0].click().run()

    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics['Current Regime'] == 'CHOPPY'
    assert any('`A`' in item.value for item in app.markdown)
    assert any('`A` (no linked peer)' in item.value for item in app.markdown)
    assert not any('✅' in item.value for item in app.markdown)
    assert any('constant returns have undefined correlations' in item.value
               for item in app.caption)
    unavailable = [info.value for info in app.info if 'not estimated' in info.value]
    chart_types = [trace['type'] for chart in app.get('plotly_chart')
                   for trace in json.loads(chart.proto.spec)['data']]
    if allocation:
        simulation.assert_called_once_with({'A': 1.0}, sims=20_000)
        replay.assert_called_once_with({'A': 1.0})
        assert metrics['10-day CVaR (95%)'] == '0.00%'
        assert metrics['Max Drawdown at Risk'] == '0.00%'
        assert metrics['P(loss in 10 days)'] == '0%'
        assert not unavailable
        assert chart_types.count('pie') == 1
    else:
        simulation.assert_not_called()
        replay.assert_not_called()
        assert unavailable == [
            'Risk and crisis replay are not estimated because no positions were allocated.'
        ]
        assert '10-day CVaR (95%)' not in metrics
        assert 'Max Drawdown at Risk' not in metrics
        assert 'P(loss in 10 days)' not in metrics
        assert 'pie' not in chart_types


def test_dashboard_explains_inverse_and_indirect_correlation_groups(monkeypatch, dashboard):
    # Exercise the actual engine with two opposite return series, not a mock group.
    returns = pd.DataFrame({'A': [-.02, -.01, .01, .02],
                            'INVERSE': [.02, .01, -.01, -.02]})
    prices = pd.concat([pd.DataFrame({'A': [100.], 'INVERSE': [100.]}),
                        100 * (1 + returns).cumprod()], ignore_index=True)
    monkeypatch.setattr(clusters, 'correlation_clusters', correlation_clusters)
    monkeypatch.setattr(clusters, 'get_prices', Mock(return_value=prices))
    monkeypatch.setattr(sizing, 'size_positions', Mock(return_value=pd.DataFrame()))

    app = AppTest.from_file(
        Path(__file__).parents[1] / 'app.py', default_timeout=10,
    ).run()
    app.text_input[0].set_value('A INVERSE')
    app.button[0].click().run()

    assert not app.exception
    assert any('`A` + `INVERSE`' in item.value for item in app.markdown)
    assert any('(|ρ| ≥ 0.75)' in item.value for item in app.subheader)
    captions = ' '.join(item.value for item in app.caption)
    assert 'positive or negative' in captions
    assert 'not every pair' in captions
    assert 'does not necessarily mean same-direction exposure' in captions


@pytest.mark.parametrize('available', [False, True])
def test_dashboard_marks_unavailable_crisis_replay(monkeypatch, dashboard, available):
    _, replay = dashboard
    replay.return_value = (pd.DataFrame({'event': ['synthetic'], 'portfolio_return': [0.]})
                           if available else pd.DataFrame())
    monkeypatch.setattr(sizing, 'size_positions', Mock(return_value=pd.DataFrame(
        {'ticker': ['A'], 'dollars': [100.]})))
    app = AppTest.from_file(Path(__file__).parents[1] / 'app.py', default_timeout=10).run()
    app.text_input[0].set_value('A')
    app.button[0].click().run()

    assert not app.exception
    notices = [item.value for item in app.info if 'Crisis replay is not available' in item.value]
    if available:
        assert not notices
        assert app.dataframe[-1].value['portfolio_return'].tolist() == [0.]
    else:
        assert notices == ['Crisis replay is not available: no event has usable aligned price history.']
        assert len(app.dataframe) == 1  # Position sizing remains, no empty replay table.
    assert any(metric.label == '10-day CVaR (95%)' for metric in app.metric)
