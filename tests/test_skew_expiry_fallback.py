"""Try another eligible expiry without combining quotes from different chains."""
from types import SimpleNamespace
from unittest.mock import Mock, call

import pandas as pd
import pytest

from regimeguard import skew


def chain(put_iv=0.3, call_iv=0.2):
    return SimpleNamespace(
        puts=pd.DataFrame({'strike': [92.], 'impliedVolatility': [put_iv]}),
        calls=pd.DataFrame({'strike': [108.], 'impliedVolatility': [call_iv]}),
    )


def install(monkeypatch, responses):
    today = pd.Timestamp.now().normalize()
    expiries = {days: (today + pd.Timedelta(days=days)).strftime('%Y-%m-%d')
                for days in responses}
    def fetch(expiry):
        result = responses[next(days for days, value in expiries.items() if value == expiry)]
        if isinstance(result, Exception):
            raise result
        return result
    download = Mock(side_effect=fetch)
    monkeypatch.setattr(skew.yf, 'Ticker', lambda _: SimpleNamespace(
        fast_info={'last_price': 100.}, options=list(expiries.values()),
        option_chain=download,
    ))
    return expiries, download


@pytest.mark.parametrize('unusable', [
    RuntimeError('provider unavailable'), SimpleNamespace(),
    chain(put_iv=None), chain(call_iv=0),
])
def test_unusable_nearest_expiry_tries_next_complete_pair(monkeypatch, unusable):
    expiries, download = install(monkeypatch, {
        45: chain(0.9, 0.1), 19: chain(), 46: chain(),
        33: chain(0.5, 0.2), 30: unusable, 27: chain(0.4, 0.25),
    })

    result = skew.analyze_skew('TEST')

    assert result['expiry'] == expiries[27]  # Earlier expiry wins a distance tie.
    assert result['skew'] == 0.15
    assert download.call_args_list == [call(expiries[30]), call(expiries[27])]


def test_incomplete_chains_are_not_combined_across_expiries(monkeypatch):
    expiries, download = install(monkeypatch, {30: chain(call_iv=None), 35: chain(put_iv=None)})

    assert skew.analyze_skew('TEST') == {}
    assert download.call_args_list == [call(expiries[30]), call(expiries[35])]


def test_no_chain_requests_outside_eligible_window(monkeypatch):
    _, download = install(monkeypatch, {19: chain(), 46: chain()})

    assert skew.analyze_skew('TEST') == {}
    download.assert_not_called()
