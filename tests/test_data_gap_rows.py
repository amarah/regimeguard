"""The data layer must not compress missing quotes into daily returns."""
import hashlib
import json
from unittest.mock import Mock

import pandas as pd
import pytest

from regimeguard import data, risk


@pytest.mark.parametrize('from_cache', [False, True])
def test_all_missing_rows_preserve_return_gaps(monkeypatch, tmp_path, from_cache):
    monkeypatch.setattr(data, 'CACHE_DIR', str(tmp_path))
    prices = pd.DataFrame({'A': [100., 110., None, 220., 242., 266.2]},
                          index=pd.bdate_range('2026-01-05', periods=6))
    path = data._cache_path(['A'], '2y')
    if from_cache:
        prices.to_parquet(path)
    download = Mock(return_value=pd.concat({'Close': prices}, axis=1))
    monkeypatch.setattr(data.yf, 'download', download)

    actual = data.get_prices(['A'], '2y')
    pd.testing.assert_frame_equal(actual, prices, check_freq=False)
    returns = actual.pct_change(fill_method=None).dropna()
    assert returns.index.tolist() == prices.index[[1, 4, 5]].tolist()
    assert returns['A'].tolist() == pytest.approx([.1, .1, .1])
    pd.testing.assert_frame_equal(data.get_prices(['A'], '2y'), actual, check_freq=False)
    assert download.call_count == (0 if from_cache else 1)


def test_old_cache_without_gap_rows_is_not_reused(monkeypatch, tmp_path):
    monkeypatch.setattr(data, 'CACHE_DIR', str(tmp_path))
    prices = pd.DataFrame({'A': [100., None, 120.]},
                          index=pd.bdate_range('2026-01-05', periods=3))
    # This is the previous cache-key format. Its missing dates cannot be recovered.
    identity = json.dumps({'period': '2y', 'tickers': ['A']},
                          sort_keys=True, separators=(',', ':'))
    digest = hashlib.sha256(identity.encode('utf-8')).hexdigest()[:20]
    legacy = tmp_path / f'prices_{digest}.parquet'
    prices.dropna(how='all').to_parquet(legacy)
    original = legacy.read_bytes()
    download = Mock(return_value=pd.concat({'Close': prices}, axis=1))
    monkeypatch.setattr(data.yf, 'download', download)

    actual = data.get_prices(['A'], '2y')

    pd.testing.assert_frame_equal(actual, prices, check_freq=False)
    download.assert_called_once()
    assert legacy.read_bytes() == original
    assert str(legacy) != data._cache_path(['A'], '2y')


def test_real_data_path_matches_risk_with_uncompressed_history(monkeypatch, tmp_path):
    monkeypatch.setattr(data, 'CACHE_DIR', str(tmp_path))
    prices = pd.DataFrame({'A': [100., 110., None, 220., 242., 266.2]},
                          index=pd.bdate_range('2026-01-05', periods=6))
    settings = {'sims': 100, 'horizon_days': 2, 'student_t': False}
    with monkeypatch.context() as context:
        context.setattr(risk, 'get_prices', lambda *args, **kwargs: prices)
        expected = risk.monte_carlo_cvar({'A': 1.}, **settings)
    download = Mock(return_value=pd.concat({'Close': prices}, axis=1))
    monkeypatch.setattr(data.yf, 'download', download)

    assert risk.monte_carlo_cvar({'A': 1.}, **settings) == expected
    assert risk.monte_carlo_cvar({'A': 1.}, **settings) == expected
    download.assert_called_once()
