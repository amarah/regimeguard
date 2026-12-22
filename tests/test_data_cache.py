"""Exercise the real Parquet cache using synthetic prices."""
import os
import time
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from regimeguard import data


@pytest.fixture
def cache(monkeypatch, tmp_path):
    monkeypatch.setattr(data, 'CACHE_DIR', str(tmp_path))
    return tmp_path


def prices():
    return pd.DataFrame({'AAPL': [100., None, 102.], 'MSFT': [200., None, None]},
                        index=pd.date_range('2026-01-05', periods=3))


def test_download_and_cache_hit_return_same_rows(monkeypatch, cache):
    raw = prices()
    download = Mock(return_value=pd.concat({'Close': raw}, axis=1))
    monkeypatch.setattr(data.yf, 'download', download)
    first = data.get_prices(['AAPL', 'MSFT'])
    second = data.get_prices(['MSFT', 'AAPL'])
    pd.testing.assert_frame_equal(first, raw.dropna(how='all'), check_freq=False)
    pd.testing.assert_frame_equal(second, first[['MSFT', 'AAPL']], check_freq=False)
    download.assert_called_once()
    assert len(second) == 2  # Keep partially populated rows, not all-null rows.


def test_existing_cache_with_empty_rows_is_cleaned(monkeypatch, cache):
    prices().to_parquet(data._cache_path(['AAPL', 'MSFT'], '5y'))
    download = Mock(side_effect=AssertionError('fresh cache should avoid downloads'))
    monkeypatch.setattr(data.yf, 'download', download)
    pd.testing.assert_frame_equal(data.get_prices(['AAPL', 'MSFT']), prices().dropna(how='all'), check_freq=False)


def test_corrupt_fresh_cache_is_replaced(monkeypatch, cache):
    path = Path(data._cache_path(['AAPL', 'MSFT'], '5y'))
    path.write_bytes(b'not a parquet file')
    fresh = prices() * 2
    download = Mock(return_value=pd.concat({'Close': fresh}, axis=1))
    monkeypatch.setattr(data.yf, 'download', download)

    result = data.get_prices(['AAPL', 'MSFT'])

    pd.testing.assert_frame_equal(result, fresh.dropna(how='all'), check_freq=False)
    pd.testing.assert_frame_equal(pd.read_parquet(path), result, check_freq=False)
    download.assert_called_once()


def test_incomplete_fresh_cache_is_replaced(monkeypatch, cache):
    path = Path(data._cache_path(['AAPL', 'MSFT'], '5y'))
    prices()[['AAPL']].to_parquet(path)
    fresh = prices() * 2
    download = Mock(return_value=pd.concat({'Close': fresh}, axis=1))
    monkeypatch.setattr(data.yf, 'download', download)

    result = data.get_prices(['AAPL', 'MSFT'])

    pd.testing.assert_frame_equal(result, fresh.dropna(how='all'), check_freq=False)
    pd.testing.assert_frame_equal(pd.read_parquet(path), result, check_freq=False)
    download.assert_called_once()


def test_incomplete_download_is_not_cached(monkeypatch, cache):
    partial = prices()[['AAPL']]
    monkeypatch.setattr(
        data.yf,
        'download',
        Mock(return_value=pd.concat({'Close': partial}, axis=1)),
    )

    with pytest.raises(ValueError, match='Missing price data for: MSFT'):
        data.get_prices(['AAPL', 'MSFT'])

    assert not Path(data._cache_path(['AAPL', 'MSFT'], '5y')).exists()


@pytest.mark.parametrize('bad_price', [0, -1, float('inf')])
def test_invalid_fresh_cache_is_replaced(monkeypatch, cache, bad_price):
    path = Path(data._cache_path(['AAPL', 'MSFT'], '5y'))
    cached = prices().astype(object)
    cached.loc[cached.index[0], 'AAPL'] = bad_price
    cached.to_parquet(path)
    fresh = prices() * 2
    download = Mock(return_value=pd.concat({'Close': fresh}, axis=1))
    monkeypatch.setattr(data.yf, 'download', download)

    result = data.get_prices(['AAPL', 'MSFT'])

    pd.testing.assert_frame_equal(result, fresh.dropna(how='all'), check_freq=False)
    download.assert_called_once()


@pytest.mark.parametrize('bad_price', [0, -1, float('inf'), 'missing'])
def test_invalid_download_is_not_cached(monkeypatch, cache, bad_price):
    downloaded = prices().astype(object)
    downloaded.loc[downloaded.index[0], 'AAPL'] = bad_price
    monkeypatch.setattr(
        data.yf,
        'download',
        Mock(return_value=pd.concat({'Close': downloaded}, axis=1)),
    )

    with pytest.raises(ValueError, match='positive finite values'):
        data.get_prices(['AAPL', 'MSFT'])

    assert not Path(data._cache_path(['AAPL', 'MSFT'], '5y')).exists()


@pytest.mark.parametrize("index", [
    pd.DatetimeIndex(["2026-01-05", "2026-01-05", "2026-01-07"]),
    pd.DatetimeIndex(["2026-01-07", "2026-01-06", "2026-01-05"]),
])
def test_invalid_cache_index_is_replaced(monkeypatch, cache, index):
    path = Path(data._cache_path(['AAPL', 'MSFT'], '5y'))
    invalid = prices()
    invalid.iloc[1, invalid.columns.get_loc('MSFT')] = 201.0
    invalid = invalid.set_axis(index)
    invalid.to_parquet(path)
    fresh = prices() * 2
    download = Mock(return_value=pd.concat({'Close': fresh}, axis=1))
    monkeypatch.setattr(data.yf, 'download', download)

    result = data.get_prices(['AAPL', 'MSFT'])

    pd.testing.assert_frame_equal(result, fresh.dropna(how='all'), check_freq=False)
    download.assert_called_once()


@pytest.mark.parametrize("index", [
    pd.DatetimeIndex(["2026-01-05", "2026-01-05", "2026-01-07"]),
    pd.DatetimeIndex(["2026-01-07", "2026-01-06", "2026-01-05"]),
])
def test_invalid_download_index_is_not_cached(monkeypatch, cache, index):
    invalid = prices()
    invalid.iloc[1, invalid.columns.get_loc('MSFT')] = 201.0
    invalid = invalid.set_axis(index)
    monkeypatch.setattr(
        data.yf,
        'download',
        Mock(return_value=pd.concat({'Close': invalid}, axis=1)),
    )

    with pytest.raises(ValueError, match='unique increasing index'):
        data.get_prices(['AAPL', 'MSFT'])

    assert not Path(data._cache_path(['AAPL', 'MSFT'], '5y')).exists()


def test_download_with_duplicate_columns_is_not_cached(monkeypatch, cache):
    invalid = pd.DataFrame(
        [[100.0, 101.0], [102.0, 103.0]],
        columns=['AAPL', 'AAPL'],
        index=pd.date_range('2026-01-05', periods=2),
    )
    monkeypatch.setattr(
        data.yf,
        'download',
        Mock(return_value=pd.concat({'Close': invalid}, axis=1)),
    )

    with pytest.raises(ValueError, match='unique columns'):
        data.get_prices(['AAPL'])

    assert not Path(data._cache_path(['AAPL'], '5y')).exists()


def test_download_with_an_empty_ticker_is_not_cached(monkeypatch, cache):
    downloaded = prices()
    downloaded['MSFT'] = None
    monkeypatch.setattr(
        data.yf,
        'download',
        Mock(return_value=pd.concat({'Close': downloaded}, axis=1)),
    )

    with pytest.raises(ValueError, match='positive finite values'):
        data.get_prices(['AAPL', 'MSFT'])

    assert not Path(data._cache_path(['AAPL', 'MSFT'], '5y')).exists()


def test_fresh_cache_with_an_empty_ticker_is_replaced(monkeypatch, cache):
    path = Path(data._cache_path(['AAPL', 'MSFT'], '5y'))
    incomplete = prices()
    incomplete['MSFT'] = None
    incomplete.to_parquet(path)
    fresh = prices() * 2
    download = Mock(return_value=pd.concat({'Close': fresh}, axis=1))
    monkeypatch.setattr(data.yf, 'download', download)

    result = data.get_prices(['AAPL', 'MSFT'])

    pd.testing.assert_frame_equal(result, fresh.dropna(how='all'), check_freq=False)
    pd.testing.assert_frame_equal(pd.read_parquet(path), result, check_freq=False)
    download.assert_called_once()


def test_stale_cache_downloads_replacement(monkeypatch, cache):
    path = Path(data._cache_path(['AAPL', 'MSFT'], '5y'))
    prices().to_parquet(path)
    stale = time.time() - 13 * 3600
    os.utime(path, (stale, stale))
    fresh = prices() * 2
    download = Mock(return_value=pd.concat({'Close': fresh}, axis=1))
    monkeypatch.setattr(data.yf, 'download', download)
    pd.testing.assert_frame_equal(data.get_prices(['AAPL', 'MSFT']), fresh.dropna(how='all'), check_freq=False)
    download.assert_called_once()


def test_single_ticker_series_is_named_and_cached(monkeypatch, cache):
    raw = prices()['AAPL']
    monkeypatch.setattr(data.yf, 'download', Mock(return_value=pd.DataFrame({'Close': raw})))
    expected = raw.dropna().to_frame('AAPL')
    pd.testing.assert_frame_equal(data.get_prices(['AAPL']), expected, check_freq=False)
    pd.testing.assert_frame_equal(data.get_prices(['AAPL']), expected, check_freq=False)


@pytest.mark.parametrize('age', [12 * 3600, -60])
def test_expiry_boundary_and_future_timestamp_refresh(monkeypatch, cache, age):
    path = Path(data._cache_path(['AAPL', 'MSFT'], '5y'))
    prices().to_parquet(path)
    modified = path.stat().st_mtime
    monkeypatch.setattr(data.time, 'time', lambda: modified + age)
    download = Mock(return_value=pd.concat({'Close': prices()}, axis=1))
    monkeypatch.setattr(data.yf, 'download', download)
    data.get_prices(['AAPL', 'MSFT'])
    download.assert_called_once()


def test_ambiguous_symbol_sets_use_separate_cache_files(monkeypatch, cache):
    index = pd.date_range('2026-01-05', periods=1)
    first = pd.DataFrame({'BRK': [10.], 'B': [20.]}, index=index)
    second = pd.DataFrame({'BRK_B': [30.]}, index=index)

    def download(tickers, **_kwargs):
        frame = first if tickers == ['BRK', 'B'] else second
        return pd.concat({'Close': frame}, axis=1)

    fetch = Mock(side_effect=download)
    monkeypatch.setattr(data.yf, 'download', fetch)

    pd.testing.assert_frame_equal(data.get_prices(['BRK', 'B']), first)
    pd.testing.assert_frame_equal(data.get_prices(['BRK_B']), second)
    assert fetch.call_count == 2
    assert data._cache_path(['BRK', 'B'], '5y') != data._cache_path(['BRK_B'], '5y')


def test_cache_identity_cannot_escape_cache_directory(monkeypatch, cache):
    path = Path(data._cache_path(['A/B'], '../5y'))
    assert path.parent == cache
