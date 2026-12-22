"""Extra provider or cache columns must not alter the requested portfolio."""
from unittest.mock import Mock

import pandas as pd
import pytest

from regimeguard import clusters, data


@pytest.mark.parametrize("from_cache", [False, True])
def test_prices_exclude_unrequested_columns(monkeypatch, tmp_path, from_cache):
    monkeypatch.setattr(data, "CACHE_DIR", str(tmp_path))
    raw = pd.DataFrame({
        "AAPL": [100.0, 110.0, 99.0, 118.8],
        "MSFT": [200.0, 220.0, 198.0, 237.6],
        "EXTRA": [None, None, None, None],
    }, index=pd.date_range("2026-01-05", periods=4))
    cache_path = data._cache_path(["AAPL", "MSFT"], "2y")
    if from_cache:
        raw.to_parquet(cache_path)
    download = Mock(return_value=pd.concat({"Close": raw}, axis=1))
    monkeypatch.setattr(data.yf, "download", download)

    result = data.get_prices(["AAPL", "MSFT"], "2y")

    pd.testing.assert_frame_equal(result, raw[["AAPL", "MSFT"]], check_freq=False)
    # Exercise the real data path: an empty unrelated column used to discard
    # every return row and make this otherwise usable portfolio fail.
    assert clusters.correlation_clusters(["AAPL", "MSFT"]) == [["AAPL", "MSFT"]]
    if from_cache:
        download.assert_not_called()
    else:
        download.assert_called_once()
        pd.testing.assert_frame_equal(pd.read_parquet(cache_path), result, check_freq=False)


@pytest.mark.parametrize("from_cache", [False, True])
def test_unrequested_quotes_do_not_keep_empty_portfolio_rows(monkeypatch, tmp_path, from_cache):
    monkeypatch.setattr(data, "CACHE_DIR", str(tmp_path))
    raw = pd.DataFrame({"AAPL": [100.0, None, 102.0], "EXTRA": [50.0, 51.0, 52.0]},
                       index=pd.date_range("2026-01-05", periods=3))
    if from_cache:
        raw.to_parquet(data._cache_path(["AAPL"], "5y"))
    monkeypatch.setattr(data.yf, "download", Mock(return_value=pd.concat({"Close": raw}, axis=1)))

    result = data.get_prices(["AAPL"])

    pd.testing.assert_frame_equal(result, raw[["AAPL"]].dropna(how="all"), check_freq=False)
