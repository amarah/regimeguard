"""Accepted numeric text must be usable by downstream return calculations."""
from unittest.mock import Mock

import pandas as pd
import pytest

from regimeguard import data


@pytest.mark.parametrize("from_cache", [False, True])
def test_numeric_text_prices_return_numbers(monkeypatch, tmp_path, from_cache):
    monkeypatch.setattr(data, "CACHE_DIR", str(tmp_path))
    index = pd.date_range("2026-01-05", periods=4)
    raw = pd.DataFrame({
        "AAPL": ["100.0", "102.0", None, "105.0"],
        "MSFT": ["200.0", "204.0", "206.0", "208.0"],
    }, index=index)
    expected = raw.apply(pd.to_numeric)
    path = data._cache_path(["AAPL", "MSFT"], "5y")
    if from_cache:
        raw.to_parquet(path)
    download = Mock(return_value=pd.concat({"Close": raw}, axis=1))
    monkeypatch.setattr(data.yf, "download", download)

    result = data.get_prices(["AAPL", "MSFT"])

    pd.testing.assert_frame_equal(result, expected, check_freq=False)
    returns = result.pct_change(fill_method=None)
    assert returns.loc[index[1], "AAPL"] == pytest.approx(0.02)
    assert pd.isna(returns.loc[index[2], "AAPL"])
    assert pd.isna(returns.loc[index[3], "AAPL"])
    if from_cache:
        download.assert_not_called()
    else:
        download.assert_called_once()
        pd.testing.assert_frame_equal(pd.read_parquet(path), expected, check_freq=False)
    pd.testing.assert_frame_equal(
        data.get_prices(["AAPL", "MSFT"]), result, check_freq=False
    )
    assert raw.loc[index[0], "AAPL"] == "100.0"
