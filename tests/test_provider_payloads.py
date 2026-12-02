"""Malformed provider responses should fail cleanly and never be cached."""
from unittest.mock import Mock

import pandas as pd
import pytest

from regimeguard import data


@pytest.mark.parametrize(
    "payload",
    [None, pd.DataFrame(), pd.DataFrame({"Adj Close": [100.0]}), {"Close": 100.0}],
)
def test_missing_close_frame_is_rejected(monkeypatch, tmp_path, payload):
    monkeypatch.setattr(data, "CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(data.yf, "download", Mock(return_value=payload))

    with pytest.raises(ValueError, match="No price data"):
        data.get_prices(["AAPL"])

    assert not list(tmp_path.glob("*.parquet"))


def test_provider_exception_is_sanitized_and_preserves_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "CACHE_DIR", str(tmp_path))
    path = tmp_path / data._cache_path(["AAPL"], "5y").rsplit("/", 1)[-1]
    path.write_bytes(b"existing stale cache")
    monkeypatch.setattr(
        data.yf,
        "download",
        Mock(side_effect=RuntimeError("provider URL with request details")),
    )

    with pytest.raises(ValueError, match="Price download failed") as error:
        data.get_prices(["AAPL"])

    assert "provider URL" not in str(error.value)
    assert path.read_bytes() == b"existing stale cache"
