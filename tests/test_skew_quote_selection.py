"""Select usable IV quotes without relying on provider row labels."""
from types import SimpleNamespace

import pandas as pd
import pytest

from regimeguard import skew


def install_chain(monkeypatch, puts, calls):
    expiry = (pd.Timestamp.now().normalize() + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    ticker = SimpleNamespace(
        fast_info={"last_price": 100.0}, options=[expiry],
        option_chain=lambda _: SimpleNamespace(puts=puts, calls=calls),
    )
    monkeypatch.setattr(skew.yf, "Ticker", lambda _: ticker)


@pytest.mark.parametrize("bad_iv", [0.0, -0.1])
def test_invalid_nearest_quote_does_not_hide_valid_quote(monkeypatch, bad_iv):
    puts = pd.DataFrame({"strike": [93.0, 92.0], "impliedVolatility": [bad_iv, 0.30]})
    calls = pd.DataFrame({"strike": [107.0, 108.0], "impliedVolatility": [bad_iv, 0.20]})
    install_chain(monkeypatch, puts, calls)

    result = skew.analyze_skew("TEST")

    assert result["put_iv_25d_proxy"] == 0.30
    assert result["call_iv_25d_proxy"] == 0.20


def test_duplicate_row_labels_do_not_change_nearest_quote(monkeypatch):
    puts = pd.DataFrame({"strike": [90.0, 93.0], "impliedVolatility": [0.40, 0.30]}, index=[7, 7])
    calls = pd.DataFrame({"strike": [110.0, 107.0], "impliedVolatility": [0.10, 0.20]}, index=[7, 7])
    install_chain(monkeypatch, puts, calls)

    assert skew.analyze_skew("TEST")["skew"] == 0.10


@pytest.mark.parametrize("bad_strike", [0.0, -1.0])
def test_nonpositive_put_strikes_have_no_verdict(monkeypatch, bad_strike):
    puts = pd.DataFrame({"strike": [bad_strike], "impliedVolatility": [0.30]})
    calls = pd.DataFrame({"strike": [107.0], "impliedVolatility": [0.20]})
    install_chain(monkeypatch, puts, calls)

    assert skew.analyze_skew("TEST") == {}
