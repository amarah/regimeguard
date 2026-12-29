"""Missing option data must not produce an insurance-pricing verdict."""
from types import SimpleNamespace

import pandas as pd
import pytest

from regimeguard import skew


def fake_ticker(monkeypatch, spot=100.0, put_iv=0.30, call_iv=0.20,
                expiry_days=30):
    expiry = (pd.Timestamp.now().normalize()
              + pd.Timedelta(days=expiry_days)).strftime("%Y-%m-%d")
    chain = SimpleNamespace(
        puts=pd.DataFrame({"strike": [92.0], "impliedVolatility": [put_iv]}),
        calls=pd.DataFrame({"strike": [108.0], "impliedVolatility": [call_iv]}),
    )
    ticker = SimpleNamespace(fast_info={"last_price": spot}, options=[expiry],
                             option_chain=lambda _: chain)
    monkeypatch.setattr(skew.yf, "Ticker", lambda _: ticker)


@pytest.mark.parametrize("side", ["put_iv", "call_iv"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 0.0])
def test_invalid_iv_has_no_verdict(monkeypatch, side, value):
    fake_ticker(monkeypatch, **{side: value})
    assert skew.analyze_skew("TEST") == {}


@pytest.mark.parametrize(
    "spot",
    [float("nan"), float("inf"), -100.0, 0.0, "missing", object()],
)
def test_invalid_spot_has_no_verdict(monkeypatch, spot):
    fake_ticker(monkeypatch, spot=spot)
    assert skew.analyze_skew("TEST") == {}


def test_numeric_provider_spot_is_normalized(monkeypatch):
    fake_ticker(monkeypatch, spot="100.0")

    assert skew.analyze_skew("TEST")["skew"] == 0.10


def test_invalid_fast_quote_uses_latest_close(monkeypatch):
    expiry = (pd.Timestamp.now().normalize()
              + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    chain = SimpleNamespace(
        puts=pd.DataFrame({"strike": [92.0], "impliedVolatility": [0.30]}),
        calls=pd.DataFrame({"strike": [108.0], "impliedVolatility": [0.20]}),
    )
    ticker = SimpleNamespace(
        fast_info={"last_price": "missing"},
        history=lambda **_: pd.DataFrame({"Close": [99.0, 100.0]}),
        options=[expiry], option_chain=lambda _: chain,
    )
    monkeypatch.setattr(skew.yf, "Ticker", lambda _: ticker)

    assert skew.analyze_skew("TEST")["skew"] == 0.10


def test_valid_skew_is_preserved(monkeypatch):
    fake_ticker(monkeypatch)
    result = skew.analyze_skew("TEST")
    assert result["skew"] == 0.10
    assert result["put_iv_25d_proxy"] == 0.30
    assert result["call_iv_25d_proxy"] == 0.20
    assert result["verdict"] == "Put minus call IV: +10.00 percentage points"


@pytest.mark.parametrize("put_iv,call_iv,spread", [
    (0.30, 0.20, "+10.00"),
    (0.20, 0.30, "-10.00"),
    (0.20, 0.20, "+0.00"),
])
def test_report_describes_snapshot_without_hedge_timing_claims(monkeypatch, capsys, put_iv, call_iv, spread):
    fake_ticker(monkeypatch, put_iv=put_iv, call_iv=call_iv)
    expiry = skew.analyze_skew("TEST")["expiry"]

    skew.print_skew_report(["TEST"])

    output = capsys.readouterr().out
    assert expiry in output
    assert f"Put minus call IV: {spread} percentage points" in output
    assert "CHEAP" not in output
    assert "EXPENSIVE" not in output
    assert "good time" not in output


def test_twenty_calendar_day_expiry_is_included(monkeypatch):
    fake_ticker(monkeypatch, expiry_days=20)

    result = skew.analyze_skew("TEST")

    assert result["expiry"] == (pd.Timestamp.now().normalize()
                                + pd.Timedelta(days=20)).strftime("%Y-%m-%d")


def test_report_keeps_unavailable_tickers_and_valid_results(monkeypatch, capsys):
    fake_ticker(monkeypatch)
    valid = skew.analyze_skew('VALID')
    analyze = lambda ticker: valid if ticker == 'VALID' else {}
    monkeypatch.setattr(skew, 'analyze_skew', analyze)

    skew.print_skew_report(['MISSING', 'VALID'])

    output = capsys.readouterr().out
    assert 'MISSING skew not available' in output
    assert 'paired IV quotes at a 20 to 45 day expiry' in output
    assert 'VALID' in output and 'Put minus call IV: +10.00 percentage points' in output
    assert output.index('MISSING') < output.index('VALID')


@pytest.mark.parametrize("failure", ["expiries", "chain"])
def test_provider_failures_have_no_verdict(monkeypatch, failure):
    expiry = (pd.Timestamp.now().normalize()
              + pd.Timedelta(days=30)).strftime("%Y-%m-%d")

    class Ticker:
        fast_info = {"last_price": 100.0}

        @property
        def options(self):
            if failure == "expiries":
                raise RuntimeError("provider unavailable")
            return [expiry]

        def option_chain(self, _):
            raise RuntimeError("provider unavailable")

    monkeypatch.setattr(skew.yf, "Ticker", lambda _: Ticker())

    assert skew.analyze_skew("TEST") == {}


@pytest.mark.parametrize(
    "puts,calls",
    [
        (pd.DataFrame({"strike": [92.0]}),
         pd.DataFrame({"strike": [108.0], "impliedVolatility": [0.20]})),
        (pd.DataFrame({"strike": [92.0], "impliedVolatility": ["missing"]}),
         pd.DataFrame({"strike": [108.0], "impliedVolatility": [0.20]})),
        (None, pd.DataFrame({"strike": [108.0], "impliedVolatility": [0.20]})),
    ],
)
def test_malformed_chain_has_no_verdict(monkeypatch, puts, calls):
    expiry = (pd.Timestamp.now().normalize()
              + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    chain = SimpleNamespace(puts=puts, calls=calls)
    ticker = SimpleNamespace(fast_info={"last_price": 100.0}, options=[expiry],
                             option_chain=lambda _: chain)
    monkeypatch.setattr(skew.yf, "Ticker", lambda _: ticker)

    assert skew.analyze_skew("TEST") == {}


def test_chain_without_sides_has_no_verdict(monkeypatch):
    expiry = (pd.Timestamp.now().normalize()
              + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    ticker = SimpleNamespace(fast_info={"last_price": 100.0}, options=[expiry],
                             option_chain=lambda _: SimpleNamespace())
    monkeypatch.setattr(skew.yf, "Ticker", lambda _: ticker)

    assert skew.analyze_skew("TEST") == {}


def test_malformed_expiries_are_skipped(monkeypatch):
    valid_expiry = (pd.Timestamp.now().normalize()
                    + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    chain = SimpleNamespace(
        puts=pd.DataFrame({"strike": [92.0], "impliedVolatility": [0.30]}),
        calls=pd.DataFrame({"strike": [108.0], "impliedVolatility": [0.20]}),
    )
    ticker = SimpleNamespace(
        fast_info={"last_price": 100.0},
        options=[None, "not-a-date", valid_expiry],
        option_chain=lambda expiry: chain if expiry == valid_expiry else None,
    )
    monkeypatch.setattr(skew.yf, "Ticker", lambda _: ticker)

    assert skew.analyze_skew("TEST")["expiry"] == valid_expiry


def test_noniterable_expiries_have_no_verdict(monkeypatch):
    ticker = SimpleNamespace(fast_info={"last_price": 100.0}, options=None)
    monkeypatch.setattr(skew.yf, "Ticker", lambda _: ticker)

    assert skew.analyze_skew("TEST") == {}


def test_expiry_nearest_thirty_days_is_selected(monkeypatch):
    today = pd.Timestamp.now().normalize()
    expiries = [
        (today + pd.Timedelta(days=20)).strftime("%Y-%m-%d"),
        (today + pd.Timedelta(days=33)).strftime("%Y-%m-%d"),
        (today + pd.Timedelta(days=27)).strftime("%Y-%m-%d"),
    ]
    requested = []
    chain = SimpleNamespace(
        puts=pd.DataFrame({"strike": [92.0], "impliedVolatility": [0.30]}),
        calls=pd.DataFrame({"strike": [108.0], "impliedVolatility": [0.20]}),
    )
    ticker = SimpleNamespace(
        fast_info={"last_price": 100.0}, options=expiries,
        option_chain=lambda expiry: requested.append(expiry) or chain,
    )
    monkeypatch.setattr(skew.yf, "Ticker", lambda _: ticker)

    result = skew.analyze_skew("TEST")

    assert result["expiry"] == expiries[2]
    assert requested == [expiries[2]]


def test_quotes_exactly_at_target_strikes_are_used(monkeypatch):
    expiry = (pd.Timestamp.now().normalize()
              + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    chain = SimpleNamespace(
        puts=pd.DataFrame({"strike": [93.0], "impliedVolatility": [0.30]}),
        calls=pd.DataFrame({"strike": [107.0], "impliedVolatility": [0.20]}),
    )
    ticker = SimpleNamespace(fast_info={"last_price": 100.0}, options=[expiry],
                             option_chain=lambda _: chain)
    monkeypatch.setattr(skew.yf, "Ticker", lambda _: ticker)

    result = skew.analyze_skew("TEST")

    assert result["put_iv_25d_proxy"] == 0.30
    assert result["call_iv_25d_proxy"] == 0.20
