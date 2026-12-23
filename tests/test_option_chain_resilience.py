from types import SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from regimeguard import options


def test_expiry_boundary_uses_calendar_days(monkeypatch):
    today = pd.Timestamp("2026-11-09 23:45")
    assert options._days_to_expiry("2026-11-29", today) == 20


def test_failed_expiry_does_not_hide_other_chains(monkeypatch):
    today = pd.Timestamp.now().normalize()
    first = (today + pd.Timedelta(days=25)).strftime("%Y-%m-%d")
    second = (today + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    valid = pd.DataFrame({"strike": [90, 101], "ask": [2.0, 1.0]})

    def chain(expiry):
        if expiry == first:
            raise RuntimeError("provider failed for one expiry")
        return SimpleNamespace(puts=valid)

    monkeypatch.setattr(options.yf, "Ticker", lambda _: SimpleNamespace(
        fast_info={"last_price": 100}, options=[first, second], option_chain=chain))

    result = options.fetch_put_chain("TEST")

    assert result["expiry"].tolist() == [second]
    assert result["dte"].tolist() == [30]
    assert result["strike"].tolist() == [90]


def test_invalid_spot_and_expiry_list_return_no_candidates(monkeypatch):
    chain = Mock(side_effect=AssertionError("option chain should not be requested"))
    monkeypatch.setattr(options.yf, "Ticker", lambda _: SimpleNamespace(
        fast_info={"last_price": float("nan")}, options=["2026-12-01"], option_chain=chain))
    assert options.fetch_put_chain("TEST").empty
    chain.assert_not_called()

    class BrokenTicker:
        fast_info = {"last_price": 100}

        @property
        def options(self):
            raise RuntimeError("provider unavailable")

    monkeypatch.setattr(options.yf, "Ticker", lambda _: BrokenTicker())
    assert options.fetch_put_chain("TEST").empty


@pytest.mark.parametrize("expiries", [None, 123, "2026-12-18"])
def test_malformed_expiry_collection_returns_no_candidates(monkeypatch, expiries):
    chain = Mock(side_effect=AssertionError("option chain should not be requested"))
    monkeypatch.setattr(options.yf, "Ticker", lambda _: SimpleNamespace(
        fast_info={"last_price": 100}, options=expiries, option_chain=chain))

    assert options.fetch_put_chain("TEST").empty
    chain.assert_not_called()


def test_nearest_expiry_accepts_pandas_index():
    today = pd.Timestamp.now().normalize()
    expiry = (today + pd.Timedelta(days=30)).strftime("%Y-%m-%d")

    assert options._nearest_expiry(pd.Index([expiry])) == (expiry, 30)


def test_invalid_fast_quote_falls_back_to_latest_close(monkeypatch):
    expiry = (pd.Timestamp.now().normalize()
              + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    ticker = SimpleNamespace(
        fast_info={"last_price": "missing"},
        history=lambda **_: pd.DataFrame({"Close": [99.0, 100.0]}),
        options=[expiry],
        option_chain=lambda _: SimpleNamespace(
            puts=pd.DataFrame({"strike": [90.0], "ask": [2.0]})),
    )
    monkeypatch.setattr(options.yf, "Ticker", lambda _: ticker)

    result = options.fetch_put_chain("TEST")

    assert result.loc[result.index[0], "spot"] == 100.0


def test_failed_spot_fallback_returns_no_candidates(monkeypatch):
    chain = Mock(side_effect=AssertionError("option chain should not be requested"))

    def unavailable_history(**_):
        raise RuntimeError("provider unavailable")

    ticker = SimpleNamespace(
        fast_info={"last_price": "missing"}, history=unavailable_history,
        options=["2026-12-18"], option_chain=chain,
    )
    monkeypatch.setattr(options.yf, "Ticker", lambda _: ticker)

    assert options.fetch_put_chain("TEST").empty
    chain.assert_not_called()


def test_malformed_quotes_are_excluded_from_put_candidates(monkeypatch):
    expiry = (pd.Timestamp.now().normalize()
              + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    quotes = pd.DataFrame({
        "strike": [90, 91, "missing", 93, 94],
        "ask": [2.0, "missing", 1.0, float("inf"), 0.0],
    })
    monkeypatch.setattr(options.yf, "Ticker", lambda _: SimpleNamespace(
        fast_info={"last_price": 100}, options=[expiry],
        option_chain=lambda _: SimpleNamespace(puts=quotes)))

    result = options.fetch_put_chain("TEST")

    assert result["strike"].tolist() == [90.0]
    assert result["ask"].tolist() == [2.0]


def test_chain_without_ask_is_skipped(monkeypatch):
    expiry = (pd.Timestamp.now().normalize()
              + pd.Timedelta(days=30)).strftime("%Y-%m-%d")
    monkeypatch.setattr(options.yf, "Ticker", lambda _: SimpleNamespace(
        fast_info={"last_price": 100}, options=[expiry],
        option_chain=lambda _: SimpleNamespace(
            puts=pd.DataFrame({"strike": [90]}))))

    assert options.fetch_put_chain("TEST").empty


@pytest.mark.parametrize("min_dte", [-1, 2.5, "20", True])
def test_put_chain_rejects_invalid_minimum_dte(min_dte, monkeypatch):
    ticker = Mock(side_effect=AssertionError("provider should not be called"))
    monkeypatch.setattr(options.yf, "Ticker", ticker)

    with pytest.raises(ValueError, match="min_dte must be a nonnegative integer"):
        options.fetch_put_chain("TEST", min_dte=min_dte)

    ticker.assert_not_called()


@pytest.mark.parametrize("max_dte", [-1, 60.5, "60", True])
def test_put_chain_rejects_invalid_maximum_dte(max_dte, monkeypatch):
    ticker = Mock(side_effect=AssertionError("provider should not be called"))
    monkeypatch.setattr(options.yf, "Ticker", ticker)

    with pytest.raises(ValueError, match="max_dte must be a nonnegative integer"):
        options.fetch_put_chain("TEST", max_dte=max_dte)

    ticker.assert_not_called()


def test_put_chain_rejects_reversed_dte_range(monkeypatch):
    ticker = Mock(side_effect=AssertionError("provider should not be called"))
    monkeypatch.setattr(options.yf, "Ticker", ticker)

    with pytest.raises(ValueError, match="min_dte cannot exceed max_dte"):
        options.fetch_put_chain("TEST", min_dte=61, max_dte=60)

    ticker.assert_not_called()


def test_hedge_cost_uses_executable_ask_quote(monkeypatch):
    monkeypatch.setattr(options, "fetch_put_chain", lambda _: pd.DataFrame({
        "strike": [90.0], "lastPrice": [1.0], "ask": [2.5],
        "spot": [100.0], "expiry": ["2026-12-18"], "dte": [35],
    }))

    result = options.optimize_hedge(
        ["TEST"], {"TEST": 10_000}, cvar_pct=0.2, top_n=1)

    assert result.loc[0, "premium"] == 2.5
    assert result.loc[0, "cost_pct"] == 0.025


def test_hedge_ranking_rewards_tail_loss_coverage(monkeypatch):
    monkeypatch.setattr(options, "fetch_put_chain", lambda _: pd.DataFrame({
        "strike": [90.0, 80.0], "ask": [1.0, 1.0], "spot": [100.0, 100.0],
        "expiry": ["2026-12-18", "2026-12-18"], "dte": [35, 35],
    }))

    result = options.optimize_hedge(
        ["TEST"], {"TEST": 10_000}, cvar_pct=0.2, top_n=2,
        target_coverage=0.5,
    )

    assert result["strike"].tolist() == [90.0, 80.0]
    assert result["tail_loss_covered_pct"].tolist() == [0.1, 0.0]
    assert result["covers_cvar_target"].tolist() == [True, False]


@pytest.mark.parametrize("cvar_pct", [-0.01, 1.01, float("nan"), None, True])
def test_optimize_hedge_rejects_invalid_cvar(cvar_pct, monkeypatch):
    fetch = Mock(side_effect=AssertionError("quotes should not be fetched"))
    monkeypatch.setattr(options, "fetch_put_chain", fetch)

    with pytest.raises(ValueError, match="cvar_pct must be between 0 and 1"):
        options.optimize_hedge(["TEST"], {"TEST": 10_000}, cvar_pct=cvar_pct)

    fetch.assert_not_called()


@pytest.mark.parametrize("top_n", [0, -1, 1.5, True])
def test_optimize_hedge_rejects_invalid_result_limit(top_n):
    with pytest.raises(ValueError, match="top_n must be a positive integer"):
        options.optimize_hedge([], {}, cvar_pct=0.2, top_n=top_n)


@pytest.mark.parametrize(
    "target_coverage", [-0.01, 1.01, float("inf"), None, True]
)
def test_optimize_hedge_rejects_invalid_target_coverage(target_coverage):
    with pytest.raises(ValueError, match="target_coverage must be between 0 and 1"):
        options.optimize_hedge(
            [], {}, cvar_pct=0.2, target_coverage=target_coverage
        )
