"""Ticker normalization prevents duplicate positions and collapsed weights."""
from unittest.mock import Mock

import pytest

from regimeguard.symbols import normalize_tickers


def test_tickers_are_canonicalized_and_deduplicated_in_order():
    assert normalize_tickers(["aapl", " MSFT ", "AAPL", "msft", "BRK.B"]) == [
        "AAPL", "MSFT", "BRK.B"]


def test_blank_ticker_is_rejected():
    with pytest.raises(ValueError, match="cannot be blank"):
        normalize_tickers(["AAPL", " "])


def test_empty_ticker_list_is_rejected():
    with pytest.raises(ValueError, match="At least one"):
        normalize_tickers([])


@pytest.mark.parametrize("tickers", ["AAPL", ("AAPL",), {"AAPL"}, None])
def test_tickers_must_be_supplied_as_a_list(tickers):
    with pytest.raises(ValueError, match="supplied as a list"):
        normalize_tickers(tickers)


@pytest.mark.parametrize("ticker", [None, 123, True, object()])
def test_non_string_ticker_is_rejected_cleanly(ticker):
    with pytest.raises(ValueError, match="must be strings"):
        normalize_tickers(["AAPL", ticker])


@pytest.mark.parametrize("ticker", ["", "   "])
def test_cli_reports_blank_symbols_as_usage_errors(monkeypatch, capsys, ticker):
    import cli

    market = Mock()
    monkeypatch.setattr(cli, "detect_regime", market)
    monkeypatch.setattr("sys.argv", ["regimeguard", "--tickers", "AAPL", ticker])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    captured = capsys.readouterr()
    assert "--tickers: Ticker symbols cannot be blank" in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""
    market.assert_not_called()
