from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("function_name", [
    "optimize_hedge", "optimize_collar", "build_put_spreads",
])
@pytest.mark.parametrize("position_values", [
    None,
    {"AAPL": True},
    {"AAPL": -1},
    {"AAPL": float("nan")},
    {"AAPL": float("inf")},
    {"AAPL": "missing"},
])
def test_invalid_position_values_are_rejected_before_quotes(
        monkeypatch, function_name, position_values):
    import regimeguard.options as options

    ticker = Mock()
    monkeypatch.setattr(options.yf, "Ticker", ticker)
    function = getattr(options, function_name)
    kwargs = {"cvar_pct": 0.2} if function_name == "optimize_hedge" else {}

    with pytest.raises(ValueError, match="Position values"):
        function(["AAPL"], position_values, **kwargs)

    ticker.assert_not_called()


@pytest.mark.parametrize("function_name", [
    "optimize_hedge", "optimize_collar", "build_put_spreads",
])
def test_overlay_inputs_share_ticker_normalization(monkeypatch, function_name):
    import regimeguard.options as options

    ticker = Mock()
    ticker.return_value.fast_info = {"last_price": None}
    ticker.return_value.history.return_value = None
    monkeypatch.setattr(options.yf, "Ticker", ticker)
    function = getattr(options, function_name)
    kwargs = {"cvar_pct": 0.2} if function_name == "optimize_hedge" else {}

    function([" aapl ", "AAPL"], {" aapl ": "1000"}, **kwargs)

    ticker.assert_called_once_with("AAPL")
