"""Invalid sidebar inputs must stop before market-data work starts."""
from pathlib import Path
from unittest.mock import Mock

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from regimeguard import data, regimes, sizing


@pytest.mark.parametrize('capital', [0, -1000])
def test_invalid_capital_is_rejected_before_analysis(monkeypatch, capital):
    detect = Mock(side_effect=AssertionError('Regime fit should not run'))
    prices = Mock(side_effect=AssertionError('Prices should not be fetched'))
    sizes = Mock(side_effect=AssertionError('Sizing should not run'))
    monkeypatch.setattr(regimes, 'detect_regime', detect)
    monkeypatch.setattr(data, 'get_prices', prices)
    monkeypatch.setattr(sizing, 'size_positions', sizes)
    st.cache_data.clear()
    try:
        app = AppTest.from_file(
            Path(__file__).parents[1] / 'app.py', default_timeout=10,
        ).run()
        app.number_input[0].set_value(capital)
        app.button[0].click().run()

        assert not app.exception
        assert [error.value for error in app.error] == ['Capital must be greater than zero.']
        detect.assert_not_called()
        prices.assert_not_called()
        sizes.assert_not_called()
        assert not app.metric
    finally:
        st.cache_data.clear()
