"""Independent portfolio examples protect weight alignment and compounding."""
import pandas as pd
import pytest

from regimeguard import stress


@pytest.mark.parametrize('reversed_order', [False, True])
@pytest.mark.parametrize('weights, total, drawdown, relative, recovery', [
    ({'A': .75, 'B': .25}, .0312, -.1, -.0688, 53),
    ({'A': .375, 'B': .125}, .0193, -.05, -.0807, 26),
])
def test_crisis_replay_aligns_weights_and_compounds_daily_portfolio_returns(
        monkeypatch, reversed_order, weights, total, drawdown, relative, recovery):
    dates = pd.date_range('2026-01-05', periods=5)
    prices = pd.DataFrame({
        'A': [100., 80., 100., 100., 100.],
        'B': [100., 120., 100., 100., 100.],
        'SPY': [100., 110., 110., 110., 110.],
    }, index=dates)
    # Deliberately return provider columns in a different order from the weights.
    if reversed_order:
        weights = dict(reversed(list(weights.items())))
    prices = prices[['B', 'SPY', 'A']]
    monkeypatch.setattr(stress, 'get_prices', lambda *args, **kwargs: prices)
    monkeypatch.setattr(stress, 'STRESS_EVENTS', {'example': (dates[0], dates[-1])})

    result = stress.run_stress_tests(weights)

    # A: -20%, +25%; B: +20%, -1/6. Each asset finishes where it started.
    # 75/25 daily portfolio: -10%, +7/48, then two flat days.
    # Compounded return: (9/10)*(55/48)-1 = 1/32, not buy-and-hold's zero.
    # Half exposure: (19/20)*(103/96)-1 = 37/1920; idle cash earns zero.
    assert len(result) == 1
    row = result.iloc[0]
    assert row['portfolio_return'] == pytest.approx(total, abs=.0001)
    assert row['portfolio_max_dd'] == drawdown
    assert row['spy_return'] == .1
    assert row['vs_spy'] == pytest.approx(relative, abs=.0001)
    assert row['days_to_recover_estimate'] == recovery
