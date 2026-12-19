"""Historical crisis replay against user's actual weights."""
from collections.abc import Mapping
import math

import numpy as np
import pandas as pd

from .data import get_prices
from .config import STRESS_EVENTS
from .symbols import normalize_weight_map


def _recovery_days(drawdown: float, daily_return: float = 0.002) -> int | None:
    """Estimate compounded positive days needed to regain the prior peak."""
    if drawdown >= 0:
        return 0
    if drawdown <= -1:
        return None
    return math.ceil(-math.log1p(drawdown) / math.log1p(daily_return))


def run_stress_tests(weights: dict[str, float]) -> pd.DataFrame:
    if not isinstance(weights, Mapping):
        raise ValueError("Portfolio weights must be supplied as a mapping.")
    if not weights:
        raise ValueError("At least one portfolio weight is required for stress testing.")
    if any(isinstance(value, bool) for value in weights.values()):
        raise ValueError("Portfolio weights must be finite numbers.")
    try:
        numeric_weights = pd.Series(weights, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Portfolio weights must be finite numbers.") from None
    if not np.isfinite(numeric_weights).all():
        raise ValueError("Portfolio weights must be finite numbers.")
    weights = normalize_weight_map(numeric_weights.to_dict())
    # Keep zero-weight holdings out of the history-alignment requirements.
    weights = {ticker: weight for ticker, weight in weights.items() if weight != 0}
    numeric_weights = pd.Series(weights, dtype=float)
    if not numeric_weights.ne(0).any():
        raise ValueError("At least one portfolio weight must be nonzero.")
    tickers = list(weights.keys())
    requested = tickers if "SPY" in weights else tickers + ["SPY"]
    prices = get_prices(requested, period="max")
    missing = [ticker for ticker in requested if ticker not in prices.columns]
    if missing:
        raise ValueError(f"Missing price data for: {', '.join(missing)}.")
    rows = []
    for name, (start, end) in STRESS_EVENTS.items():
        try:
            window = prices.loc[start:end]
            if len(window) < 5:
                continue
            # Filling a missing quote creates a zero return followed by a
            # multi-day return. Use only genuinely adjacent, aligned prices.
            rets = window.pct_change(fill_method=None).dropna(
                subset=list(dict.fromkeys(tickers + ["SPY"])))
            if rets.empty:
                continue
            port_ret = (rets[tickers] * numeric_weights).sum(axis=1)
            total = (1 + port_ret).prod() - 1
            equity = pd.concat([
                pd.Series([1.0], index=[window.index[0]]),
                (1 + port_ret).cumprod(),
            ])
            max_dd = ((equity - equity.cummax()) / equity.cummax()).min()
            spy_total = (1 + rets["SPY"].fillna(0)).prod() - 1
            rows.append({
                "event": name,
                "portfolio_return": round(total, 4),
                "portfolio_max_dd": round(max_dd, 4),
                "spy_return": round(spy_total, 4),
                "vs_spy": round(total - spy_total, 4),
                "days_to_recover_estimate": _recovery_days(float(max_dd)),
            })
        except KeyError:
            continue
    return pd.DataFrame(rows)
