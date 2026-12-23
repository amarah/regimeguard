"""
Full Strategy Backtester — simulates the complete RegimeGuard loop:
regime multiplier × Kelly × vol-target weights, monthly rebalance,
optional hedge drag. Benchmarks: equal-weight B&H and SPY.
Note: uses full-history regime fit (fast); strict walk-forward refitting
is a roadmap item.
"""
import hashlib
import os
import pickle
import tempfile

import numpy as np
import pandas as pd

from .config import TRADING_DAYS, CACHE_DIR
from .data import get_prices
from .regimes import MULTIPLIERS, _detect_regime_from_prices
from .symbols import normalize_tickers


def _fit_regime_series(spy_prices: pd.Series) -> pd.Series:
    _, state = _detect_regime_from_prices(spy_prices.to_frame("SPY"))
    return state.history.map(MULTIPLIERS)


def _backtest_cache_path(tickers: list[str], period: str) -> str:
    identity = "\0".join([*sorted(tickers), period])
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
    return os.path.join(CACHE_DIR, f"backtest_{digest}.pkl")


def _regime_source_digest(spy_prices: pd.Series) -> str:
    """Identify the exact SPY history used to fit cached regime multipliers."""
    hashed = pd.util.hash_pandas_object(spy_prices, index=True).values.tobytes()
    return hashlib.sha256(hashed).hexdigest()


def _load_regime_cache(path: str, source_digest: str,
                       expected_index: pd.Index | None = None):
    """Return a matching cached series, or None for stale and corrupt caches."""
    try:
        with open(path, "rb") as cache_file:
            payload = pickle.load(cache_file)
    except (OSError, EOFError, pickle.PickleError, AttributeError, ValueError, TypeError):
        return None
    if (not isinstance(payload, dict)
            or payload.get("source_digest") != source_digest
            or not isinstance(payload.get("multipliers"), pd.Series)):
        return None
    multipliers = payload["multipliers"]
    numeric = pd.to_numeric(multipliers, errors="coerce")
    observed = numeric.dropna()
    invalid_text = multipliers.notna() & numeric.isna()
    if (invalid_text.any()
            or observed.empty
            or not np.isfinite(observed).all()
            or not observed.isin(MULTIPLIERS.values()).all()
            or not multipliers.index.is_unique
            or not multipliers.index.is_monotonic_increasing
            or (expected_index is not None
                and not multipliers.index.equals(expected_index))):
        return None
    return numeric


def _write_regime_cache(path: str, source_digest: str, multipliers: pd.Series):
    """Publish a complete cache file without exposing partial writes."""
    fd, temporary = tempfile.mkstemp(prefix=".backtest-", suffix=".pkl",
                                     dir=os.path.dirname(path))
    os.close(fd)
    try:
        with open(temporary, "wb") as cache_file:
            pickle.dump({"source_digest": source_digest,
                         "multipliers": multipliers}, cache_file)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def run_backtest(tickers: list[str], capital: float = 100_000,
                 period: str = "10y", hedge_drag_annual: float = 0.015,
                 use_cached: bool = True) -> dict:
    tickers = normalize_tickers(tickers)
    if not isinstance(use_cached, bool):
        raise ValueError("Cache usage must be true or false.")
    if isinstance(capital, bool):
        raise ValueError("Capital must be a positive finite number.")
    try:
        capital = float(capital)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Capital must be a positive finite number.") from None
    if not np.isfinite(capital) or capital <= 0:
        raise ValueError("Capital must be a positive finite number.")
    if isinstance(hedge_drag_annual, bool):
        raise ValueError("Annual hedge drag must be a nonnegative finite number.")
    try:
        hedge_drag_annual = float(hedge_drag_annual)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Annual hedge drag must be a nonnegative finite number.") from None
    if not np.isfinite(hedge_drag_annual) or hedge_drag_annual < 0:
        raise ValueError("Annual hedge drag must be a nonnegative finite number.")
    if not isinstance(period, str) or not period.strip():
        raise ValueError("Period must be a nonempty string.")
    period = period.strip()

    cache_path = _backtest_cache_path(tickers, period)
    os.makedirs(CACHE_DIR, exist_ok=True)

    requested = list(dict.fromkeys(tickers + ["SPY"]))
    prices = get_prices(requested, period=period)
    missing = [ticker for ticker in requested if ticker not in prices.columns]
    if missing:
        raise ValueError(f"Missing price data for: {', '.join(missing)}.")
    aligned_rets = prices[requested].pct_change(fill_method=None).dropna()
    if len(aligned_rets) < 2:
        raise ValueError("Backtesting needs at least two aligned return observations.")
    rets = aligned_rets[tickers]

    source_digest = _regime_source_digest(prices["SPY"])
    mult = (_load_regime_cache(cache_path, source_digest, rets.index)
            if use_cached else None)
    if mult is None:
        mult = _fit_regime_series(prices["SPY"])
        mult = mult.reindex(rets.index).ffill()
        _write_regime_cache(cache_path, source_digest, mult)

    nav = spy_nav = capital
    bh_positions = pd.Series(capital / len(tickers), index=tickers)
    weights = pd.Series(1 / len(tickers), index=tickers)

    month_ends = set(rets.groupby([rets.index.year, rets.index.month]).tail(1).index)
    daily_hedge_drag = hedge_drag_annual / TRADING_DAYS
    spy_rets = aligned_rets["SPY"]

    curves = {"strategy": [], "spy": [], "equal_weight_bh": []}

    for date in rets.index:
        daily_ret = (rets.loc[date] * weights).sum()
        nav *= (1 + daily_ret - daily_hedge_drag)
        spy_nav *= 1 + spy_rets.loc[date]
        bh_positions *= 1 + rets.loc[date]
        curves["strategy"].append(nav)
        curves["spy"].append(spy_nav)
        curves["equal_weight_bh"].append(bh_positions.sum())

        if date in month_ends:
            window = rets.loc[:date].iloc[-126:]
            vols = window.std() * np.sqrt(TRADING_DAYS)
            win_rates = (window > 0).mean()
            avg_win = window.where(window > 0, np.nan).mean()
            avg_loss = abs(window.where(window <= 0, np.nan).mean())
            payoffs = (avg_win / avg_loss.replace(0, np.nan)).fillna(1.0)

            raw = (win_rates - (1 - win_rates) / payoffs).clip(lower=0) * 0.5
            reg_mult = mult.loc[date] if date in mult.index else 1.0
            targeted = raw * reg_mult * (0.15 / vols).clip(upper=1.0)
            weights = (targeted / targeted.sum() if targeted.sum() > 0
                       else pd.Series(1 / len(tickers), index=tickers))

    curve = pd.DataFrame(curves, index=rets.index)

    def metrics(series):
        # The curve begins after the first simulated trading day. Prepending
        # starting capital keeps that day's return in every reported metric.
        baseline = pd.Series([capital], index=["initial"])
        measured = pd.concat([baseline, series.reset_index(drop=True)])
        r = measured.pct_change().dropna()
        total = measured.iloc[-1] / capital - 1
        years = len(r) / TRADING_DAYS
        ann = (1 + total) ** (1 / years) - 1 if years > 0 else 0
        dd = ((measured - measured.cummax()) / measured.cummax()).min()
        sharpe = r.mean() / r.std() * np.sqrt(TRADING_DAYS) if r.std() else 0
        sortino_denom = r[r < 0].std() * np.sqrt(TRADING_DAYS)
        sortino = r.mean() * TRADING_DAYS / sortino_denom if sortino_denom else 0
        return {"total_return": round(total, 4), "cagr": round(ann, 4),
                "max_drawdown": round(dd, 4), "sharpe": round(sharpe, 2),
                "sortino": round(sortino, 2)}

    return {"curve": curve,
            "initial_capital": capital,
            "strategy_metrics": metrics(curve["strategy"]),
            "spy_metrics": metrics(curve["spy"]),
            "bh_metrics": metrics(curve["equal_weight_bh"])}


def print_backtest_report(result: dict):
    print("\n⏪ STRATEGY BACKTEST (regime-aware Kelly loop vs benchmarks)")
    for name, label in [("strategy_metrics", "🧭 RegimeGuard"),
                        ("bh_metrics", "⚖️ Equal-weight B&H"),
                        ("spy_metrics", "📈 SPY")]:
        m = result[name]
        print(f"   {label:<18} CAGR {m['cagr']:+.1%} | MaxDD {m['max_drawdown']:.1%}"
              f" | Sharpe {m['sharpe']:.2f} | Sortino {m['sortino']:.2f}")

    curve = result["curve"]
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 5))
        (curve / result["initial_capital"]).plot(ax=ax)
        ax.set_title("RegimeGuard Strategy vs Benchmarks")
        ax.set_ylabel("Growth of $1")
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("backtest.png", dpi=120)
        print("\n   📊 Equity curve saved to backtest.png")
    except ImportError:
        pass
