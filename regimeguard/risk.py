"""Monte Carlo VaR/CVaR and Drawdown-at-Risk using fat-tailed Student-t."""
from numbers import Real
from collections.abc import Mapping

import numpy as np

from .data import get_prices
from .symbols import normalize_weight_map


def monte_carlo_cvar(weights: dict[str, float], horizon_days: int = 10,
                     sims: int = 20_000, alpha: float = 0.95,
                     student_t: bool = True) -> dict:
    if (isinstance(alpha, bool) or not isinstance(alpha, Real)
            or not np.isfinite(alpha) or not 0 < alpha < 1):
        raise ValueError("alpha must be between 0 and 1.")
    if not isinstance(horizon_days, int) or isinstance(horizon_days, bool) or horizon_days <= 0:
        raise ValueError("horizon_days must be a positive integer.")
    if not isinstance(sims, int) or isinstance(sims, bool) or sims <= 0:
        raise ValueError("sims must be a positive integer.")
    if not isinstance(student_t, bool):
        raise ValueError("student_t must be a boolean: True for Student-t or False for Gaussian shocks.")
    if not isinstance(weights, Mapping):
        raise ValueError("Portfolio weights must be supplied as a mapping.")
    if not weights:
        raise ValueError("At least one portfolio weight is required.")
    if any(isinstance(value, bool) for value in weights.values()):
        raise ValueError("Portfolio weights must be finite numbers.")
    try:
        supplied_weights = np.asarray(list(weights.values()), dtype=float)
    except (TypeError, ValueError):
        raise ValueError("Portfolio weights must be finite numbers.") from None
    if not np.isfinite(supplied_weights).all():
        raise ValueError("Portfolio weights must be finite numbers.")
    if (supplied_weights < 0).any():
        raise ValueError("Portfolio weights must be nonnegative.")
    weights = normalize_weight_map(dict(zip(weights, supplied_weights)))
    # Unheld assets must not require quotes or shorten the fitted history.
    weights = {ticker: weight for ticker, weight in weights.items() if weight != 0}
    supplied_weights = np.asarray(list(weights.values()))
    if np.isclose(supplied_weights.sum(), 0):
        raise ValueError("Portfolio weights must have a nonzero net total.")
    tickers = list(weights.keys())
    prices = get_prices(tickers, period="3y")
    missing = [ticker for ticker in tickers if ticker not in prices.columns]
    if missing:
        raise ValueError(f"Missing price data for: {', '.join(missing)}.")
    rets = prices[tickers].pct_change(fill_method=None).dropna()
    if len(rets) < 2:
        raise ValueError("Risk estimation needs at least two aligned return observations.")
    mu, cov = rets.mean().values, rets.cov().values
    w = np.array([float(weights.get(c, 0)) for c in rets.columns])
    if np.isclose(w.sum(), 0):
        raise ValueError("Downloaded assets must have a nonzero net portfolio weight.")
    w /= w.sum()

    rng = np.random.default_rng(7)
    L = np.linalg.cholesky(cov + np.eye(len(mu)) * 1e-12)
    z = rng.standard_normal((sims, horizon_days, len(mu)))

    if student_t:
        nu = 5
        scale = np.sqrt(nu / rng.chisquare(nu, size=(sims, horizon_days, 1)))
        # A raw Student-t draw has variance nu / (nu - 2). Standardize it so
        # the fitted covariance still controls volatility while tails get heavier.
        z *= scale * np.sqrt((nu - 2) / nu)

    paths = (z @ L.T + mu) @ w
    # These are simple returns for a normalized, long-only, unlevered portfolio.
    # A simulated day cannot lose more than the portfolio's full equity.
    paths = np.maximum(paths, -1.0)
    cumulative = np.prod(1 + paths, axis=1) - 1

    var = np.percentile(cumulative, (1 - alpha) * 100)
    cvar = cumulative[cumulative <= var].mean()

    equity = np.cumprod(1 + paths, axis=1)
    running_max = np.maximum.accumulate(equity, axis=1)
    dd = ((equity - running_max) / running_max).min(axis=1)
    dd_var = np.percentile(dd, (1 - alpha) * 100)

    confidence = f"{alpha * 100:.6f}".rstrip("0").rstrip(".").replace(".", "_")
    return {
        f"VaR_{confidence}": round(float(-var), 4),
        f"CVaR_{confidence}": round(float(-cvar), 4),
        "worst_sim": round(float(-cumulative.min()), 4),
        "median_return": round(float(np.median(cumulative)), 4),
        "prob_loss": round(float((cumulative < 0).mean()), 4),
        f"DaR_{confidence}": round(float(-dd_var), 4),
    }
