"""Market regime detection via HMM (preferred) or GMM fallback."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

try:
    from hmmlearn.hmm import GaussianHMM
    HAS_HMM = True
except ImportError:
    HAS_HMM = False
from sklearn.mixture import GaussianMixture

from .config import TRADING_DAYS
from .data import get_prices


@dataclass
class RegimeState:
    label: str
    probability: float
    ann_vol: float
    ann_trend: float
    position_multiplier: float
    history: pd.Series


MULTIPLIERS = {"RISK-ON": 1.0, "CHOPPY": 0.6, "RISK-OFF": 0.25}


def _detect_regime_from_prices(prices: pd.DataFrame) -> tuple[pd.DataFrame, RegimeState]:
    """Fit a regime model to an already selected SPY price history."""
    if "SPY" not in prices.columns:
        raise ValueError("Regime detection needs SPY price data.")
    spy = pd.to_numeric(prices["SPY"], errors="coerce")
    invalid = prices["SPY"].notna() & spy.isna()
    observed = spy.dropna()
    if invalid.any() or not np.isfinite(observed).all() or (observed <= 0).any():
        raise ValueError("SPY prices must contain positive finite values.")
    rets = spy.pct_change(fill_method=None)
    vol = rets.rolling(21).std() * np.sqrt(TRADING_DAYS)
    mom = spy.pct_change(63, fill_method=None)
    X = pd.concat({"ret": rets, "vol": vol, "mom": mom}, axis=1).dropna()
    if len(X) < 3:
        raise ValueError("Regime detection needs at least 3 complete feature rows after the 63-day warmup.")

    if HAS_HMM:
        model = GaussianHMM(n_components=3, covariance_type="full",
                            n_iter=300, random_state=42)
        model.fit(X.values)
        states = model.predict(X.values)
        probs = model.predict_proba(X.values)[-1]
    else:
        model = GaussianMixture(n_components=3, covariance_type="full",
                                n_init=10, random_state=42)
        model.fit(X.values)
        states = model.predict(X.values)
        probs = model.predict_proba(X.values)[-1]

    tmp = X.copy()
    tmp["state"] = states
    means = tmp.groupby("state")["ret"].mean().sort_values(ascending=False)
    if len(means) != 3:
        raise ValueError("Regime model did not populate all 3 states; no exposure label can be assigned.")
    label_map = {means.index[0]: "RISK-ON",
                 means.index[1]: "CHOPPY",
                 means.index[2]: "RISK-OFF"}
    labels = pd.Series(states, index=X.index).map(label_map)

    cur = int(states[-1])
    sub = tmp[tmp["state"] == cur]
    state = RegimeState(
        label=label_map[cur],
        probability=round(float(probs[cur]), 3),
        ann_vol=round(float(sub["vol"].mean()), 4),
        ann_trend=round(float(sub["ret"].mean() * TRADING_DAYS), 4),
        position_multiplier=MULTIPLIERS[label_map[cur]],
        history=labels,
    )
    return tmp, state


def detect_regime(period: str = "5y") -> tuple[pd.DataFrame, RegimeState]:
    return _detect_regime_from_prices(get_prices(["SPY"], period))
