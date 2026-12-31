"""Compare put and call implied volatility from one option-chain snapshot."""
from math import isfinite

import pandas as pd
import yfinance as yf

from .options import _latest_spot


def analyze_skew(ticker: str) -> dict:
    """
    Compare today's roughly 7% out-of-the-money put/call IV spread.
    Positive skew means put IV exceeds call IV, not that a hedge is overpriced.
    """
    tk = yf.Ticker(ticker)
    spot = _latest_spot(tk)
    if spot is None:
        return {}
    today = pd.Timestamp.now().normalize()
    try:
        expiries = tk.options
    except Exception:
        return {}
    candidates = []
    try:
        for candidate in expiries:
            try:
                dte = (pd.Timestamp(candidate).normalize() - today).days
            except (AttributeError, TypeError, ValueError, OverflowError):
                continue
            if 20 <= dte <= 45:
                candidates.append((abs(dte - 30), dte, candidate))
    except TypeError:
        return {}
    if not candidates:
        return {}

    def iv_near_moneyness(df, side):
        required = {"strike", "impliedVolatility"}
        if not isinstance(df, pd.DataFrame) or not required.issubset(df.columns):
            return None
        values = df.loc[:, ["strike", "impliedVolatility"]].apply(
            pd.to_numeric, errors="coerce"
        ).dropna()
        values = values[
            values["strike"].map(isfinite)
            & values["impliedVolatility"].map(isfinite)
            & (values["strike"] > 0)
            & (values["impliedVolatility"] > 0)
        ]
        target = spot * (0.93 if side == "put" else 1.07)
        sub = (values[values["strike"] <= target] if side == "put"
               else values[values["strike"] >= target])
        if sub.empty:
            return None
        # Provider row labels need not be unique. Select by position so one
        # nearest valid quote always produces one IV value.
        row = sub.iloc[(sub["strike"] - target).abs().argmin()]
        return float(row["impliedVolatility"])

    # Prefer the nearest expiry, but a failed or incomplete chain should not
    # hide a usable pair at another eligible expiry. Never mix snapshots.
    for _, _, expiry in sorted(candidates):
        try:
            chain = tk.option_chain(expiry)
        except Exception:
            continue
        try:
            puts, calls = chain.puts, chain.calls
        except (AttributeError, TypeError):
            continue
        put_iv = iv_near_moneyness(puts, "put")
        call_iv = iv_near_moneyness(calls, "call")
        if any(iv is None or not isfinite(iv) or iv <= 0 for iv in (put_iv, call_iv)):
            continue
        skew = put_iv - call_iv

        verdict = f"Put minus call IV: {skew * 100:+.2f} percentage points"

        return {"ticker": ticker, "expiry": expiry,
                "put_iv_25d_proxy": round(put_iv, 4),
                "call_iv_25d_proxy": round(call_iv, 4),
                "skew": round(skew, 4), "verdict": verdict}
    return {}


def print_skew_report(tickers: list[str]):
    print("\n📐 IV SKEW ANALYSIS (put/call snapshot)")
    for t in tickers:
        r = analyze_skew(t)
        if r:
            print(f"   {t:<6} exp {r['expiry']} | put IV {r['put_iv_25d_proxy']:.1%} | "
                  f"call IV {r['call_iv_25d_proxy']:.1%} | "
                  f"{r['verdict']}")
        else:
            print(f"   {t:<6} skew not available: requires a usable spot and paired "
                  "IV quotes at a 20 to 45 day expiry.")
