"""IV skew analysis — is downside insurance cheap or rich today?"""
from math import isfinite

import pandas as pd
import yfinance as yf

from .options import _latest_spot


def analyze_skew(ticker: str) -> dict:
    """
    Compare today's roughly 7% out-of-the-money put/call IV spread.
    Very negative skew = expensive crash insurance; unusually flat = cheap.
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
    _, _, expiry = min(candidates)

    try:
        chain = tk.option_chain(expiry)
    except Exception:
        return {}
    try:
        puts, calls = chain.puts, chain.calls
    except (AttributeError, TypeError):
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

    put_iv = iv_near_moneyness(puts, "put")
    call_iv = iv_near_moneyness(calls, "call")
    if any(iv is None or not isfinite(iv) or iv <= 0 for iv in (put_iv, call_iv)):
        return {}
    skew = put_iv - call_iv

    verdict = ("⚠️ Insurance EXPENSIVE — market pricing crash fear"
               if skew > 0.06 else
               "✅ Insurance reasonably CHEAP — good time to hedge"
               if skew < 0.02 else
               "➖ Skew near normal")

    return {"ticker": ticker, "expiry": expiry,
            "put_iv_25d_proxy": round(put_iv, 4),
            "call_iv_25d_proxy": round(call_iv, 4),
            "skew": round(skew, 4), "verdict": verdict}


def print_skew_report(tickers: list[str]):
    print("\n📐 IV SKEW ANALYSIS (downside insurance pricing)")
    for t in tickers:
        r = analyze_skew(t)
        if r:
            print(f"   {t:<6} put IV {r['put_iv_25d_proxy']:.1%} | "
                  f"call IV {r['call_iv_25d_proxy']:.1%} | "
                  f"skew {r['skew']:+.3f} → {r['verdict']}")
