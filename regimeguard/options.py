"""
Options overlay module:
  1. Protective put optimizer (CVaR-linked)
  2. Zero-cost collar optimizer
  3. Bear put-spread builder
All use real option chains via yfinance.
"""

from dataclasses import dataclass
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd
import yfinance as yf

from .symbols import normalize_tickers


@dataclass
class PutCandidate:
    ticker: str
    expiry: str
    strike: float
    spot: float
    premium: float
    cost_pct: float
    protection_floor: str
    tail_loss_covered_pct: float
    days_to_expiry: int
    efficiency: float


def _normalize_positions(tickers, position_values):
    """Validate public overlay inputs before making market-data requests."""
    normalized_tickers = normalize_tickers(tickers)
    if not isinstance(position_values, dict):
        raise ValueError("Position values must be supplied as a ticker-to-value mapping.")
    normalized_values = {}
    for ticker, value in position_values.items():
        symbol = normalize_tickers([ticker])[0]
        if isinstance(value, bool):
            raise ValueError("Position values must be nonnegative finite numbers.")
        try:
            value = float(value)
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                "Position values must be nonnegative finite numbers."
            ) from None
        if not isfinite(value) or value < 0:
            raise ValueError("Position values must be nonnegative finite numbers.")
        normalized_values[symbol] = normalized_values.get(symbol, 0.0) + value
    return normalized_tickers, normalized_values


def _latest_spot(ticker) -> float | None:
    """Use the fast quote when valid, then fall back to the latest daily close."""
    try:
        spot = ticker.fast_info.get("last_price")
    except Exception:
        spot = None
    try:
        spot = float(spot)
    except (TypeError, ValueError, OverflowError):
        spot = None
    if spot is not None and isfinite(spot) and spot > 0:
        return spot
    try:
        history = ticker.history(period="1d")
    except Exception:
        return None
    try:
        closes = pd.to_numeric(history["Close"], errors="coerce").dropna()
        spot = float(closes.iloc[-1])
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return None
    return spot if isfinite(spot) and spot > 0 else None


def _norm_cdf(x: float) -> float:
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


def black_scholes_put(S: float, K: float, T: float, r: float = 0.04,
                      sigma: float = 0.25) -> float:
    """Theoretical put price — sanity-checks market quotes."""
    try:
        S, K, T, r, sigma = (float(value) for value in (S, K, T, r, sigma))
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Put model inputs must be finite numbers.") from None
    if not all(isfinite(value) for value in (S, K, T, r, sigma)):
        raise ValueError("Put model inputs must be finite numbers.")
    if S <= 0 or K <= 0:
        raise ValueError("Spot and strike must be positive.")
    if T < 0 or sigma < 0:
        raise ValueError("Time and volatility cannot be negative.")
    if T == 0:
        return max(K - S, 0)
    with np.errstate(over="ignore", invalid="ignore"):
        discounted_strike = K * np.exp(-r * T)
    if not isfinite(discounted_strike):
        raise ValueError("Put model inputs produce a value outside the supported range.")
    if sigma == 0:
        return max(discounted_strike - S, 0)
    d1 = (np.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    price = max(discounted_strike * _norm_cdf(-d2) - S * _norm_cdf(-d1), 0)
    if not isfinite(price):
        raise ValueError("Put model inputs produce a value outside the supported range.")
    return price


def _days_to_expiry(expiry: str, today: pd.Timestamp | None = None) -> int:
    """Count calendar days without letting the current clock time remove a day."""
    reference = pd.Timestamp.now().normalize() if today is None else today.normalize()
    return (pd.Timestamp(expiry).normalize() - reference).days


def _expiry_values(expiries) -> tuple:
    """Return provider expiries only when they arrive as a real collection."""
    if expiries is None or isinstance(expiries, (str, bytes)):
        return ()
    try:
        return tuple(expiries)
    except TypeError:
        return ()


def _nearest_expiry(expiries, min_dte: int = 30, max_dte: int = 60,
                    target_dte: int = 30) -> tuple[str | None, int | None]:
    """Choose the valid expiry nearest the target regardless of provider order."""
    candidates = []
    for expiry in _expiry_values(expiries):
        try:
            dte = _days_to_expiry(expiry)
        except (TypeError, ValueError, OverflowError):
            continue
        if min_dte <= dte <= max_dte:
            candidates.append((abs(dte - target_dte), dte, str(expiry), expiry))
    if not candidates:
        return None, None
    _, dte, _, expiry = min(candidates)
    return expiry, dte


def fetch_put_chain(ticker: str, min_dte: int = 20, max_dte: int = 60) -> pd.DataFrame:
    if (not isinstance(min_dte, int) or isinstance(min_dte, bool)
            or min_dte < 0):
        raise ValueError("min_dte must be a nonnegative integer.")
    if (not isinstance(max_dte, int) or isinstance(max_dte, bool)
            or max_dte < 0):
        raise ValueError("max_dte must be a nonnegative integer.")
    if min_dte > max_dte:
        raise ValueError("min_dte cannot exceed max_dte.")

    tk = yf.Ticker(ticker)
    spot = _latest_spot(tk)
    if spot is None:
        return pd.DataFrame()
    try:
        expiries = tk.options
    except Exception:
        return pd.DataFrame()
    rows = []
    for expiry in _expiry_values(expiries):
        try:
            dte = _days_to_expiry(expiry)
        except (TypeError, ValueError, OverflowError):
            continue
        if not (min_dte <= dte <= max_dte):
            continue
        try:
            chain = tk.option_chain(expiry).puts
        except Exception:
            continue
        required = {"strike", "ask"}
        if not isinstance(chain, pd.DataFrame) or not required.issubset(chain.columns):
            continue
        chain = chain.copy()
        chain[["strike", "ask"]] = chain[["strike", "ask"]].apply(
            pd.to_numeric, errors="coerce"
        )
        chain = chain[
            chain["strike"].map(isfinite)
            & chain["ask"].map(isfinite)
            & (chain["ask"] > 0)
        ]
        otm = chain[(chain["strike"] >= spot * 0.80) &
                    (chain["strike"] <= spot * 0.995)].copy()
        otm["expiry"], otm["dte"], otm["spot"] = expiry, dte, spot
        rows.append(otm)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows)


def optimize_hedge(tickers: list[str], position_values: dict[str, float],
                   cvar_pct: float, top_n: int = 5,
                   target_coverage: float = 0.75) -> pd.DataFrame:
    if (isinstance(cvar_pct, bool) or not isinstance(cvar_pct, Real)
            or not isfinite(cvar_pct) or not 0 <= cvar_pct <= 1):
        raise ValueError("cvar_pct must be between 0 and 1.")
    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n <= 0:
        raise ValueError("top_n must be a positive integer.")
    if (isinstance(target_coverage, bool)
            or not isinstance(target_coverage, Real)
            or not isfinite(target_coverage)
            or not 0 <= target_coverage <= 1):
        raise ValueError("target_coverage must be between 0 and 1.")
    tickers, position_values = _normalize_positions(tickers, position_values)

    results = []
    for t in tickers:
        pos_val = position_values.get(t, 0)
        if pos_val <= 0:
            continue
        chain = fetch_put_chain(t)
        if chain.empty:
            print(f"⚠ No suitable put chain found for {t}")
            continue
        for _, row in chain.iterrows():
            strike, prem, spot = row["strike"], row["ask"], row["spot"]
            if prem <= 0 or np.isnan(prem):
                continue
            contracts_needed = int(pos_val // (strike * 100)) or 1
            total_cost = contracts_needed * prem * 100
            cost_pct = total_cost / pos_val
            floor_loss_pct = 1 - (strike / spot)
            tail_loss_covered_pct = max(cvar_pct - floor_loss_pct, 0)
            efficiency = tail_loss_covered_pct / max(cost_pct, 1e-6)
            results.append(PutCandidate(
                ticker=t, expiry=row["expiry"], strike=round(strike, 2),
                spot=round(spot, 2), premium=round(prem, 2),
                cost_pct=round(cost_pct, 4),
                protection_floor=f"{-floor_loss_pct:+.1%}",
                tail_loss_covered_pct=round(tail_loss_covered_pct, 4),
                days_to_expiry=int(row["dte"]),
                efficiency=round(efficiency, 2)))
    df = pd.DataFrame([vars(c) for c in results])
    if df.empty:
        return df
    df = df.sort_values("efficiency", ascending=False).head(top_n)
    needed_protection = cvar_pct * target_coverage
    df["covers_cvar_target"] = (
        df["tail_loss_covered_pct"] + 1e-12 >= needed_protection
    )
    return df.reset_index(drop=True)


def print_hedge_report(df: pd.DataFrame, cvar_pct: float):
    print("\n🛡️ PROTECTIVE PUT OPTIMIZER")
    print(f"   Your modeled tail loss (CVaR): {cvar_pct:.2%}")
    print("   Target coverage: 75% of tail loss\n")
    if df.empty:
        print("   No candidates found.")
        return
    cols = ["ticker", "expiry", "strike", "spot", "premium",
            "cost_pct", "protection_floor", "tail_loss_covered_pct",
            "days_to_expiry", "efficiency"]
    print(df[cols].to_string(index=False))
    for _, r in df.iterrows():
        mark = "✓" if r["covers_cvar_target"] else "✗"
        print(f"   {mark} {r['ticker']} {r['strike']:.0f}P exp {r['expiry']} @ ${r['premium']:.2f} ({r['cost_pct']:.1%} drag)")


def optimize_collar(tickers: list[str], position_values: dict[str, float],
                    max_cost_pct: float = 0.01,
                    min_floor: float = -0.20) -> pd.DataFrame:
    """Zero-cost collar finder: buy protective put funded by covered call."""
    if (isinstance(max_cost_pct, bool)
            or not isinstance(max_cost_pct, Real)
            or not isfinite(max_cost_pct)):
        raise ValueError("max_cost_pct must be a finite number.")
    if (isinstance(min_floor, bool) or not isinstance(min_floor, Real)
            or not isfinite(min_floor) or not -1 < min_floor < 0):
        raise ValueError("min_floor must be between -1 and 0.")
    tickers, position_values = _normalize_positions(tickers, position_values)

    rows = []
    for t in tickers:
        pos_val = position_values.get(t, 0)
        if pos_val <= 0:
            continue
        tk = yf.Ticker(t)
        spot = _latest_spot(tk)
        if spot is None:
            continue
        try:
            expiries = tk.options
        except Exception:
            continue
        expiry, dte = _nearest_expiry(expiries)
        if not expiry:
            continue
        try:
            option_chain = tk.option_chain(expiry)
            puts, calls = option_chain.puts, option_chain.calls
        except Exception:
            continue
        if (not isinstance(puts, pd.DataFrame)
                or not {"strike", "ask"}.issubset(puts.columns)
                or not isinstance(calls, pd.DataFrame)
                or not {"strike", "bid"}.issubset(calls.columns)):
            continue
        puts = puts.loc[:, ["strike", "ask"]].apply(pd.to_numeric, errors="coerce")
        calls = calls.loc[:, ["strike", "bid"]].apply(pd.to_numeric, errors="coerce")
        puts = puts[
            puts["strike"].map(isfinite) & puts["ask"].map(isfinite)
            & (puts["strike"] > 0) & (puts["ask"] > 0)
        ]
        calls = calls[
            calls["strike"].map(isfinite) & calls["bid"].map(isfinite)
            & (calls["strike"] > 0) & (calls["bid"] > 0)
        ]

        cand_puts = puts[(puts["strike"] >= spot * (1 + min_floor)) &
                         (puts["strike"] <= spot * 0.92)]
        cand_calls = calls[(calls["strike"] > spot * 1.05) &
                           (calls["strike"] < spot * 1.25)]

        for _, p in cand_puts.iterrows():
            best_call, best_diff = None, float("inf")
            for _, c in cand_calls.iterrows():
                diff = abs(c["bid"] - p["ask"])
                if diff < best_diff:
                    best_diff, best_call = diff, c
            if best_call is None or best_call["bid"] <= 0:
                continue
            n_contracts = max(int(pos_val // (p["strike"] * 100)), 1)
            net_cost = (p["ask"] - best_call["bid"]) * 100 * n_contracts
            cost_pct = net_cost / pos_val
            if cost_pct > max_cost_pct:
                continue
            rows.append({
                "ticker": t, "expiry": expiry, "dte": dte,
                "spot": round(spot, 2),
                "buy_put": round(p["strike"], 2),
                "sell_call": round(best_call["strike"], 2),
                "put_ask": round(p["ask"], 2),
                "call_bid": round(best_call["bid"], 2),
                "net_cost_per_set": round(p["ask"] - best_call["bid"], 2),
                "total_net_cost": round(net_cost, 2),
                "cost_pct": round(cost_pct, 4),
                "floor": f"{(p['strike']/spot-1):+.0%}",
                "cap": f"{(best_call['strike']/spot-1):+.0%}",
                "contracts": n_contracts})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["cost_pct", "floor"], ascending=[True, False]).head(10)


def print_collar_report(df: pd.DataFrame):
    print("\n🛡️💰 COLLAR OPTIMIZER (put bought / call sold per contract set)")
    if df.empty:
        print("   No viable zero-cost collars found.")
        return
    print(df[["ticker", "expiry", "buy_put", "sell_call", "net_cost_per_set",
              "cost_pct", "floor", "cap"]].to_string(index=False))
    print("\n   Trade-off: protection below 'floor' paid for by giving up gains above 'cap'.")


def build_put_spreads(tickers: list[str], position_values: dict[str, float],
                      width_targets: tuple = (0.05, 0.10, 0.15)) -> pd.DataFrame:
    """Bear put spreads: cheaper capped protection than naked puts."""
    try:
        widths = tuple(width_targets)
    except TypeError:
        raise ValueError(
            "width_targets must contain values between 0 and 1."
        ) from None
    if (isinstance(width_targets, (str, bytes)) or not widths
            or any(isinstance(width, bool) or not isinstance(width, Real)
                   or not isfinite(width) or not 0 < width < 1
                   for width in widths)):
        raise ValueError("width_targets must contain values between 0 and 1.")
    tickers, position_values = _normalize_positions(tickers, position_values)

    rows = []
    for t in tickers:
        pos_val = position_values.get(t, 0)
        if pos_val <= 0:
            continue
        tk = yf.Ticker(t)
        spot = _latest_spot(tk)
        if spot is None:
            continue
        try:
            expiries = tk.options
        except Exception:
            continue
        expiry, _ = _nearest_expiry(expiries)
        if not expiry:
            continue
        try:
            puts = tk.option_chain(expiry).puts
        except Exception:
            continue
        if (not isinstance(puts, pd.DataFrame)
                or not {"strike", "ask", "bid"}.issubset(puts.columns)):
            continue
        puts = puts.loc[:, ["strike", "ask", "bid"]].apply(
            pd.to_numeric, errors="coerce"
        )
        puts = puts[
            puts["strike"].map(isfinite)
            & puts["ask"].map(isfinite)
            & puts["bid"].map(isfinite)
            & (puts[["strike", "ask", "bid"]] > 0).all(axis=1)
        ]
        chain = puts.groupby("strike").agg(ask=("ask", "min"), bid=("bid", "max"))
        available_strikes = chain.index.tolist()
        long_candidates = [strike for strike in available_strikes if strike < spot]
        if not long_candidates:
            continue
        long_target = spot * 0.95
        long_k = min(long_candidates, key=lambda strike: (abs(strike - long_target), strike))
        selected_spreads = set()

        for w in widths:
            short_target = long_k * (1 - w)
            short_candidates = [strike for strike in available_strikes if strike < long_k]
            if not short_candidates:
                continue
            short_k = min(short_candidates,
                          key=lambda strike: (abs(strike - short_target), strike))
            if (long_k, short_k) in selected_spreads:
                continue
            selected_spreads.add((long_k, short_k))
            debit = chain.loc[long_k, "ask"] - chain.loc[short_k, "bid"]
            if debit <= 0:
                continue
            max_profit = (long_k - short_k) - debit
            if max_profit <= 0:
                continue
            contracts = max(int(pos_val // (long_k * 100)), 1)
            rows.append({
                "ticker": t, "expiry": expiry,
                "spread": f"{long_k:.0f}/{short_k:.0f}P",
                "width_pct": round((long_k - short_k) / long_k, 4),
                "debit": round(debit, 2),
                "max_gain_ps": round(max_profit, 2),
                "roi_on_debit": round(max_profit / debit, 2),
                "total_cost": round(debit * 100 * contracts, 2),
                "contracts": contracts,
                "protection_if_below_short_k": f"{max_profit / spot:.1%}"})
    return pd.DataFrame(rows)


def print_spread_report(df: pd.DataFrame):
    print("\n📉 PUT SPREAD BUILDER (bear verticals)")
    if df.empty:
        print("   No valid spreads found.")
        return
    print(df.to_string(index=False))
    print("\n   Cheaper than naked puts; protection capped at spread width.")
