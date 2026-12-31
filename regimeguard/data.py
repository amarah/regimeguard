"""Data fetching with local parquet caching to avoid rate limits."""
import hashlib
import json
import os
import time
import tempfile

import numpy as np
import pandas as pd
import yfinance as yf

from .config import CACHE_DIR
from .symbols import normalize_tickers


def _prices_are_valid(frame: pd.DataFrame, tickers: list[str]) -> bool:
    """Return whether every ticker has numeric, finite, positive observations."""
    if (not frame.columns.is_unique
            or not frame.index.is_unique
            or not frame.index.is_monotonic_increasing):
        return False
    for ticker in tickers:
        original = frame[ticker]
        numeric = pd.to_numeric(original, errors="coerce")
        invalid_text = original.notna() & numeric.isna()
        observed = numeric.dropna()
        if (observed.empty or invalid_text.any()
                or not np.isfinite(observed).all() or (observed <= 0).any()):
            return False
    return True


def _cache_path(tickers: list[str], period: str) -> str:
    """Build a stable filename without ambiguous separators or path input."""
    identity = json.dumps(
        {"schema": 2, "period": period, "tickers": sorted(tickers)},
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
    return os.path.join(CACHE_DIR, f"prices_{digest}.parquet")


def get_prices(tickers: list[str], period: str = "5y") -> pd.DataFrame:
    """Download adjusted closes, cached for 12 hours on disk."""
    if not isinstance(tickers, list) or not tickers:
        raise ValueError("Provide at least one ticker.")
    tickers = normalize_tickers(tickers)
    if not isinstance(period, str) or not period.strip():
        raise ValueError("Period must be a nonempty string.")
    period = period.strip()
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = _cache_path(tickers, period)

    if os.path.exists(path):
        age = time.time() - os.path.getmtime(path)
        if 0 <= age < 12 * 3600:
            try:
                cached = pd.read_parquet(path)
            except (OSError, ValueError):
                cached = pd.DataFrame()
            if (not cached.empty
                    and all(ticker in cached.columns for ticker in tickers)
                    and _prices_are_valid(cached, tickers)):
                return cached.loc[:, tickers].assign(**{
                    ticker: pd.to_numeric(cached[ticker]) for ticker in tickers
                })

    try:
        downloaded = yf.download(
            tickers, period=period, auto_adjust=True, progress=False
        )
    except Exception:
        # Provider exceptions can contain request details and vary by transport.
        # Expose one stable message and leave any existing cache untouched.
        raise ValueError(
            "Price download failed; the existing cache was not changed. Try again later."
        ) from None
    try:
        df = downloaded["Close"]
    except (KeyError, TypeError):
        raise ValueError(
            "No price data returned; the download was not cached. Try again later."
        ) from None
    if isinstance(df, pd.Series):
        df = df.to_frame(tickers[0])
    elif not isinstance(df, pd.DataFrame):
        raise ValueError(
            "No price data returned; the download was not cached. Try again later."
        )
    if df.dropna(how="all").empty:
        raise ValueError("No price data returned; the download was not cached. Try again later.")
    missing = [ticker for ticker in tickers if ticker not in df.columns]
    if missing:
        raise ValueError(
            f"Missing price data for: {', '.join(missing)}; the incomplete download was not cached."
        )
    # Scope both the cache and downstream analysis to the requested portfolio.
    # An unrelated empty column would otherwise discard valid correlation rows.
    # Keep missing rows: removing one makes pct_change treat the next quote's
    # multi-day move as a daily return. Do not invent dates absent from the feed.
    df = df.loc[:, tickers]
    if not _prices_are_valid(df, tickers):
        raise ValueError(
            "Price data must have unique columns, a unique increasing index, and positive "
            "finite values; the invalid download was not cached."
        )
    # Validation accepts numeric text. Return and cache the numeric values,
    # not the original strings that would break pct_change downstream.
    df = df.assign(**{ticker: pd.to_numeric(df[ticker]) for ticker in tickers})
    # Publish only a complete Parquet file. A same-directory replacement is
    # atomic, so readers keep seeing the old cache until serialization succeeds.
    fd, temporary = tempfile.mkstemp(prefix=".prices-", suffix=".parquet", dir=CACHE_DIR)
    os.close(fd)
    try:
        df.to_parquet(temporary)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return df
