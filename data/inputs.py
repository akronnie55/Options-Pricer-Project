"""Turns raw market data into clean ModelInputs: spot, strike, time to expiry,
risk-free rate, dividend yield and volatility, with every fallback labelled."""

from __future__ import annotations

import math
from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from engines.black_scholes import implied_vol
from engines.model import TRADING_DAYS_PER_YEAR, ModelInputs

from . import fred, yahoo

MARKET_TZ = ZoneInfo("America/New_York")
MARKET_OPEN = time(9, 30)
MARKET_CLOSE = time(16, 0)
# Below this a vol is treated as a data placeholder (Yahoo reports ~0 IV for many
# deep ITM strikes), and it also keeps the binomial tree's probabilities valid.
MIN_SIGMA = 0.01


def _same_day_fraction(now: datetime) -> float:
    """Fraction of today's trading session still remaining, for 0DTE expiries."""
    close = datetime.combine(now.date(), MARKET_CLOSE, tzinfo=now.tzinfo)
    open_ = datetime.combine(now.date(), MARKET_OPEN, tzinfo=now.tzinfo)
    if now >= close:
        return 0.0
    session_start = max(now, open_)
    return (close - session_start) / (close - open_)


def _trading_days_to_expiry(expiry: str) -> float:
    expiry_dt = datetime.strptime(expiry, "%Y-%m-%d").date()
    now = datetime.now(MARKET_TZ)
    today = now.date()

    if expiry_dt < today:
        return 0.0
    if expiry_dt == today:
        return _same_day_fraction(now) / TRADING_DAYS_PER_YEAR

    # full sessions after today through expiry, plus whatever's left of today's
    full_days = len(pd.bdate_range(today + timedelta(days=1), expiry_dt))
    today_frac = _same_day_fraction(now) if today.weekday() < 5 else 0.0
    return (full_days + today_frac) / TRADING_DAYS_PER_YEAR


def _trailing_dividend_yield(ticker: str, spot: float) -> float:
    divs = yahoo.get_dividends(ticker)
    if divs.empty:
        return 0.0
    cutoff = pd.Timestamp.now(tz=divs.index.tz) - pd.Timedelta(days=365)
    trailing = divs[divs.index >= cutoff].sum()
    return float(trailing / spot)


def _historical_volatility(ticker: str) -> float:
    """Annualized close-to-close volatility, used when Yahoo's quoted
    impliedVolatility can't be trusted (no live bid/ask on the chain)."""
    hist = yahoo.get_price_history(ticker)
    log_returns = np.log(hist["Close"] / hist["Close"].shift(1)).dropna()
    return float(log_returns.std() * np.sqrt(TRADING_DAYS_PER_YEAR))


def get_inputs(
    ticker: str,
    expiry: str,
    strike: float,
    option_type: str = "call",
) -> ModelInputs:
    if option_type not in ("call", "put"):
        raise ValueError(f"option_type must be 'call' or 'put', got {option_type!r}")

    spot = yahoo.get_spot(ticker)
    chain = yahoo.get_options_chain(ticker, expiry, option_type)

    row = chain.loc[chain["strike"] == strike]
    if row.empty:
        nearest = chain.iloc[(chain["strike"] - strike).abs().argsort()[:5]]
        raise ValueError(
            f"strike {strike} not found for {ticker} {expiry}. "
            f"nearest: {nearest['strike'].tolist()}"
        )

    T = _trading_days_to_expiry(expiry)
    r_source = "fred"
    if T > 0:
        try:
            r = fred.get_treasury_yield(T)
        except Exception:
            r = 0.0
            r_source = "fallback"
    else:
        r = 0.0
        r_source = "fallback"
    q = _trailing_dividend_yield(ticker, spot)

    bid = float(row["bid"].iloc[0])
    ask = float(row["ask"].iloc[0])
    last_price = float(row["lastPrice"].iloc[0])
    quoted_iv = float(row["impliedVolatility"].iloc[0])
    has_quote = bid > 0 and ask > 0

    sigma, sigma_source = None, None
    if has_quote and math.isfinite(quoted_iv) and quoted_iv >= MIN_SIGMA:
        sigma, sigma_source = quoted_iv, "quoted"
    elif T > 0:
        # Either there's no live bid/ask (so Yahoo's impliedVolatility is computed off
        # a stale/zero price), or Yahoo's IV is a placeholder. Fall back to inverting
        # Black-Scholes against the best real price we have instead. (This is a
        # European inversion of what may be an American price; close enough unless
        # early exercise is worth a lot, in which case it returns None and we fall
        # through to historical vol.)
        target, source = ((bid + ask) / 2, "mid") if has_quote else (last_price, "lastPrice")
        if target > 0:
            iv = implied_vol(spot, strike, T, r, q, option_type == "call", target)
            if iv is not None and iv >= MIN_SIGMA:
                sigma, sigma_source = iv, source

    if sigma is None:
        sigma = _historical_volatility(ticker)
        sigma_source = "historical"
    if not math.isfinite(sigma):
        raise ValueError(f"couldn't determine a volatility for {ticker} {expiry} {strike}")

    return ModelInputs(
        S=spot,
        K=strike,
        T=T,
        r=r,
        r_source=r_source,
        sigma=sigma,
        sigma_source=sigma_source,
        q=q,
        option_type=option_type,
        ticker=ticker,
        expiry=expiry,
    )