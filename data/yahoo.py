import pandas as pd
import yfinance as yf
from .cache import cached


@cached(ttl_seconds=3600)
def get_spot(ticker: str) -> float:
    return float(yf.Ticker(ticker).fast_info["last_price"])


@cached(ttl_seconds=3600)
def get_expiries(ticker: str) -> list[str]:
    return list(yf.Ticker(ticker).options)


@cached(ttl_seconds=3600)
def get_options_chain(ticker: str, expiry: str, option_type: str) -> pd.DataFrame:
    chain = yf.Ticker(ticker).option_chain(expiry)
    return chain.calls if option_type == "call" else chain.puts


@cached(ttl_seconds=86400)
def get_dividends(ticker: str) -> pd.Series:
    return yf.Ticker(ticker).dividends


@cached(ttl_seconds=3600)
def get_price_history(ticker: str, period: str = "1y") -> pd.DataFrame:
    return yf.Ticker(ticker).history(period=period)