"""Data-layer tests. Yahoo and FRED are replaced with fakes, so these run offline."""

from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from data import cache, fred, inputs, yahoo
from engines import black_scholes

SPOT = 100.0
STRIKE = 100.0


def _expiry_in(days: int) -> str:
    return (date.today() + timedelta(days=days)).isoformat()


def _chain(bid, ask, last_price, iv) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "strike": [95.0, STRIKE, 105.0],
            "bid": [0.0, bid, 0.0],
            "ask": [0.0, ask, 0.0],
            "lastPrice": [0.0, last_price, 0.0],
            "impliedVolatility": [0.0, iv, 0.0],
        }
    )


@pytest.fixture
def market(monkeypatch):
    """Fake Yahoo + FRED. Tests tweak `state` to set up the chain they need."""
    state = {"chain": _chain(4.9, 5.1, 5.0, 0.30), "rate": 0.045}

    def fake_rate(T):
        if isinstance(state["rate"], Exception):
            raise state["rate"]
        return state["rate"]

    closes = pd.Series([100.0 * (1.01 if i % 2 else 0.99) for i in range(252)])
    monkeypatch.setattr(yahoo, "get_spot", lambda t: SPOT)
    monkeypatch.setattr(yahoo, "get_options_chain", lambda t, e, o: state["chain"])
    monkeypatch.setattr(yahoo, "get_dividends", lambda t: pd.Series(dtype=float))
    monkeypatch.setattr(yahoo, "get_price_history", lambda t: pd.DataFrame({"Close": closes}))
    monkeypatch.setattr(fred, "get_treasury_yield", fake_rate)
    return state


def test_uses_quoted_iv_when_market_is_live(market):
    i = inputs.get_inputs("TEST", _expiry_in(60), STRIKE, "call")
    assert (i.sigma, i.sigma_source) == (0.30, "quoted")
    assert (i.r, i.r_source) == (0.045, "fred")


def test_backs_out_iv_from_mid_when_quoted_iv_is_placeholder(market):
    market["chain"] = _chain(4.9, 5.1, 5.0, 1e-5)
    i = inputs.get_inputs("TEST", _expiry_in(60), STRIKE, "call")
    assert i.sigma_source == "mid"
    assert black_scholes.price(i) == pytest.approx(5.0, abs=1e-4)


def test_backs_out_iv_from_last_trade_when_no_live_quote(market):
    market["chain"] = _chain(0.0, 0.0, 6.0, 0.0)
    i = inputs.get_inputs("TEST", _expiry_in(60), STRIKE, "call")
    assert i.sigma_source == "lastPrice"
    assert black_scholes.price(i) == pytest.approx(6.0, abs=1e-4)


def test_falls_back_to_historical_vol_when_no_usable_price(market):
    market["chain"] = _chain(0.0, 0.0, 0.0, 0.0)
    i = inputs.get_inputs("TEST", _expiry_in(60), STRIKE, "call")
    assert i.sigma_source == "historical"
    assert 0.1 < i.sigma < 1.0


def test_rate_falls_back_to_zero_and_says_so(market):
    market["rate"] = RuntimeError("FRED_API_KEY not set")
    i = inputs.get_inputs("TEST", _expiry_in(60), STRIKE, "call")
    assert (i.r, i.r_source) == (0.0, "fallback")


def test_unknown_strike_lists_nearest(market):
    with pytest.raises(ValueError, match="nearest"):
        inputs.get_inputs("TEST", _expiry_in(60), 101.0, "call")


def test_rejects_bad_option_type(market):
    with pytest.raises(ValueError, match="option_type"):
        inputs.get_inputs("TEST", _expiry_in(60), STRIKE, "straddle")


# ---- time to expiry ----------------------------------------------------------


def _ny(hour, minute=0):
    return datetime(2026, 12, 15, hour, minute, tzinfo=inputs.MARKET_TZ)


@pytest.mark.parametrize(
    "now, expected",
    [(_ny(8), 1.0), (_ny(9, 30), 1.0), (_ny(12, 45), 0.5), (_ny(16), 0.0), (_ny(18), 0.0)],
)
def test_same_day_fraction(now, expected):
    assert inputs._same_day_fraction(now) == pytest.approx(expected)


def test_expired_contract_has_zero_time():
    assert inputs._trading_days_to_expiry("2000-01-21") == 0.0


def test_time_counts_trading_days_not_calendar_days():
    T = inputs._trading_days_to_expiry(_expiry_in(28))
    # four weeks out is 19-21 sessions, depending on today and time of day
    assert 19 / 252 <= T <= 21 / 252


# ---- FRED curve interpolation ------------------------------------------------


def test_treasury_curve_interpolates_between_tenors(monkeypatch):
    curve = {"DGS1MO": 0.050, "DGS3MO": 0.048, "DGS1": 0.040, "DGS30": 0.045}
    monkeypatch.setattr(fred, "_fetch_latest_yield", lambda sid: curve[sid])
    assert fred.get_treasury_yield(1 / 12) == 0.050
    assert fred.get_treasury_yield(2 / 12) == pytest.approx(0.049)  # halfway 1M-3M
    assert fred.get_treasury_yield(0.01) == 0.050  # clamps below the short end
    assert fred.get_treasury_yield(40) == 0.045  # clamps beyond the long end


# ---- disk cache --------------------------------------------------------------


def test_cache_reuses_results_until_ttl_expires(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
    calls = []

    @cache.cached(ttl_seconds=60)
    def fetch(x):
        calls.append(x)
        return x * 2

    assert fetch(2) == 4 and fetch(2) == 4
    assert calls == [2]  # second call came from disk
    assert fetch(3) == 6 and calls == [2, 3]  # different args, different entry

    @cache.cached(ttl_seconds=0)
    def always_fresh(x):
        calls.append(x)
        return x

    always_fresh(9)
    always_fresh(9)
    assert calls.count(9) == 2


def test_cache_recovers_from_corrupt_file(monkeypatch, tmp_path):
    monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)

    @cache.cached(ttl_seconds=60)
    def fetch():
        return "fresh"

    fetch()
    for f in tmp_path.glob("*.pkl"):
        f.write_bytes(b"not a pickle")
    assert fetch() == "fresh"
