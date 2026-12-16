import math

import pytest

from engines import black_scholes as bs
from tests.conftest import make_inputs


def test_matches_textbook_value():
    # Hull, Options, Futures and Other Derivatives, Example 15.6:
    # S=42, K=40, r=10%, sigma=20%, T=0.5 -> call 4.76, put 0.81
    assert bs.bs_price(42, 40, 0.5, 0.10, 0.20, 0.0, True) == pytest.approx(4.76, abs=0.005)
    assert bs.bs_price(42, 40, 0.5, 0.10, 0.20, 0.0, False) == pytest.approx(0.81, abs=0.005)


@pytest.mark.parametrize("K", [80.0, 100.0, 120.0])
def test_put_call_parity(K):
    call = bs.price(make_inputs(K=K))
    put = bs.price(make_inputs(K=K, option_type="put"))
    i = make_inputs(K=K)
    assert call - put == pytest.approx(i.S * math.exp(-i.q * i.T) - K * math.exp(-i.r * i.T))


def test_expired_option_is_intrinsic():
    assert bs.price(make_inputs(S=110, T=0)) == pytest.approx(10.0)
    assert bs.price(make_inputs(S=110, T=0, option_type="put")) == 0.0


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("K", [85.0, 100.0, 115.0])
def test_analytic_greeks_match_finite_differences(option_type, K):
    from dataclasses import replace

    i = make_inputs(K=K, option_type=option_type)
    g = bs.greeks(i)
    h = 1e-4

    def fd(field, step):
        up = bs.price(replace(i, **{field: getattr(i, field) + step}))
        dn = bs.price(replace(i, **{field: getattr(i, field) - step}))
        return (up - dn) / (2 * step)

    assert g.delta == pytest.approx(fd("S", h), rel=1e-5)
    up, mid, dn = (bs.price(replace(i, S=i.S + s)) for s in (h * 10, 0, -h * 10))
    assert g.gamma == pytest.approx((up - 2 * mid + dn) / (h * 10) ** 2, rel=1e-3)
    assert g.vega == pytest.approx(fd("sigma", h) * 0.01, rel=1e-5)
    assert g.rho == pytest.approx(fd("r", h) * 0.01, rel=1e-5)
    assert g.theta == pytest.approx(-fd("T", h) / 252, rel=1e-5)


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("sigma", [0.05, 0.25, 1.5])
def test_implied_vol_round_trip(option_type, sigma):
    i = make_inputs(sigma=sigma, option_type=option_type, K=95.0)
    target = bs.price(i)
    iv = bs.implied_vol(i.S, i.K, i.T, i.r, i.q, i.is_call, target)
    assert iv == pytest.approx(sigma, abs=1e-6)


def test_implied_vol_rejects_impossible_prices():
    # below intrinsic: no sigma can produce it
    assert bs.implied_vol(120, 100, 0.5, 0.04, 0.0, True, 19.0) is None
    # above the underlying itself: impossible at any vol
    assert bs.implied_vol(100, 100, 0.5, 0.04, 0.0, True, 150.0) is None
    # no time left
    assert bs.implied_vol(100, 100, 0.0, 0.04, 0.0, True, 5.0) is None
