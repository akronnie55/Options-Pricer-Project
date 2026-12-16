"""Closed-form Black-Scholes-Merton for European options with a continuous
dividend yield. Used as the analytic benchmark the numerical engines are checked
against, and to back implied volatility out of market prices."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

from .model import TRADING_DAYS_PER_YEAR, Greeks, ModelInputs


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _d1_d2(S: float, K: float, T: float, r: float, sigma: float, q: float) -> tuple[float, float]:
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    return d1, d1 - sigma * math.sqrt(T)


def bs_price(S: float, K: float, T: float, r: float, sigma: float, q: float, is_call: bool) -> float:
    if T <= 0 or sigma <= 0:
        # no time or no uncertainty left: the option is worth its discounted forward payoff
        fwd = S * math.exp(-q * max(T, 0.0)) - K * math.exp(-r * max(T, 0.0))
        return max(fwd, 0.0) if is_call else max(-fwd, 0.0)
    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    if is_call:
        return S * math.exp(-q * T) * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
    return K * math.exp(-r * T) * _norm_cdf(-d2) - S * math.exp(-q * T) * _norm_cdf(-d1)


def bs_price_vec(
    S: np.ndarray, K: float, T: float, r: float, sigma: float, q: float, is_call: bool
) -> np.ndarray:
    """bs_price over an array of spots (T > 0, sigma > 0), for the Monte Carlo engine."""
    sqrt_T = math.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    if is_call:
        return S * math.exp(-q * T) * ndtr(d1) - K * math.exp(-r * T) * ndtr(d2)
    return K * math.exp(-r * T) * ndtr(-d2) - S * math.exp(-q * T) * ndtr(-d1)


def price(inputs: ModelInputs) -> float:
    i = inputs
    return bs_price(i.S, i.K, i.T, i.r, i.sigma, i.q, i.is_call)


def greeks(inputs: ModelInputs) -> Greeks:
    """Analytic Greeks, in the same units as the numerical ones in engines.greeks."""
    S, K, T, r, sigma, q = inputs.S, inputs.K, inputs.T, inputs.r, inputs.sigma, inputs.q
    if T <= 0:
        itm = (S > K) if inputs.is_call else (S < K)
        sign = 1.0 if inputs.is_call else -1.0
        return Greeks(delta=sign if itm else 0.0, gamma=0.0, vega=0.0, theta=0.0, rho=0.0)

    d1, d2 = _d1_d2(S, K, T, r, sigma, q)
    disc_q, disc_r = math.exp(-q * T), math.exp(-r * T)
    pdf_d1 = _norm_pdf(d1)

    gamma = disc_q * pdf_d1 / (S * sigma * math.sqrt(T))
    vega = S * disc_q * pdf_d1 * math.sqrt(T) * 0.01
    decay = -S * disc_q * pdf_d1 * sigma / (2 * math.sqrt(T))

    if inputs.is_call:
        delta = disc_q * _norm_cdf(d1)
        theta = decay - r * K * disc_r * _norm_cdf(d2) + q * S * disc_q * _norm_cdf(d1)
        rho = K * T * disc_r * _norm_cdf(d2) * 0.01
    else:
        delta = -disc_q * _norm_cdf(-d1)
        theta = decay + r * K * disc_r * _norm_cdf(-d2) - q * S * disc_q * _norm_cdf(-d1)
        rho = -K * T * disc_r * _norm_cdf(-d2) * 0.01

    return Greeks(
        delta=delta,
        gamma=gamma,
        vega=vega,
        theta=theta / TRADING_DAYS_PER_YEAR,
        rho=rho,
    )


def implied_vol(
    S: float, K: float, T: float, r: float, q: float, is_call: bool, target_price: float
) -> float | None:
    """Bisect for the sigma whose Black-Scholes price matches target_price.

    Returns None when no sigma can produce that price: a stale trade below
    intrinsic, an American put's early-exercise value below the zero-vol price,
    or a price implausibly high even at 500% vol."""
    if T <= 0:
        return None
    intrinsic = max(S - K, 0.0) if is_call else max(K - S, 0.0)
    if target_price <= intrinsic + 1e-6:
        return None

    lo, hi = 1e-4, 5.0
    if target_price >= bs_price(S, K, T, r, hi, q, is_call):
        return None
    if target_price <= bs_price(S, K, T, r, lo, q, is_call):
        return None

    # price is monotonic in sigma, so bisection always converges
    for _ in range(100):
        mid = (lo + hi) / 2
        p = bs_price(S, K, T, r, mid, q, is_call)
        if abs(p - target_price) < 1e-8:
            return mid
        if p < target_price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
