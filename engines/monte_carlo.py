"""Monte Carlo under geometric Brownian motion.

European options are priced from terminal prices alone. American options use
Longstaff-Schwartz: simulate whole paths, then walk backwards and, at each date,
regress the discounted future cash flow on the current price (in-the-money paths
only) to estimate the value of holding on. Exercise wherever the payoff beats it.
The regression includes the European value of the remaining option, which is
also used as a floor on the continuation value; that removes most of the low
bias plain LSM picks up from exercising too early on noisy regressions.

Both modes use antithetic variates (each draw z is paired with -z) to cut variance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .black_scholes import bs_price_vec
from .model import ModelInputs


@dataclass(frozen=True)
class MCResult:
    price: float
    std_error: float
    n_paths: int

    @property
    def ci95(self) -> tuple[float, float]:
        half_width = 1.96 * self.std_error
        return self.price - half_width, self.price + half_width


def _payoff(prices: np.ndarray, K: float, is_call: bool) -> np.ndarray:
    return np.maximum(prices - K, 0.0) if is_call else np.maximum(K - prices, 0.0)


def _summarize(discounted: np.ndarray) -> MCResult:
    # antithetic pairs aren't independent, so the error comes from the pair averages
    half = len(discounted) // 2
    pair_means = (discounted[:half] + discounted[half:]) / 2
    return MCResult(
        price=float(discounted.mean()),
        std_error=float(pair_means.std(ddof=1) / math.sqrt(half)),
        n_paths=len(discounted),
    )


def price(
    inputs: ModelInputs,
    n_paths: int = 100_000,
    seed: Optional[int] = None,
    american: bool = False,
    n_steps: int = 50,
) -> MCResult:
    S, K, T = inputs.S, inputs.K, inputs.T
    r, sigma, q = inputs.r, inputs.sigma, inputs.q
    is_call = inputs.is_call

    if T <= 0:
        intrinsic = max(S - K, 0.0) if is_call else max(K - S, 0.0)
        return MCResult(price=intrinsic, std_error=0.0, n_paths=0)

    rng = np.random.default_rng(seed)
    if not american:
        z = rng.standard_normal(n_paths // 2)
        z = np.concatenate([z, -z])
        ST = S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * math.sqrt(T) * z)
        return _summarize(math.exp(-r * T) * _payoff(ST, K, is_call))

    return _longstaff_schwartz(inputs, n_paths, rng, n_steps)


def _longstaff_schwartz(
    inputs: ModelInputs, n_paths: int, rng: np.random.Generator, n_steps: int
) -> MCResult:
    S, K, T = inputs.S, inputs.K, inputs.T
    r, sigma, q = inputs.r, inputs.sigma, inputs.q
    is_call = inputs.is_call
    dt = T / n_steps
    disc = math.exp(-r * dt)

    # paths[:, t] is the price at time (t + 1) * dt; built in place to save memory
    z = rng.standard_normal((n_paths // 2, n_steps))
    paths = np.concatenate([z, -z])
    del z
    paths *= sigma * math.sqrt(dt)
    paths += (r - q - 0.5 * sigma**2) * dt
    np.cumsum(paths, axis=1, out=paths)
    np.exp(paths, out=paths)
    paths *= S

    # cash flow each path receives, valued at the date currently being considered
    cash = _payoff(paths[:, -1], K, is_call)

    for t in range(n_steps - 2, -1, -1):
        cash *= disc
        spot_t = paths[:, t]
        exercise = _payoff(spot_t, K, is_call)
        itm = np.flatnonzero(exercise > 0)
        if len(itm) < 10:
            continue  # too few points to fit a continuation value

        # Holding is worth at least the European option on the remaining life, so
        # never exercise below that. It also goes in the regression: the quadratic
        # then only has to fit the (small) early-exercise premium on top of it.
        x = spot_t[itm] / K  # scaled by K to keep the regression well conditioned
        european = bs_price_vec(spot_t[itm], K, T - (t + 1) * dt, r, sigma, q, is_call)
        basis = np.column_stack([np.ones_like(x), x, x * x, european])
        (a, b, c, e), *_ = np.linalg.lstsq(basis, cash[itm], rcond=None)
        continuation = np.maximum(a + b * x + c * x * x + e * european, european)

        exercise_now = itm[exercise[itm] > continuation]
        cash[exercise_now] = exercise[exercise_now]

    cash *= disc  # first exercise date (dt) back to today

    result = _summarize(cash)
    intrinsic_now = max(S - K, 0.0) if is_call else max(K - S, 0.0)
    if intrinsic_now > result.price:
        # exercising immediately beats every simulated strategy
        return MCResult(price=intrinsic_now, std_error=0.0, n_paths=result.n_paths)
    return result
