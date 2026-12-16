"""Numerical Greeks from the binomial tree, so they work for American options,
where there is no closed form. Delta and gamma come straight off the tree's
first nodes; vega, theta and rho bump one input, re-price, and difference."""

from dataclasses import replace

from . import binomial
from .model import TRADING_DAYS_PER_YEAR, Greeks, ModelInputs

ONE_DAY = 1.0 / TRADING_DAYS_PER_YEAR


def compute(inputs: ModelInputs, n_steps: int = 200, american: bool = True) -> Greeks:
    def reprice(**bumped) -> float:
        return binomial.price(replace(inputs, **bumped), n_steps, american)

    base = binomial.price(inputs, n_steps, american)

    if inputs.T > 0:
        delta, gamma = binomial.delta_gamma(inputs, n_steps, american)
    else:
        itm = inputs.S > inputs.K if inputs.is_call else inputs.S < inputs.K
        delta, gamma = (1.0 if inputs.is_call else -1.0) if itm else 0.0, 0.0

    # per 1 vol point; shrink the bump for low vols so sigma - dv stays positive
    dv = min(0.01, inputs.sigma / 2)
    vega = (reprice(sigma=inputs.sigma + dv) - reprice(sigma=inputs.sigma - dv)) / (2 * dv) * 0.01

    # value lost by letting one trading day pass, everything else held fixed
    # (with a day or less left, that's everything above intrinsic)
    theta = reprice(T=max(inputs.T - ONE_DAY, 0.0)) - base

    # per 1% move in rates
    dr = 0.01
    rho = (reprice(r=inputs.r + dr) - reprice(r=inputs.r - dr)) / 2

    return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)
