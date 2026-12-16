"""Cox-Ross-Rubinstein binomial tree, European or American exercise."""

import math

import numpy as np

from .model import ModelInputs


def _payoff(prices: np.ndarray, K: float, is_call: bool) -> np.ndarray:
    return np.maximum(prices - K, 0.0) if is_call else np.maximum(K - prices, 0.0)


def _roll_back(inputs: ModelInputs, n_steps: int, american: bool):
    """Value the tree back to the root. Returns (layers, S, u, d), where layers[k]
    holds the option values at step k for k = 0, 1, 2 (node j = j down-moves)."""
    S, K, T = inputs.S, inputs.K, inputs.T
    r, sigma, q = inputs.r, inputs.sigma, inputs.q
    is_call = inputs.is_call

    dt = T / n_steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(
            f"binomial tree unstable (p={p:.4f}): sigma={sigma:.4%} is too low "
            f"for {n_steps} steps - increase sigma or the step count"
        )

    # terminal layer: node j has j down-moves
    j = np.arange(n_steps + 1)
    values = _payoff(S * u ** (n_steps - j) * d**j, K, is_call)
    layers = {}

    # roll back one layer at a time; with early exercise, each node is worth the
    # larger of holding (discounted expectation) and exercising right now
    for step in range(n_steps - 1, -1, -1):
        values = disc * (p * values[:-1] + (1.0 - p) * values[1:])
        if american:
            j = np.arange(step + 1)
            values = np.maximum(values, _payoff(S * u ** (step - j) * d**j, K, is_call))
        if step <= 2:
            layers[step] = values
    return layers, S, u, d


def price(inputs: ModelInputs, n_steps: int = 200, american: bool = True) -> float:
    if inputs.T <= 0:
        return float(_payoff(np.array(inputs.S), inputs.K, inputs.is_call))
    layers, *_ = _roll_back(inputs, n_steps, american)
    return float(layers[0][0])


def delta_gamma(inputs: ModelInputs, n_steps: int = 200, american: bool = True):
    """Delta and gamma read off the first two layers of the tree (Hull's method):
    no bumping, so no bump size to tune, and the nodes sit very close to spot."""
    layers, S, u, d = _roll_back(inputs, max(n_steps, 3), american)
    f_u, f_d = layers[1]
    f_uu, f_ud, f_dd = layers[2]
    delta = (f_u - f_d) / (S * u - S * d)
    delta_up = (f_uu - f_ud) / (S * u * u - S)
    delta_dn = (f_ud - f_dd) / (S - S * d * d)
    gamma = (delta_up - delta_dn) / (0.5 * (S * u * u - S * d * d))
    return float(delta), float(gamma)
