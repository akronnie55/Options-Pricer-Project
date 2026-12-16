"""Command-line demo: prices an at-the-money AAPL call with every engine."""

from data import get_inputs
from data.yahoo import get_expiries, get_options_chain, get_spot
from engines import binomial, black_scholes, monte_carlo

TICKER = "AAPL"

spot = get_spot(TICKER)
expiries = get_expiries(TICKER)
if not expiries:
    raise SystemExit(f"no options chain found for {TICKER}")

print(f"{TICKER} spot: ${spot:.2f}")

expiry = expiries[10] if len(expiries) > 10 else expiries[-1]
chain = get_options_chain(TICKER, expiry, "call")
atm_row = chain.iloc[(chain["strike"] - spot).abs().argsort().iloc[0]]
strike = float(atm_row["strike"])
bid, ask = float(atm_row["bid"]), float(atm_row["ask"])
market_mid = (bid + ask) / 2 if bid > 0 and ask > 0 else None

inputs = get_inputs(TICKER, expiry, strike, "call")

print(f"\n{TICKER} {expiry} ${strike:.2f} call")
print(f"  S={inputs.S:.2f}  K={inputs.K:.2f}  T={inputs.T:.4f}")
print(
    f"  r={inputs.r:.2%} ({inputs.r_source})  "
    f"sigma={inputs.sigma:.2%} ({inputs.sigma_source})  q={inputs.q:.2%}"
)

tree_american = binomial.price(inputs, n_steps=500, american=True)
tree_european = binomial.price(inputs, n_steps=500, american=False)
mc_american = monte_carlo.price(inputs, n_paths=100_000, seed=42, american=True)
mc_european = monte_carlo.price(inputs, n_paths=100_000, seed=42)


def with_ci(result):
    return f"${result.price:.4f} +/- ${1.96 * result.std_error:.4f} (95% CI)"


print("\nPrices:")
print(f"  Binomial American    : ${tree_american:.4f}")
print(f"  Monte Carlo American : {with_ci(mc_american)}")
print(f"  Binomial European    : ${tree_european:.4f}")
print(f"  Monte Carlo European : {with_ci(mc_european)}")
print(f"  Black-Scholes        : ${black_scholes.price(inputs):.4f}")
print(f"  Market mid           : {f'${market_mid:.4f}' if market_mid is not None else 'n/a'}")
print(f"\n  Early exercise premium: ${tree_american - tree_european:.4f}")
