# Options Pricer

[![tests](https://github.com/akronnie55/Options-Pricer-Project/actions/workflows/tests.yml/badge.svg)](https://github.com/akronnie55/Options-Pricer-Project/actions/workflows/tests.yml)
[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://options-pricer-kingston-alexander.streamlit.app/)

Prices real stock options three independent ways and puts the results next to
what the option is actually trading for. Pick a ticker, an expiry and a strike;
the app pulls live market data, builds the model inputs, and runs a binomial
tree, a Monte Carlo simulation and the Black-Scholes formula side by side.

**[Try the live app →](https://options-pricer-kingston-alexander.streamlit.app/)**
(if nobody has used it in a while it may take about 30 seconds to wake up)

![Pricing tab](docs/pricing.png)

## What's an option, quickly?

An option is a contract that gives you the right (not the obligation) to buy
(a **call**) or sell (a **put**) a stock at a fixed price (the **strike**)
before a certain date (the **expiry**). What that right is worth today depends
on the current stock price, how much the stock tends to move (volatility), how
long is left, interest rates and dividends. That's the math this project does.

## What it does

1. **Pulls live data**: spot price, dividend history and the full options chain
   from Yahoo Finance, and the Treasury yield curve from the
   [FRED](https://fred.stlouisfed.org/) API, interpolated to the option's maturity.
2. **Builds clean inputs**: time to expiry in trading days (including the part
   of today's session that's left), trailing dividend yield, and a volatility
   it can defend: the market's quoted implied vol when there's a live quote,
   otherwise vol backed out of the bid/ask mid or the last trade, otherwise
   historical vol. Every fallback is labelled in the UI, never silent.
3. **Prices the option three ways**:
   - **Binomial tree (Cox-Ross-Rubinstein)**: steps the stock price forward in
     up/down moves, then works backwards; handles American early exercise.
   - **Monte Carlo**: simulates many price paths with antithetic variates and
     reports a 95% confidence interval. American options use
     **Longstaff-Schwartz** regression to decide when to exercise early.
   - **Black-Scholes**: the closed-form answer for European options, used as
     the benchmark the other two are tested against.
4. **Computes the Greeks** (delta, gamma, vega, theta, rho) on the tree, so
   they work for American options too, and compares them with the analytic
   Black-Scholes Greeks.
5. **Charts** the volatility smile across strikes and the binomial price
   converging as the tree gets finer.

| Greeks | Charts |
| --- | --- |
| ![Greeks tab](docs/greeks.png) | ![Charts tab](docs/charts.png) |

## How do I know the numbers are right?

There's a test suite of about 80 tests (`pytest`, runs in a couple of seconds,
no network needed) that checks the engines against known answers and against
each other. A few of them:

| Check | Expected | This project |
| --- | --- | --- |
| Hull, *Options, Futures and Other Derivatives*, Ex. 15.6 (European call) | 4.76 | Black-Scholes 4.7594, tree 4.7593, Monte Carlo 4.7504 ± 0.011 |
| Longstaff & Schwartz (2001), Table 1 (American put, S=36, K=40) | 4.478 | Longstaff-Schwartz 4.492, tree 4.487 |
| American call, no dividends | equals European | equal to 10 decimal places |
| Put-call parity | C − P = Se^(−qT) − Ke^(−rT) | holds across strikes |
| Monte Carlo vs Black-Scholes | within confidence interval | 8 contracts, all within 4 standard errors |
| Tree Greeks vs analytic Greeks | match | delta ±0.005, gamma/vega/rho within 1-3% |

The data layer is tested with fake Yahoo and FRED responses: each volatility
fallback, the rate fallback, trading-day counting and the disk cache.

## Running it

Needs Python 3.9+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt

cp .env.example .env          # then put your free FRED API key in .env
                              # https://fred.stlouisfed.org/docs/api/api_key.html

streamlit run app.py          # the web app
python main.py                # command-line demo on an AAPL call
pytest                        # the test suite
```

Without a FRED key the app still runs, but uses a 0% risk-free rate and shows a
warning saying so.

## Project layout

```
app.py                  Streamlit web app
main.py                 command-line demo
engines/
  model.py              ModelInputs and Greeks dataclasses
  black_scholes.py      closed form, analytic Greeks, implied vol solver
  binomial.py           CRR tree; delta and gamma read off the tree's first nodes
  monte_carlo.py        European MC and Longstaff-Schwartz for American
  greeks.py             tree Greeks (works for American options)
data/
  yahoo.py              spot, dividends, options chain, price history
  fred.py               Treasury curve, interpolated to the option's maturity
  inputs.py             turns raw data into ModelInputs, with labelled fallbacks
  cache.py              small on-disk cache so reruns don't hit the APIs again
tests/                  engine and data-layer tests (offline)
```

## Design notes

- **Time is measured in trading days** (T = trading days left / 252), and today
  counts only the fraction of the session still open, so same-day and next-day
  expiries get sensible values. Theta is quoted per trading day to match.
- **Yahoo's implied vol is often junk** when the market is closed (bid/ask of 0)
  or for deep in-the-money strikes (IV near 0). Rather than trusting it, the
  code inverts Black-Scholes against the best real price available, and says
  which source it used.
- **Longstaff-Schwartz bias.** Plain LSM exercises too early when its
  regression is noisy, which pulls the price down. This implementation adds the
  European value of the remaining option to the regression and uses it as a
  floor on the value of holding on, which removes most of that bias (tested on
  a one-day call where early exercise should be worth nothing).
- **Gamma from the tree, not by bumping.** A tree's price is slightly jagged in
  spot, so finite-difference gamma depends heavily on the bump size. Reading
  delta and gamma off the tree's first two layers (Hull's method) avoids that.

## Limitations

- Constant volatility (one sigma per contract); no stochastic vol or jumps.
- Dividends are a continuous yield from the trailing 12 months, not discrete
  payments on their actual dates.
- Implied vol is backed out with the European formula, a close approximation
  for American options unless early exercise is worth a lot.
- Yahoo Finance data is free, unofficial and sometimes delayed.

This is a learning and portfolio project, not financial advice.
