import math
from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import get_inputs
from data.yahoo import get_expiries, get_options_chain, get_spot
from engines import binomial, black_scholes, greeks, monte_carlo

st.set_page_config(page_title="Options Pricer", layout="wide", page_icon="📈")

SIGMA_NOTES = {
    "mid": (
        st.info,
        "Yahoo's quoted IV for this strike looks like a placeholder, so sigma is "
        "backed out of the bid/ask mid instead.",
    ),
    "lastPrice": (
        st.info,
        "No live bid/ask on this chain, so sigma is backed out of the last traded "
        "price instead of Yahoo's (untrustworthy) quoted IV.",
    ),
    "historical": (
        st.warning,
        "No usable bid/ask or last trade for this strike, so sigma falls back to "
        "trailing one-year historical volatility.",
    ),
}


@st.cache_data(ttl=3600, show_spinner=False)
def cached_spot(ticker):
    return get_spot(ticker)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_expiries(ticker):
    return get_expiries(ticker)


@st.cache_data(ttl=3600, show_spinner=False)
def cached_chain(ticker, expiry, option_type):
    return get_options_chain(ticker, expiry, option_type)


@st.cache_data(ttl=300, show_spinner=False)
def cached_inputs(ticker, expiry, strike, option_type):
    return get_inputs(ticker, expiry, strike, option_type)


@st.cache_data(show_spinner=False)
def convergence(inputs, american):
    steps = list(range(10, 401, 10))
    return steps, [binomial.price(inputs, n, american=american) for n in steps]


def money(x):
    return f"${x:,.4f}" if x is not None else "n/a"


def vs_market(model_price, market_mid):
    if market_mid is None:
        return None
    return f"{model_price - market_mid:+,.4f} vs mid"


st.title("Options Pricer")
st.caption(
    "CRR binomial tree, Monte Carlo (Longstaff-Schwartz for American exercise) and "
    "Black-Scholes, on live Yahoo Finance and FRED data"
)

with st.sidebar:
    st.header("Contract")
    ticker = st.text_input("Ticker", "AAPL").strip().upper()

    try:
        spot = cached_spot(ticker)
        expiries = cached_expiries(ticker)
    except Exception as e:
        st.error(f"couldn't load {ticker}: {e}")
        st.stop()

    if not expiries or not math.isfinite(spot):
        st.error(f"no options chain found for {ticker}")
        st.stop()

    st.metric("Spot", f"${spot:,.2f}")
    # default to roughly a month out rather than the nearest (often 0-1 day) expiry
    month_out = (date.today() + timedelta(days=28)).isoformat()
    default_expiry = next((i for i, e in enumerate(expiries) if e >= month_out), 0)
    expiry = st.selectbox("Expiry", expiries, index=default_expiry)
    option_type = st.radio("Type", ["call", "put"], horizontal=True)

    try:
        chain = cached_chain(ticker, expiry, option_type)
    except Exception as e:
        st.error(f"couldn't load the {ticker} {expiry} chain: {e}")
        st.stop()
    strikes = sorted(chain["strike"].unique().tolist())
    if not strikes:
        st.error(f"no {option_type} strikes found for {ticker} {expiry}")
        st.stop()
    atm_idx = min(range(len(strikes)), key=lambda i: abs(strikes[i] - spot))
    strike = st.selectbox("Strike", strikes, index=atm_idx, format_func=lambda x: f"${x:,.2f}")

    american = st.toggle("American exercise", value=True)

    with st.expander("Engine settings"):
        n_steps = st.slider("Binomial steps", 50, 1000, 300, 50)
        n_paths = st.slider("Monte Carlo paths", 10_000, 500_000, 100_000, 10_000)
        seed = int(st.number_input("Monte Carlo seed", value=42, step=1))

try:
    inputs = cached_inputs(ticker, expiry, strike, option_type)
except Exception as e:
    st.error(f"couldn't build model inputs: {e}")
    st.stop()

row = chain.loc[chain["strike"] == strike]
market_mid = None
if not row.empty:
    bid, ask = float(row["bid"].iloc[0]), float(row["ask"].iloc[0])
    if bid > 0 and ask > 0:
        market_mid = (bid + ask) / 2

style = "American" if american else "European"
try:
    tree_price = binomial.price(inputs, n_steps=n_steps, american=american)
    tree_european = tree_price if not american else binomial.price(inputs, n_steps, american=False)
    mc = monte_carlo.price(inputs, n_paths=n_paths, seed=seed, american=american)
    bs_price = black_scholes.price(inputs)
    tree_greeks = greeks.compute(inputs, n_steps=n_steps, american=american)
    bs_greeks = black_scholes.greeks(inputs)
except ValueError as e:
    st.error(f"pricing failed: {e}")
    st.stop()

has_quote = (chain["bid"] > 0) & (chain["ask"] > 0)
chain_is_stale = not has_quote.any()

tab_price, tab_greeks, tab_chain, tab_charts = st.tabs(["Pricing", "Greeks", "Chain", "Charts"])

with tab_price:
    st.subheader(f"{ticker} {expiry} ${strike:,.2f} {option_type} · {style}")

    if inputs.r_source == "fallback":
        st.warning(
            "Couldn't get a risk-free rate from FRED, so r falls back to 0%, which will "
            "skew prices. Set FRED_API_KEY in .env when running locally, or in the "
            "app's Secrets when deployed on Streamlit Community Cloud.",
            icon="⚠️",
        )
    if inputs.sigma_source in SIGMA_NOTES:
        show, message = SIGMA_NOTES[inputs.sigma_source]
        show(message)

    st.write("#### Inputs")
    c = st.columns(6)
    c[0].metric("Spot (S)", f"${inputs.S:,.2f}")
    c[1].metric("Strike (K)", f"${inputs.K:,.2f}")
    c[2].metric("Time (T)", f"{inputs.T:.4f} yr", help="trading years: trading days left / 252")
    c[3].metric("Rate (r)", f"{inputs.r:.2%}", help=f"source: {inputs.r_source}")
    c[4].metric("Vol (σ)", f"{inputs.sigma:.2%}", help=f"source: {inputs.sigma_source}")
    c[5].metric("Div yield (q)", f"{inputs.q:.2%}", help="trailing 12-month dividends / spot")

    st.write("#### Model prices")
    p = st.columns(4)
    p[0].metric(
        f"Binomial ({style})",
        money(tree_price),
        vs_market(tree_price, market_mid),
        delta_color="off",
        help=f"CRR tree with {n_steps} steps",
    )
    p[1].metric(
        f"Monte Carlo ({style})",
        money(mc.price),
        vs_market(mc.price, market_mid),
        delta_color="off",
        help=f"{mc.n_paths:,} antithetic paths"
        + ("; Longstaff-Schwartz with 50 exercise dates" if american else ""),
    )
    p[2].metric(
        "Black-Scholes (European)",
        money(bs_price),
        vs_market(bs_price, market_mid),
        delta_color="off",
        help="closed form; the benchmark the numerical engines are tested against",
    )
    p[3].metric("Market mid", money(market_mid), help="(bid + ask) / 2")

    lo, hi = mc.ci95
    notes = [f"**Monte Carlo 95% CI:** \\${lo:,.4f} to \\${hi:,.4f}"]
    if american:
        notes.append(f"**Early exercise premium:** \\${tree_price - tree_european:,.4f}")
    st.markdown(" · ".join(notes))

with tab_greeks:
    st.write("#### Greeks")
    st.caption(
        f"Greeks from the {style} binomial tree: delta and gamma are read off the tree's "
        "first nodes, while vega, theta and rho bump one input and re-price. "
        "Black-Scholes values are exact for European options, so for an American option "
        "the gap between the two shows what early exercise is worth."
    )
    g = st.columns(5)
    g[0].metric("Delta", f"{tree_greeks.delta:.4f}", help="$ change per $1 move in spot")
    g[1].metric("Gamma", f"{tree_greeks.gamma:.4f}", help="change in delta per $1 move in spot")
    g[2].metric("Vega", f"{tree_greeks.vega:.4f}", help="$ change per 1 vol point")
    g[3].metric("Theta", f"{tree_greeks.theta:.4f}", help="$ change per trading day")
    g[4].metric("Rho", f"{tree_greeks.rho:.4f}", help="$ change per 1% move in rates")

    names = ["delta", "gamma", "vega", "theta", "rho"]
    st.dataframe(
        pd.DataFrame(
            {
                "Greek": [n.capitalize() for n in names],
                "Unit": ["per $1", "per $1", "per vol pt", "per day", "per 1% rate"],
                f"Binomial ({style})": [getattr(tree_greeks, n) for n in names],
                "Black-Scholes (European)": [getattr(bs_greeks, n) for n in names],
            }
        ),
        hide_index=True,
        column_config={
            c: st.column_config.NumberColumn(format="%.5f")
            for c in (f"Binomial ({style})", "Black-Scholes (European)")
        },
    )

with tab_chain:
    st.write(f"#### {ticker} {expiry} {option_type}s")
    if chain_is_stale:
        st.warning("No live bid/ask for this expiry, so impliedVolatility below is unreliable.")
    cols = ["strike", "bid", "ask", "lastPrice", "impliedVolatility", "volume", "openInterest"]
    st.dataframe(
        chain[[c for c in cols if c in chain.columns]],
        hide_index=True,
        column_config={"impliedVolatility": st.column_config.NumberColumn(format="percent")},
    )

with tab_charts:
    left, right = st.columns(2)

    with left:
        if chain_is_stale:
            st.warning(
                "No live bid/ask for this expiry, so this smile is built from Yahoo "
                "placeholder values, not real market data."
            )
        # strikes far from spot trade rarely and Yahoo's IV there is mostly noise
        near = chain["strike"].between(0.7 * spot, 1.3 * spot)
        live = chain[has_quote & near & (chain["impliedVolatility"] > 0.01)]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(x=live["strike"], y=live["impliedVolatility"], mode="lines+markers", name="Yahoo IV")
        )
        fig.add_vline(x=spot, line_dash="dot", annotation_text="spot")
        fig.add_trace(
            go.Scatter(
                x=[strike], y=[inputs.sigma], mode="markers", name="σ used",
                marker=dict(size=12, symbol="diamond"),
            )
        )
        fig.update_layout(
            title="Volatility smile",
            xaxis_title="Strike",
            yaxis=dict(title="Implied volatility", tickformat=".0%"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig)

    with right:
        steps, prices = convergence(inputs, american)
        # frame the tree's path, the benchmark and the whole MC interval
        y_lo, y_hi = min(min(prices), bs_price, lo), max(max(prices), bs_price, hi)
        pad = 0.1 * (y_hi - y_lo) or 0.01
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=steps, y=prices, mode="lines", name=f"Binomial ({style})"))
        fig.add_hline(y=bs_price, line_dash="dash", annotation_text="Black-Scholes (European)")
        fig.add_hrect(
            y0=lo, y1=hi, fillcolor="royalblue", opacity=0.12, line_width=0, layer="below",
            annotation_text=f"Monte Carlo ({style}) 95% CI", annotation_position="bottom right",
        )
        fig.update_layout(
            title="Binomial convergence",
            xaxis_title="Tree steps",
            yaxis=dict(title="Price", tickprefix="$", range=[y_lo - pad, y_hi + pad]),
            showlegend=False,
        )
        st.plotly_chart(fig)
