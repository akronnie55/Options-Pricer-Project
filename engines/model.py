from dataclasses import dataclass

# T is measured in trading years: time to expiry counts trading sessions, not
# calendar days, so one day of theta is one trading day.
TRADING_DAYS_PER_YEAR = 252


@dataclass(frozen=True)
class ModelInputs:
    """Everything a pricing engine needs, in model units (rates and vols as decimals)."""

    S: float  # spot price
    K: float  # strike
    T: float  # time to expiry, in trading years
    r: float  # continuously compounded risk-free rate
    r_source: str  # "fred" or "fallback"
    sigma: float  # annualized volatility
    sigma_source: str  # "quoted", "mid", "lastPrice" or "historical"
    q: float  # continuous dividend yield
    option_type: str  # "call" or "put"
    ticker: str = ""
    expiry: str = ""

    @property
    def is_call(self) -> bool:
        return self.option_type == "call"


@dataclass(frozen=True)
class Greeks:
    """Sensitivities in trader units: delta and gamma per $1 of spot, vega per
    1 vol point, theta per trading day, rho per 1% move in rates."""

    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
