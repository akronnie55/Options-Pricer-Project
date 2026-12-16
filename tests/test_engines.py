import pytest

from engines import binomial, black_scholes, greeks, monte_carlo
from tests.conftest import make_inputs

CASES = [
    dict(K=100.0),
    dict(K=85.0, sigma=0.40),
    dict(K=120.0, T=1.5, q=0.0),
    dict(K=100.0, T=0.02, sigma=0.15),  # about 5 trading days
]


# ---- binomial ----------------------------------------------------------------


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("case", CASES)
def test_binomial_european_converges_to_black_scholes(case, option_type):
    i = make_inputs(option_type=option_type, **case)
    assert binomial.price(i, n_steps=1000, american=False) == pytest.approx(
        black_scholes.price(i), abs=0.01
    )


def test_binomial_error_shrinks_with_more_steps(atm_put):
    exact = black_scholes.price(atm_put)
    errors = [abs(binomial.price(atm_put, n, american=False) - exact) for n in (50, 200, 800)]
    assert errors[0] > errors[1] > errors[2]


def test_american_call_without_dividends_equals_european():
    # never optimal to exercise a call early on a non-dividend stock
    i = make_inputs(q=0.0)
    assert binomial.price(i, 500, american=True) == pytest.approx(
        binomial.price(i, 500, american=False), abs=1e-10
    )


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_american_is_worth_at_least_european(option_type):
    i = make_inputs(option_type=option_type, q=0.03, K=110.0)
    assert binomial.price(i, 300, american=True) >= binomial.price(i, 300, american=False)


def test_deep_itm_american_put_has_early_exercise_premium():
    i = make_inputs(option_type="put", S=60.0, K=100.0, r=0.05, q=0.0)
    american = binomial.price(i, 500, american=True)
    assert american == pytest.approx(40.0, abs=0.01)  # exercise right away
    assert american - binomial.price(i, 500, american=False) > 1.0


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_expired_option_is_intrinsic(option_type):
    i = make_inputs(S=105.0, T=0.0, option_type=option_type)
    expected = 5.0 if option_type == "call" else 0.0
    assert binomial.price(i) == expected
    assert monte_carlo.price(i).price == expected


def test_binomial_rejects_unstable_tree():
    # sigma far too low for the drift: up-probability leaves (0, 1)
    with pytest.raises(ValueError, match="unstable"):
        binomial.price(make_inputs(sigma=0.001, r=0.10, q=0.0), n_steps=10)


# ---- Monte Carlo -------------------------------------------------------------


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("case", CASES)
def test_monte_carlo_european_within_confidence_interval(case, option_type):
    i = make_inputs(option_type=option_type, **case)
    mc = monte_carlo.price(i, n_paths=200_000, seed=7)
    exact = black_scholes.price(i)
    # 4 standard errors: a fixed seed should essentially never fail this
    assert abs(mc.price - exact) < 4 * mc.std_error
    assert mc.ci95[0] < mc.price < mc.ci95[1]


def test_monte_carlo_is_reproducible_with_seed(atm_call):
    a = monte_carlo.price(atm_call, n_paths=10_000, seed=123)
    b = monte_carlo.price(atm_call, n_paths=10_000, seed=123)
    assert a == b


def test_monte_carlo_error_shrinks_with_more_paths(atm_call):
    small = monte_carlo.price(atm_call, n_paths=10_000, seed=1).std_error
    large = monte_carlo.price(atm_call, n_paths=160_000, seed=1).std_error
    assert large == pytest.approx(small / 4, rel=0.1)  # error ~ 1/sqrt(n)


@pytest.mark.parametrize(
    "case",
    [
        dict(option_type="put", K=100.0, r=0.06, q=0.0),
        dict(option_type="put", K=110.0, r=0.05, q=0.0, T=1.0),
        dict(option_type="call", K=95.0, r=0.02, q=0.06, T=1.0),
    ],
)
def test_longstaff_schwartz_matches_american_binomial(case):
    i = make_inputs(**case)
    tree = binomial.price(i, n_steps=1000, american=True)
    lsm = monte_carlo.price(i, n_paths=100_000, seed=11, american=True, n_steps=50)
    # LSM exercises at 50 dates with an approximate rule, so it sits slightly below
    # the tree; within 1% is the expected accuracy for this setup
    assert lsm.price == pytest.approx(tree, rel=0.01)
    assert lsm.price > black_scholes.price(i) - 3 * lsm.std_error


def test_longstaff_schwartz_reproduces_paper_benchmark():
    # Longstaff & Schwartz (2001), Table 1: S=36, K=40, r=6%, sigma=20%, T=1.
    # Finite-difference American value 4.478.
    i = make_inputs(S=36.0, K=40.0, r=0.06, sigma=0.20, T=1.0, q=0.0, option_type="put")
    assert monte_carlo.price(i, n_paths=100_000, seed=5, american=True).price == pytest.approx(
        4.478, abs=0.02
    )


def test_longstaff_schwartz_does_not_exercise_calls_too_early():
    # one day left, tiny dividend: early exercise is worthless, so LSM should
    # land on the European price rather than below it
    i = make_inputs(S=327.68, K=327.5, T=1 / 252, r=0.043, sigma=0.34, q=0.0033)
    lsm = monte_carlo.price(i, n_paths=100_000, seed=42, american=True)
    assert abs(lsm.price - black_scholes.price(i)) < 3 * lsm.std_error


def test_longstaff_schwartz_deep_itm_put_exercises_now():
    i = make_inputs(option_type="put", S=50.0, K=100.0, r=0.05, q=0.0)
    assert monte_carlo.price(i, n_paths=20_000, seed=3, american=True).price == pytest.approx(
        50.0, abs=0.01
    )


# ---- Greeks ------------------------------------------------------------------


@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize(
    "case",
    [dict(K=90.0), dict(K=100.0), dict(K=110.0), dict(K=100.0, T=10 / 252, sigma=0.35)],
)
def test_tree_greeks_match_analytic_for_european(option_type, case):
    i = make_inputs(option_type=option_type, **case)
    tree = greeks.compute(i, n_steps=400, american=False)
    exact = black_scholes.greeks(i)
    assert tree.delta == pytest.approx(exact.delta, abs=0.005)
    assert tree.gamma == pytest.approx(exact.gamma, rel=0.03)
    assert tree.vega == pytest.approx(exact.vega, rel=0.01)
    assert tree.theta == pytest.approx(exact.theta, rel=0.05)
    assert tree.rho == pytest.approx(exact.rho, rel=0.01)


def test_theta_on_last_day_is_loss_of_time_value():
    i = make_inputs(T=0.5 / 252)
    g = greeks.compute(i, n_steps=200, american=False)
    assert g.theta == pytest.approx(-binomial.price(i, 200, american=False), abs=1e-9)


def test_greek_signs(atm_call, atm_put):
    c = greeks.compute(atm_call, 200, american=True)
    p = greeks.compute(atm_put, 200, american=True)
    assert 0 < c.delta < 1 and -1 < p.delta < 0
    assert c.gamma > 0 and p.gamma > 0
    assert c.vega > 0 and p.vega > 0
    assert c.theta < 0 and p.theta < 0
    assert c.rho > 0 and p.rho < 0


def test_greeks_survive_very_low_vol():
    # the vega bump shrinks so sigma - dv stays positive
    i = make_inputs(sigma=0.012, r=0.0, q=0.0)
    g = greeks.compute(i, n_steps=50, american=False)
    assert g.vega >= 0
