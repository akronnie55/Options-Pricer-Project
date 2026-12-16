import pytest

from engines.model import ModelInputs


def make_inputs(**overrides) -> ModelInputs:
    base = dict(
        S=100.0,
        K=100.0,
        T=0.5,
        r=0.04,
        r_source="test",
        sigma=0.25,
        sigma_source="test",
        q=0.01,
        option_type="call",
    )
    base.update(overrides)
    return ModelInputs(**base)


@pytest.fixture
def atm_call() -> ModelInputs:
    return make_inputs()


@pytest.fixture
def atm_put() -> ModelInputs:
    return make_inputs(option_type="put")
