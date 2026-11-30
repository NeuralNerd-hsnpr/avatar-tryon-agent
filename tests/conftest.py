import pytest

from tryon.config import load_config
from tryon.generators import SimulatedTryOn
from tryon.segment import SimSegmenter
from tryon.synth import synthetic_catalog, synthetic_model


@pytest.fixture(scope="session")
def cfg():
    return load_config("demo.yaml")


@pytest.fixture(scope="session")
def seg():
    return SimSegmenter()


@pytest.fixture
def gen():
    return SimulatedTryOn()


@pytest.fixture(scope="session")
def model():
    return synthetic_model("M1")


@pytest.fixture(scope="session")
def catalog():
    return {p.sku: p for p in synthetic_catalog(12)}
