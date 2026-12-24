import random
import shutil

import numpy as np
import pandas as pd
import pytest

from causal_nest.dataset import Dataset, FeatureType, FeatureTypeMap
from causal_nest.problem import Problem


def pytest_configure(config):
    config.addinivalue_line("markers", "r: needs R and the packages from docker/install_r_packages.R")


def pytest_collection_modifyitems(items):
    if shutil.which("Rscript"):
        return
    for item in items:
        if "r" in item.keywords:
            item.add_marker(pytest.mark.skip(reason="Rscript is not available, run inside the Docker image"))


@pytest.fixture(autouse=True)
def _seed():
    """Several tests draw normal samples and then test them for normality: without a seed they fail once in a while."""
    random.seed(7)
    np.random.seed(7)


@pytest.fixture
def linear_problem():
    """cause -> mediator -> outcome <- other, with known effects: other = -1.5 and mediator = 2."""
    rng = np.random.default_rng(0)
    n = 400
    cause = rng.normal(size=n)
    other = rng.normal(size=n)
    mediator = 0.8 * cause + 0.5 * rng.normal(size=n)
    outcome = 2 * mediator - 1.5 * other + 0.5 * rng.normal(size=n)
    df = pd.DataFrame({"cause": cause, "mediator": mediator, "other": other, "outcome": outcome})
    return Problem(
        dataset=Dataset(
            data=df,
            target="outcome",
            feature_mapping=[FeatureTypeMap(c, FeatureType.CONTINUOUS) for c in ["cause", "mediator", "other"]],
        )
    )


@pytest.fixture
def linear_edges():
    return [("cause", "mediator"), ("mediator", "outcome"), ("other", "outcome")]
