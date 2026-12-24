import numpy as np
import pandas as pd
import pytest

from causal_nest.dataset import Dataset, FeatureType, FeatureTypeMap
from causal_nest.discovery_models import LINGAM


@pytest.fixture
def non_gaussian_chain():
    """X -> Y -> Z with uniform noise. Only the non-Gaussian noise makes its direction identifiable."""
    rng = np.random.default_rng(3)
    x, noise_y, noise_z = rng.uniform(-1, 1, size=(3, 3000))
    y = 1.5 * x + noise_y
    z = -2 * y + noise_z
    return Dataset(
        data=pd.DataFrame({"X": x, "Y": y, "Z": z}),
        target="Z",
        feature_mapping=[FeatureTypeMap(c, FeatureType.CONTINUOUS) for c in "XY"],
    )


def test_is_method_allowed_with_non_gaussian_data(non_gaussian_chain):
    assert LINGAM().is_method_allowed(non_gaussian_chain)


@pytest.mark.r
def test_directions_are_recovered(non_gaussian_chain):
    graph = LINGAM().create_graph_from_data(non_gaussian_chain)
    assert set(graph.edges()) == {("X", "Y"), ("Y", "Z")}
