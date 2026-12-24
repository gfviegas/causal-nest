"""Collider X -> Z <- Y: its orientation is identifiable from data, so a wrapper that is correct outputs exactly it."""

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from causal_nest.dataset import Dataset, FeatureType, FeatureTypeMap
from causal_nest.discovery_models import BES, CCDR, GES, GIES, GRASP, GS, IAMB, PC


@pytest.fixture(scope="module")
def collider():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(2, 2000))
    z = x + y + 0.3 * rng.normal(size=2000)
    return Dataset(
        data=pd.DataFrame({"X": x, "Y": y, "Z": z}),
        target="Z",
        feature_mapping=[FeatureTypeMap(c, FeatureType.CONTINUOUS) for c in "XY"],
    )


@pytest.mark.parametrize(
    "model", [GRASP, BES, *(pytest.param(m, marks=pytest.mark.r) for m in [PC, GES, GIES, GS, IAMB])]
)
def test_collider_is_recovered(collider, model):
    graph = model().create_graph_from_data(collider)
    assert isinstance(graph, nx.DiGraph)
    assert set(graph.edges()) == {("X", "Z"), ("Y", "Z")}


@pytest.mark.r
def test_ccdr_finds_the_adjacencies(collider):
    # CCDr is not guaranteed to orient the edges
    graph = CCDR().create_graph_from_data(collider)
    assert {frozenset(e) for e in graph.edges()} >= {frozenset("XZ"), frozenset("YZ")}
