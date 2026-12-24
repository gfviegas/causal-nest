from dataclasses import replace
from unittest.mock import patch

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from causal_nest.dataset import Dataset, FeatureType, FeatureTypeMap
from causal_nest.estimation import estimate_all_effects, estimate_effect, estimate_model_effects
from causal_nest.problem import Problem
from causal_nest.results import DiscoveryResult, EstimationResult


def test_estimate_model_effects_timeout():
    df = pd.DataFrame({"treatment": [0, 1, 0, 1, 0, 1], "outcome": [1, 2, 1, 3, 1, 4], "covariate": [5, 6, 5, 6, 5, 6]})

    dataset = Dataset(
        data=df,
        target="outcome",
        feature_mapping=[
            FeatureTypeMap(feature="treatment", type=FeatureType.DISCRETE),
            FeatureTypeMap(feature="outcome", type=FeatureType.CONTINUOUS),
            FeatureTypeMap(feature="covariate", type=FeatureType.CONTINUOUS),
        ],
    )

    problem = Problem(dataset=dataset)
    graph = nx.DiGraph()
    graph.add_edges_from([("treatment", "outcome"), ("covariate", "outcome")])
    discovery_result = DiscoveryResult(output_graph=graph, model="test_model")

    response = estimate_model_effects(problem, discovery_result, timeout=0)  # Set timeout to 0 to trigger timeout
    assert isinstance(response, dict)
    assert response["model"] == "test_model"
    assert "results" in response
    assert isinstance(response["results"], list)
    assert len(response["results"]) == 0  # No results should be returned due to timeout


def test_estimate_effect():
    df = pd.DataFrame({"treatment": [0, 1, 0, 1, 0, 1], "outcome": [1, 2, 1, 3, 1, 4], "covariate": [5, 6, 5, 6, 5, 6]})

    dataset = Dataset(
        data=df,
        target="outcome",
        feature_mapping=[
            FeatureTypeMap(feature="treatment", type=FeatureType.DISCRETE),
            FeatureTypeMap(feature="outcome", type=FeatureType.CONTINUOUS),
            FeatureTypeMap(feature="covariate", type=FeatureType.CONTINUOUS),
        ],
    )

    problem = Problem(dataset=dataset)
    graph = nx.DiGraph()
    graph.add_edges_from([("treatment", "outcome"), ("covariate", "outcome")])
    discovery_result = DiscoveryResult(output_graph=graph, model="test_model")

    result = estimate_effect(problem, discovery_result, treatment="treatment")
    assert isinstance(result, EstimationResult)
    assert result.treatment == "treatment"
    assert result.estimand is not None
    assert result.p_value is not None


def discovery(edges, model="test_model"):
    return DiscoveryResult(output_graph=nx.DiGraph(edges), model=model)


def test_estimates_recover_the_known_effects(linear_problem, linear_edges):
    response = estimate_model_effects(linear_problem, discovery(linear_edges))
    effects = {r.treatment: r.estimate.value for r in response["results"]}
    assert effects == pytest.approx({"cause": 1.6, "mediator": 2.0, "other": -1.5}, abs=0.2)
    assert all(r.p_value < 0.05 for r in response["results"])


def test_one_failing_treatment_does_not_discard_the_others(linear_problem, linear_edges):
    def fail_on_mediator(problem, dr, treatment):
        if treatment == "mediator":
            raise RuntimeError("boom")
        return estimate_effect(problem, dr, treatment)

    with patch("causal_nest.estimation.estimate_effect", side_effect=fail_on_mediator):
        response = estimate_model_effects(linear_problem, discovery(linear_edges))
    assert [r.treatment for r in response["results"]] == ["cause", "other"]


@pytest.mark.parametrize("name", ["with space", "p44/42", "a:b", 'quo"te', "notes.txt", "file.dot", "graph", "1st"])
def test_any_column_name_can_be_a_treatment(name):
    x = np.random.normal(size=200)
    dataset = Dataset(
        data=pd.DataFrame({name: x, "T": 2 * x + 0.1 * np.random.normal(size=200)}),
        target="T",
        feature_mapping=[FeatureTypeMap(name, FeatureType.CONTINUOUS)],
    )
    result = estimate_effect(Problem(dataset=dataset), discovery([(name, "T")]), name)
    assert result.estimate.value == pytest.approx(2, abs=0.05)


@pytest.mark.timeout(90)
def test_estimate_all_effects_skips_models_without_a_graph(linear_problem, linear_edges):
    problem = replace(linear_problem, discovery_results={"A": discovery(linear_edges, "A"), "TimedOut": None})
    results = estimate_all_effects(problem, max_workers=1).estimation_results
    assert list(results) == ["A"]
    assert len(results["A"]) == 3
