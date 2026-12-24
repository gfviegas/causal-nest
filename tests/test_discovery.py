import os
import subprocess
import tempfile
import time
from dataclasses import replace
from unittest.mock import MagicMock, patch

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from causal_nest.dataset import Dataset, FeatureType, FeatureTypeMap
from causal_nest.discovery import (
    _run_discover_with_model_task,
    applyable_models,
    discover_with_all_models,
    discover_with_model,
)
from causal_nest.discovery_models import CAM, GRASP, GS, IAMB, LINGAM, SAM, DiscoveryMethodModel
from causal_nest.knowledge import Knowledge
from causal_nest.problem import Problem
from causal_nest.results import DiscoveryOutcome, DiscoveryStatus


@pytest.fixture
def mock_problem():
    dataset = MagicMock(spec=Dataset)
    ground_truth = MagicMock()
    knowledge = MagicMock(spec=Knowledge)
    return Problem(dataset=dataset, ground_truth=ground_truth, knowledge=knowledge)


@pytest.fixture
def mock_model():
    model = MagicMock(spec=DiscoveryMethodModel)
    model.__name__ = "MockModel"
    return model


def test_applyable_models(mock_problem):
    mock_problem.dataset = MagicMock(spec=Dataset)
    mock_problem.dataset.target = "target"
    mock_problem.dataset.some_property = True

    with patch("causal_nest.discovery.known_methods", [MagicMock()]) as mock_methods:
        mock_methods[0]().is_method_allowed.return_value = True
        result = applyable_models(mock_problem)
        assert len(result) == 1
        assert result[0] == mock_methods[0]


def test_run_discover_with_model_task(mock_problem, mock_model):
    args = (mock_problem, mock_model, False, True)
    with patch("causal_nest.discovery.discover_with_model", return_value="result"):
        result = _run_discover_with_model_task(args)
        assert result == "result"


# Models used by the tests below. They are at module level because they are sent to other processes.
class Working(DiscoveryMethodModel):
    def create_graph_from_data(self, dataset):
        return nx.DiGraph([("mediator", "outcome"), ("outcome", "mediator"), ("other", "outcome")])


class Empty(DiscoveryMethodModel):
    def create_graph_from_data(self, dataset):
        graph = nx.DiGraph()
        graph.add_nodes_from(["mediator", "outcome"])
        return graph


class Failing(DiscoveryMethodModel):
    def create_graph_from_data(self, dataset):
        raise RuntimeError("boom")


class Crashing(DiscoveryMethodModel):
    def create_graph_from_data(self, dataset):
        os._exit(3)


class Hanging(DiscoveryMethodModel):
    """Waits for a child process, as the methods implemented in R do."""

    pid_file = os.path.join(tempfile.gettempdir(), "causal_nest_test_hanging.pid")

    def create_graph_from_data(self, dataset):
        child = subprocess.Popen(["sleep", "60"])
        with open(self.pid_file, "w") as f:
            f.write(str(child.pid))
        child.wait()


def is_running(pid):
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and not state.startswith("Z")


def test_discover_with_model(linear_problem):
    result = discover_with_model(linear_problem, Working)
    assert result.model == "Working"
    assert set(result.output_graph.edges()) == {("mediator", "outcome"), ("other", "outcome")}
    assert result.runtime >= 0
    assert result.knowledge_integrity_score is None


def test_required_edges_are_evaluated_without_forbidden_ones(linear_problem):
    problem = replace(linear_problem, knowledge=Knowledge(required_edges=[("other", "outcome"), ("cause", "outcome")]))
    result = discover_with_model(problem, Working)
    assert result.required_edges_compliance_rate == 0.5
    assert result.knowledge_integrity_score == 0.5


@pytest.mark.timeout(90)
def test_one_bad_model_does_not_affect_the_others(linear_problem):
    with patch("causal_nest.discovery.known_methods", [Failing, Crashing, Hanging, Working, Empty]):
        problem = discover_with_all_models(linear_problem, max_seconds_model=12, max_workers=5)
    results, outcomes = problem.discovery_results, problem.discovery_outcomes

    assert results["Working"].model == "Working"
    assert results["Failing"] is results["Crashing"] is results["Hanging"] is None

    assert outcomes["Working"] == DiscoveryOutcome(DiscoveryStatus.FOUND)
    assert outcomes["Empty"] == DiscoveryOutcome(DiscoveryStatus.EMPTY)
    assert outcomes["Hanging"] == DiscoveryOutcome(DiscoveryStatus.TIMED_OUT)
    assert outcomes["Failing"] == DiscoveryOutcome(DiscoveryStatus.FAILED, "RuntimeError: boom")
    assert outcomes["Crashing"].status == DiscoveryStatus.FAILED

    with open(Hanging.pid_file) as f:
        child = int(f.read())
    deadline = time.time() + 5
    while is_running(child) and time.time() < deadline:
        time.sleep(0.1)
    assert not is_running(child), "the subprocess of a method that timed out must be terminated"


def test_methods_that_do_not_suit_the_data_say_why(linear_problem):
    data = linear_problem.dataset.data.assign(cause=np.exp(linear_problem.dataset.data["cause"]))
    mapping = [FeatureTypeMap("cause", FeatureType.CONTINUOUS), FeatureTypeMap("other", FeatureType.CATEGORICAL)]
    categorical = Problem(dataset=Dataset(data=data, target="outcome", feature_mapping=mapping))
    skewed = Problem(dataset=Dataset(data=data, target="outcome", feature_mapping=mapping[:1]))

    with patch("causal_nest.discovery.known_methods", [SAM]):
        problem = discover_with_all_models(categorical, max_workers=1)
    assert problem.discovery_outcomes == {"SAM": DiscoveryOutcome(DiscoveryStatus.NOT_APPLICABLE, "feature_types")}
    assert problem.discovery_results == {}

    with patch("causal_nest.discovery.known_methods", [CAM]):
        problem = discover_with_all_models(skewed, max_workers=1)
    assert problem.discovery_outcomes == {"CAM": DiscoveryOutcome(DiscoveryStatus.NOT_APPLICABLE, "not_normal")}


@pytest.mark.r
def test_whole_numbers_and_categories_are_accepted(linear_problem):
    data = (linear_problem.dataset.data * 10).round().astype(int)
    data["group"] = np.where(data["cause"] > 0, "a", "b")
    mapping = [FeatureTypeMap(c, FeatureType.DISCRETE) for c in ["cause", "mediator", "other"]]
    mapping.append(FeatureTypeMap("group", FeatureType.CATEGORICAL))
    problem = Problem(dataset=Dataset(data=data, target="outcome", feature_mapping=mapping))
    for method in (GS, IAMB):
        assert discover_with_model(problem, method).output_graph.number_of_edges() > 0, method


@pytest.mark.r
def test_a_seed_makes_the_result_repeatable(linear_problem):
    rng = np.random.default_rng(1)
    noise = pd.DataFrame(rng.uniform(size=(400, 6)) @ rng.uniform(size=(6, 6)), columns=list("abcdef"))
    mapping = [FeatureTypeMap(c, FeatureType.CONTINUOUS) for c in "abcde"]
    problem = Problem(dataset=Dataset(data=noise, target="f", feature_mapping=mapping))

    with patch("causal_nest.discovery.known_methods", [GRASP, LINGAM]):
        runs = [discover_with_all_models(problem, max_workers=2, seed=5).discovery_results for _ in range(3)]
    for method in ("GRASP", "LINGAM"):
        edges = [sorted(run[method].output_graph.edges()) for run in runs]
        assert edges[0] == edges[1] == edges[2], method
