import os
import subprocess
import tempfile
import time
from dataclasses import replace
from unittest.mock import MagicMock, patch

import networkx as nx
import pytest

from causal_nest.dataset import Dataset
from causal_nest.discovery import (
    _run_discover_with_model_task,
    applyable_models,
    discover_with_all_models,
    discover_with_model,
)
from causal_nest.discovery_models import DiscoveryMethodModel
from causal_nest.knowledge import Knowledge
from causal_nest.problem import Problem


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
    with patch("causal_nest.discovery.known_methods", [Failing, Crashing, Hanging, Working]):
        results = discover_with_all_models(linear_problem, max_seconds_model=12, max_workers=4).discovery_results

    assert results["Working"].model == "Working"
    assert results["Failing"] is results["Crashing"] is results["Hanging"] is None

    with open(Hanging.pid_file) as f:
        child = int(f.read())
    deadline = time.time() + 5
    while is_running(child) and time.time() < deadline:
        time.sleep(0.1)
    assert not is_running(child), "the subprocess of a method that timed out must be terminated"
