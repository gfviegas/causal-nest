import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import pytest

from causal_nest.estimation import estimate_effect
from causal_nest.refutation import _is_refutable, refute_all_results, refute_estimation
from causal_nest.refutation_models import PlaceboPermute, RandomCommonCause, RefutationMethodModel, SubsetRemoval
from causal_nest.result import generate_all_results
from causal_nest.results import DiscoveryResult, EstimationResult


class Slow(RefutationMethodModel):
    def refute_estimate(self, dataset, estimation_result, **kwargs):
        time.sleep(40)


class Failing(RefutationMethodModel):
    def refute_estimate(self, dataset, estimation_result, **kwargs):
        raise RuntimeError("boom")


def estimation(value, treatment="cause", model="A"):
    return EstimationResult(model=model, treatment=treatment, estimate=SimpleNamespace(value=value))


def slow_refutation(problem, er, timeout, seed=None):
    time.sleep(40)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("model", [PlaceboPermute, RandomCommonCause, SubsetRemoval])
def test_a_true_effect_passes_every_refuter(linear_problem, linear_edges, model):
    dr = DiscoveryResult(output_graph=nx.DiGraph(linear_edges), model="A")
    result = model().refute_estimate(linear_problem.dataset, estimate_effect(linear_problem, dr, "other"))
    assert result.passed
    assert result.estimated_effect == pytest.approx(-1.5, abs=0.2)
    # The placebo has no effect; the other two should not change the estimate
    assert result.new_effect == pytest.approx(0 if model is PlaceboPermute else -1.5, abs=0.2)


def test_one_failing_refuter_does_not_discard_the_others(linear_problem, linear_edges):
    dr = DiscoveryResult(output_graph=nx.DiGraph(linear_edges), model="A")
    er = estimate_effect(linear_problem, dr, "other")
    with patch("causal_nest.refutation.known_methods", [Failing, RandomCommonCause]):
        assert [r.model for r in refute_estimation(linear_problem, er)["results"]] == ["RandomCommonCause"]


@pytest.mark.timeout(60)
def test_features_without_a_path_to_the_target_are_not_refuted(linear_problem, linear_edges):
    edges = [e for e in linear_edges if e[0] != "other"]
    dr = DiscoveryResult(output_graph=nx.DiGraph([*edges, (linear_problem.dataset.target, "other")]), model="A")
    er = estimate_effect(linear_problem, dr, "other")
    assert er.estimate.value == 0
    assert not _is_refutable(er)
    problem = refute_all_results(replace(linear_problem, estimation_results={"A": [er]}), max_workers=1)
    assert problem.refutation_results == {"A": []}


@pytest.mark.timeout(60)
def test_the_global_time_limit_is_respected(linear_problem):
    problem = replace(linear_problem, estimation_results={"A": [estimation(v) for v in (1.0, 2.0, 3.0)]})
    start = time.time()
    with patch("causal_nest.refutation.refute_estimation", slow_refutation):
        result = refute_all_results(problem, max_seconds_global=2, max_workers=1)
    assert time.time() - start < 20
    assert result.refutation_results == {"A": []}


@pytest.mark.timeout(60)
def test_results_missing_from_previous_steps_are_tolerated(linear_problem, linear_edges):
    # B reached its time limit while estimating; the effect in A could not be identified
    problem = replace(
        linear_problem,
        discovery_results={m: DiscoveryResult(output_graph=nx.DiGraph(linear_edges), model=m) for m in "AB"},
        estimation_results={"A": [estimation(None), estimation(float("nan"))], "B": None},
    )
    problem = refute_all_results(problem, max_workers=1)
    assert problem.refutation_results == {"A": [], "B": []}
    assert set(generate_all_results(replace(problem, estimation_results={"A": [estimation(None)], "B": None}))) == {
        "A",
        "B",
    }
