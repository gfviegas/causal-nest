import os
import subprocess
import sys

import networkx as nx
import pytest

from causal_nest.utils import dagify_graph, dagify_graph_v2, dagify_graph_v3, graph_to_pydot_string


def test_graph_to_pydot_string():
    graph = nx.DiGraph()
    graph.add_edges_from([("A", "B"), ("B", "C")])
    pydot_string = graph_to_pydot_string(graph)
    assert isinstance(pydot_string, str)
    assert "digraph" in pydot_string
    assert "A -> B" in pydot_string
    assert "B -> C" in pydot_string


def test_dagify_graph():
    graph = nx.DiGraph()
    graph.add_edges_from([("A", "B"), ("B", "C"), ("C", "A")])  # This creates a cycle
    dagified_graph = dagify_graph(graph)
    assert isinstance(dagified_graph, nx.DiGraph)
    assert nx.is_directed_acyclic_graph(dagified_graph)
    # One of the edges in the cycle should be removed or reversed
    assert (
        not dagified_graph.has_edge("C", "A")
        or not dagified_graph.has_edge("A", "B")
        or not dagified_graph.has_edge("B", "C")
    )


def test_dagify_graph_no_cycles():
    graph = nx.DiGraph()
    graph.add_edges_from([("A", "B"), ("B", "C")])  # No cycles
    dagified_graph = dagify_graph(graph)
    assert isinstance(dagified_graph, nx.DiGraph)
    assert nx.is_directed_acyclic_graph(dagified_graph)
    assert dagified_graph.has_edge("A", "B")
    assert dagified_graph.has_edge("B", "C")
    assert dagified_graph.number_of_edges() == 2  # No edges should be removed


TARGET_DAGIFY = [dagify_graph_v2, dagify_graph_v3]
ALL_DAGIFY = [lambda g, _target: dagify_graph(g), *TARGET_DAGIFY]


@pytest.mark.timeout(20)
@pytest.mark.parametrize("dagify", TARGET_DAGIFY)
@pytest.mark.parametrize("edges", [[("X", "T"), ("T", "X")], [("T", "X"), ("X", "T")]])
def test_undirected_edge_is_oriented_toward_the_target(dagify, edges):
    # Used to loop forever, so methods that output undirected edges were reported as timeouts
    assert list(dagify(nx.DiGraph(edges), "T").edges()) == [("X", "T")]


@pytest.mark.timeout(20)
@pytest.mark.parametrize("dagify", TARGET_DAGIFY)
def test_cycle_through_the_target_keeps_its_cause(dagify):
    result = dagify(nx.DiGraph([("T", "A"), ("A", "B"), ("B", "T")]), "T")
    assert nx.is_directed_acyclic_graph(result)
    assert result.has_edge("B", "T")


@pytest.mark.timeout(60)
@pytest.mark.parametrize("dagify", ALL_DAGIFY)
@pytest.mark.parametrize("seed", range(15))
def test_any_graph_becomes_a_dag_on_the_same_nodes(dagify, seed):
    g = nx.gnp_random_graph(7, 0.35, seed=seed, directed=True)
    g.add_edge(0, 0)
    before = set(g.edges())

    result = dagify(g, 0)

    assert nx.is_directed_acyclic_graph(result)
    assert set(result.nodes()) == set(g.nodes())
    # Edges are only removed or reversed, never invented
    assert all(g.has_edge(u, v) or g.has_edge(v, u) for u, v in result.edges())
    assert set(g.edges()) == before, "the input graph must not be modified"


def test_lightest_edge_of_the_cycle_is_the_one_reversed():
    g = nx.DiGraph()
    g.add_weighted_edges_from([("A", "B", 5), ("B", "C", 1), ("C", "A", 5)])
    assert set(dagify_graph(g).edges()) == {("A", "B"), ("C", "B"), ("C", "A")}


def test_result_does_not_depend_on_the_hash_seed():
    code = (
        "import networkx as nx; from causal_nest.utils import dagify_graph_v3 as d;"
        "g = nx.DiGraph([(a, b) for a in 'abcde' for b in 'abcde' if a != b and (ord(a) * ord(b)) % 3]);"
        "print(sorted(d(g, 'e').edges()))"
    )
    procs = [
        subprocess.Popen([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": s}, stdout=subprocess.PIPE)
        for s in ["1", "2", "3"]
    ]
    assert len({p.communicate()[0] for p in procs}) == 1
