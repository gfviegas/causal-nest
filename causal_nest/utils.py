import os
import random
import sys
import tempfile

import networkx as nx
import numpy as np
from networkx.drawing.nx_pydot import to_pydot


def graph_to_pydot_string(graph: nx.DiGraph):
    """
    Converts a NetworkX directed graph to a Pydot string representation.

    This function takes a NetworkX directed graph and converts it to a string representation
    in the Pydot format, which can be used for visualization or further processing.

    Args:
        graph (nx.DiGraph): The NetworkX directed graph to convert.

    Returns:
        str: The Pydot string representation of the graph.
    """
    return to_pydot(graph).to_string()


def _next_cycle(g: nx.DiGraph) -> list:
    """
    Returns one cycle of the graph, always the same one for the same graph.

    `nx.simple_cycles` iterates over sets, so with string nodes the cycle it returns first changes with Python's hash seed.
    That made the resulting DAG (and everything estimated from it) vary between runs. Searching on integer labels avoids it.
    """
    nodes = list(g.nodes())
    index = {node: i for i, node in enumerate(nodes)}
    cycle = next(nx.simple_cycles(nx.relabel_nodes(g, index)))
    start = cycle.index(min(cycle))
    return [nodes[i] for i in cycle[start:] + cycle[:start]]


def _count_cycles(g: nx.DiGraph) -> int:
    return sum(1 for _ in nx.simple_cycles(g))


def _resolve_two_cycles(g: nx.DiGraph, target_node=None) -> None:
    """
    Keeps a single direction for every pair of nodes connected both ways (how undirected edges are represented).

    If one of the nodes is the target, X -> target is the direction that is kept.
    """
    position = {node: i for i, node in enumerate(g.nodes())}
    pairs = [(u, v) for u, v in g.edges() if position[u] < position[v] and g.has_edge(v, u)]
    for u, v in pairs:
        if v == target_node:
            g.remove_edge(v, u)
        else:
            g.remove_edge(u, v)


def _dagify(g: nx.DiGraph, pick_edge, target_node=None) -> nx.DiGraph:
    """
    Shared loop of the dagify functions. Works on a copy, the input graph is not modified.

    While there is a cycle, `pick_edge(graph, edges)` chooses one of its edges, which is reversed if that reduces the
    number of cycles and removed otherwise. Each step lowers the number of cycles or edges, so it always terminates.
    """
    g = g.copy()
    g.remove_edges_from(list(nx.selfloop_edges(g)))
    _resolve_two_cycles(g, target_node)
    if nx.is_directed_acyclic_graph(g):
        return g

    n_cycles = _count_cycles(g)
    while n_cycles > 0:
        cycle = _next_cycle(g)
        i, j = pick_edge(g, [(cycle[-1], cycle[0])] + list(zip(cycle[:-1], cycle[1:])))
        attributes = dict(g[i][j])

        g.remove_edge(i, j)
        n_cycles_removed = _count_cycles(g)
        g.add_edge(j, i, **attributes)
        n_cycles_reversed = _count_cycles(g)

        if n_cycles_reversed < n_cycles:
            n_cycles = n_cycles_reversed
        else:
            g.remove_edge(j, i)
            n_cycles = n_cycles_removed

    return g


def _weight(g: nx.DiGraph, edge) -> float:
    return g[edge[0]][edge[1]].get("weight", 1)


def dagify_graph(g: nx.DiGraph) -> nx.DiGraph:
    """
    Input a graph and output a DAG.

    The heuristic is to reverse the edge with the lowest score of the cycle
    if possible, else remove it.

    Args:
        g (networkx.DiGraph): Graph to make a DAG from. It is not modified.

    Returns:
        networkx.DiGraph: DAG made out of the input graph.
    """
    return _dagify(g, lambda graph, edges: min(edges, key=lambda e: _weight(graph, e)))


def dagify_graph_v2(g: nx.DiGraph, target_node) -> nx.DiGraph:
    """
    Input a graph and output a DAG while handling cycles involving a target node.

    If a cycle contains an edge X -> Y where Y is the target_node, this edge is preserved. If edges are not
    oriented and one of the nodes in it is the target_node, it orients it as X -> target_node.

    Args:
        g (networkx.DiGraph): Graph to make a DAG from. It is not modified.
        target_node: The node that should be treated specially in cycle handling.

    Returns:
        networkx.DiGraph: DAG made out of the input graph.
    """

    def pick_edge(graph, edges):
        return min((e for e in edges if e[1] != target_node), key=lambda e: _weight(graph, e))

    return _dagify(g, pick_edge, target_node)


def dagify_graph_v3(g: nx.DiGraph, target_node) -> nx.DiGraph:
    """
    Transform a cyclic directed graph into a DAG, with a bias toward preserving
    paths leading to a target node (i.e., encourage causal direction toward the target).

    Args:
        g (networkx.DiGraph): Graph to make a DAG from. It is not modified.
        target_node (str or int): Node to bias the DAG toward (e.g., a churn label).

    Returns:
        networkx.DiGraph: Directed Acyclic Graph (DAG) with preferential paths to the target_node.
    """

    def on_path_to_target(graph, u, v):
        paths = nx.all_simple_paths(graph, source=v, target=target_node, cutoff=5) if target_node in graph else []
        return any(u in path for path in paths)

    def pick_edge(graph, edges):
        # First try an edge not on any path to the target. Fallback: the lightest edge, even if it's part of a path.
        candidates = [e for e in edges if not on_path_to_target(graph, *e)] or edges
        # Between edges of the same weight, avoid the ones pointing to the target.
        return min(candidates, key=lambda e: (_weight(graph, e), e[1] == target_node))

    return _dagify(g, pick_edge, target_node)


def seed_everything(seed: int):
    """
    Makes every source of random numbers used by the methods repeatable, in this process and in the R ones it starts.

    Args:
        seed (int): The seed.
    """
    random.seed(seed)
    np.random.seed(seed)

    torch = sys.modules.get("torch")
    if torch is not None:
        torch.manual_seed(seed)

    # R runs in another process, and reads this file when it starts
    profile = os.path.join(tempfile.gettempdir(), f"causal_nest_{os.getuid() if hasattr(os, 'getuid') else 0}_{seed}.R")
    with open(profile, "w") as file:
        file.write(f"set.seed({int(seed)})\n")
    os.environ["R_PROFILE_USER"] = profile
