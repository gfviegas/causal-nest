import logging
import os
import signal
from concurrent.futures import TimeoutError
from dataclasses import replace
from multiprocessing import cpu_count
from timeit import default_timer as timer

import networkx as nx
from pebble import ProcessExpired, ProcessPool

from causal_nest.discovery_models import (
    BES,
    CAM,
    CCDR,
    CGNN,
    FAST_IAMB,
    GES,
    GIES,
    GRASP,
    GS,
    IAMB,
    INTER_IAMB,
    LINGAM,
    PC,
    SAM,
    DiscoveryMethodModel,
)
from causal_nest.problem import Problem
from causal_nest.results import DiscoveryOutcome, DiscoveryResult, DiscoveryStatus
from causal_nest.stats import (
    calculate_auc_pr,
    calculate_graph_ranking_score,
    calculate_shd,
    calculate_sid,
    forbidden_edges_violation_rate,
    graph_integrity_score,
    required_edges_compliance_rate,
)
from causal_nest.utils import dagify_graph, dagify_graph_v3, seed_everything

logger = logging.getLogger(__name__)

known_methods = [
    PC,
    GS,
    GES,
    GIES,
    CAM,
    CCDR,
    IAMB,
    # FAST_IAMB,
    # INTER_IAMB,
    LINGAM,
    SAM,
    BES,
    GRASP,
    # CGNN,
]


def applyable_models(problem: Problem):
    """
    Filters and returns a list of models that are applicable to the given problem.

    Args:
        problem (Problem): The problem instance containing the dataset.

    Returns:
        list: A list of models that are applicable to the given problem.
    """
    return list(filter(lambda m: m().is_method_allowed(problem.dataset), known_methods))


def discover_with_model(
    problem: Problem, model: DiscoveryMethodModel, verbose: bool = False, orient_toward_target: bool = True
):
    """
    Discovers a causal graph using the specified model.

    Args:
        problem (Problem): The problem instance containing the dataset.
        model (DiscoveryMethodModel): The discovery model to use.
        verbose (bool, optional): If True, prints and plots the discovered graph. Defaults to False.
        orient_toward_target (bool, optional): If True, orients the graph toward the target. Defaults to True.

    Returns:
        DiscoveryResult: The result of the discovery process, including the discovered graph and various statistics.
    """
    model_name = model.__name__

    start = timer()
    m = model()
    output_graph = m.create_graph_from_data(problem.dataset)
    end = timer()

    runtime = end - start

    output_graph = (
        dagify_graph_v3(output_graph, problem.dataset.target) if orient_toward_target else dagify_graph(output_graph)
    )

    priority_score = calculate_graph_ranking_score(output_graph, problem.dataset.target)
    stats = {"auc_pr": None, "shd": None, "sid": None, "kis": None, "fevr": None, "recr": None}

    if problem.ground_truth is not None:
        stats["auc_pr"] = calculate_auc_pr(problem.ground_truth, output_graph)
        stats["shd"] = calculate_shd(problem.ground_truth, output_graph)
        stats["sid"] = calculate_sid(problem.ground_truth, output_graph)

    if problem.knowledge is not None and (problem.knowledge.forbidden_edges or problem.knowledge.required_edges):
        stats["fevr"] = forbidden_edges_violation_rate(output_graph, problem.knowledge)
        stats["recr"] = required_edges_compliance_rate(output_graph, problem.knowledge)
        stats["kis"] = graph_integrity_score(stats["fevr"], stats["recr"])

    dr = DiscoveryResult(
        model=model_name,
        output_graph=output_graph,
        runtime=runtime,
        priority_score=priority_score,
        auc_pr=stats["auc_pr"],
        shd=stats["shd"],
        sid=stats["sid"],
        knowledge_integrity_score=stats["kis"],
        forbidden_edges_violation_rate=stats["fevr"],
        required_edges_compliance_rate=stats["recr"],
    )

    if verbose:
        import matplotlib.pyplot as plt

        dr.print()
        nx.draw(output_graph, with_labels=True, node_size=500, font_size=8, node_color="yellow")
        plt.title(f"Discovered graph for {model_name}")
        plt.show()

    return dr


def _run_discover_with_model_task(args, seed=None):
    """
    Helper function to run the discovery process with a model.

    Args:
        args (tuple): A tuple containing the arguments for the discover_with_model function.
        seed (int, optional): Makes the methods that use random numbers repeatable.

    Returns:
        DiscoveryResult: The result of the discovery process.
    """
    if seed is not None:
        seed_everything(seed)
    return discover_with_model(*args)


def _init_discovery_worker():
    """
    Makes a worker take its R subprocesses down with it.

    Most methods run in an `Rscript` child process. When a method times out only the Python worker is terminated, and the R
    process would keep using a CPU until it finished by itself. Each worker leads its own process group and kills it whole.
    """
    if os.name != "posix":
        return

    os.setpgrp()

    def kill_group(_signum, _frame):
        os.killpg(os.getpgrp(), signal.SIGKILL)

    signal.signal(signal.SIGTERM, kill_group)


def discover_with_all_models(
    problem: Problem,
    max_seconds_model: int = 90,
    verbose: bool = False,
    max_workers: int = None,
    orient_toward_target: bool = True,
    seed: int = None,
):
    """
    Discovers causal graphs using all applicable models.

    Args:
        problem (Problem): The problem instance containing the dataset.
        max_seconds_model (int, optional): The maximum time allowed for each model. Defaults to 90.
        verbose (bool, optional): If True, prints warnings and errors. Defaults to False.
        max_workers (int, optional): The maximum number of workers to use. Defaults to the number of CPU cores.
        orient_toward_target (bool, optional): If True, orients the graph toward the target. Defaults to True.
        seed (int, optional): Makes the random methods repeatable. Defaults to None, a new result each time.

    Returns:
        Problem: The problem instance with the discovery results and outcomes added.
    """
    if max_workers is None:
        max_workers = cpu_count()

    restrictions = {model: model().restriction_for(problem.dataset) for model in known_methods}
    models = [model for model, restriction in restrictions.items() if restriction is None]

    outcomes = {
        model.__name__: DiscoveryOutcome(DiscoveryStatus.NOT_APPLICABLE, restriction.value)
        for model, restriction in restrictions.items()
        if restriction is not None
    }
    discovery_results = {model.__name__: None for model in models}

    with ProcessPool(max_workers=max_workers, initializer=_init_discovery_worker) as pool:
        futures = {
            model.__name__: pool.schedule(
                _run_discover_with_model_task,
                args=[(problem, model, verbose, orient_toward_target), seed],
                timeout=max_seconds_model,
            )
            for model in models
        }

        for name, future in futures.items():
            try:
                result = discovery_results[name] = future.result()
                has_edges = result.output_graph.number_of_edges() > 0
                outcomes[name] = DiscoveryOutcome(DiscoveryStatus.FOUND if has_edges else DiscoveryStatus.EMPTY)
            except TimeoutError:
                logger.warning("Discovery with %s took longer than %s seconds", name, max_seconds_model)
                outcomes[name] = DiscoveryOutcome(DiscoveryStatus.TIMED_OUT)
            except ProcessExpired as error:
                logger.error("Discovery with %s crashed: %s (exit code %s)", name, error, error.exitcode)
                outcomes[name] = DiscoveryOutcome(
                    DiscoveryStatus.FAILED, f"The process ended with code {error.exitcode}"
                )
            except Exception as error:
                logger.exception("Discovery with %s failed", name)
                outcomes[name] = DiscoveryOutcome(DiscoveryStatus.FAILED, f"{type(error).__name__}: {error}")

    return replace(problem, discovery_results=discovery_results, discovery_outcomes=outcomes)
