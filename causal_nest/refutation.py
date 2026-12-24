import logging
import math
import time
from concurrent.futures import wait
from dataclasses import replace
from multiprocessing import cpu_count
from timeit import default_timer as timer

from pebble import ProcessPool

from causal_nest.problem import Problem
from causal_nest.refutation_models import PlaceboPermute, RandomCommonCause, RefutationMethodModel, SubsetRemoval
from causal_nest.results import EstimationResult
from causal_nest.utils import seed_everything

logger = logging.getLogger(__name__)

known_methods = [PlaceboPermute, RandomCommonCause, SubsetRemoval]


def refute_with_model(problem: Problem, estimation_result: EstimationResult, model: RefutationMethodModel):
    """
    Refutes an estimation result using the specified refutation model.

    Args:
        problem (Problem): The problem instance containing the dataset.
        estimation_result (EstimationResult): The estimation result to be refuted.
        model (RefutationMethodModel): The refutation model to use.

    Returns:
        RefutationResult: The result of the refutation process, including runtime.
    """
    start = timer()
    m = model()
    result = m.refute_estimate(problem.dataset, estimation_result)
    end = timer()

    result.runtime = end - start

    return result


def refute_estimation(problem: Problem, er: EstimationResult, timeout: int = 180, seed: int = None):
    """
    Refutes an estimation result using all known refutation models within a given timeout.

    Args:
        problem (Problem): The problem instance containing the dataset.
        er (EstimationResult): The estimation result to be refuted.
        timeout (int, optional): The maximum time allowed for the refutation process. Defaults to 180 seconds.
        seed (int, optional): Makes the tests repeatable, since all of them use random numbers.

    Returns:
        dict: A dictionary containing the model name and the refutation results.
    """
    if seed is not None:
        seed_everything(seed)

    response = {"model": er.model, "results": []}
    start_time = time.time()

    for m in known_methods:
        if time.time() - start_time >= timeout:
            # If timeout thershold is reached, then return the results up to that point
            return response

        try:
            response["results"].append(refute_with_model(problem, er, m))
        except Exception:
            logger.exception("%s failed to refute %s with the graph from %s", m.__name__, er.treatment, er.model)

    return response


def _is_refutable(er: EstimationResult) -> bool:
    """
    Tells if there is something to refute in an estimation.

    Unidentifiable effects have no numeric estimate. When the graph has no path from the feature to the target the effect is
    zero by definition, not estimated from the data, and DoWhy can't refute it.
    """
    if er is None or er.estimate is None or er.estimate.value is None:
        return False
    if getattr(er.estimand, "no_directed_path", False):
        return False
    return not math.isnan(er.estimate.value)


def refute_all_results(
    problem: Problem,
    max_seconds_global: int = 180,
    max_seconds_model: int = 25,
    verbose: bool = False,
    max_workers=None,
    seed: int = None,
):
    """
    Refutes all estimation results using all known refutation models within given time constraints.

    Args:
        problem (Problem): The problem instance containing the dataset and estimation results.
        max_seconds_global (int, optional): The maximum time allowed for the global refutation process. Defaults to 180 seconds.
        max_seconds_model (int, optional): The maximum time allowed for each model's refutation process. Defaults to 25 seconds.
        verbose (bool, optional): If True, prints warnings and errors. Defaults to False.
        max_workers (int, optional): The maximum number of workers to use. Defaults to the number of CPU cores.
        seed (int, optional): Makes the tests repeatable. Defaults to None, a different result each time.

    Returns:
        Problem: The problem instance with the refutation results added.
    """
    sorted_results = list(
        sorted(
            filter(_is_refutable, [item for sublist in problem.estimation_results.values() for item in sublist or []]),
            key=lambda x: x.estimate.value,
            reverse=True,
        )
    )
    refutation_results = {key: [] for key in problem.estimation_results.keys()}

    if max_workers is None:
        max_workers = cpu_count()

    with ProcessPool(max_workers=max_workers) as pool:
        futures = [
            pool.schedule(refute_estimation, args=(problem, er, max_seconds_model, seed)) for er in sorted_results
        ]

        done, not_done = wait(futures, timeout=max_seconds_global)

        if not_done:
            # Leaving the `with` block waits for everything still scheduled, so stop the pool or the limit has no effect
            logger.warning("Refutation reached %s seconds, %d estimates left", max_seconds_global, len(not_done))
            pool.stop()

        for future in filter(lambda f: f in done, futures):
            try:
                future_result = future.result()
                refutation_results[future_result["model"]] += future_result["results"]
            except Exception:
                logger.exception("Refutation failed")

    return replace(problem, refutation_results=refutation_results)
