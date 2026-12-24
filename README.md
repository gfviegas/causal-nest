# CausalNest
A nest of causal tools for building a full causal pipeline: from data treating, exploring to causal discovery and inference!

## Overview
CausalNest provides a comprehensive suite of tools for building a full causal pipeline, from data treatment and exploration to causal discovery and inference. The framework is organized into several modules:

- `dataset`: Tools for handling datasets, including missing data handling and feature type definitions.
- `discovery_models`: Implementations of various causal discovery algorithms.
- `distribution`: Functions for statistical distribution analysis.
- `estimation`: Methods for estimating causal effects.
- `knowledge`: Structures for encoding prior knowledge about causal relationships.
- `problem`: Defines the causal problem and integrates various components.
- `refutation_models`: Methods for refuting causal claims.
- `result`: Structures for storing and displaying results from causal discovery, estimation, and refutation.
- `stats`: Statistical functions for evaluating causal models.
- `utils`: Utility functions used across the framework.

## Getting started
Some discovery algorithms (PC, GES, CAM, the IAMB family...) run in R, so the easiest way to get everything working is the Docker image. It runs natively on Intel/AMD and on Apple Silicon:

```bash
docker compose up --build                                        # JupyterLab on http://localhost:8080 (the link with the token is in the logs)
docker compose run --rm causal-nest poe test                     # test suite
docker build --target runtime -t causal-nest .                   # smaller image, only with the library
```

Without Docker, you need [uv](https://docs.astral.sh/uv/). Algorithms written in R only work if you also have R and the packages listed in `docker/install_r_packages.R`; the tests that need them are skipped when `Rscript` is not found.

- Install: `uv sync` (add `--group notebooks` to run the notebooks)
- Test: `uv run poe test`
- Lint: `uv run poe lint`
- Format: `uv run poe format`

### Upgrading dependencies
Every version is pinned, so the image builds the same way every time. To upgrade:

| What | Where |
| --- | --- |
| Python packages | Move `exclude-newer` in `pyproject.toml`, then run `uv lock --upgrade` |
| R packages from CRAN and Bioconductor | `CRAN_SNAPSHOT` in the `Dockerfile` |
| R packages that were removed from CRAN (and RCIT, from GitHub) | Versions in `docker/install_r_packages.R` |
| R and Ubuntu | `R_VERSION` in the `Dockerfile` |

Then build the image and run the tests in it.

## Quick Example
Here is a quick example of how to use the CausalNest framework with the Sachs dataset:

```python
from cdt.data import load_dataset

from causal_nest.dataset import (
    Dataset,
    FeatureType,
    FeatureTypeMap,
    MissingDataHandlingMethod,
    estimate_feature_importances,
    handle_missing_data,
)
from causal_nest.discovery import applyable_models, discover_with_all_models
from causal_nest.estimation import estimate_all_effects
from causal_nest.problem import Problem
from causal_nest.refutation import refute_all_results
from causal_nest.result import generate_all_results


# The steps run in separate processes, so scripts need this guard (notebooks don't)
if __name__ == "__main__":
    sachs, sachs_ground_truth = load_dataset("sachs")

    # Define the dataset: its target and the type of each feature
    target = "plcg"
    feature_mapping = [FeatureTypeMap(feature=c, type=FeatureType.CONTINUOUS) for c in sachs.columns if c != target]
    dataset = Dataset(data=sachs, target=target, feature_mapping=feature_mapping)
    dataset = handle_missing_data(dataset, MissingDataHandlingMethod.FORWARD_FILL)
    dataset = estimate_feature_importances(dataset)
    print([(f.feature, round(f.importance, 3)) for f in dataset.feature_mapping])  # sorted by importance

    # Define the problem. The ground truth is optional, and so is `knowledge` (see `causal_nest.knowledge`)
    problem = Problem(dataset=dataset, description="Sachs", ground_truth=sachs_ground_truth)

    # Causal discovery, with every algorithm that suits the data
    print(applyable_models(problem))
    problem = discover_with_all_models(problem, max_seconds_model=90)

    found = [r for r in problem.discovery_results.values() if r]
    for result in sorted(found, key=lambda r: r.priority_score, reverse=True):
        print(result.model, result.priority_score, result.shd)

    # Effect of each feature on the target, according to each graph
    problem = estimate_all_effects(problem)

    # Try to refute these effects
    problem = refute_all_results(problem, max_seconds_global=300, max_seconds_model=120)

    # Draw the graphs. Each one is a DOT string, which Graphviz can render
    for model, dot in generate_all_results(problem).items():
        if dot is None:  # the algorithm timed out or failed
            continue
        with open(f"{model}.dot", "w") as file:
            file.write(dot)
```

For more detailed examples and usage, please refer to the notebooks directory.
