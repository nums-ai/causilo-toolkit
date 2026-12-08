"""Tune supervised leaf similarity on declared training-side inner folds.

Each candidate/fold receives a new LeafContext and predictor. The caller owns
backend execution and official scoring; outer-query labels are not inputs.
Invalid grids, folds, scores and candidate failures propagate without fallback.
"""

from collections.abc import Mapping
from numbers import Integral

from .inner_validation import choose_baseline
from .selectors import LeafContext


DEFAULT_LEAF_GRID = ((64, 4), (64, 6), (128, 4), (128, 6))


def _positive_integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def tune_leaf_parameters(X_train, y_train, *, n_neighbors, predictor_factory,
                         folds, score, classification=False, grid=DEFAULT_LEAF_GRID,
                         policy_options=None, regime="iid", groups=None, times=None,
                         prediction_method="predict"):
    """Score explicit (iterations, depth) pairs with fresh inner-fold fits.

    ``policy_options`` may fix seed (default 42), thread_count (default 1),
    eligibility and tie_by_index, where supported by LeafContext. It cannot
    override the budget, classification flag or grid parameters. CatBoost CPU
    depths are restricted to 1..16; iterations and thread_count must be positive
    integers. The complete grid is validated before any predictor is created.

    Returns every configuration and its fold/geometric errors, the selected
    configuration and validated folds. Equal scores use explicit grid order.
    Every prediction call contains one held-out query; predict_proba is allowed.
    Non-IID folds require aligned groups/timestamps through choose_baseline.
    """
    n_neighbors = _positive_integer(n_neighbors, "n_neighbors")
    if not isinstance(classification, bool):
        raise ValueError("classification must be boolean.")
    if policy_options is not None and not isinstance(policy_options, Mapping):
        raise ValueError("policy_options must be a mapping or None.")
    options = dict(policy_options or {})
    forbidden = {"n_neighbors", "classification", "iterations", "depth"} & options.keys()
    if forbidden:
        raise ValueError(f"Grid-controlled options cannot be overridden: {sorted(forbidden)}")
    unknown = options.keys() - {"seed", "thread_count", "eligibility", "tie_by_index"}
    if unknown:
        raise ValueError(f"Unsupported leaf policy options: {sorted(unknown)}")
    options["thread_count"] = _positive_integer(options.get("thread_count", 1), "thread_count")
    seed = options.get("seed", 42)
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    options["seed"] = int(seed)
    if options.get("eligibility") is not None and not callable(options["eligibility"]):
        raise ValueError("eligibility must be callable or None.")
    if "tie_by_index" in options and not isinstance(options["tie_by_index"], bool):
        raise ValueError("tie_by_index must be boolean.")
    try:
        pairs = list(grid)
    except TypeError as error:
        raise ValueError("An explicit nonempty leaf tuning grid is required.") from error
    if not pairs:
        raise ValueError("An explicit nonempty leaf tuning grid is required.")
    configurations = {}
    for index, pair in enumerate(pairs):
        try:
            iterations, depth = pair
        except (TypeError, ValueError) as error:
            raise ValueError("Each leaf configuration requires iterations and depth.") from error
        iterations = _positive_integer(iterations, "iterations")
        depth = _positive_integer(depth, "depth")
        if depth > 16:
            raise ValueError("CatBoost CPU depth must be within 1..16.")
        configurations[f"leaf_{index:06d}"] = dict(options, n_neighbors=n_neighbors,
            classification=classification, iterations=iterations, depth=depth)
    # Construct all policies before fitting; reject even a late unsupported
    # option/configuration before a costly backend fit has started.
    for configuration in configurations.values():
        LeafContext(**configuration)
    candidates = {
        name: (lambda configuration=configuration: predictor_factory(LeafContext(**configuration)))
        for name, configuration in configurations.items()
    }
    result = choose_baseline(X_train, y_train, candidates=candidates, folds=folds,
        score=score, regime=regime, groups=groups, times=times,
        prediction_method=prediction_method, query_batch_size=1)
    return dict(result, family="leaf", configurations=configurations,
                selected_configuration=configurations[result["selected"]].copy())
