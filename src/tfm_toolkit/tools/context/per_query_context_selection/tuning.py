"""Explicit source-inner-fold tuning; no outer-query labels enter this API.

Caller factories take a newly constructed policy and return a fresh predictor.
They own backend execution and must preserve the same context budget, source
pool and eligibility rules. Non-IID folds must be explicitly declared with the
matching groups or timestamps; invalid folds and any candidate failure raise.
No failed configurations are silently dropped and no fallback is substituted.
"""

from .inner_validation import choose_baseline
from .selectors import HybridContext, MixedFeatureContext


DEFAULT_MIXED_GRID = ((1., 1., 1.), (2., 1., 1.), (1., 2., 1.), (1., 1., 2.))
DEFAULT_FUSION_GRID = (.25, .5, .75)


def _tune(X_train, y_train, *, family, policy_type, configurations,
          predictor_factory, folds, score, regime, groups, times, prediction_method):
    if not configurations:
        raise ValueError("An explicit nonempty tuning grid is required.")
    # Validate the entire grid before starting any backend fit. These temporary
    # policy objects do not fit anything; each factory creates a fresh one.
    for configuration in configurations.values():
        policy_type(**configuration)
    candidates = {
        name: (lambda configuration=configuration: predictor_factory(policy_type(**configuration)))
        for name, configuration in configurations.items()
    }
    result = choose_baseline(
        X_train, y_train, candidates=candidates, folds=folds, score=score,
        regime=regime, groups=groups, times=times,
        prediction_method=prediction_method, query_batch_size=1)
    return dict(result, family=family, configurations=configurations,
                selected_configuration=configurations[result['selected']].copy())


def tune_mixed_weights(X_train, y_train, *, n_neighbors, predictor_factory,
                       folds, score, classification=False, grid=DEFAULT_MIXED_GRID,
                       policy_options=None, regime='iid', groups=None, times=None,
                       prediction_method='predict'):
    """Score an explicit ordered grid of (numeric, categorical, text) weights.

    ``policy_options`` may supply embedding columns and eligibility, but cannot
    override the budget, classification flag or grid weights. Return all fold
    scores, geometric errors, full configurations, selected configuration and
    validated folds. Ties use grid order, independently of query/test labels.
    ``prediction_method='predict_proba'`` supports official probability losses.
    Every prediction call contains exactly one validation query.
    """
    options = dict(policy_options or {})
    forbidden = {'n_neighbors', 'classification', 'numeric_weight',
                 'categorical_weight', 'text_weight'} & options.keys()
    if forbidden:
        raise ValueError(f"Grid-controlled options cannot be overridden: {sorted(forbidden)}")
    configurations = {}
    for i, weights in enumerate(grid):
        try:
            numeric, categorical, text = weights
        except (TypeError, ValueError) as exc:
            raise ValueError("Each mixed configuration requires three modality weights.") from exc
        configurations[f'mixed_{i:06d}'] = dict(
            options, n_neighbors=n_neighbors, classification=classification,
            numeric_weight=numeric, categorical_weight=categorical, text_weight=text)
    return _tune(X_train, y_train, family='mixed', policy_type=MixedFeatureContext,
                 configurations=configurations, predictor_factory=predictor_factory,
                 folds=folds, score=score, regime=regime, groups=groups, times=times,
                 prediction_method=prediction_method)


def tune_fusion_weights(X_train, y_train, *, n_neighbors, predictor_factory,
                        folds, score, classification=False, grid=DEFAULT_FUSION_GRID,
                        policy_options=None, regime='iid', groups=None, times=None,
                        prediction_method='predict'):
    """Score explicit hybrid fusion weights on the declared source inner folds.

    ``policy_options`` fixes modality, embedding, eligibility and leaf options.
    It cannot override n_neighbors, classification or fusion_weight. The same
    fresh-fit, single-query, complete-score and failure rules as mixed tuning
    apply. The default grid is prespecified; it makes no quality claim.
    """
    options = dict(policy_options or {})
    forbidden = {'n_neighbors', 'classification', 'fusion_weight'} & options.keys()
    if forbidden:
        raise ValueError(f"Grid-controlled options cannot be overridden: {sorted(forbidden)}")
    configurations = {
        f'hybrid_{i:06d}': dict(options, n_neighbors=n_neighbors,
                              classification=classification, fusion_weight=weight)
        for i, weight in enumerate(grid)
    }
    return _tune(X_train, y_train, family='hybrid', policy_type=HybridContext,
                 configurations=configurations, predictor_factory=predictor_factory,
                 folds=folds, score=score, regime=regime, groups=groups, times=times,
                 prediction_method=prediction_method)
