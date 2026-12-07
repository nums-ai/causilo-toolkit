"""Official TabArena scorer bridge, with explicit backend class order."""
import numpy as np
import pandas as pd


def evaluate_downstream(adapter, X_train, y_train, X_test, y_test, *, problem_type, metric):
    """Fit on intact training targets and return official lower-is-better loss.

    Targets enter only this downstream stage. The imputation interface never
    receives them. Probability columns are aligned before scoring; ROC AUC loss
    uses AutoGluon's error conversion (1-AUC), not an independently chosen sign.
    """
    from autogluon.core.data.label_cleaner import LabelCleaner
    from autogluon.core.metrics import get_metric
    if not y_train.index.equals(X_train.index) or not y_test.index.equals(X_test.index):
        raise ValueError('Downstream target rows must align with predictor rows')
    cleaner = LabelCleaner.construct(problem_type=problem_type, y=y_train)
    train_labels, test_labels = cleaner.transform(y_train), cleaner.transform(y_test)
    if train_labels.isna().any() or test_labels.isna().any():
        raise ValueError('Official label cleaning produced missing/unsupported labels')
    scorer = get_metric(metric=metric, problem_type=problem_type)
    prepared = adapter.prepare(X_train, train_labels)
    metadata = dict(problem_type=problem_type, metric=metric, loss_direction='lower_is_better')
    if problem_type == 'regression':
        predictions = prepared(X_test)
        if not predictions.index.equals(X_test.index) or not np.isfinite(predictions.to_numpy(dtype=float)).all():
            raise ValueError('Invalid downstream regression predictions')
        loss = scorer.error(test_labels.to_numpy(), predictions.to_numpy())
        saved = predictions.to_frame(name='prediction')
    else:
        probabilities = prepared.predict_proba(X_test)
        order = list(cleaner.ordered_class_labels_transformed)
        probabilities = probabilities.reindex(columns=order)
        values = probabilities.to_numpy(dtype=float)
        if (not np.isfinite(values).all() or (values < 0).any() or (values > 1).any()
                or not np.allclose(values.sum(axis=1), 1., atol=1e-5)):
            raise ValueError('Invalid or missing aligned class probabilities')
        scored = values[:, 1] if problem_type == 'binary' else values
        loss = scorer.error(test_labels.to_numpy(), scored)
        metadata.update(original_class_order=list(cleaner.ordered_class_labels),
                        encoded_class_order=order,
                        positive_class=cleaner.ordered_class_labels[1] if problem_type == 'binary' else None)
        saved = probabilities
    if not np.isfinite(loss):
        raise ValueError('Official scorer returned a nonfinite loss')
    return float(loss), saved, metadata
