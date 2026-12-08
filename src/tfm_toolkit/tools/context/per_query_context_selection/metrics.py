"""Official errors and declared calibration summaries for saved predictions."""

import numpy as np
import pandas as pd


def score_predictions(expected, prediction, *, task, classes=None, normalize_probabilities=True):
    """Score aligned Series (regression) or explicit-class probability frames.

    Binary positive class is classes[1]. Class labels, including their order,
    must come from the training-side task metadata or prepared model. Values
    are checked before optional, explicitly reported float64 row normalization.
    Invalid output is never repaired or replaced after a model failure.
    """
    if not isinstance(expected, pd.Series) or expected.empty or expected.isna().any():
        raise ValueError("Expected labels must be a nonempty Series without missing values.")
    if not isinstance(prediction, (pd.Series, pd.DataFrame)) or not prediction.index.equals(expected.index):
        raise ValueError("Predictions must preserve query row identity and order.")
    if task == "regression":
        if not isinstance(prediction, pd.Series):
            raise ValueError("Regression requires a prediction Series.")
        values = np.column_stack((expected.to_numpy(float), prediction.to_numpy(float)))
        if not np.isfinite(values).all():
            raise ValueError("Regression labels and predictions must be finite.")
        return {"metric": "rmse", "error": float(np.sqrt(np.mean((values[:, 0] - values[:, 1]) ** 2)))}
    if task not in ("binary", "multiclass"):
        raise ValueError("Declare regression, binary, or multiclass task.")
    if classes is None or not isinstance(prediction, pd.DataFrame):
        raise ValueError("Classification requires a probability DataFrame and explicit classes.")
    class_index = pd.Index(classes)
    if not class_index.is_unique or len(classes) < 2 or not prediction.columns.equals(class_index):
        raise ValueError("Probability columns must exactly match the explicit unique class order.")
    if task == "binary" and len(classes) != 2:
        raise ValueError("Binary scoring requires exactly two classes.")
    if not expected.isin(classes).all():
        raise ValueError("Held-out labels contain a class absent from the declared model classes.")
    probabilities = prediction.to_numpy(float)
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or (probabilities > 1).any() or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-6)):
        raise ValueError("Probability rows must be finite, nonnegative, and sum to one.")
    if normalize_probabilities:
        probabilities = probabilities / probabilities.sum(axis=1, keepdims=True)
    from sklearn.metrics import log_loss, roc_auc_score
    # Encode explicitly so sklearn's sorted label conventions cannot reorder
    # arbitrary class labels relative to the supplied probability columns.
    codes = class_index.get_indexer(expected)
    calibration_loss = float(log_loss(codes, probabilities, labels=np.arange(len(classes))))
    if task == "binary":
        if len(np.unique(codes)) != 2:
            raise ValueError("Official binary AUROC is undefined for a one-class test fold.")
        metric, error = "1-auroc", 1 - float(roc_auc_score(codes, probabilities[:, 1]))
    else:
        metric, error = "log_loss", calibration_loss
    targets = np.eye(len(classes))[codes]
    brier = float(np.mean(np.sum((probabilities - targets) ** 2, axis=1)))
    confidence = probabilities.max(axis=1)
    correct = (probabilities.argmax(axis=1) == codes).astype(float)
    bins = np.minimum((confidence * 15).astype(int), 14)
    ece = sum(float(np.mean(bins == i)) * abs(float(correct[bins == i].mean()) - float(confidence[bins == i].mean()))
              for i in range(15) if np.any(bins == i))
    return {"metric": metric, "error": error, "log_loss": calibration_loss,
            "probability_normalization": "float64_rows" if normalize_probabilities else "none",
            "multiclass_brier_sum": brier, "confidence_ece_15_equal_width": ece,
            "classes": list(classes), "queries": len(expected)}
