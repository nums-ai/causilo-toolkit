"""Independent numeric reconstruction metric matching the pinned MissBench rule."""
import numpy as np


def columnwise_nrmse(truth, prediction, missing):
    """Return mean NRMSE and scored/skipped masked column counts.

    Normalize each column by the population std of its masked true entries.
    Columns with std and RMSE both below 1e-3 contribute zero. Columns with
    std < 1e-3 but larger error are skipped. The upstream empty mean is 0;
    scorable=False exposes that case separately from prediction completion.
    """
    truth = np.asarray(truth)
    prediction = np.asarray(prediction)
    missing = np.asarray(missing)
    if truth.ndim != 2 or truth.shape != prediction.shape or missing.shape != truth.shape:
        raise ValueError('Truth, prediction and mask must be matching 2-D matrices.')
    if missing.dtype != bool:
        raise ValueError('Mask must be boolean, True for masked cells.')
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError('Metric requires finite matrices.')
    scores, skipped = [], 0
    for col in range(truth.shape[1]):
        selected = missing[:, col]
        if not selected.any():
            continue
        expected, actual = truth[selected, col], prediction[selected, col]
        rmse = np.sqrt(np.mean((expected - actual) ** 2))
        std = np.std(expected)
        if std < 1e-3:
            if rmse < 1e-3:
                scores.append(0.)
            else:
                skipped += 1
        else:
            scores.append(float(rmse / std))
    return dict(nrmse=float(np.mean(scores)) if scores else 0.,
                scorable=bool(scores), scored_columns=len(scores), skipped_columns=skipped,
                masked_cells=int(missing.sum()))
