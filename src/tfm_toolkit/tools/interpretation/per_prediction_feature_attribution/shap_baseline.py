"""Direct original-column SHAP baseline with exact donor-row invariants.

This independently authored masker supplies the same whole-row donor replacement
game as ReplacementGame. SHAP owns permutation sampling and unchanged-row reuse.
No prediction values are cached by this adapter. All setup is timed per request.
"""

from importlib.metadata import version
from time import perf_counter

import numpy as np
import pandas as pd

from . import _same_dtype


class _DonorMasker:
    supports_delta_masking = False
    immutable_outputs = True

    def __init__(self, background, query):
        self.background = background.copy(deep=True)
        self.query = query.copy(deep=True)
        self.shape = background.shape
        # Exact equality avoids numerical isclose shortcuts that can change the
        # declared game. Equal missing values are unchanged donor cells too.
        invariants = []
        for column in background.columns:
            value = query[column].iloc[0]
            equal = (background[column].isna() if pd.isna(value)
                     else background[column].eq(value).fillna(False))
            invariants.append(equal.to_numpy(dtype=bool))
        self._invariants = np.column_stack(invariants)

    def invariants(self, x):
        return self._invariants.copy()

    def __call__(self, mask, x):
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.shape[1],):
            raise ValueError("Expected one Boolean mask per original feature.")
        rows = self.background.copy(deep=True)
        for position in np.flatnonzero(mask):
            column = rows.columns[position]
            rows[column] = self.query[column].iloc[np.zeros(len(rows), dtype=int)].set_axis(rows.index)
        # SHAP concatenates mask outputs as ndarrays. The prediction wrapper
        # restores the single frozen schema before calling the fitted backend.
        return (rows.to_numpy(dtype=object),)


def run_shap(predict, background, query, budget, batch_size, seed):
    """Return values, baseline, requests, scored_rows, elapsed_seconds.

    Query must be one DataFrame row with the same ordered columns and dtypes as
    the background. In particular categorical levels must already use a common
    declared schema; this adapter rejects mismatches rather than replacing novel
    categories with missing values. The scalar predictor must be deterministic
    and row-separable, returning a finite Series aligned to every input batch.
    ``batch_size`` caps actual backend rows, not SHAP's number of masks.
    """
    start = perf_counter()
    if version("shap") != "0.54.1":
        raise RuntimeError("This benchmark requires shap==0.54.1.")
    import shap

    if (not isinstance(background, pd.DataFrame) or background.empty
            or not background.columns.is_unique or not isinstance(query, pd.DataFrame)
            or len(query) != 1 or not query.columns.equals(background.columns)):
        raise ValueError("Use nonempty unique-column background and one query with identical ordered columns.")
    if any(not _same_dtype(background[column].dtype, query[column].dtype)
           for column in background.columns):
        raise ValueError("Background and query must have the same original-column dtypes.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError("budget must be a positive integer.")
    columns = background.columns.copy()
    dtypes = background.dtypes.copy()
    requests = scored_rows = 0

    def model(values):
        nonlocal requests, scored_rows
        array = np.asarray(values, dtype=object)
        if array.ndim != 2 or array.shape[1] != len(columns):
            raise ValueError("SHAP model inputs must retain every original feature.")
        outputs = []
        for first in range(0, len(array), batch_size):
            chunk = array[first:first + batch_size]
            frame = pd.DataFrame({column: pd.Series(chunk[:, j], dtype=dtypes.iloc[j])
                                  for j, column in enumerate(columns)})
            # Preserve even nonstring original feature labels and column order.
            frame = frame.reindex(columns=columns)
            result = predict(frame)
            requests += 1
            scored_rows += len(frame)
            if not isinstance(result, pd.Series) or not result.index.equals(frame.index):
                raise ValueError("Scalar predictor must return a Series aligned to input rows.")
            output = result.to_numpy(dtype=float)
            if output.shape != (len(frame),) or not np.isfinite(output).all():
                raise ValueError("Scalar predictor must return one finite value per row.")
            outputs.append(output)
        return np.concatenate(outputs) if outputs else np.empty(0, dtype=float)

    masker = _DonorMasker(background, query)
    explainer = shap.PermutationExplainer(model, masker, seed=seed,
                                         feature_names=list(columns))
    # Number of mask blocks is bounded independently of the backend row cap.
    result = explainer(query.to_numpy(dtype=object), max_evals=budget,
                       batch_size=max(1, batch_size // len(background)), silent=True)
    values = np.asarray(result.values[0], dtype=float)
    baseline = float(result.base_values[0])
    if not np.isfinite(values).all() or not np.isfinite(baseline):
        raise ValueError("SHAP returned nonfinite explanation values.")
    return values, baseline, requests, scored_rows, perf_counter() - start
