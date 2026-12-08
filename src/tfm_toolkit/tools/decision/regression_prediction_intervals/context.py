"""Frozen common input-context selection, separate from the proper-train pool."""
import numpy as np

CONTEXT_LIMIT = 200000  # Pinned export's max_context, not a 2000-row cap.


def select_model_context(proper_positions, *, seed=42, limit=CONTEXT_LIMIT):
    """Uniform no-replacement positions, retaining original proper-pool order.

    This caller-side policy supplies identical input contexts across providers;
    it is not a claim their native sampling defaults coincide. Full proper-train
    rows still define calibration separation, target scale and slice cutpoints.
    Labels are not accepted. Below the cap every row/order remains unchanged.
    """
    rows=np.asarray(proper_positions)
    if (rows.ndim!=1 or not len(rows) or not np.issubdtype(rows.dtype,np.integer)
            or np.any(rows<0) or int(rows.max())>np.iinfo(np.int64).max
            or len(np.unique(rows))!=len(rows)):
        raise ValueError("Proper context positions must be unique nonnegative integers.")
    if isinstance(limit,bool) or not isinstance(limit,int) or limit<1:
        raise ValueError("Context limit must be a positive integer.")
    rows=rows.astype(np.int64,copy=True)
    if len(rows)<=limit:
        return rows
    local=np.random.default_rng(seed).choice(len(rows),size=limit,replace=False)
    return rows[np.sort(local)]


__all__=["CONTEXT_LIMIT","select_model_context"]
