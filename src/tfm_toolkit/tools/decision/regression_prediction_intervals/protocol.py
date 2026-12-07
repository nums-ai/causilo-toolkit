"""Calibration partitions within official train; never accepts test outcomes."""

import numpy as np
import pandas as pd


def calibration_partition(n_rows, *, regime="iid", seed=42, groups=None, timestamps=None):
    """Return positional proper-train/calibration rows or an explicit rejection.

    IID uses a seeded permutation. Group uses whole seeded groups until at
    least 20% of rows are reserved. Temporal uses the final whole timestamps.
    Group-time uses final whole groups ordered by their last timestamp and
    rejects overlapping time ranges rather than weakening either constraint.
    Minimum support is 50 calibration rows and two calibration groups.
    """
    if isinstance(n_rows, bool) or not isinstance(n_rows, int) or n_rows < 2:
        raise ValueError("n_rows must be an integer of at least two.")
    if regime not in {"iid", "group", "temporal", "group_time"}:
        raise ValueError("Unknown split regime.")
    target = int(np.ceil(.2 * n_rows))
    rng = np.random.default_rng(seed)
    grouped = regime in {"group", "group_time"}
    temporal = regime in {"temporal", "group_time"}
    if grouped:
        if groups is None or len(groups) != n_rows or pd.isna(groups).any():
            raise ValueError("Complete aligned group labels are required.")
        codes, unique = pd.factorize(groups, sort=False)
    if temporal:
        if timestamps is None or len(timestamps) != n_rows or pd.isna(timestamps).any():
            raise ValueError("Complete aligned timestamps are required.")
        times = np.asarray(timestamps)
    if regime == "iid":
        calibration = rng.permutation(n_rows)[:target]
    elif regime == "temporal":
        cutoff = np.sort(times)[-target]
        calibration = np.flatnonzero(times >= cutoff)
    else:
        order = rng.permutation(len(unique)) if regime == "group" else np.array(
            sorted(range(len(unique)), key=lambda g: times[codes == g].max(), reverse=True))
        selected = []
        count = 0
        for group in order:
            selected.append(group)
            count += int(np.sum(codes == group))
            if count >= target and len(selected) >= 2:
                break
        calibration = np.flatnonzero(np.isin(codes, selected))
    calibration = np.sort(calibration)
    proper = np.setdiff1d(np.arange(n_rows), calibration)
    if len(calibration) < 50 or not len(proper):
        raise ValueError("Ineligible: need 50 calibration rows and nonempty proper train.")
    if grouped and len(np.unique(codes[calibration])) < 2:
        raise ValueError("Ineligible: need at least two calibration groups.")
    if temporal and not times[proper].max() < times[calibration].min():
        raise ValueError("Ineligible: group-disjoint chronological calibration is impossible under this policy.")
    return proper, calibration
