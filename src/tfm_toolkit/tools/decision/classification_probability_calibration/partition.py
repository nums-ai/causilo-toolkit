"""Deterministic official-train-only calibration partitions and nested budgets.

Frozen rules
------------
* IID: reserve ceil(pool_fraction * train_rows), capped so at least one row of
  every official-train class remains in model fit. Within each class, sample
  without replacement with the seeded generator. Allocate rows by largest
  proportional deficit, then independently order the reserved pool by the same
  rule using its realized class proportions. Budgets are prefixes of exactly
  128/512 rows, or explicit exclusions when the pool is smaller. Singleton
  classes stay in model fit; missing calibration classes are not repaired.
* Grouped: require group metadata for train and test, with no shared group.
  Seed-permute train groups, then reserve the nonempty group prefix nearest
  ceil(pool_fraction * train_rows), leaving at least one fit group. Ties choose
  fewer calibration rows. Pool rows follow that group order; within a group,
  retain official-train order. Budgets use the longest whole-group prefix no
  larger than the budget. A pool smaller than the requested budget, or a first
  group larger than the budget, is an explicit
  exclusion, even if a later smaller group might fit. Grouped CV greedily
  balances three disjoint group folds by row count; omit all folds at a budget
  unless all three training folds contain at least two rows of every declared
  official-train class.
* Temporal: require timestamp metadata, with every official-train time strictly
  before every test time. Reserve the nonempty chronological timestamp suffix
  nearest the same target, leaving at least one fit timestamp block. Ties choose
  fewer calibration rows. Pool/budgets are chronological whole-timestamp
  prefixes; no tied block is cut. Omit a requested budget if the full pool is
  smaller. Split eligible calibration timestamps into
  four consecutive blocks by timestamp count. Use up to three forward folds,
  training on all earlier blocks and validating on the next block. Skip a fold
  when its training rows lack two examples of any declared train class. Initial
  rows can remain unscored; omit selection folds if none are supportable.

Full always means the complete reserved pool. A base fit is identical across
budgets. Group/time reservations do not use class support to move future rows
or break groups. Such reservations can leave a class absent from model fit;
the caller must report a backend failure rather than repair using test labels.
No function reads test label values; groups and timestamps are metadata only.
The planner rejects a split when no disjoint nonempty fit/pool is possible.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _index(values, name):
    result = pd.Index(list(values), tupleize_cols=False)
    if not len(result) or not result.is_unique or result.hasnans:
        raise ValueError(f"{name} must be nonempty, unique, and non-missing.")
    return result


def _metadata(series, ids, name):
    if not isinstance(series, pd.Series) or not series.index.is_unique:
        raise ValueError(f"{name} must be a Series indexed by unique stable row IDs.")
    if not ids.isin(series.index).all():
        raise ValueError(f"{name} must cover the official partition row IDs.")
    result = series.loc[ids]
    if result.isna().any():
        raise ValueError(f"{name} must contain non-missing official-partition values.")
    return result


def normalized_times(series):
    values = series.tolist()
    numeric = [isinstance(value, (int, float, np.integer, np.floating))
               and not isinstance(value, (bool, np.bool_)) for value in values]
    if all(numeric):
        parsed = np.asarray(values)
        if not np.isfinite(parsed).all():
            raise ValueError("times must be finite.")
        return parsed, values
    if any(numeric):
        raise ValueError("times must not mix numeric and timestamp values.")
    try:
        timestamps = pd.to_datetime(series, utc=True, errors="raise")
    except (ValueError, TypeError) as error:
        raise ValueError("times must be comparable timestamps or numeric values.") from error
    if timestamps.isna().any():
        raise ValueError("times must contain non-missing timestamps.")
    return timestamps.to_numpy(), [stamp.isoformat() for stamp in timestamps]


def _factorize(values, name):
    try:
        codes, unique = pd.factorize(values, sort=False)
    except TypeError as error:
        raise ValueError(f"{name} must contain hashable scalar values.") from error
    if (codes < 0).any():
        raise ValueError(f"{name} must not contain missing values.")
    return codes, unique


def _deficit_order(codes, rng, *, length=None, capacities=None):
    """Return row positions by largest class deficit, with seeded tie order."""
    counts = np.bincount(codes)
    if capacities is None:
        capacities = counts.copy()
    length = int(np.sum(capacities)) if length is None else length
    weights = counts / len(codes)
    rows = [rng.permutation(np.flatnonzero(codes == label)) for label in range(len(counts))]
    priority = rng.permutation(len(counts))
    used = np.zeros(len(counts), dtype=int)
    result = np.empty(length, dtype=int)
    for position in range(length):
        deficit = (position + 1) * weights - used
        deficit[used >= capacities] = -np.inf
        selected = int(priority[np.argmax(deficit[priority])])
        result[position] = rows[selected][used[selected]]
        used[selected] += 1
    return result


def _nearest_prefix(counts, target):
    """Choose a nonempty prefix but retain at least one block outside it."""
    if len(counts) < 2:
        raise ValueError("At least two intact groups/timestamp blocks are needed for fit and calibration.")
    candidates = np.cumsum(counts)[:-1]
    return min(range(len(candidates)), key=lambda i: (abs(int(candidates[i])-target), int(candidates[i]))) + 1


def _prefix_budgets(block_sizes, regime):
    cumulative = np.cumsum(block_sizes)
    budgets, exclusions = {}, {}
    for budget in (128, 512):
        if cumulative[-1] < budget:
            exclusions[str(budget)] = (
                f"Eligible {regime} calibration pool has {int(cumulative[-1])} labels, fewer than {budget}.")
            continue
        eligible = cumulative[cumulative <= budget]
        if len(eligible):
            budgets[str(budget)] = list(range(int(eligible[-1])))
        else:
            exclusions[str(budget)] = (
                f"No complete {regime} prefix block fits within {budget} labels; "
                f"first block has {int(block_sizes[0])} rows.")
    budgets["full"] = list(range(int(cumulative[-1])))
    return budgets, exclusions


def _supported(codes, positions, classes):
    return bool(len(positions) and np.bincount(codes[positions], minlength=classes).min() >= 2)


def _group_folds(group_codes, label_codes, classes):
    unique = list(dict.fromkeys(group_codes.tolist()))
    if len(unique) < 3:
        return None
    counts = np.bincount(group_codes)
    # Stable ties retain the seeded pool order. No labels determine folds.
    ordered = sorted(unique, key=lambda group: -counts[group])
    assignments = [[], [], []]
    sizes = [0, 0, 0]
    for group in ordered:
        fold = int(np.argmin(sizes))
        assignments[fold].append(group)
        sizes[fold] += int(counts[group])
    folds = []
    for groups in assignments:
        valid = np.flatnonzero(np.isin(group_codes, groups))
        train = np.flatnonzero(~np.isin(group_codes, groups))
        if not len(valid) or not _supported(label_codes, train, classes):
            return None
        folds.append({"train": train.tolist(), "valid": valid.tolist()})
    return folds


def _temporal_folds(time_codes, label_codes, classes):
    unique = np.unique(time_codes)
    blocks = [block for block in np.array_split(unique, 4) if len(block)]
    folds = []
    for block in blocks[1:]:
        valid = np.flatnonzero(np.isin(time_codes, block))
        train = np.flatnonzero(time_codes < block[0])
        if len(valid) and _supported(label_codes, train, classes):
            folds.append({"train": train.tolist(), "valid": valid.tolist()})
    return folds or None


def make_calibration_plan(official_train_ids, official_test_ids, labels: pd.Series, *,
                          regime="iid", groups=None, times=None, seed=19,
                          pool_fraction=.25):
    """Return row-ID partitions, nested positional budgets and safe CV folds.

    ``labels`` may contain train rows only; test values are never needed.
    Group/time metadata must cover both official partitions so their boundary
    can be checked. Budget and fold positions index ``calibration_ids`` and the
    selected budget, respectively. Missing non-IID folds trigger raw selection
    fallback in the calibrator. For IID, the core supplies its frozen three-fold
    stratified CV, so this planner leaves ``selection_folds`` empty.
    """
    train = _index(official_train_ids, "official_train_ids")
    test = _index(official_test_ids, "official_test_ids")
    if len(train.intersection(test)):
        raise ValueError("Official train and test row IDs must be disjoint.")
    if regime not in ("iid", "grouped", "temporal"):
        raise ValueError("regime must be iid, grouped, or temporal.")
    if (not isinstance(pool_fraction, (int, float, np.integer, np.floating))
            or isinstance(pool_fraction, (bool, np.bool_))
            or not np.isfinite(pool_fraction) or not 0 < pool_fraction < 1):
        raise ValueError("pool_fraction must be strictly between zero and one.")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer for deterministic replay.")
    # This is the sole label lookup. No validation ever inspects test values.
    y_train = _metadata(labels, train, "labels")
    label_codes, classes = _factorize(y_train, "labels")
    n_classes = len(classes)
    rng = np.random.default_rng(seed)
    target = math.ceil(len(train) * pool_fraction)
    metadata = {}
    if regime == "iid":
        capacities = np.bincount(label_codes) - 1
        pool_size = min(target, int(capacities.sum()))
        if pool_size < 1:
            raise ValueError("Cannot reserve a calibration row while retaining every class in model fit.")
        reserved = _deficit_order(label_codes, rng, length=pool_size, capacities=capacities)
        order = _deficit_order(label_codes[reserved], rng)
        pool_positions = reserved[order]
        budgets = {str(budget): list(range(budget)) for budget in (128, 512) if pool_size >= budget}
        exclusions = {str(budget): f"Eligible IID calibration pool has {pool_size} labels, fewer than {budget}."
                      for budget in (128, 512) if pool_size < budget}
        budgets["full"] = list(range(pool_size))
        selection_folds = {}
    elif regime == "grouped":
        all_groups = _metadata(groups, train.append(test), "groups")
        codes, unique = _factorize(all_groups, "groups")
        train_groups, test_groups = codes[:len(train)], codes[len(train):]
        if set(train_groups) & set(test_groups):
            raise ValueError("Official train and test groups must be disjoint.")
        train_unique = np.unique(train_groups)
        ordered = rng.permutation(train_unique)
        group_counts = np.bincount(train_groups)
        sizes = group_counts[ordered].tolist()
        count = _nearest_prefix(sizes, target)
        chosen = ordered[:count]
        rank = np.full(len(group_counts), len(group_counts), dtype=int)
        rank[chosen] = np.arange(count)
        reserved = np.flatnonzero(rank[train_groups] < count)
        pool_positions = reserved[np.argsort(rank[train_groups[reserved]], kind="stable")]
        budgets, exclusions = _prefix_budgets(sizes[:count], "group")
        pool_groups = train_groups[pool_positions]
        selection_folds = {}
        for budget, selected in budgets.items():
            folds = _group_folds(pool_groups[selected], label_codes[pool_positions[selected]], n_classes)
            if folds:
                selection_folds[budget] = folds
        metadata["calibration_groups"] = all_groups.iloc[pool_positions].tolist()
    else:
        all_times = _metadata(times, train.append(test), "times")
        parsed, serialized = normalized_times(all_times)
        train_times, test_times = parsed[:len(train)], parsed[len(train):]
        if train_times.max() >= test_times.min():
            raise ValueError("Every official train time must be strictly before every test time.")
        order = np.argsort(train_times, kind="stable")
        _, sizes = np.unique(train_times[order], return_counts=True)
        reverse_count = _nearest_prefix(sizes[::-1], target)
        pool_size = int(sizes[-reverse_count:].sum())
        pool_positions = order[-pool_size:]
        pool_sizes = sizes[-reverse_count:]
        budgets, exclusions = _prefix_budgets(pool_sizes, "timestamp")
        # Time codes preserve strict timestamp ordering without float conversion.
        pool_time_codes = np.repeat(np.arange(reverse_count), pool_sizes)
        selection_folds = {}
        for budget, selected in budgets.items():
            folds = _temporal_folds(pool_time_codes[selected], label_codes[pool_positions[selected]], n_classes)
            if folds:
                selection_folds[budget] = folds
        metadata["calibration_times"] = [serialized[position] for position in pool_positions]
    pool_set = set(pool_positions.tolist())
    fit_positions = [position for position in range(len(train)) if position not in pool_set]
    if not fit_positions or not len(pool_positions):
        raise ValueError("A nonempty disjoint model fit and calibration pool are required.")
    return {"official_train_ids": train.tolist(), "model_fit_ids": train[fit_positions].tolist(),
            "calibration_ids": train[pool_positions].tolist(), "test_ids": test.tolist(),
            "budgets": budgets, "budget_exclusions": exclusions,
            "selection_folds": selection_folds, "regime": regime, **metadata}
