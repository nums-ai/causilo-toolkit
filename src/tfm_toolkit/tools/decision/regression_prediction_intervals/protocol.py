"""Calibration partitions within official train; never accepts test outcomes."""

import numpy as np
import pandas as pd
import hashlib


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


def verify_partition_provenance(frame, metadata, expected, *, seed=42):
    """Reconcile saved row identities and calibration policy with a pinned split.

    Train ordinals reconstruct original official-train order, so the pinned
    hash is checked directly rather than trusting a declared hash in metadata.
    Group/time proofs are recorded per train row when the regime requires them.
    Label integrity still depends on the versioned capture's source receipt.
    """
    required = {"partition", "row_position", "train_ordinal"}
    if not required <= set(frame):
        raise ValueError("Strict replay requires row_position and train_ordinal.")
    positions = frame.row_position.to_numpy(dtype=float)
    if not np.isfinite(positions).all() or np.any(positions < 0) or np.any(positions != np.floor(positions)):
        raise ValueError("row_position must contain nonnegative integers.")
    if len(np.unique(positions)) != len(positions):
        raise ValueError("Proper train, calibration, and test rows must be disjoint and unique.")
    if set(frame.partition) != {"proper_train", "calibration", "test"}:
        raise ValueError("Strict replay requires exactly the three declared partitions.")
    train = frame[frame.partition != "test"].copy()
    test = frame[frame.partition == "test"]
    ordinals = train.train_ordinal.to_numpy(dtype=float)
    if not np.isfinite(ordinals).all() or not np.array_equal(np.sort(ordinals), np.arange(len(train))):
        raise ValueError("Train ordinals must reconstruct each official train row exactly once.")
    train = train.sort_values("train_ordinal")
    def row_hash(values):
        return hashlib.sha256(np.asarray(values, dtype="<i8").tobytes()).hexdigest()
    if len(train) != expected["train_rows"] or len(test) != expected["test_rows"]:
        raise ValueError("Saved row counts do not match the pinned official split.")
    if row_hash(train.row_position) != expected["official_train_sha256"] or row_hash(test.row_position) != expected["official_test_sha256"]:
        raise ValueError("Saved official row identities/order do not match the pinned split.")
    if metadata.get("dataset") != expected["dataset"] or metadata.get("official_split") != expected["split_id"] or metadata.get("seed") != seed:
        raise ValueError("Dataset, split, or seed disagrees with the frozen benchmark plan.")
    for name in ("git_commit", "config", "versions", "checkpoint_revision", "device", "job_id", "capture_sha256"):
        if not metadata.get(name):
            raise ValueError(f"Missing required capture provenance: {name}")
    for partition in ("proper_train", "calibration", "test"):
        if row_hash(frame.loc[frame.partition == partition,"row_position"]) != metadata.get("row_hashes",{}).get(partition):
            raise ValueError(f"Capture row hash disagrees with saved {partition} rows.")
    regime = expected["regime"]
    grouped, temporal = regime in {"group", "group_time"}, regime in {"temporal", "group_time"}
    if grouped and "calibration_group" not in train:
        raise ValueError("Group provenance is required for this regime.")
    if temporal and "calibration_time" not in train:
        raise ValueError("Temporal provenance is required for this regime.")
    times = None
    if temporal:
        values = train.calibration_time
        times = pd.to_numeric(values, errors="coerce")
        if times.isna().any():
            times = pd.to_datetime(values, utc=True, errors="raise")
    proper, calibration = calibration_partition(len(train), regime=regime, seed=seed,
        groups=train.calibration_group if grouped else None, timestamps=times)
    for partition, indices in (("proper_train", proper), ("calibration", calibration)):
        if set(frame.loc[frame.partition == partition,"row_position"]) != set(train.row_position.iloc[indices]):
            raise ValueError("Saved calibration partition does not reproduce the prespecified policy.")
    if metadata.get("model_context"):
        from .context import CONTEXT_LIMIT, select_model_context
        proof=metadata["model_context"]
        pool=train.row_position.iloc[proper].to_numpy(dtype=np.int64)
        context=select_model_context(pool,seed=seed)
        if (proof.get("limit")!=CONTEXT_LIMIT or proof.get("seed")!=seed
                or proof.get("pool_rows")!=len(pool) or proof.get("fit_rows")!=len(context)
                or proof.get("pool_sha256")!=row_hash(pool) or proof.get("fit_sha256")!=row_hash(context)):
            raise ValueError("Model context does not reproduce the frozen proper-pool selection.")
    return {"row_identity_and_policy": "verified", "source_labels": "require independently checked source receipt in capture"}
