"""Original-file AQuA tabular loading; never download or corrupt data here."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

AQUA_REVISION = "84d3abd1c6e64b09057de854c4f908e733598457"
ADULT_COLUMNS = ("age workclass fnlwgt education education-num marital-status occupation "
                 "relationship race sex capital-gain capital-loss hours-per-week native-country target").split()
MUSHROOM_COLUMNS = ("target cap-shape cap-surface cap-color bruises odor gill-attachment "
                    "gill-spacing gill-size gill-color stalk-shape stalk-root stalk-surface-above-ring "
                    "stalk-surface-below-ring stalk-color-above-ring stalk-color-below-ring veil-type "
                    "veil-color ring-number ring-type spore-print-color population habitat").split()
CAR_COLUMNS = "buying maint doors persons lug_boot safety target".split()
BEAN_COLUMNS = ("Area Perimeter MajorAxisLength MinorAxisLength AspectRation Eccentricity "
                "ConvexArea EquivDiameter Extent Solidity roundness Compactness ShapeFactor1 "
                "ShapeFactor2 ShapeFactor3 ShapeFactor4 Class").split()
COMPAS_COLUMNS = ("Two_yr_Recidivism Number_of_Priors score_factor Age_Above_FourtyFive "
                  "Age_Below_TwentyFive African_American Asian Hispanic Native_American Other Female Misdemeanor").split()
CREDIT_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]
FILES = {
    "credit_fraud": ("creditcard.csv",),
    "mushrooms": ("agaricus-lepiota.data",),
    "adult": ("adult.data", "adult.test"),
    "dry_bean": ("Dry_Bean_Dataset.xlsx",),
    "compas": ("propublica_data_for_fairml.csv",),
    "car_evaluation": ("car.data",),
}


@dataclass(frozen=True)
class TabularDataset:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    train_ids: tuple[str, ...]
    test_ids: tuple[str, ...]
    classes: tuple[Any, ...]
    manifest: dict


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path: Path, columns: list[str], *, headerless=False, skiprows=0) -> pd.DataFrame:
    if path.suffix == ".xlsx":
        table = pd.read_excel(path, engine="openpyxl")
    else:
        table = pd.read_csv(path, header=None if headerless else 0, skiprows=skiprows)
    if headerless:
        if len(table.columns) != len(columns):
            raise ValueError(f"{path.name}: expected {len(columns)} columns.")
        table.columns = columns
    if list(table.columns) != columns or table.empty:
        raise ValueError(f"{path.name}: unexpected or empty source schema; expected {columns}.")
    if table.isna().any().any():
        raise ValueError(f"{path.name}: missing CSV fields are not allowed; preserve '?' tokens.")
    return table


def load_aqua_dataset(name: str, directory: str | Path, *, adult_test_header: str = "upstream") -> TabularDataset:
    """Read original files and reconstruct AQuA's untouched outer partition.

    ``adult_test_header='upstream'`` skips comment and first actual test row,
    matching AQuA ``read_csv(header=1, names=...)``. ``'official'`` retains
    every official test row and is an explicitly different reconstruction.
    Features remain raw; estimators must fit preprocessing within each fold.
    Labels alone are encoded in sorted source-label order.
    """
    if name not in FILES:
        raise ValueError(f"Unknown AQuA tabular dataset: {name!r}.")
    if adult_test_header not in {"upstream", "official"}:
        raise ValueError("adult_test_header must be 'upstream' or 'official'.")
    directory = Path(directory)
    paths = [directory / filename for filename in FILES[name]]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required original source file: {path}")
    source_hashes = {path.name: _sha256(path) for path in paths}
    specs = {
        "credit_fraud": (CREDIT_COLUMNS, "Class", False),
        "mushrooms": (MUSHROOM_COLUMNS, "target", True),
        "dry_bean": (BEAN_COLUMNS, "Class", False),
        "compas": (COMPAS_COLUMNS, "Two_yr_Recidivism", False),
        "car_evaluation": (CAR_COLUMNS, "target", True),
        "adult": (ADULT_COLUMNS, "target", True),
    }
    columns, target, headerless = specs[name]
    table = _read(paths[0], columns, headerless=headerless)
    source_ids = [f"{name}/{paths[0].name}:row:{i}" for i in range(len(table))]
    if name == "adult":
        # row numbers count data records, excluding the file's leading comment.
        with paths[1].open() as stream:
            if not stream.readline().startswith("|1x3 Cross validator"):
                raise ValueError("adult.test: expected original leading cross-validator comment.")
        skip = 2 if adult_test_header == "upstream" else 1
        test = _read(paths[1], columns, headerless=True, skiprows=skip)
        source_ids.extend(f"{name}/{paths[1].name}:row:{i}" for i in range(skip - 1, len(test) + skip - 1))
        train_positions = np.arange(len(table))
        test_positions = np.arange(len(table), len(table) + len(test))
        table = pd.concat([table, test], ignore_index=True)
        # Source labels differ only by surrounding whitespace and test terminal period.
        table[target] = table[target].str.strip().str.removesuffix(".")
    else:
        from sklearn.model_selection import train_test_split
        train_positions, test_positions = train_test_split(
            np.arange(len(table)), test_size=.15, random_state=1,
            shuffle=True, stratify=table[target],
        )
    labels = table.pop(target)
    if name == "credit_fraud":
        table = table.drop(columns="Time")
    if name in {"credit_fraud", "dry_bean", "compas"}:
        try:
            numeric = table.to_numpy(dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name}: all feature fields must be numeric.") from exc
        if not np.isfinite(numeric).all():
            raise ValueError(f"{name}: all numeric features must be finite.")
    allowed = {
        "credit_fraud": {0, 1}, "compas": {0, 1}, "adult": {"<=50K", ">50K"},
        "mushrooms": {"e", "p"}, "car_evaluation": {"unacc", "acc", "good", "vgood"},
        "dry_bean": {"SEKER", "BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SIRA"},
    }[name]
    if not set(pd.unique(labels)).issubset(allowed) or labels.isna().any():
        raise ValueError(f"{name}: unexpected source labels.")
    classes = tuple(sorted(pd.unique(labels)))
    encoded = pd.Series(pd.Index(classes).get_indexer(labels), name=target)
    if len(classes) < 2:
        raise ValueError("Source must contain at least two label classes.")
    ids = np.asarray(source_ids)
    train_ids, test_ids = tuple(ids[train_positions]), tuple(ids[test_positions])
    manifest = {
        "dataset": name, "aqua_revision": AQUA_REVISION,
        "source_sha256": source_hashes, "source_rows": len(table),
        "split": {"method": "official_files" if name == "adult" else "stratified_train_test_split",
                  "test_size": None if name == "adult" else .15,
                  "random_state": None if name == "adult" else 1,
                  "adult_test_header": adult_test_header if name == "adult" else None},
        "train_rows": len(train_ids), "test_rows": len(test_ids),
        "train_ids_sha256": hashlib.sha256("\n".join(train_ids).encode()).hexdigest(),
        "test_ids_sha256": hashlib.sha256("\n".join(test_ids).encode()).hexdigest(),
        "class_labels": [x.item() if isinstance(x, np.generic) else x for x in classes],
        "feature_columns": list(table.columns), "preprocessing": "none; label encoding only",
        "pandas_version": pd.__version__,
    }
    if name != "adult":
        import sklearn
        manifest["sklearn_version"] = sklearn.__version__
    return TabularDataset(
        table.iloc[train_positions].reset_index(drop=True), encoded.iloc[train_positions].reset_index(drop=True),
        table.iloc[test_positions].reset_index(drop=True), encoded.iloc[test_positions].reset_index(drop=True),
        train_ids, test_ids, tuple(range(len(classes))), manifest,
    )


def grouped_oof_folds(X: pd.DataFrame, y: pd.Series, *, n_splits: int = 5, seed: int = 42) -> tuple[int, ...]:
    """Stratify deterministic folds while grouping identical raw feature rows.

    Grouping uses every feature, excludes the index and labels, and retains
    conflicting-label duplicates together. Fails if any context loses a class.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
        raise ValueError("X must be a nonempty DataFrame with unique columns.")
    if not isinstance(y, pd.Series) or not X.index.equals(y.index) or y.isna().any():
        raise ValueError("y must be nonmissing and match X index exactly.")
    if isinstance(n_splits, bool) or not isinstance(n_splits, int) or n_splits < 2:
        raise ValueError("n_splits must be an integer at least two.")
    groups = X.groupby(list(X.columns), sort=False, dropna=False, observed=True).ngroup().to_numpy()
    if len(np.unique(groups)) < n_splits or y.nunique() < 2:
        raise ValueError("Need at least n_splits feature groups and two classes.")
    folds = np.full(len(X), -1, dtype=int)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (train, valid) in enumerate(splitter.split(X, y, groups)):
        if set(y.iloc[train]) != set(y):
            raise ValueError("Every OOF training context must retain every label class.")
        folds[valid] = fold
    if (folds < 0).any() or len(np.unique(folds)) != n_splits:
        raise ValueError("Unable to construct every requested OOF fold.")
    return tuple(int(value) for value in folds)
