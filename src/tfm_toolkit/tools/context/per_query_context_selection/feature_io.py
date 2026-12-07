"""Preserve training-declared categorical semantics across source CSV bundles."""
import datetime
import json
import math

import numpy as np
import pandas as pd


def feature_schema(training):
    if not training.columns.is_unique or not all(isinstance(c, str) for c in training):
        raise ValueError("Source feature columns must be unique strings.")
    numeric = set(training.select_dtypes(include="number", exclude="complex").columns)
    return {"encoding": "categorical-json-v1", "columns": {
        c: "numeric" if c in numeric else "categorical" for c in training}}


def _category(value):
    if not pd.api.types.is_scalar(value):
        raise ValueError("Categorical bundle values must be supported scalars.")
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, str):
        item = ["string", value]
    elif isinstance(value, (bool, int)):
        item = ["number", str(int(value))]
    elif isinstance(value, float) and math.isfinite(value):
        # Preserve the original equality of integral float/int categories.
        item = ["number", str(int(value)) if value.is_integer() else repr(value)]
    elif isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        item = ["datetime", value.isoformat()]
    else:
        raise ValueError(f"Unsupported categorical bundle scalar: {type(value).__name__}")
    return "tfm-cat-v1:" + json.dumps(item, ensure_ascii=False, separators=(",", ":"))


def encode_features(frame, schema):
    if schema.get("encoding") != "categorical-json-v1":
        raise ValueError("Unknown source feature encoding.")
    columns = schema["columns"]
    if not frame.columns.is_unique or set(columns) != set(frame):
        raise ValueError("Source feature columns changed across the declared partition.")
    encoded = frame.copy()
    for column, kind in columns.items():
        if kind == "categorical":
            encoded[column] = frame[column].astype(object).map(_category)
        elif kind != "numeric" or not pd.api.types.is_numeric_dtype(frame[column]):
            raise ValueError("Source numeric feature schema changed.")
    return encoded
