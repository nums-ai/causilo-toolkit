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
    orders = {}
    for column in training:
        if isinstance(training[column].dtype, pd.CategoricalDtype):
            observed = set(training[column].dropna())
            orders[column] = [_category(value) for value in training[column].cat.categories if value in observed]
    return {"encoding": "categorical-json-v1", "columns": {
        c: "numeric" if c in numeric else "categorical" for c in training},
        "training_category_orders": orders}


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


def _decode_category(value):
    if pd.isna(value):
        return None
    if not isinstance(value, str) or not value.startswith("tfm-cat-v1:"):
        raise ValueError("Malformed categorical source bundle value.")
    kind, content = json.loads(value[len("tfm-cat-v1:"):])
    if kind == "string" and isinstance(content, str):
        return content
    if kind == "number" and isinstance(content, str):
        return float(content) if any(c in content for c in ".eE") else int(content)
    if kind == "datetime" and isinstance(content, str):
        if "T" in content:
            return datetime.datetime.fromisoformat(content)
        return datetime.time.fromisoformat(content) if ":" in content else datetime.date.fromisoformat(content)
    raise ValueError("Unknown categorical source scalar encoding.")


def decode_features(frame, schema, *, training=False):
    """Restore source values before inference; only fit training category levels.

    Query columns remain object-valued so unseen categories do not become
    missing values (which would incorrectly match missing training categories).
    """
    if schema.get("encoding") != "categorical-json-v1" or set(frame) != set(schema["columns"]):
        raise ValueError("Source feature schema does not match its CSV.")
    decoded = frame.copy()
    for column, kind in schema["columns"].items():
        if kind == "categorical":
            values = frame[column].map(_decode_category).astype(object)
            if training:
                order = schema.get("training_category_orders", {}).get(column)
                categories = [_decode_category(value) for value in order] if order is not None else None
                decoded[column] = pd.Categorical(values, categories=categories)
            else:
                decoded[column] = values
        elif kind != "numeric" or not pd.api.types.is_numeric_dtype(frame[column]):
            raise ValueError("Numeric source column changed during serialization.")
    return decoded
