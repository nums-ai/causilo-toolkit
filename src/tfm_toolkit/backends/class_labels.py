"""Preserve categorical floating labels across sklearn-style target validation."""
import numpy as np
import pandas as pd


def encode_fractional_classes(labels):
    values = labels.to_numpy()
    if np.issubdtype(values.dtype, np.floating) and not np.equal(values, np.floor(values)).all():
        codes, classes = pd.factorize(labels, sort=True)
        return pd.Series(codes, index=labels.index, name=labels.name), tuple(classes)
    return labels, None


def decode_classes(values, classes):
    if classes is None:
        return values
    values = np.asarray(values)
    if (not np.isfinite(values).all() or not (values == np.floor(values)).all()
            or (values < 0).any() or (values >= len(classes)).any()):
        raise ValueError('Classifier returned a value outside its encoded class map')
    return [classes[int(value)] for value in values]
