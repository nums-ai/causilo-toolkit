"""Preserve categorical labels across sklearn-style target validation."""
import numpy as np
import pandas as pd


def encode_class_labels(labels):
    # Factorize observed values, not categorical metadata/order. This also
    # supports fractional and mixed-type categorical labels that sklearn's
    # target validator would otherwise treat as continuous/unknown.
    codes, classes = pd.factorize(labels.astype(object), sort=True)
    if (codes < 0).any():
        raise ValueError('Classification labels must be observed.')
    return pd.Series(codes, index=labels.index, name=labels.name), tuple(classes)


def decode_classes(values, classes):
    if classes is None:
        return values
    values = np.asarray(values)
    if (not np.isfinite(values).all() or not (values == np.floor(values)).all()
            or (values < 0).any() or (values >= len(classes)).any()):
        raise ValueError('Classifier returned a value outside its encoded class map')
    return [classes[int(value)] for value in values]
