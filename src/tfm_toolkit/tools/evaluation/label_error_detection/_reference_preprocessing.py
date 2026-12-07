"""Pinned AQuA tabular feature preparation, independent of model imports."""
import hashlib

import numpy as np
import pandas as pd


def preprocess_upstream(data):
    """Reconstruct upstream feature encoding and outer-training standardization.

    Non-Adult categorical vocabularies use original train + test features, as
    upstream does before its outer split. Adult's training file is encoded on
    its own. No held-out labels are accessed; outputs are training features only.
    """
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    name = data.manifest['dataset']
    train = data.X_train.copy()
    vocabulary = train if name == 'adult' else pd.concat([train, data.X_test], ignore_index=True)
    encodings = {}
    for column in train:
        if not pd.api.types.is_numeric_dtype(vocabulary[column].dtype):
            if vocabulary[column].nunique(dropna=False) / len(vocabulary) < .05:
                encoder = LabelEncoder().fit(vocabulary[column])
                train[column] = encoder.transform(train[column])
                encodings[column] = encoder.classes_.tolist()
    numeric = train.to_numpy(dtype=np.float32)
    if not np.isfinite(numeric).all():
        raise ValueError('Pinned tabular preprocessing requires finite numeric encoded features.')
    scaler = StandardScaler().fit(numeric)
    scaled = scaler.transform(numeric)
    return scaled, {'category_vocabularies': encodings,
                    'category_scope': 'original training file' if name == 'adult' else 'original outer train and test features',
                    'scaler_scope': 'outer training features only',
                    'scaler_mean': scaler.mean_.tolist(), 'scaler_scale': scaler.scale_.tolist(),
                    'features_sha256': hashlib.sha256(scaled.tobytes()).hexdigest(),
                    'dtype': str(scaled.dtype), 'shape': list(scaled.shape)}

