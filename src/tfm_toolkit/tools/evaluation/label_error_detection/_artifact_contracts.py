"""Closed scientific artifact contracts; source evidence still needs job review."""
import hashlib
from importlib.resources import files
import json
from pathlib import Path
import re

import numpy as np

from .noise import calibrated_class_matrix
from ._provenance import source_file_sha256


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def protocol():
    return json.loads(files('tfm_toolkit.tools.evaluation.label_error_detection').joinpath('protocol.json').read_text())


def _hex(value, length=64):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{' + str(length) + '}', value) is not None


def seal_noise_artifact(artifact, *, producer, replay_verified):
    return {'schema': 'aqua-noise-artifact-v1', 'producer': producer,
            'producer_source_sha256': source_file_sha256(Path(__file__).with_name(producer + '.py')),
            'deterministic_replay_verified': bool(replay_verified),
            'data_manifest_sha256': digest_json(artifact['data_manifest']),
            'row_ids_sha256': digest_json(artifact['row_ids']),
            'observed_labels_sha256': digest_json(artifact['observed_labels']),
            'recipe_sha256': digest_json(artifact['noise_manifest'])}


def validate_reference(data, evidence, *, checkpoint_path, simifeat, inspect_checkpoint=False):
    frozen = protocol()
    if evidence.get('source_sha256') != frozen['reference_source_sha256']:
        raise ValueError('AQuA reference source hashes do not match the exact frozen modules.')
    expected = dict(frozen['mlp_config'], input_dim=data.X_train.shape[1])
    if data.manifest['dataset'] == 'car_evaluation':
        expected.update(epochs=200, layers=[10])
    prep = evidence.get('preprocessing', {})
    if (evidence.get('model_config') != expected or evidence.get('recipe_version') != 'aqua-tabular-reference-v1' or
            prep.get('shape') != list(data.X_train.shape) or prep.get('dtype') != 'float32' or
            not _hex(prep.get('features_sha256')) or prep.get('scaler_scope') != 'outer training features only' or
            evidence.get('data_source_sha256') != data.manifest['source_sha256'] or
            evidence.get('training_label_role') != ('observed_outer_training_labels_simi_feat' if simifeat else 'original_outer_training_labels')):
        raise ValueError('AQuA reference model/preprocessing recipe or data identity is incomplete.')
    from ._reference_preprocessing import preprocess_upstream
    _, expected_preprocessing = preprocess_upstream(data)
    # Float64 fit statistics can differ by a few ulps between the pinned
    # reference and evaluation NumPy/sklearn runtimes. The transformed float32
    # feature digest and every other preparation field must still match exactly.
    statistic_keys = ('scaler_mean', 'scaler_scale')
    same_statistics = True
    tolerance = 64 * np.finfo(np.float64).eps
    for key in statistic_keys:
        actual, expected_statistic = np.asarray(prep.get(key)), np.asarray(expected_preprocessing[key])
        if (actual.dtype.kind not in 'fiu' or actual.shape != expected_statistic.shape or
                not np.isfinite(actual).all() or
                not np.allclose(actual, expected_statistic, rtol=tolerance, atol=tolerance)):
            same_statistics = False
    if (not same_statistics or
            {k: v for k, v in prep.items() if k not in statistic_keys} !=
            {k: v for k, v in expected_preprocessing.items() if k not in statistic_keys}):
        raise ValueError('AQuA reference transformed features, categories or scaler differ from the frozen preparation.')
    if (not _hex(evidence.get('git_commit'), 40) or evidence.get('device') not in ('cpu', 'cuda:0') or
            evidence.get('versions') != frozen['reference_runtime_versions'] or
            not (str(evidence.get('job_id', '')).isdigit() or _hex(evidence.get('request_id'), 32))):
        raise ValueError('AQuA reference execution provenance is incomplete.')
    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    if (checkpoint is None or not checkpoint.is_file() or checkpoint.stat().st_size > 16 * 1024 * 1024 or not _hex(evidence.get('reference_checkpoint_sha256')) or
            source_file_sha256(checkpoint) != evidence['reference_checkpoint_sha256']):
        raise ValueError('Retain and verify the actual trained AQuA reference checkpoint.')
    if simifeat and (evidence.get('simifeat_config') != frozen['simifeat_config'] or
                     evidence.get('source_behavior') != 'same model/Adam state retained across both passes; not strictly OOF' or
                     evidence.get('tie_policy') != 'flagged first, stable source input order' or
                     evidence.get('includes_feature_model_training') is not True):
        raise ValueError('Exact SimiFeat configuration, continuation, or tie policy is missing.')
    if inspect_checkpoint:
        # Run only where Torch is already approved/installed. Never unpickle
        # arbitrary objects or load checkpoint tensors onto a GPU for inspection.
        import torch
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        required_source = ('git_commit', 'job_id', 'seed', 'source_sha256', 'preprocessing',
                           'model_config', 'training_label_role', 'recipe_version', 'data_source_sha256',
                           'device', 'versions', 'dataset', 'aqua_revision')
        source = state.get('source', {})
        if (state.get('model_config') != expected or
                any(source.get(k) != evidence.get(k) for k in required_source)):
            raise ValueError('Stored checkpoint configuration/source differs from the reference receipt.')
        widths = [data.X_train.shape[1]] + (expected['layers'] or
                                          [data.X_train.shape[1] // 2, data.X_train.shape[1] // 4])
        shapes = {}
        for i, (before, after) in enumerate(zip(widths, widths[1:])):
            shapes[f'model.model.{i * 3}.weight'] = (after, before)
            shapes[f'model.model.{i * 3}.bias'] = (after,)
        shapes.update({'output_layer.weight': (len(data.classes), widths[-1]),
                       'output_layer.bias': (len(data.classes),)})
        tensors = state.get('model', {})
        if (set(tensors) != set(shapes) or any(not isinstance(tensors[k], torch.Tensor) or
                tuple(tensors[k].shape) != shape or not torch.isfinite(tensors[k]).all()
                for k, shape in shapes.items()) or not state.get('optimizer', {}).get('state') or
                not state.get('optimizer', {}).get('param_groups')):
            raise ValueError('Reference checkpoint lacks the expected finite MLP tensors/trained Adam state.')


def validate_noise_recipe(data, artifact, *, feature_checkpoint=None, inspect_checkpoint=False):
    noise = artifact['noise_manifest']
    method = noise['mechanism']
    frozen = protocol()
    if noise.get('source_sha256') != frozen['noise_source_sha256'][method]:
        raise ValueError('Noise mechanism does not have its exact pinned upstream source hashes.')
    if method == 'class_dependent':
        expected = calibrated_class_matrix(data.y_train, noise['nominal_rate'])
        actual = np.asarray(noise.get('transition_matrix'), dtype=float)
        if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-12, rtol=0):
            raise ValueError('Class-dependent transition matrix differs from the frozen rate calibration.')
    producer = 'aqua_reference' if method == 'instance_dependent' else 'prepare_noise'
    expected_seal = seal_noise_artifact(artifact, producer=producer, replay_verified=True)
    # Retained artifacts remain replayable after compatible validator changes.
    # Only explicitly reviewed historical producer bytes are accepted; the rest
    # of the exact recipe and every content digest is still checked below.
    actual_source = artifact.get('integrity', {}).get('producer_source_sha256')
    historical = frozen.get('reviewed_historical_producers', {}).get(producer, [])
    if actual_source in historical:
        expected_seal['producer_source_sha256'] = actual_source
    if artifact.get('integrity') != expected_seal:
        raise ValueError('Noise artifact lacks the checked producer/replay/integrity receipt.')
    if method == 'instance_dependent':
        feature = noise.get('feature_model', {})
        if feature.get('seed') != noise['seed']:
            raise ValueError('Instance-noise feature model seed differs from the frozen repetition.')
        validate_reference(data, feature, checkpoint_path=feature_checkpoint, simifeat=False,
                           inspect_checkpoint=inspect_checkpoint)
