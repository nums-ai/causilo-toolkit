"""Tiny independent generated development cases; never benchmark confirmation.

No classifiers, datasets, Cleanlab source, or pilot artifacts are used. Latent
truth is generated here and stays in these evaluator-side tests. Settings are
frozen in the implementation; no assertion requires a positive quality delta.
"""
import json
import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.evaluation.label_error_detection.experimental_channel import (
    FROZEN_SETTINGS, rank_experimental_channel,
)


def generated(seed, *, n=384, k=3, imbalanced=False, noise=True, overlap=True):
    rng = np.random.default_rng(seed)
    prior = np.array([.75, .20, .05]) if imbalanced else np.full(k, 1 / k)
    center = rng.choice(k, size=n, p=prior)
    if overlap:
        logits = rng.normal(size=(n, k))
        logits[np.arange(n), center] += 2.5
        posterior = np.exp(logits - logits.max(axis=1, keepdims=True))
        posterior /= posterior.sum(axis=1, keepdims=True)
        latent = (rng.random(n)[:, None] > posterior.cumsum(axis=1)).sum(axis=1)
    else:
        posterior = np.eye(k)[center]
        latent = center.copy()
    transition = np.eye(k)
    if noise:
        transition = np.array([[.82, .16, .02], [.02, .96, .02], [.01, .01, .98]])
    scores = posterior @ transition
    observed = (rng.random(n)[:, None] > transition[latent].cumsum(axis=1)).sum(axis=1)
    y = pd.Series(observed)
    probabilities = pd.DataFrame(scores, columns=np.arange(k))
    return y, probabilities, latent != observed


def metrics(truth, scores, budget=20):
    # AP sums precision at each distinct-score threshold, weighted by its
    # fraction of positives. Equal scores share a threshold (not a tie oracle).
    truth = np.asarray(truth, dtype=bool)
    scores = np.asarray(scores)
    order = np.argsort(-scores, kind='stable')
    budget = min(budget, len(truth))
    found = 100 * float(truth[order[:budget]].mean())
    ap = None
    if truth.any():
        sorted_scores = scores[order]
        ends = np.flatnonzero(np.r_[sorted_scores[:-1] != sorted_scores[1:], True])
        positives = np.cumsum(truth[order])[ends]
        increments = np.diff(np.r_[0, positives])
        ap = float(np.sum((positives / (ends + 1)) * increments) / truth.sum())
    return {'planted_errors_per_100_reviews': found, 'injected_ap': ap}


def report(y, probabilities, truth):
    result = rank_experimental_channel(y, probabilities)
    queue = result.queue.sort_values('position')
    control = result.disagreement_queue.sort_values('position')
    given = probabilities.to_numpy()[np.arange(len(y)), probabilities.columns.get_indexer(y)]
    return {
        'rows': len(y), 'planted': int(np.sum(truth)),
        'experimental': metrics(truth, queue.review_score.to_numpy()),
        'raw_disagreement': metrics(truth, control.review_score.to_numpy()),
        'raw_self_confidence': metrics(truth, 1 - given),
        'fallback_rows': result.diagnostics['fallback_rows'],
    }


class ExperimentalChannelContracts(unittest.TestCase):
    def assert_contract(self, y, probabilities, result):
        n = len(y)
        self.assertEqual(sorted(result.queue.position), list(range(n)))
        self.assertEqual(sorted(result.disagreement_queue.position), list(range(n)))
        aligned = result.queue.sort_values('position')
        np.testing.assert_array_equal(aligned.observed_label.to_numpy(), y.to_numpy())
        self.assertTrue(np.isfinite(aligned.review_score).all())
        self.assertTrue((aligned.review_score >= 0).all())
        self.assertTrue((aligned.review_score <= aligned.disagreement_control_score).all())
        given = probabilities.to_numpy()[np.arange(n), probabilities.columns.get_indexer(y)]
        np.testing.assert_array_equal(aligned.given_probability, given)
        self.assertEqual(result.diagnostics['channel_rows'] + result.diagnostics['fallback_rows'], n)
        for evidence in result.diagnostics['channels']:
            self.assertFalse(set(evidence['anchor_positions']) & set(evidence['scored_positions']))

    def test_frozen_settings_and_complete_ordered_queues(self):
        self.assertEqual(FROZEN_SETTINGS['diagonal_pseudocount'], 32.)
        self.assertEqual(FROZEN_SETTINGS['anchor_fraction'], .1)
        self.assertEqual(FROZEN_SETTINGS['calibration_seed'], 1729)
        with self.assertRaises(TypeError):
            FROZEN_SETTINGS['anchor_fraction'] = .5
        y, probabilities, _ = generated(10103, imbalanced=True)
        y.index = probabilities.index = pd.Index(np.arange(len(y)) // 2 + 400)
        original_y, original_p = y.copy(deep=True), probabilities.copy(deep=True)
        result = rank_experimental_channel(y, probabilities)
        self.assert_contract(y, probabilities, result)
        pd.testing.assert_series_equal(y, original_y)
        pd.testing.assert_frame_equal(probabilities, original_p)
        pd.testing.assert_frame_equal(result.queue, rank_experimental_channel(y, probabilities).queue)
        permuted = rank_experimental_channel(y, probabilities[[2, 0, 1]])
        np.testing.assert_allclose(result.queue.sort_values('position').review_score,
                                   permuted.queue.sort_values('position').review_score, atol=1e-12)
        self.assertEqual(result.queue.position.tolist(), permuted.queue.position.tolist())

    def test_noiseless_confident_and_weak_correct_rare_rows_are_not_amplified(self):
        y = pd.Series([0] * 80 + [1] * 8)
        probabilities = pd.DataFrame([[.99, .01]] * 80 + [[.49, .51]] * 8, columns=[0, 1])
        result = rank_experimental_channel(y, probabilities)
        self.assert_contract(y, probabilities, result)
        np.testing.assert_array_equal(result.queue.review_score, np.zeros(len(y)))
        self.assertEqual(result.queue.position.tolist(), list(range(len(y))))

    def test_scored_observed_label_does_not_estimate_its_own_channel(self):
        y, probabilities, _ = generated(20207, noise=False)
        original = rank_experimental_channel(y, probabilities)
        position = 0
        fold = original.diagnostics['calibration_fold_ids'][position]
        changed_y = y.copy()
        changed_y.iloc[position] = (int(changed_y.iloc[position]) + 1) % 3
        changed = rank_experimental_channel(changed_y, probabilities)
        before = next(c for c in original.diagnostics['channels'] if c['scored_fold'] == fold)
        after = next(c for c in changed.diagnostics['channels'] if c['scored_fold'] == fold)
        self.assertEqual(before['channel'], after['channel'])
        self.assertEqual(before['anchor_counts'], after['anchor_counts'])

    def test_unidentifiable_rare_class_suppression_is_an_explicit_failure_limit(self):
        # World A: every label is correct but the backend suppresses the rare class.
        # World B: all latent classes are 0 and observed class-1 rows are errors.
        # Both expose identical (observed_y, p); the detector cannot distinguish them.
        y = pd.Series([0] * 120 + [1] * 8)
        probabilities = pd.DataFrame(np.tile([.95, .05], (128, 1)), columns=[0, 1])
        result = rank_experimental_channel(y, probabilities)
        self.assertEqual(result.diagnostics['fallback_rows'], len(y))
        self.assertTrue(result.queue.fallback_reason.str.contains('insufficient_anchors').all())
        self.assertEqual(result.queue.position.iloc[:8].tolist(), list(range(120, 128)))
        self.assertTrue((result.queue.review_score.iloc[:8] > 0).all())
        # These eight priorities are false positives in World A; this failure is
        # deliberately retained, not turned into a tuning or success assertion.
        no_errors = np.zeros(len(y), dtype=bool)
        hidden_errors = y.to_numpy() == 1
        self.assertEqual(metrics(no_errors, result.queue.sort_values('position').review_score)['planted_errors_per_100_reviews'], 0)
        self.assertEqual(metrics(hidden_errors, result.queue.sort_values('position').review_score)['planted_errors_per_100_reviews'], 40)

    def test_nonmajority_channel_falls_back_without_forcing_an_inverse(self):
        # Every predicted class has many confident anchors, but all observed
        # labels oppose its prediction. The majority-correct assumption fails.
        predicted = np.r_[np.zeros(640, dtype=int), np.ones(640, dtype=int)]
        probabilities = pd.DataFrame(np.eye(2)[predicted] * .98 + .01, columns=[0, 1])
        y = pd.Series(1 - predicted)
        result = rank_experimental_channel(y, probabilities)
        self.assert_contract(y, probabilities, result)
        self.assertEqual(result.diagnostics['fallback_rows'], len(y))
        self.assertTrue((result.queue.fallback_reason == 'channel_not_strictly_majority_correct').all())
        self.assertEqual(result.diagnostics['assumptions'], 'not identifiable or certified from observed labels and probabilities alone')

    def test_channel_reconstruction_failure_falls_back_per_row(self):
        predicted = np.r_[np.zeros(400, dtype=int), np.ones(400, dtype=int)]
        probabilities = pd.DataFrame(np.eye(2)[predicted] * .98 + .01, columns=[0, 1])
        y = pd.Series(1 - predicted)
        result = rank_experimental_channel(y, probabilities)
        # Here shrinkage dominates 20 contrary anchors; the fitted majority-
        # correct channel cannot reconstruct near-one-hot observed scores.
        self.assertEqual(result.diagnostics['fallback_rows'], len(y))
        self.assertTrue((result.queue.fallback_reason == 'probabilities_outside_fitted_channel').all())
        np.testing.assert_array_equal(result.queue.review_score, result.queue.disagreement_control_score)

    def test_seven_classes_and_errors_supported_by_the_model_remain_a_limit(self):
        y, probabilities, _ = generated(80863, k=7, noise=False)
        self.assert_contract(y, probabilities, rank_experimental_channel(y, probabilities))
        original = np.tile([0, 1], 64)
        observed = original.copy()
        observed[-20:] = 1 - observed[-20:]
        scores = pd.DataFrame(np.eye(2)[observed] * .98 + .01, columns=[0, 1])
        result = rank_experimental_channel(pd.Series(observed), scores)
        np.testing.assert_array_equal(result.queue.review_score, np.zeros(len(observed)))
        truth = original != observed
        measured = metrics(truth, result.queue.sort_values('position').review_score)
        self.assertEqual(measured['planted_errors_per_100_reviews'], 0)

    def test_invalid_inputs_and_no_truth_parameter(self):
        y = pd.Series([0, 1, 0, 1])
        probabilities = pd.DataFrame([[.8, .2], [.2, .8]] * 2, columns=[0, 1])
        for bad in [probabilities.set_axis([1, 2, 3, 4]), probabilities.set_axis([0, 0], axis=1),
                    probabilities * 2, probabilities.assign(extra=np.nan)]:
            with self.assertRaises(ValueError):
                rank_experimental_channel(y, bad)
        with self.assertRaises(TypeError):
            rank_experimental_channel(y, probabilities, original_labels=y)

    def test_generated_development_report_without_gain_assertions(self):
        cases = {}
        for name, seed, options in [
            ('directional_overlap_balanced', 30311, {}),
            ('directional_overlap_imbalanced', 40423, {'imbalanced': True}),
            ('directional_separated_ceiling', 50543, {'overlap': False}),
            ('no_corruption_overlap', 60647, {'noise': False, 'imbalanced': True}),
            ('no_corruption_separated', 70753, {'noise': False, 'overlap': False}),
        ]:
            y, probabilities, truth = generated(seed, **options)
            result = rank_experimental_channel(y, probabilities)
            self.assert_contract(y, probabilities, result)
            cases[name] = report(y, probabilities, truth)
        print('\nGENERATED_DEVELOPMENT_ONLY ' + json.dumps(cases, sort_keys=True))


if __name__ == '__main__':
    unittest.main()
