import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal, assert_series_equal

from tfm_toolkit.tools.context.time_series_forecasting_context import ForecastContextBuilder


class ForecastContextTests(unittest.TestCase):
    def setUp(self):
        self.history = pd.Series(np.arange(24, dtype=float), pd.date_range("2024-01-01", periods=24))

    def build(self, builder, at, history=None):
        return builder.build(
            self.history if history is None else history,
            cutoff=self.history.index[at], horizon=3, freq="D", series_id="a",
        )

    def assert_context_equal(self, first, second):
        assert_series_equal(first.y_context, second.y_context)
        for name in ("X_context", "X_query", "context_keys", "query_keys"):
            assert_frame_equal(getattr(first, name), getattr(second, name))

    def test_training_labels_lags_and_future_keys(self):
        builder = ForecastContextBuilder(lags=(0, 2), max_rows_per_horizon=2)
        poisoned = self.history.astype(object)
        poisoned.iloc[13:] = "unobserved"
        result = self.build(builder, 12, poisoned)
        self.assert_context_equal(result, self.build(builder, 12, self.history.iloc[:13]))
        self.assertEqual(result.y_context.tolist(), [11, 12, 11, 12, 11, 12])
        self.assertEqual(result.X_context["lag_2"].tolist(), [8, 9, 7, 8, 6, 7])
        self.assertEqual(result.X_query["lag_0"].tolist(), [12, 12, 12])
        self.assertEqual(result.query_keys.timestamp.tolist(), self.history.index[13:16].tolist())

    def test_reuse_matches_rebuild_and_invalidates_after_correction(self):
        warm = ForecastContextBuilder()
        control = ForecastContextBuilder(reuse=False)
        for cutoff in (11, 15, 15, 13, 20):
            result = self.build(warm, cutoff)
            self.assert_context_equal(result, self.build(control, cutoff))
            result.X_query.iloc[0, 0] = -999
        revised = self.history.copy()
        revised.iloc[7] = -99
        self.assert_context_equal(self.build(warm, 21, revised), self.build(control, 21, revised))

    def test_rejects_irregular_observed_prefix(self):
        builder = ForecastContextBuilder()
        self.build(builder, 12)
        with self.assertRaisesRegex(ValueError, "regular frequency"):
            self.build(builder, 16, self.history.drop(self.history.index[14]))


class ForecastReplayTests(unittest.TestCase):
    def test_offline_model_replay_keeps_keys_and_values_identical(self):
        from tfm_toolkit.tools.context.time_series_forecasting_context.benchmark import (
            OfflineMean, Reduction, replay, synthetic_batches,
        )

        batches = synthetic_batches(42)
        timings, reuse = replay(lambda: Reduction(OfflineMean(), reuse=True, rows_per_horizon=8), batches, repeats=2)
        _, control = replay(lambda: Reduction(OfflineMean(), reuse=False, rows_per_horizon=8), batches, repeats=2)
        self.assertEqual(timings["samples"], 6)
        for (keys, values), (control_keys, control_values) in zip(reuse, control, strict=True):
            assert_frame_equal(keys, control_keys)
            self.assertEqual(values.shape, (9, 4))
            np.testing.assert_array_equal(values, control_values)
            self.assertTrue(np.all(np.diff(values, axis=0) >= 0))

    def test_gate_rejects_coverage_and_split_mismatch(self):
        from tfm_toolkit.tools.context.time_series_forecasting_context.results import qualify

        configurations = tuple(f"dataset{i}/D/short" for i in range(97))
        baseline = {
            name: {"mase": 1.0, "crps": 1.0, "split_sha256": "split",
                   "batch_plan_sha256": "batch", "warm_blocks_seconds": [[1.0, 1.0]]}
            for name in configurations
        }
        reuse = {
            name: {**row, "mase": 1.01, "crps": 1.02, "warm_blocks_seconds": [[0.6, 0.6]]}
            for name, row in baseline.items()
        }
        arguments = {"expected_configurations": configurations}
        with self.assertRaisesRegex(ValueError, "97-configuration"):
            qualify(reuse, baseline, baseline, configurations[:-1], **arguments)
        result = qualify(reuse, baseline, baseline, configurations, **arguments)
        self.assertTrue(result["recommend"])
        self.assertAlmostEqual(result["latency"]["reduction"], 0.4)
        self.assertEqual(result["latency"]["specialist_p95"], 1.0)
        self.assertEqual(result["latency"]["by_configuration"][configurations[0]]["warm_samples_per_arm"], 2)

        # Equal aggregate counts can still mask a shift across configurations.
        reuse[configurations[0]]["warm_blocks_seconds"] = [[0.6]]
        reuse[configurations[1]]["warm_blocks_seconds"] = [[0.6, 0.6, 0.6]]
        with self.assertRaisesRegex(ValueError, "Replay block lengths differ"):
            qualify(reuse, baseline, baseline, configurations, **arguments)
        reuse[configurations[0]]["split_sha256"] = "mismatch"
        with self.assertRaisesRegex(ValueError, "split differs"):
            qualify(reuse, baseline, baseline, configurations, **arguments)

    def test_short_history_padding_uses_only_values_at_the_training_origin(self):
        builder = ForecastContextBuilder(lags=(0, 7), pad_initial_lags=True)
        history = pd.Series([8.0, 9.0, 70.0, 99.0], pd.date_range("2024-01-01", periods=4))
        result = builder.build(history, cutoff=history.index[2], horizon=2, freq="D")
        self.assertEqual(result.X_context["lag_7"].tolist(), [8.0, 8.0, 8.0])
        self.assertEqual(result.y_context.tolist(), [9.0, 70.0, 70.0])
        self.assertEqual(result.X_query["lag_7"].tolist(), [8.0, 8.0])

    def test_latency_bootstrap_matches_explicit_paired_resampling(self):
        from tfm_toolkit.tools.context.time_series_forecasting_context.results import paired_latency

        reuse = [[7, 2], [7], [9, 2, 4, 2]]
        control = [[2, 8], [6], [19, 5, 4, 10]]
        rng = np.random.default_rng(42)
        expected = []
        for _ in range(50):
            indices = rng.integers(3, size=3)
            a = np.concatenate([reuse[i] for i in indices])
            b = np.concatenate([control[i] for i in indices])
            expected.append(1 - np.quantile(a, .95) / np.quantile(b, .95))
        measured = paired_latency(reuse, control, draws=50)
        np.testing.assert_allclose(measured["ci95"], np.quantile(expected, [.025, .975]))
        self.assertEqual(measured["samples_per_arm"], 7)

    def test_bounded_feature_suffix_matches_full_reduction_with_changing_horizons(self):
        history = pd.Series(np.arange(120, dtype=float) ** 2, pd.date_range("2024-01-01", periods=120))
        bounded = ForecastContextBuilder(max_rows_per_horizon=3)
        full = ForecastContextBuilder(reuse=False)
        for end, horizon in ((90, 5), (92, 4), (92, 22), (94, 6), (69, 8)):
            args = {"cutoff": history.index[end], "horizon": horizon, "freq": "D"}
            actual = bounded.build(history, **args)
            expected = full.build(history, **args)
            kept = expected.context_keys.groupby("horizon", sort=False).tail(3).index
            assert_frame_equal(actual.X_query, expected.X_query)
            assert_frame_equal(actual.query_keys, expected.query_keys)
            assert_frame_equal(actual.X_context, expected.X_context.loc[kept].reset_index(drop=True))
            assert_frame_equal(actual.context_keys, expected.context_keys.loc[kept].reset_index(drop=True))
            assert_series_equal(actual.y_context, expected.y_context.loc[kept].reset_index(drop=True))

    def test_causilo_residency_refits_new_labels_and_preserves_callback(self):
        from unittest.mock import Mock
        from tfm_toolkit.tools.context.time_series_forecasting_context.provider_arms import CausiloBackend

        class Estimator:
            def fit(self, context, labels):
                self.level = float(labels.iloc[-1])
                return self

            def predict(self, query, output_type, quantiles=None):
                if output_type == "quantiles":
                    return np.full((len(query), len(quantiles)), self.level)
                return np.full(len(query), self.level)

        retained = CausiloBackend("fixture", device="cpu", seed=42, reuse_weights=True)
        direct = CausiloBackend("fixture", device="cpu", seed=42, reuse_weights=False)
        retained._new_estimator = Mock(side_effect=Estimator)
        direct._new_estimator = Mock(side_effect=Estimator)
        context = pd.DataFrame({"lag_0": [1, 2]})
        callback = retained.prepare_quantiles(context, pd.Series([0, 99]), (.1, .5, .9))
        for value in (5, 3):
            labels = pd.Series([0, value])
            expected = direct.forecast_quantiles(context, labels, context, (.1, .5, .9))
            actual = retained.forecast_quantiles(context, labels, context, (.1, .5, .9))
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(callback(context), np.full((3, 2), 99))
        self.assertEqual(retained._new_estimator.call_count, 2)
        self.assertEqual(direct._new_estimator.call_count, 2)
