from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from tfm_toolkit.tools.context.time_series_forecasting_context.benchmark import QUANTILES, Window
from tfm_toolkit.tools.context.time_series_forecasting_context.provider_arms import TabPFNTimeSeries


class LocalSpecialistContractTests(TestCase):
    def setUp(self):
        predictor = Mock()
        self.predict_df = predictor.predict_df
        self.pipeline = Mock(return_value=predictor)
        release = SimpleNamespace(
            DEFAULT_QUANTILE_CONFIG=list(QUANTILES),
            TabPFNMode=SimpleNamespace(LOCAL=object()),
            TabPFNTSPipeline=self.pipeline,
        )
        with patch.dict("sys.modules", {"tabpfn_time_series": release}), patch(
            "tfm_toolkit.tools.context.time_series_forecasting_context.provider_arms._require_version",
        ) as require_version:
            self.route = TabPFNTimeSeries("fixture.safetensors", device="cuda", seed=42)
        self.pipeline.assert_called_once_with(
            tabpfn_mode=release.TabPFNMode.LOCAL,
            tabpfn_model_config={"model_path": "fixture.safetensors", "device": "cuda", "random_state": 42},
        )
        self.assertEqual(
            [call.args for call in require_version.call_args_list],
            [("tabpfn", "9.2.0"), ("tabpfn-time-series", "1.4.0")],
        )
        self.batch = [
            Window("b", pd.Series([2.0, 3.0], pd.date_range("2024-01-01", periods=2)), 3, "D"),
            Window("a", pd.Series([7.0, 8.0], pd.date_range("2024-01-02", periods=2)), 2, "D"),
        ]

    def test_aligns_provider_float_quantiles_back_to_requested_series_and_dates(self):
        def predict(history, *, future_df, quantiles):
            self.assertEqual(history["target"].tolist(), [2.0, 3.0, 7.0, 8.0])
            self.assertEqual(quantiles, list(QUANTILES))
            self.assertEqual(future_df["item_id"].tolist(), ["b", "b", "b", "a", "a"])
            forecast = pd.DataFrame(
                {q: np.arange(len(future_df)) + q for q in quantiles},
                index=pd.MultiIndex.from_frame(future_df),
            )
            return forecast.iloc[::-1]

        self.predict_df.side_effect = predict
        first, second = self.route.forecast(self.batch)
        self.assertEqual(first[0]["series_id"].tolist(), ["b"] * 3)
        self.assertEqual(second[0]["timestamp"].tolist(), pd.date_range("2024-01-04", periods=2).tolist())
        np.testing.assert_allclose(first[1][4], [0.5, 1.5, 2.5])
        np.testing.assert_allclose(second[1][4], [3.5, 4.5])

    def test_rejects_a_forecast_for_the_wrong_cutoff(self):
        def predict(history, *, future_df, quantiles):
            wrong_keys = future_df.assign(timestamp=future_df["timestamp"] + pd.Timedelta(days=1))
            return pd.DataFrame(0.0, index=pd.MultiIndex.from_frame(wrong_keys), columns=quantiles)

        self.predict_df.side_effect = predict
        with self.assertRaisesRegex(ValueError, "unexpected forecast keys"):
            self.route.forecast(self.batch)
