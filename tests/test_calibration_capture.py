"""Frozen partition and provider capability contracts."""
import unittest
import numpy as np
import pandas as pd

from tfm_toolkit.tools.decision.classification_probability_calibration import CalibratedPredictor
from tfm_toolkit.tools.decision.classification_probability_calibration.capture import capture, validate_plan
from tfm_toolkit.tools.decision.classification_probability_calibration.partition import make_calibration_plan


class CaptureContracts(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({"x": range(12), "target": [0, 1]*6})
        self.plan = dict(backend="fixture", dataset="fixture", split_id="fixture/r0f0",
                         regime="iid", official_train_ids=list(range(8)),
                         model_fit_ids=list(range(4)), calibration_ids=list(range(4, 8)),
                         test_ids=list(range(8, 12)), budgets={"full": list(range(4))})

    def test_fit_is_called_once_without_calibration_or_test(self):
        calls = []
        class Model:
            classes_ = np.array([1, 0])
            def fit(self, X, y):
                calls.append(list(X.index))
                return self
            def predict_proba(self, X):
                return np.tile([.7, .3], (len(X), 1))
        record = capture(self.frame, "target", self.plan, Model, {}, {})
        self.assertEqual(calls, [[0, 1, 2, 3]])
        self.assertEqual(record["classes"], [1, 0])
        self.assertEqual(record["y_test"], [0, 1, 0, 1])

    def test_shared_prepared_backend_is_fit_once_and_declares_score_class_order(self):
        fits = []
        class Backend:
            def prepare_proba(self, X, y):
                fits.append(list(X.index))
                def predict(query):
                    if query.index[0] < 8:
                        return pd.DataFrame(np.tile([.7,.3], (len(query),1)), index=query.index, columns=[1,0])
                    return pd.DataFrame(np.tile([.2,.8], (len(query),1)), index=query.index, columns=[0,1])
                return predict
        record = capture(self.frame, "target", self.plan, Backend, {}, {})
        self.assertEqual(fits, [[0,1,2,3]])
        self.assertEqual(record["classes"], [1,0])
        np.testing.assert_allclose(record["p_test"], np.tile([.8,.2], (4,1)))
        self.assertEqual(record["provider_interface"], "prepared_backend")

    def test_partition_must_cover_official_train(self):
        self.plan["model_fit_ids"] = [0, 1]
        with self.assertRaisesRegex(ValueError, "partition"):
            validate_plan(self.plan, self.frame)

    def test_group_overlap_rejected(self):
        self.frame["group"] = [0, 1]*6
        self.plan.update(regime="grouped", group_column="group")
        with self.assertRaisesRegex(ValueError, "Groups"):
            validate_plan(self.plan, self.frame)

    def test_time_overlap_rejected(self):
        self.frame["time"] = pd.Timestamp("2020-01-01")
        self.plan.update(regime="temporal", time_column="time")
        with self.assertRaisesRegex(ValueError, "past-only"):
            validate_plan(self.plan, self.frame)

    def test_temporal_budget_cannot_select_future_pool_rows_first(self):
        self.frame["time"] = pd.date_range("2020-01-01", periods=12)
        self.plan.update(regime="temporal", time_column="time")
        self.plan["budgets"] = {"128": [2, 3], "full": list(range(4))}
        with self.assertRaisesRegex(ValueError, "prefix"):
            validate_plan(self.plan, self.frame)

    def test_capture_rejects_dataframe_score_row_reordering(self):
        class Model:
            classes_ = [0, 1]
            def fit(self, X, y):
                return self
            def predict_proba(self, X):
                return pd.DataFrame(np.tile([.5,.5], (len(X),1)), index=X.index[::-1])
        with self.assertRaisesRegex(ValueError, "row identity"):
            capture(self.frame, "target", self.plan, Model, {}, {})

    def test_capture_rejects_a_provider_dropping_array_query_rows(self):
        class Model:
            classes_ = [0, 1]
            def fit(self, X, y):
                return self
            def predict_proba(self, X):
                return np.tile([.5,.5], (len(X)-1,1))
        with self.assertRaisesRegex(ValueError, "one probability row per query"):
            capture(self.frame, "target", self.plan, Model, {}, {})

    def test_fractional_numeric_time_is_not_converted_to_nanoseconds(self):
        frame = pd.DataFrame({"x": range(18), "time": [i/100 for i in range(18)],
                              "target": [0, 1]*9})
        plan = make_calibration_plan(range(16), [16, 17], frame.target,
                                     regime="temporal", times=frame.time)
        plan.update(backend="fixture", dataset="fixture", split_id="fixture/r0f0",
                    time_column="time", exclude_columns=["time"])
        class Model:
            classes_ = [0, 1]
            def fit(self, X, y):
                return self
            def predict_proba(self, X):
                return np.tile([.5, .5], (len(X), 1))
        record = capture(frame, "target", plan, Model, {}, {})
        self.assertEqual(record["calibration_times"], [.12, .13, .14, .15])

    def test_wrapper_forwards_non_iid_and_rejects_provider_row_loss(self):
        class Provider:
            def predict_proba(self, X):
                return pd.DataFrame(np.tile([.4,.6], (len(X),1)), index=X.index, columns=[0,1])
        frame = pd.DataFrame({"x": range(12)}, index=range(100,112))
        labels = pd.Series([0,1]*6, index=frame.index)
        wrapped = CalibratedPredictor(Provider(), model_fit_ids=range(20))
        wrapped.fit(frame, labels, regime="grouped")
        self.assertEqual(wrapped.calibrator.fallback_reason_, "selection_folds_unavailable")
        class BrokenProvider:
            def predict_proba(self, X):
                return Provider().predict_proba(X).reset_index(drop=True)
        with self.assertRaisesRegex(ValueError, "index"):
            CalibratedPredictor(BrokenProvider(), model_fit_ids=range(20)).fit(frame, labels)

    def test_wrapper_accepts_prepared_backend_probability_callable(self):
        calls = []
        def prepared(X):
            calls.append(list(X.index))
            return pd.DataFrame(np.tile([.7,.3], (len(X),1)), index=X.index, columns=[1,0])
        frame = pd.DataFrame({"x": range(12)}, index=range(100,112))
        labels = pd.Series([0,1]*6, index=frame.index)
        wrapped = CalibratedPredictor(prepared, model_fit_ids=range(20), method="raw")
        wrapped.fit(frame, labels)
        query = frame.iloc[:2].set_axis([400,400])
        out = wrapped.predict_proba(query)
        self.assertEqual(list(out.columns), [1,0])
        self.assertEqual(list(out.index), [400,400])
        self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
