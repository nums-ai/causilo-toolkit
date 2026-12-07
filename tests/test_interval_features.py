import json
import unittest

import numpy as np
import pandas as pd

from tfm_toolkit.tools.decision.regression_prediction_intervals.features import CommonFeaturePreparation, NS_PER_DAY


class FeaturePreparationTests(unittest.TestCase):
    def test_full_proper_train_origin_future_queries_and_duplicate_indices(self):
        proper = pd.DataFrame({"when": pd.to_datetime(["2020-03-01","2020-01-01","2020-02-01"]),
                               "x": [3.,1.,2.]}, index=[7,3,7])
        original = proper.copy(deep=True)
        prep = CommonFeaturePreparation().fit(proper)
        transformed = prep.transform(proper)
        self.assertEqual(transformed.index.tolist(), [7,3,7])
        self.assertEqual(transformed.columns.tolist(), ["when","x"])
        np.testing.assert_array_equal(transformed.when, [60.,0.,31.])
        self.assertEqual(transformed.when.dtype, np.dtype("float64"))
        self.assertEqual(prep.metadata["proper_train_rows"],3)
        self.assertEqual(prep.metadata["origins"]["when"]["origin_utc"],"2020-01-01T00:00:00+00:00")
        query = pd.DataFrame({"when":["2040-01-01T00:00:00Z","2019-12-31T00:00:00Z",None],
                              "x":[4.,5.,6.]},index=[9,2,9])
        query_original = query.copy(deep=True)
        result = prep.transform(query)
        self.assertEqual(result.index.tolist(),[9,2,9])
        self.assertEqual(result.when.iloc[0],7305.)
        self.assertEqual(result.when.iloc[1],-1.)
        self.assertTrue(np.isnan(result.when.iloc[2]))
        pd.testing.assert_frame_equal(proper,original)
        pd.testing.assert_frame_equal(query,query_original)
        self.assertTrue(np.shares_memory(result.x.to_numpy(),query.x.to_numpy()))
        changed = prep.metadata
        changed["origins"]["when"]["origin_unix_ns"] = "bad"
        self.assertEqual(prep.metadata["origins"]["when"]["origin_unix_ns"],str(pd.Timestamp("2020-01-01").value))
        json.dumps(prep.metadata,allow_nan=False)

    def test_ns_and_us_storage_preserve_near_origin_resolution(self):
        frame = pd.DataFrame({
            "ns": pd.Series(np.array(["2020-01-01T00:00:00.000000000","2020-01-01T00:00:00.000000001","NaT"],dtype="datetime64[ns]")),
            "us": pd.Series(np.array(["2020-01-01T00:00:00.000000","2020-01-01T00:00:00.000001","NaT"],dtype="datetime64[us]"),dtype="datetime64[us]")})
        prep = CommonFeaturePreparation().fit(frame)
        result = prep.transform(frame)
        self.assertEqual(result.ns.iloc[1],1/NS_PER_DAY)
        self.assertEqual(result.us.iloc[1],1000/NS_PER_DAY)
        self.assertTrue(result.iloc[2].isna().all())
        self.assertEqual(prep.metadata["policy"]["datetime_storage_unit"],"ns")
        self.assertEqual(prep.kumo_stypes,{"ns":"numerical","us":"numerical"})

    def test_timezone_normalizes_to_utc_across_daylight_saving(self):
        dates = pd.date_range("2024-03-09", periods=3, freq="D",tz="America/New_York")
        proper = pd.DataFrame({"when":dates})
        prep = CommonFeaturePreparation().fit(proper)
        np.testing.assert_allclose(prep.transform(proper).when,[0.,1.,47/24])
        self.assertEqual(prep.metadata["origins"]["when"]["origin_utc"],"2024-03-09T05:00:00+00:00")
        query = pd.DataFrame({"when":["2024-03-09T07:00:00+02:00"]})
        self.assertEqual(prep.transform(query).when.iloc[0],0.)

    def test_all_missing_train_uses_fixed_epoch_without_query_learning(self):
        proper = pd.DataFrame({"when":pd.Series([pd.NaT,pd.NaT],dtype="datetime64[us]")})
        prep = CommonFeaturePreparation().fit(proper)
        self.assertEqual(prep.metadata["origins"]["when"]["origin_unix_ns"],"0")
        query = pd.DataFrame({"when":pd.to_datetime(["1970-01-02",None])})
        result = prep.transform(query)
        self.assertEqual(result.when.iloc[0],1.)
        self.assertTrue(np.isnan(result.when.iloc[1]))
        self.assertTrue(prep.transform(pd.DataFrame({"when":[np.nan,np.nan]})).when.isna().all())
        self.assertEqual(prep.metadata["origins"]["when"]["origin_unix_ns"],"0")

    def test_complete_stypes_and_other_columns_are_unchanged(self):
        proper = pd.DataFrame({"number":[1.,2.],"boolean":[True,False],
            "category":pd.Categorical(["a","b"]),"string":pd.Series(["text","more"],dtype="string"),
            "object":pd.Series(["first","second"],dtype=object),"when":pd.to_datetime(["2020-01-01","2020-01-02"])})
        prep = CommonFeaturePreparation().fit(proper)
        self.assertEqual(prep.kumo_stypes,{"number":"numerical","boolean":"numerical","category":"categorical",
                                         "string":"categorical","object":"categorical","when":"numerical"})
        query = proper.copy(deep=True)
        query["category"] = pd.Categorical(["unseen","test-only"])
        query["string"] = pd.Series(["unseen words","new text"],dtype="string")
        result = prep.transform(query)
        pd.testing.assert_frame_equal(result.drop(columns="when"),query.drop(columns="when"))
        self.assertNotIn("unseen",json.dumps(prep.metadata))
        self.assertNotIn("test-only",json.dumps(prep.metadata))

    def test_invalid_schema_values_and_unsupported_types_are_rejected(self):
        proper = pd.DataFrame({"when":pd.to_datetime(["2020-01-01"]),"x":[1.]})
        prep = CommonFeaturePreparation().fit(proper)
        for query in (proper[["x","when"]],proper.drop(columns="x"),proper.assign(extra=1),
                      proper.assign(x=["changed"]),proper.assign(when=["not a date"]),
                      proper.assign(when=[""]),proper.assign(when=[1]),
                      proper.assign(when=pd.Series([1],dtype=object))):
            with self.subTest(columns=query.columns.tolist()), self.assertRaises(ValueError):
                prep.transform(query)
        for values in ([complex(1,2)],pd.to_timedelta([1],unit="D")):
            with self.assertRaisesRegex(ValueError,"Complex and timedelta"):
                CommonFeaturePreparation().fit(pd.DataFrame({"bad":values}))
        with self.assertRaisesRegex(ValueError,"Fit on full proper train"):
            CommonFeaturePreparation().transform(proper)
        with self.assertRaises(TypeError):
            CommonFeaturePreparation().fit(proper,pd.Series([1.]))

    def test_centuries_do_not_wrap_int64_and_empty_transform_keeps_schema(self):
        proper = pd.DataFrame({"when":pd.to_datetime(["1700-01-01"]),"x":[1.]})
        prep = CommonFeaturePreparation().fit(proper)
        future = pd.DataFrame({"when":pd.to_datetime(["2250-01-01"]),"x":[2.]})
        actual = prep.transform(future).when.iloc[0]
        expected = (int(pd.Timestamp("2250-01-01").value)-int(pd.Timestamp("1700-01-01").value))/NS_PER_DAY
        self.assertGreater(actual,0)
        self.assertEqual(actual,expected)
        reverse = CommonFeaturePreparation().fit(future).transform(proper).when.iloc[0]
        self.assertEqual(reverse,-expected)
        empty = prep.transform(proper.iloc[:0])
        self.assertEqual(empty.columns.tolist(),["when","x"])
        self.assertEqual(empty.when.dtype,np.dtype("float64"))
        with self.assertRaisesRegex(ValueError,"ns UTC range"):
            prep.transform(pd.DataFrame({"when":["2500-01-01"],"x":[1.]}))


if __name__ == "__main__":
    unittest.main()
