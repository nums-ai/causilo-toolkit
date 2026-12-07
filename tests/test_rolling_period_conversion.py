"""Vectorized ordinal conversion is exactly the original scalar Period mapping."""
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.identity import forecast_identity
from dataclasses import asdict
from types import SimpleNamespace
import unittest
import numpy as np
import pandas as pd
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests import Observation,Window,ForecastSpec,ArtifactCache
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.official import windows_from_test_data

class PeriodConversionTests(unittest.TestCase):
    def test_scalar_reference_exact_history_targets_and_legacy_cache_keys(self):
        for freq in ('D','M','Q-DEC','A-DEC','W-SUN','W-MON','15min','5min','10s','2H','2Q-DEC'):
            with self.subTest(freq=freq):
                start=pd.Period('1900-01-01',freq=freq)
                values=np.array([-0.,1.125,np.nan,-2.75,3.5,4.,np.nan,8.],dtype=np.float32)
                targets=np.array([np.nan,9.,-0.],dtype=np.float32)
                label=start+len(values)
                data=SimpleNamespace(input=[dict(item_id='s',start=start,target=values)],label=[dict(item_id='s',start=label,target=targets)])
                actual=list(windows_from_test_data('test/'+freq+'/short',data))[0]
                scalar=lambda value: None if np.isnan(value) else float(value)
                expected=Window.from_observations(configuration='test/'+freq+'/short',series_id='s',target='target',
                    origin=int((start+len(values)-1).ordinal),timestamps=tuple(int((label+i).ordinal) for i in range(len(targets))),
                    observations=tuple(Observation(int((start+i).ordinal),scalar(v),int((start+i).ordinal)) for i,v in enumerate(values)),
                    targets=tuple(scalar(v) for v in targets))
                self.assertEqual(asdict(actual),asdict(expected))
                self.assertEqual(np.signbit(actual.inputs.history[0].value),True)
                spec=ForecastSpec('fixture:period','1','1','{}')
                self.assertEqual(forecast_identity(actual.inputs,spec),forecast_identity(expected.inputs,spec))
    def test_integer_and_float64_source_values_preserve_original_widening(self):
        for dtype in (np.int32,np.float64):
            with self.subTest(dtype=dtype):
                start=pd.Period('2020-01-01',freq='D');values=np.asarray([1,2,3],dtype=dtype)
                data=SimpleNamespace(input=[dict(item_id='s',start=start,target=values)],label=[dict(item_id='s',start=start+3,target=np.array([4],dtype=dtype))])
                actual=list(windows_from_test_data('test/D/short',data))[0]
                self.assertEqual([o.value for o in actual.inputs.history],[1.,2.,3.])
                self.assertEqual(actual.targets,(4.,))

if __name__=='__main__':unittest.main()
