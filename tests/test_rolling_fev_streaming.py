"""Native aligned slicing keeps row histories bounded without changing defaults."""
from datetime import datetime, timedelta
import unittest
from unittest.mock import patch
import weakref

from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.fev_workflow import iter_fev_windows

class Row(dict):
    pass

class Native:
    def __init__(self, ids, *, future_ids=None, truth_ids=None, references=None):
        self.ids=ids
        self.future_ids=ids if future_ids is None else future_ids
        self.truth_ids=ids if truth_ids is None else truth_ids
        self.references=[] if references is None else references
    def rows(self, ids, offset, target):
        for identity in ids:
            row=Row(id=identity, timestamp=[datetime(2020,1,1)+timedelta(days=offset+i) for i in range(2)])
            if target:row['target']=[float(offset+1),float(offset+2)]
            self.references.append(weakref.ref(row))
            yield row
    def get_input_data(self):return self.rows(self.ids,0,True),self.rows(self.future_ids,2,False)
    def get_ground_truth(self):return self.rows(self.truth_ids,2,True)

class Task:
    target_columns=['target']; known_dynamic_columns=[]; past_dynamic_columns=[]; static_columns=[]
    id_column='id'; timestamp_column='timestamp'
    def __init__(self,native):self.native=native
    def iter_windows(self,num_proc):
        assert num_proc==1
        yield self.native

class StreamingFEVTests(unittest.TestCase):
    def windows(self,native,**kwargs):
        with patch('tfm_toolkit.tools.evaluation.rolling_forecast_backtests.fev_workflow.importlib.metadata.version',return_value='0.10.0'):
            return list(iter_fev_windows('fixture/D/short',Task(native),frequency='D',**kwargs))
    def test_same_values_with_native_order_preserved(self):
        default=self.windows(Native(['b','a']))
        streamed=self.windows(Native(['b','a']),aligned_rows=True)
        self.assertEqual([w.inputs.series_id for w in streamed],['b','a'])
        self.assertEqual(default,sorted(streamed,key=lambda w:w.inputs.key))
    def test_misalignment_population_and_duplicate_fail_explicitly(self):
        for native,message in [(Native(['a'],future_ids=['b']),'identities'),
                (Native(['a','b'],truth_ids=['a']),'populations'),(Native(['a','a']),'Duplicate')]:
            with self.subTest(message=message),self.assertRaisesRegex(ValueError,message):
                self.windows(native,aligned_rows=True)
        # Existing by-ID mode continues to support valid reordering.
        self.assertEqual(len(self.windows(Native(['a','b'],future_ids=['b','a']))),2)
    def test_generator_does_not_retain_all_series_histories(self):
        references=[]
        native=Native([str(i) for i in range(50)],references=references)
        with patch('tfm_toolkit.tools.evaluation.rolling_forecast_backtests.fev_workflow.importlib.metadata.version',return_value='0.10.0'):
            count=0
            for window in iter_fev_windows('fixture/D/short',Task(native),frequency='D',aligned_rows=True):
                count+=1
                self.assertLessEqual(sum(ref() is not None for ref in references),6)
            self.assertEqual(count,50)
    def test_nonboolean_mode_rejected(self):
        with self.assertRaisesRegex(ValueError,'boolean'):
            self.windows(Native(['a']),aligned_rows='yes')

if __name__=='__main__':unittest.main()
