import unittest
import numpy as np

from tfm_toolkit.tools.decision.regression_prediction_intervals.context import select_model_context


class CommonContextTests(unittest.TestCase):
    def test_below_cap_preserves_every_row_and_input_order(self):
        rows=np.array([91,3,48,7],dtype=np.int64)
        selected=select_model_context(rows,limit=4)
        np.testing.assert_array_equal(selected,rows)
        selected[0]=0
        self.assertEqual(rows[0],91)

    def test_cap_is_reproducible_subset_in_original_pool_order(self):
        rows=np.arange(40,dtype=np.int64)[::-1]*13
        selected=select_model_context(rows,limit=7)
        np.testing.assert_array_equal(selected,select_model_context(rows,limit=7))
        self.assertEqual(len(selected),7)
        self.assertTrue(set(selected)<=set(rows))
        positions=[list(rows).index(r) for r in selected]
        self.assertEqual(positions,sorted(positions))
        self.assertFalse(np.array_equal(selected,select_model_context(rows,seed=43,limit=7)))

    def test_invalid_context_inputs_reject(self):
        for rows,limit in [([],2),([1,1],2),([-1,2],2),([1.,2.],2),([True,False],2),([1,2],True),([1,2],0)]:
            with self.subTest(rows=rows,limit=limit),self.assertRaises(ValueError):
                select_model_context(rows,limit=limit)


if __name__=="__main__":
    unittest.main()
