"""Global interruption membership survives arbitrary dataset/worker ordering."""
import unittest
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.replay import ForecastSpec
from tfm_toolkit.tools.evaluation.rolling_forecast_backtests.workload_plan import GlobalWorkloadPlan

SPECS=tuple(ForecastSpec('fixture:global','model','v1',str(i)) for i in range(3))

class GlobalPlanTests(unittest.TestCase):
    def test_local_prefix_union_equals_global_prefix_at_every_possible_boundary(self):
        counts={'z/D/short':7,'a/D/short':2,'m/D/short':4}
        plan=GlobalWorkloadPlan.build(counts,SPECS,required_configurations=list(reversed(counts)))
        for end in range(plan.combinations+1):
            with self.subTest(end=end):
                selected=set()
                for name,count in reversed(plan.configuration_counts):
                    local_end=plan.local_selection_end(name,end=end)
                    for spec_rank,spec in enumerate(plan.forecast_ids):
                        for rank in range(count):
                            global_rank=plan.global_rank(name,spec,rank)
                            self.assertEqual(spec_rank*count+rank<local_end,global_rank<end)
                            if spec_rank*count+rank<local_end:selected.add(global_rank)
                self.assertEqual(selected,set(range(end)))
    def test_fixed40_percent_has_exact_global_population_and_order_independence(self):
        counts=[('z',1),('a',9),('m',3)]
        a=GlobalWorkloadPlan.build(counts,SPECS)
        b=GlobalWorkloadPlan.build(reversed(counts),reversed(SPECS))
        self.assertEqual(a.to_dict(),b.to_dict())
        self.assertEqual(sum(a.local_selection_end(c) for c,_ in counts),15)
        self.assertEqual(a.interruption_end,15)
        self.assertFalse(a.to_dict()['required_manifest_supplied'])
    def test_plan_does_not_mislabel_incomplete_or_duplicate_manifest(self):
        for required in ([],['a','b'],['a','a']):
            with self.subTest(required=required),self.assertRaises(ValueError):
                GlobalWorkloadPlan.build({'a':2},SPECS,required_configurations=required)
        with self.assertRaises(ValueError):GlobalWorkloadPlan.build([('a',1),('a',2)],SPECS)
    def test_reject_invalid_counts_specifications_and_coordinates(self):
        for count in (0,-1,True,1.0):
            with self.subTest(count=count),self.assertRaises(ValueError):GlobalWorkloadPlan.build({'a':count},SPECS)
        for specs in (SPECS[:2],(SPECS[0],)*3,SPECS[:2]+(ForecastSpec('other:backend','m','v'),)):
            with self.subTest(specs=specs),self.assertRaises(ValueError):GlobalWorkloadPlan.build({'a':1},specs)
        p=GlobalWorkloadPlan.build({'a':1},SPECS)
        with self.assertRaises(KeyError):p.local_selection_end('missing')
        with self.assertRaises(KeyError):p.global_rank('a','missing',0)
        for end in (-1,True,4):
            with self.assertRaises(ValueError):p.local_selection_end('a',end=end)
        for rank in (-1,True,1):
            with self.assertRaises(ValueError):p.global_rank('a',p.forecast_ids[0],rank)
    def test_large_counts_use_exact_integer_floor(self):
        n=2**60+3;p=GlobalWorkloadPlan.build({'a':n,'z':n+1},SPECS)
        self.assertEqual(p.interruption_end,p.combinations*2//5)
        self.assertEqual(sum(p.local_selection_end(c) for c,_ in p.configuration_counts),p.interruption_end)

if __name__=='__main__':unittest.main()
