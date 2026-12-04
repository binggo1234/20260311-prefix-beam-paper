import importlib.util
from itertools import permutations
from pathlib import Path
import unittest


def classify():
    p=Path(__file__).with_name('table.py');assert p.exists(),'full24 accounting is missing'
    s=importlib.util.spec_from_file_location('local_table',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    return m.classify


def initial(sequence,boards):return {'sequence':list(sequence),'panels':boards,'score':[-boards]}


class TableTests(unittest.TestCase):
    def setUp(self):self.values={p:2 for p in permutations((1,2,3,4))}

    def test_feasible_order_outside_fixed_K2_is_not_a_geometry_failure(self):
        self.values[(4,3,2,1)]=1
        r=classify()([initial((1,2,3,4),2)]*2,self.values)
        self.assertEqual((r['K1_min'],r['K2_min'],r['ALL24_min']),(2,2,1))
        self.assertEqual(r['interpretation'],'fixed_K2_coverage_gap_on_this_subset')

    def test_two_item_gain_is_distinct_from_one_item_gain(self):
        self.values[(4,3,1,2)]=1
        r=classify()([initial((1,2,3,4),2)]*2,self.values)
        self.assertEqual((r['K1_min'],r['K2_min'],r['ALL24_min']),(2,1,1))

    def test_identical_initial_orders_still_cost_two_starts(self):
        r=classify()([initial((1,2,3,4),2)]*2,self.values)
        self.assertEqual(r['expected_complete_starts'],25)
        self.assertEqual(r['interpretation'],'decoder_order_exhausted_gap_on_this_subset')

    def test_distinct_initial_orders_cost_24_total_starts(self):
        r=classify()([initial((1,2,3,4),2),initial((4,3,2,1),2)],self.values)
        self.assertEqual(r['expected_complete_starts'],24)
        self.assertEqual(r['anchor'],[1,2,3,4])

    def test_initial_single_board_is_not_prefix_gain(self):
        self.values[(1,2,3,4)]=1
        r=classify()([initial((1,2,3,4),1),initial((4,3,2,1),2)],self.values)
        self.assertEqual(r['interpretation'],'initial_already_one_board')
        self.assertEqual((r['initial_plus_K1_min'],r['initial_plus_K2_min']),(1,1))

    def test_incomplete_table_cannot_support_exhaustion_claim(self):
        del self.values[(4,3,2,1)]
        with self.assertRaises(ValueError):classify()([initial((1,2,3,4),2)]*2,self.values)


if __name__=='__main__':unittest.main()
