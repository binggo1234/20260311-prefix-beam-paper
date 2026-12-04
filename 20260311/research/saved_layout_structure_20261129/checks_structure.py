import importlib.util
from pathlib import Path
import unittest


def implementation():
    path=Path(__file__).with_name('structure.py')
    assert path.exists(),'layout structure comparison is missing'
    spec=importlib.util.spec_from_file_location('layout_structure',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.compare


def layout(groups,shapes,rotated=()):
    rows=[]
    for board,uids in groups:
        for index,uid in enumerate(uids):
            w,h=shapes[uid-1];w+=600;h+=600
            if uid in rotated:w,h=h,w
            rows.append({'uid':uid,'board':board,'x':500+5000*index,'y':500,'w':w,'h':h})
    return rows


class StructureTests(unittest.TestCase):
    def setUp(self):
        self.shapes=[[1000,2000],[1000,2000],[2000,2000],[2000,2000]]
        self.old=layout([(1,[1,3]),(2,[2,4])],self.shapes)

    def test_board_renumbering_and_identical_copy_swaps_are_not_regrouping(self):
        new=layout([(80,[2,3]),(20,[1,4])],self.shapes)
        result=implementation()(self.shapes,self.old,new)
        self.assertEqual(result['minimum_regrouped_parts'],0)
        self.assertEqual(result['shared_complete_board_compositions'],2)

    def test_mixing_AA_and_BB_requires_two_regrouped_copies(self):
        new=layout([(10,[1,2]),(11,[3,4])],self.shapes)
        result=implementation()(self.shapes,self.old,new)
        self.assertEqual(result['maximum_same_board_parts'],2)
        self.assertEqual(result['minimum_regrouped_parts'],2)
        self.assertEqual(result['shared_complete_board_compositions'],0)

    def test_assignment_must_choose_global_optimum_instead_of_greedy(self):
        # Overlaps [[9,8],[8,0]]: best retains16, greedy only9.
        shapes=[[1000,2000]]*9+[[2000,2000]]*8+[[1000,3000]]*8
        old=layout([(1,list(range(1,18))),(2,list(range(18,26)))],shapes)
        new=layout([(3,list(range(1,10))+list(range(18,26))),(4,list(range(10,18)))],shapes)
        result=implementation()(shapes,old,new)
        self.assertEqual(result['maximum_same_board_parts'],16)
        self.assertEqual(result['minimum_regrouped_parts'],9)

    def test_one_physical_orientation_change_is_counted(self):
        new=layout([(80,[2,3]),(20,[1,4])],self.shapes,rotated=(1,))
        result=implementation()(self.shapes,self.old,new)
        self.assertEqual(result['minimum_reoriented_parts'],1)

    def test_raw_axis_swap_is_not_a_physical_orientation_change(self):
        shapes=[[1000,2000],[2000,1000]]
        old=layout([(1,[1]),(2,[2])],shapes,rotated=(2,))
        new=layout([(4,[2]),(5,[1])],shapes,rotated=(2,))
        self.assertEqual(implementation()(shapes,old,new)['minimum_reoriented_parts'],0)

    def test_missing_or_duplicate_copy_is_rejected(self):
        new=[dict(r) for r in self.old];new[0]['uid']=2
        with self.assertRaises(ValueError):implementation()(self.shapes,self.old,new)

    def test_wrong_envelope_is_rejected(self):
        new=[dict(r) for r in self.old];new[0]['w']=1000
        with self.assertRaises(ValueError):implementation()(self.shapes,self.old,new)

    def test_overlapping_layout_is_rejected(self):
        new=[dict(r) for r in self.old];new[1]['x']=500
        with self.assertRaises(ValueError):implementation()(self.shapes,self.old,new)

    def test_rectangular_matching_can_leave_an_old_board_unmatched(self):
        new=layout([(4,[1,2,3,4])],self.shapes)
        result=implementation()(self.shapes,self.old,new)
        self.assertEqual(result['maximum_same_board_parts'],2)
        self.assertEqual(result['minimum_regrouped_parts'],2)
        self.assertEqual((result['old_boards'],result['new_boards']),(2,1))


if __name__=='__main__':unittest.main()
