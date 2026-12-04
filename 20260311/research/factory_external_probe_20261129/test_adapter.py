import importlib.util
from pathlib import Path
import unittest


HEADER='TYPE,ID,COPIES,BIN,X,Y,LX,LY,GROUP_ID\n'


def implementation():
    path=Path(__file__).with_name('adapter.py')
    assert path.exists(), 'external geometry adapter is missing'
    spec=importlib.util.spec_from_file_location('external_factory_adapter',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class AdapterTests(unittest.TestCase):
    def test_decimal_dimensions_and_repeated_parts_preserved(self):
        # Catches rounding, missing cutter inflation, and lost source copies.
        spec=implementation().convert([{'Fleng':'10.25','Fwidth':'20'}]*2)
        self.assertEqual(spec['instance']['bin_types'],[{'x':243000,'y':121000,'copies':2}])
        self.assertEqual(spec['instance']['item_types'],[{'x':1625,'y':2600,'copies':2,'oriented':False}])
        self.assertEqual(spec['uids_by_type'],[[1,2]])

    def test_invalid_or_unrepresented_precision_is_rejected(self):
        for length in ('0','-1','NaN','10.001'):
            with self.subTest(length=length),self.assertRaises(ValueError):
                implementation().convert([{'Fleng':length,'Fwidth':'20'}])

    def test_required_rotation_and_trim_translation(self):
        a=implementation();spec=a.convert([{'Fleng':'1000','Fwidth':'2000'}])
        cert=HEADER+'BIN,0,1,0,0,0,243000,121000,\nITEM,0,1,0,0,0,200600,100600,0\n'
        result=a.audit(spec,cert)
        self.assertEqual((result['boards'],result['parts']),(1,1))
        self.assertEqual(result['placements'][0],{'uid':1,'board':1,'x':500,'y':500,'w':200600,'h':100600,'rotated':True})

    def test_repeated_bin_pattern_expands_source_identity(self):
        a=implementation();spec=a.convert([{'Fleng':'10','Fwidth':'20'}]*2)
        cert=HEADER+'BIN,0,2,0,0,0,243000,121000,\nITEM,0,1,0,0,0,1600,2600,0\n'
        result=a.audit(spec,cert)
        self.assertEqual((result['boards'],result['parts']),(2,2))
        self.assertEqual([(p['uid'],p['board']) for p in result['placements']],[(1,1),(2,2)])

    def test_overlapping_envelopes_rejected(self):
        a=implementation();spec=a.convert([{'Fleng':'10','Fwidth':'20'},{'Fleng':'15','Fwidth':'15'}])
        cert=HEADER+'BIN,0,1,0,0,0,243000,121000,\nITEM,0,1,0,0,0,1600,2600,0\nITEM,1,1,0,0,0,2100,2100,0\n'
        with self.assertRaises(ValueError):a.audit(spec,cert)

    def test_missing_copy_rejected(self):
        a=implementation();spec=a.convert([{'Fleng':'10','Fwidth':'20'}]*2)
        cert=HEADER+'BIN,0,1,0,0,0,243000,121000,\nITEM,0,1,0,0,0,1600,2600,0\n'
        with self.assertRaises(ValueError):a.audit(spec,cert)

    def test_one_hundredth_mm_boundary_violation_rejected(self):
        a=implementation();spec=a.convert([{'Fleng':'10','Fwidth':'20'}])
        cert=HEADER+'BIN,0,1,0,0,0,243000,121000,\nITEM,0,1,0,241401,0,1600,2600,0\n'
        with self.assertRaises(ValueError):a.audit(spec,cert)

    def test_wrong_dimension_rejected(self):
        a=implementation();spec=a.convert([{'Fleng':'10','Fwidth':'20'}])
        cert=HEADER+'BIN,0,1,0,0,0,243000,121000,\nITEM,0,1,0,0,0,1000,2000,0\n'
        with self.assertRaises(ValueError):a.audit(spec,cert)


if __name__=='__main__':unittest.main()
