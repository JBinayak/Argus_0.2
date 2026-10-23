import io
import unittest
import zipfile
import warnings
from fractions import Fraction
from acquire_edi_handwash import safe_members
from prepare_edi_handwash import agreed_codes,interiors


def annotation(codes,washing=True):
    return {'labels':[{'code':c,'is_washing':washing} for c in codes]}


class EdiTests(unittest.TestCase):
    def test_other_closure_disagreement_and_no_washing_do_not_become_targets(self):
        a=annotation([0,7,1,2,3]);b=annotation([0,7,1,3,3]);b['labels'][4]['is_washing']=False
        self.assertEqual(agreed_codes([a,b],'validation_development'),[None,None,1,None,None])

    def test_validation_requires_multiple_annotators_and_equal_frame_counts(self):
        with self.assertRaises(ValueError): agreed_codes([annotation([1])],'validation_development')
        with self.assertRaises(ValueError): agreed_codes([annotation([1]),annotation([1,1])],'validation_development')
        with self.assertRaises(ValueError): agreed_codes([annotation([1])],'test_reserved')

    def test_boundaries_disagreement_and_short_runs_are_excluded(self):
        codes=[1]*64+[None]*10+[2]*20+[3]*48
        rows=interiors(codes,Fraction(16))
        self.assertEqual([(r['code'],r['start_frame'],r['end_frame']) for r in rows],[(1,16,48),(3,102,134)])
        self.assertTrue(all(all(codes[i]==r['code'] for i in range(r['start_frame'],r['end_frame'])) for r in rows))

    def test_native_fractional_fps_margin_is_conservative(self):
        row=interiors([5]*120,Fraction(30000,1001))[0]
        self.assertEqual(row['boundary_margin_frames'],15)
        self.assertEqual(row['end_frame']-row['start_frame'],60)

    def test_archive_traversal_and_duplicate_members_are_rejected(self):
        for name in ['../outside','/outside','dir\\outside']:
            f=io.BytesIO()
            with zipfile.ZipFile(f,'w') as z:z.writestr(name,'x')
            with zipfile.ZipFile(f) as z:
                with self.assertRaises(ValueError):safe_members(z)
        f=io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',UserWarning)
            with zipfile.ZipFile(f,'w') as z:
                z.writestr('duplicate','a'); z.writestr('duplicate','b')
        with zipfile.ZipFile(f) as z:
            with self.assertRaises(ValueError): safe_members(z)


if __name__=='__main__': unittest.main()
