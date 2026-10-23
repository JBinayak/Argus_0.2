"""Data-trial schedule isolation and selective ZIP integrity checks."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from refine_qwen8b_data import batches
from acquire_qwen8b_selected_members import plan,acquire


class DataTrialTests(unittest.TestCase):
    def test_equal_update_budget_and_training_only_permutations(self):
        for count in [137,169]:
            rows=[{'id':str(i),'split':'train_development'} for i in range(count)]
            schedule=[[r['id'] for r in batch] for batch in batches(rows)]
            self.assertEqual(len(schedule),54);self.assertTrue(all(len(batch)==8 for batch in schedule))
            flat=sum(schedule,[]);self.assertEqual(len(flat),432)
            for start in range(0,len(flat)-count+1,count):self.assertEqual(len(set(flat[start:start+count])),count)
            self.assertEqual(schedule,[[r['id'] for r in batch] for batch in batches(rows)])
        with self.assertRaisesRegex(ValueError,'Training-only'):
            list(batches([{'id':'held-out','split':'validation_development'}]))

    def test_real_zip_member_reuse_and_corrupt_bytes_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);archive=root/'source.zip';video=b'nontrivial video payload '*100;annotation=b'{"labels":[]}'
            with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as bundle:
                bundle.writestr('Videos/a.mp4',video);bundle.writestr('Annotations/a.json',annotation)
            selection={'source':{'archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest()},
                'selected':[{'media_member':'Videos/a.mp4','source_media_sha256':hashlib.sha256(video).hexdigest(),
                    'annotations':[{'member':'Annotations/a.json','sha256':hashlib.sha256(annotation).hexdigest()}]}]}
            selected=root/'selection.json';selected.write_text(json.dumps(selection));ranges=root/'ranges.json'
            plan(archive,selected,ranges);output=root/'members';acquire(ranges,output,archive)
            self.assertEqual((output/'Videos/a.mp4').read_bytes(),video)
            (output/'Videos/a.mp4').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'integrity failed'):acquire(ranges,output,archive)

    def test_server_ignoring_range_is_rejected_before_reading_body(self):
        class Response:
            status=200;headers={}
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def read(self,*args):raise AssertionError('Must not read ignored-range body')
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);record={'source':{'record':'5808789','archive':'source.zip','bytes':100},
                'members':[{'member':'x','offset':5,'compressed_bytes':3}]};ranges=root/'range.json';ranges.write_text(json.dumps(record))
            with patch('acquire_qwen8b_selected_members.urllib.request.urlopen',return_value=Response()):
                with self.assertRaisesRegex(ValueError,'exact byte range'):acquire(ranges,root/'members',None)


if __name__=='__main__':unittest.main()
