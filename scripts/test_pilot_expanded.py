"""Check combined-data leakage guards, source reporting and the fixed decision rule."""
import copy
import json
from pathlib import Path
import unittest
import zipfile
from train_pilot_expanded import combine_datasets,acceptance,grouped_metrics,metrics,CLASSES


class ExpandedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[1]
        with zipfile.ZipFile(root/'outputs/datasets/pilot-text-clean-v1-trainval.zip') as z:
            cls.base=json.loads(z.read('pilot-text-clean-v1-trainval/dataset.json'))
        cls.expansion=json.loads((root/'data/training/pilot-expansion-v1/dataset.json').read_text())

    def test_fixed_combination_and_recording_roles(self):
        rows=combine_datasets(self.base,self.expansion)
        self.assertEqual(len(rows),81)
        self.assertEqual(sum(r['training_approved'] for r in rows),62)
        self.assertEqual(len({r['performance_group'] for r in rows if not r['training_approved']}),13)

    def test_reserved_targets_duplicate_inputs_and_role_changes_are_rejected(self):
        for change in ['test','duplicate','flag','role','code','consensus','side','release','coverage','source_leak']:
            with self.subTest(change=change):
                base=copy.deepcopy(self.base);x=copy.deepcopy(self.expansion)
                if change=='test': x['segments'][0]['split']='test_reserved'
                elif change=='duplicate': x['segments'][0]['id']=base['segments'][0]['id']
                elif change=='flag': x['segments'][-1]['training_approved']=True
                elif change=='role': x['segments'][0]['collection']='pskus'
                elif change=='code': x['segments'][0]['source_code']=0
                elif change=='consensus': x['segments'][-1]['annotator_count']=1
                elif change=='side': x['segments'][0]['side_target']='left'
                elif change=='release': x['base_release_sha256']='wrong'
                elif change=='coverage': x['segments'][-1].update(action='rub_fingertips',source_code=6)
                else: x['segments'][-1]['source_media_sha256']=base['segments'][0]['video_sha256']
                with self.assertRaises(ValueError):combine_datasets(base,x)

    def test_acceptance_needs_both_baselines_and_each_supported_class(self):
        a=CLASSES.index('rub_palms');b=CLASSES.index('rub_thumb')
        good=metrics([a,b],[a,b]);bad=metrics([a,b],[a,a])
        self.assertTrue(acceptance(good,bad,bad)['passed'])
        self.assertFalse(acceptance(good,good,bad)['passed'])
        self.assertFalse(acceptance(bad,metrics([a,b],[b,a]),metrics([a,b],[b,a]))['passed'])

    def test_episode_macro_accuracy_does_not_weight_longer_episodes_more(self):
        a=CLASSES.index('rub_palms');b=CLASSES.index('rub_thumb')
        rows=[dict(source_collection='pskus',performance_group=g,split='validation_development') for g in ['one','one','one','two']]
        result=grouped_metrics(rows,[a]*4,[a,a,a,b],'validation_development')
        self.assertEqual(result['source_collection']['pskus']['accuracy'],.75)
        self.assertEqual(result['episode_macro_accuracy'],.5)


if __name__=='__main__':unittest.main()
