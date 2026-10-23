"""Test leakage guards and the fixed validation selection rule."""
import copy
import json
from pathlib import Path
import unittest
import zipfile
from train_pilot_supervised import check_dataset,sample_indices,improves,metrics,CLASSES


class SupervisedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root=Path(__file__).resolve().parents[1]
        with zipfile.ZipFile(root/'outputs/datasets/pilot-text-clean-v1-trainval.zip') as z:
            cls.dataset=json.loads(z.read('pilot-text-clean-v1-trainval/dataset.json'))

    def test_only_reviewed_performance_roles_and_training_flags_allowed(self):
        check_dataset(self.dataset)
        for change in ('test','role','flag','release'):
            x=copy.deepcopy(self.dataset)
            if change=='test': x['kind']='reserved-test'
            elif change=='role': x['groups'][0]['split']='validation_development'
            elif change=='flag': x['segments'][-1]['training_approved']=False
            else: x['source_release_sha256']='wrong'
            with self.assertRaises(ValueError): check_dataset(x)

    def test_sampling_is_unique_ordered_and_covers_clip_ends(self):
        for count in [16,19,20,100,456]:
            indices=sample_indices(count)
            self.assertEqual(len(set(indices)),16)
            self.assertEqual(sorted(indices),indices)
            self.assertEqual((indices[0],indices[-1]),(0,count-1))
        with self.assertRaises(ValueError): sample_indices(15)

    def test_checkpoint_selection_is_strict_loss_improvement_and_rejects_nan(self):
        self.assertTrue(improves(.4,.5))
        self.assertFalse(improves(.4,.4))
        self.assertFalse(improves(.6,.5))
        with self.assertRaises(ValueError): improves(float('nan'),.5)

    def test_metrics_do_not_report_unsupported_classes_as_measured(self):
        a=CLASSES.index('rub_palms'); b=CLASSES.index('rub_thumb')
        result=metrics([a,b],[a,a])
        self.assertEqual(result['accuracy'],.5)
        self.assertAlmostEqual(result['macro_f1_over_represented_classes'],1/3)
        self.assertEqual(result['per_class']['dry_hands']['support'],0)
        self.assertIsNone(result['per_class']['dry_hands']['f1'])


if __name__=='__main__': unittest.main()
