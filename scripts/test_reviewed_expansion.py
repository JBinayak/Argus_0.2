"""Tests for split isolation and temporal integrity of the expanded dataset."""
import copy
from pathlib import Path
import unittest
from verify_reviewed_expansion import check_rows,child


def row(key='train',split='train_development',collection='metc'):
    return {'id':key,'split':split,'source_collection':collection,'action':'rub_palms',
            'training_approved':split=='train_development','performance_group':key,
            'source_media_sha256':key,'native_frame_count':16,'native_fps':30.0,'native_indices':list(range(16)),
            'frames':[{'path':f'frames/{split}/{key}/{i:05d}.png','native_index':i,
                       'seconds':i/30,'rgb_sha256':key+str(i)} for i in range(16)]}


class ExpansionGuards(unittest.TestCase):
    def test_role_and_reserved_targets_rejected(self):
        for key,value in [('split','test_reserved'),('training_approved',False),('source_collection','pskus'),('side_loss_enabled',True)]:
            r=row();r[key]=value
            with self.assertRaises(ValueError):check_rows([r])

    def test_cross_role_group_source_and_pixels_rejected(self):
        train=row();val=row('val','validation_development','pskus')
        check_rows([train,val])
        for field in ['performance_group','source_media_sha256']:
            changed=copy.deepcopy(val);changed[field]=train[field]
            with self.assertRaises(ValueError):check_rows([train,changed])
        changed=copy.deepcopy(val);changed['frames'][0]['rgb_sha256']=train['frames'][0]['rgb_sha256']
        with self.assertRaises(ValueError):check_rows([train,changed])

    def test_nonuniform_native_timestamps_preserved_but_reverse_time_rejected(self):
        r=row();r['frames'][5]['seconds']=r['frames'][4]['seconds']+0.00003
        check_rows([r])
        r['frames'][5]['seconds']=0
        with self.assertRaises(ValueError):check_rows([r])

    def test_sampling_duplicates_and_unsafe_paths_rejected(self):
        r=row();r['native_indices'][1]=0
        with self.assertRaises(ValueError):check_rows([r])
        with self.assertRaises(ValueError):child(Path('/tmp'),'../outside')
        with self.assertRaises(ValueError):child(Path('/tmp'),'/etc/passwd')


if __name__=='__main__':unittest.main()
