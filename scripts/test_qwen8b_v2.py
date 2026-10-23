"""V2 regression checks for native timing, split guards and cohort scoring."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from qwen8b_v2_common import PLAN,V1_PLAN,validate_rows,response_labels
from score_qwen8b_v2 import score

ROOT=Path(__file__).resolve().parents[1]


def data_root():
    root=ROOT/'outputs/datasets/qwen8b-reviewed-v2'
    return root if root.exists() else ROOT/'data'


class V2Controls(unittest.TestCase):
    def test_prior_training_controls_preserved(self):
        for key in ['model_id','model_revision','seed','prompt','epochs','lora_rank','lora_alpha',
                    'lora_dropout','target_modules','learning_rate','gradient_accumulation','loss','selection']:
            self.assertEqual(PLAN[key],V1_PLAN[key])
        self.assertEqual(V1_PLAN['expected_counts']['train_development'],62)
        self.assertEqual(PLAN['expected_counts']['train_development'],137)
        self.assertEqual(response_labels([1,2,3],[1,2]),[-100,-100,3])
        with self.assertRaises(ValueError):response_labels([1,9,3],[1,2])

    def test_released_rows_and_rejected_split_mutations(self):
        rows=json.loads((data_root()/'dataset.json').read_text())['segments']
        validate_rows(rows)
        for key,value in [('split','test_reserved'),('training_approved',False),('side_target','left')]:
            changed=copy.deepcopy(rows);changed[0][key]=value
            with self.assertRaises(ValueError):validate_rows(changed)

    def test_actual_encode_preserves_irregular_seconds(self):
        import torch
        from PIL import Image
        from run_qwen8b_v2 import encode
        calls=[]
        class Processor:
            def apply_chat_template(self,*args,**kwargs):return 'constant prompt'
            def __call__(self,**kwargs):
                calls.append(kwargs)
                return {'input_ids':torch.tensor([[1,2]]),'video_grid_thw':torch.tensor([[8,20,36]])}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);Image.new('RGB',(576,320)).save(root/'frame.png')
            seconds=[i*.03+(i//3)*.02 for i in range(16)]
            row={'native_frame_count':32,'native_fps':59.94,'native_indices':list(range(0,32,2)),
                 'frames':[{'path':'frame.png','seconds':s} for s in seconds]}
            encode(Processor(),root,row,supervised=False)
        meta=calls[0]['video_metadata'][0]
        self.assertEqual(meta.fps,1.0);self.assertEqual(list(meta.frames_indices),seconds)
        self.assertFalse(calls[0]['do_sample_frames']);self.assertFalse(calls[0]['do_resize'])

    def test_score_separates_original_and_added_and_rejects_foreign_prediction(self):
        root=data_root();data=json.loads((root/'dataset.json').read_text())
        rows=[r for r in data['segments'] if r['split']=='validation_development']
        predictions=[{'id':r['id'],'raw_response':r['action']} for r in rows]
        with tempfile.TemporaryDirectory() as temp,patch('score_qwen8b_v2.verify_packet',return_value=data):
            run=Path(temp)
            (run/'history.json').write_text(json.dumps([{'epoch':0,'validation_loss':2.0},{'epoch':1,'validation_loss':1.0},{'epoch':2,'validation_loss':1.2},{'epoch':3,'validation_loss':1.3}]))
            (run/'selection.json').write_text(json.dumps({'selected_epoch':1,'selected_validation_loss':1.0}))
            (run/'base-predictions.json').write_text(json.dumps([dict(r,raw_response='invalid') for r in predictions]))
            (run/'selected-predictions.json').write_text(json.dumps(list(reversed(predictions))))
            report=score(root,run)
            self.assertEqual(report['selected']['correct'],57)
            self.assertEqual(report['cohorts']['original_19']['selected']['total'],19)
            self.assertEqual(report['cohorts']['added_38']['selected']['total'],38)
            self.assertTrue(report['acceptance']['passed'])
            predictions[0]['id']='reserved'
            (run/'selected-predictions.json').write_text(json.dumps(predictions))
            with self.assertRaises(ValueError):score(root,run)


if __name__=='__main__':unittest.main()
