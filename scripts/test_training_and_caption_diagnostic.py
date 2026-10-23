"""Training approval scope and paired-diagnostic integrity regression tests."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from pilot_adjudication import ROOT,digest,verify_frozen
from approve_pilot_training_labels import curate,verify_approval
from jhu_caption_visibility import (SOURCES,CONDITIONS,MASK_BOX,condition_controls,
    specification,load_inputs,transform,prompt,PRIOR_RUN_NAME)
from jhu_reviewed_excerpts import make_plan,verify_packet
from qwen_who_technique_excerpts import BASELINE_VERSIONS,MODEL_CONFIG_SHA256,finish_response
from evaluate_jhu_caption_visibility import evaluate

REF=ROOT/'data/annotations/pilot-adjudicated-v1'
PACKET=ROOT/'outputs/hopper/jhu-caption-visibility-v1'
PRIOR=ROOT/'outputs/hopper'/PRIOR_RUN_NAME


class TrainingTests(unittest.TestCase):
    def test_only_reviewed_interiors_receive_approval(self):
        labels=verify_approval(ROOT/'data/training/pilot-curated-v1',REF)
        refs=verify_frozen(REF)
        self.assertEqual(len(labels['segments']),27)
        self.assertFalse(labels['automatic_model_predictions_approved'])
        for row in labels['segments']:
            source=next(r for r in refs[row['video_id']]['segments'] if r['id']==row['reference_segment'])
            self.assertGreaterEqual(row['start_seconds']-source['start_seconds'],.3-1e-8)
            self.assertGreaterEqual(source['end_seconds']-row['end_seconds'],.3-1e-8)
            self.assertIn(row['visibility'],('clear','insufficient'))
            self.assertFalse(row['side_loss_enabled'])
            self.assertFalse(row['human_confirmed'])
            if row['video_id']=='jhu':self.assertFalse(row['start_seconds']<19.4 and row['end_seconds']>18.4)

    def test_partial_visibility_removes_an_otherwise_approved_span(self):
        refs=verify_frozen(REF);original=curate(refs)
        segment=next(r for r in refs['who']['segments'] if r['action']=='rub_palms' and r['visibility']=='clear')
        segment['visibility']='partial'
        changed=curate(refs)
        self.assertEqual(len(changed['segments']),len(original['segments'])-1)


@unittest.skipUnless(PACKET.exists() and PRIOR.exists(),'Prepare packet and retrieve prior run first')
class CaptionTests(unittest.TestCase):
    def test_mask_preserves_all_pixels_outside_footer(self):
        frames,_=load_inputs(PRIOR)
        for images in frames.values():
            for source in images:
                masked=transform(source,CONDITIONS[1])
                self.assertEqual(source.crop((0,0,576,268)).tobytes(),masked.crop((0,0,576,268)).tobytes())
                self.assertEqual(set(masked.crop(MASK_BOX).tobytes()),{0})
                self.assertEqual(transform(source,CONDITIONS[0]).tobytes(),source.tobytes())

    def test_scorer_rejects_mismatched_condition_pixels_and_invalid_abstention(self):
        frames,windows=load_inputs(PRIOR);by_id={w['id']:w for w in windows}
        _,expected,_=make_plan(verify_frozen(REF)['jhu']);targets={r['id']:r for r in expected}
        spec=specification();conditions={c['name']:c for c in CONDITIONS}
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            run={'experiment':spec['experiment'],'training_approved':False,'specification':spec,
                'packet_manifest_sha256':verify_packet(PACKET),'versions':BASELINE_VERSIONS,
                'model_config_sha256':MODEL_CONFIG_SHA256,'source_files_sha256':{n:digest(PACKET/'scripts'/n) for n in SOURCES},
                'status':'completed_unreviewed','cases':[],'model_load_seconds':1,'generation_seconds_total':52,
                'preprocessing_seconds_total':52,'peak_allocated_gib':1,'peak_reserved_gib':1}
            for case in spec['schedule']:
                c=conditions[case['condition']];w=by_id[case['id']];sub=folder/c['name'];sub.mkdir(exist_ok=True)
                row={**w,'condition':c['name'],'status':'completed','controls':condition_controls(c),
                    'prompt':prompt(c),'prompt_sha256':condition_controls(c)['prompt_sha256'],
                    'processed_video_shape':[len(w['indices']),3,320,576],'video_grid_thw':[[len(w['indices'])//2,20,36]],
                    'input_tokens':1000,'generated_tokens':50,'generation_seconds':1,'preprocessing_seconds':1,
                    'input_pngs':[],'frame_rgb_sha256':[]}
                for j,source in enumerate(frames[w['id']]):
                    im=transform(source,c);path=sub/f'{w["id"]}_{j:02d}_input.png';im.save(path)
                    row['input_pngs'].append({'name':str(path.relative_to(folder)),'sha256':digest(path)})
                    row['frame_rgb_sha256'].append(hashlib.sha256(im.tobytes()).hexdigest())
                target=targets[w['id']];raw=json.dumps({'action':target['action'],
                    'visibility':'insufficient' if target['group']=='hidden' else 'clear',
                    'evidence':'Synthetic scorer test','uncertainty':''})
                path=sub/f'{w["id"]}_response.txt';path.write_text(raw+'\n')
                row.update(raw_response=raw,raw_response_path=str(path.relative_to(folder)),raw_response_sha256=digest(path))
                row.update(finish_response(raw,50));run['cases'].append(row)
            def score():
                (folder/'run.json').write_text(json.dumps(run))
                return evaluate(run,folder,PRIOR,PACKET)
            self.assertEqual(score()['summaries']['masked_original']['correct'],13)
            hidden=next(r for r in run['cases'] if r['id']=='J13' and r['condition']=='masked_original')
            path=folder/hidden['raw_response_path'];path.write_text('not JSON\n')
            hidden.update(raw_response='not JSON',raw_response_sha256=digest(path));hidden.update(finish_response('not JSON',50))
            run['status']='completed_with_structure_errors'
            self.assertEqual(score()['summaries']['masked_original']['hidden_correct'],0)
            r=next(r for r in run['cases'] if r['id']=='J01' and r['condition']=='masked_original')
            path=folder/r['input_pngs'][0]['name'];frames['J01'][0].save(path)
            r['input_pngs'][0]['sha256']=digest(path)
            with self.assertRaisesRegex(ValueError,'Condition pixels differ'):score()


if __name__=='__main__':unittest.main()
