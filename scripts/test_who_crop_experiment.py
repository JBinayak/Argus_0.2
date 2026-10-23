"""Synthetic CPU tests for crop geometry, captured inputs and comparison integrity."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image
from compare_who_crops import compare, render
from qwen_who_crop_experiment import (ROOT, PLAN_PATH, SOURCES, ANALYSIS_SOURCES, schedule,
    MODEL_CONFIG_SHA256, BASELINE_VERSIONS)
from qwen_who_sampling_experiment import load_plan, sample_plan, sampling_prompt, sampling_controls
from qwen_who_technique_excerpts import classification_prompt, finish_response
from who_crop_inputs import (EXPERIMENT, CONDITIONS, CROP_PLAN_PATH, load_crop_plan,
    transform_for, apply_transform, rgb_hash, capture_inputs)
from qwen_who_resolution_experiment import sha256


class CropTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.plan,self.crop_plan = load_plan(),load_crop_plan()
        self.reference = json.loads((ROOT/'data/annotations/who-technique-excerpts-reference.json').read_text())

    def fixture(self):
        native_image = Image.new('RGB',(1920,1080),(70,90,110))
        base = sample_plan(self.plan,2)
        native = {i:native_image for row in base for i in row['native_frame_indices']}
        rois = {r['id']:r['roi_xyxy'] for r in self.crop_plan['excerpts']}
        caches,windows = {},{}
        for name in CONDITIONS:
            caches[name],windows[name] = {},[]
            (self.folder/name).mkdir(exist_ok=True)
            for planned in base:
                transform = transform_for(name,rois[planned['id']])
                image = apply_transform(native_image,transform)
                for index in planned['native_frame_indices']: caches[name][index] = image
                windows[name].append({**planned,'input_transform':transform,
                    'native_rgb_sha256':[rgb_hash(native_image)]*len(planned['indices']),
                    'frame_rgb_sha256':[rgb_hash(image)]*len(planned['indices'])})
        probe = capture_inputs(self.folder,caches,windows,native)
        conditions = {}
        for name in CONDITIONS:
            for row in windows[name]:
                action = self.reference['expected'][row['id']]['action']
                response = json.dumps({'action':action,'visibility':'insufficient' if action == 'insufficient_visibility' else 'clear',
                    'evidence':'SYNTHETIC TEST RESPONSE; flat test images are not action examples','uncertainty':''})
                raw = self.folder/name/f'{row["id"]}_response.txt'
                raw.write_text(response+'\n')
                count = len(row['indices'])
                row.update({'status':'completed','processed_video_shape':[count,3,320,576],
                    'video_grid_thw':[[count//2,20,36]],'input_tokens':1000,
                    'prompt':sampling_prompt(2),'prompt_sha256':sampling_controls(2)['prompt_sha256'],
                    'raw_response':response,'raw_response_sha256':sha256(raw),'generated_tokens':100,
                    **finish_response(response,100),'generation_seconds':1,'preprocessing_seconds':1,
                    'peak_allocated_gib':10,'peak_reserved_gib':11})
            conditions[name] = {'controls':sampling_controls(2),'excerpts':windows[name],
                'generation_seconds_total':9,'preprocessing_seconds_total':9,
                'peak_allocated_gib':10,'peak_reserved_gib':11}
        return {'experiment':EXPERIMENT,'video_sha256':self.plan['clip_sha256'],'training_approved':False,
            'status':'completed_unreviewed','plan':self.plan,'plan_sha256':sha256(PLAN_PATH),
            'crop_plan':self.crop_plan,'crop_plan_sha256':sha256(CROP_PLAN_PATH),
            'versions':dict(BASELINE_VERSIONS),'model_config_sha256':MODEL_CONFIG_SHA256,
            'source_files_sha256':{n:sha256(ROOT/'scripts'/n) for n in SOURCES},
            'analysis_files_sha256':{n:sha256(ROOT/'scripts'/n) for n in ANALYSIS_SOURCES},
            'decoder_provenance':{'av_version':BASELINE_VERSIONS['av'],'native_frame_size':[1920,1080],
                'python_version':'SYNTHETIC','platform':'SYNTHETIC','machine':'SYNTHETIC','pillow_version':'SYNTHETIC',
                'video_codec':'SYNTHETIC','av_library_versions':{'libavcodec':[1,2,3]}},
            'native_probe':probe,'execution_schedule':schedule(self.plan),'model_load_seconds':1,
            'decode_seconds':1,'input_capture_seconds':1,'gpu_name':'SYNTHETIC GPU','conditions':conditions}

    def response(self,run,name,index,action,tokens=100):
        row = run['conditions'][name]['excerpts'][index]
        response = json.dumps({'action':action,'visibility':'insufficient' if action == 'insufficient_visibility' else 'clear',
            'evidence':'SYNTHETIC MODIFIED RESPONSE','uncertainty':''})
        raw = self.folder/name/f'{row["id"]}_response.txt'
        raw.write_text(response+'\n')
        row.update({'raw_response':response,'raw_response_sha256':sha256(raw),'generated_tokens':tokens,
                    **finish_response(response,tokens)})
        run['status'] = 'completed_with_structure_errors' if any(
            r['structure_error'] for c in run['conditions'].values() for r in c['excerpts']) else 'completed_unreviewed'

    def test_plan_rejects_labels_bad_rois_and_missing_ids(self):
        for mutation in ('label','bounds','boolean','missing','method'):
            bad = copy.deepcopy(self.crop_plan)
            if mutation == 'label': bad['excerpts'][0]['expected_action'] = 'rub_fingertips'
            if mutation == 'bounds': bad['excerpts'][0]['roi_xyxy'][2] = 1921
            if mutation == 'boolean': bad['excerpts'][0]['roi_xyxy'][0] = True
            if mutation == 'missing': bad['excerpts'].pop()
            if mutation == 'method': bad['crop_method'] = 'stretch'
            path = self.folder/'plan.json'
            path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError): load_crop_plan(path)

    def test_aspect_fit_and_baseline_pixels(self):
        image = Image.new('RGB',(1920,1080),(80,100,120))
        full = apply_transform(image,transform_for('full_frame_2fps',[480,0,1640,820]))
        self.assertEqual(full.tobytes(),image.resize((576,320)).tobytes())
        transform = transform_for('hand_focus_2fps',[480,0,1640,820])
        focused = apply_transform(image,transform)
        self.assertEqual(focused.size,(576,320))
        self.assertAlmostEqual(transform['resize_size'][0]/transform['resize_size'][1],1160/820,delta=.004)
        self.assertEqual(focused.getpixel((0,100)),(0,0,0))
        self.assertEqual(focused.getpixel((288,160)),(80,100,120))
        self.assertEqual(apply_transform(image,transform_for('hand_focus_2fps',None)).tobytes(),full.tobytes())
        with self.assertRaises(ValueError): apply_transform(full,transform)

    def test_crops_use_native_detail_and_have_fixed_geometry(self):
        image = Image.new('RGB',(1920,1080),(0,0,0))
        # A native feature located inside the ROI remains at its mapped location.
        for x in range(950,970):
            for y in range(400,420): image.putpixel((x,y),(255,255,255))
        transform = transform_for('hand_focus_2fps',[480,0,1640,820])
        output = apply_transform(image,transform)
        x = transform['padding_ltrb'][0]+round((960-480)*transform['resize_size'][0]/1160)
        y = round(410*transform['resize_size'][1]/820)
        self.assertGreater(output.getpixel((x,y))[0],200)
        self.assertEqual(sampling_prompt(2),classification_prompt())
        self.assertEqual(sum(len(r['indices']) for r in sample_plan(self.plan,2)),48)

    def test_candidate_requires_improvement_without_regression(self):
        run = self.fixture()
        self.assertFalse(compare(run,self.folder,self.reference)['candidate_gate']['passes'])
        self.response(run,'full_frame_2fps',4,'rub_palms')
        result = compare(run,self.folder,self.reference)
        self.assertTrue(result['candidate_gate']['passes'])
        self.assertFalse(result['training_approved'])
        self.assertTrue(result['input_checks']['saved_png_files_and_rgb_hashes_verified'])
        self.assertIn('SYNTHETIC TEST RESPONSE',render(result))
        self.response(run,'hand_focus_2fps',2,'rub_dorsum')
        self.assertFalse(compare(run,self.folder,self.reference)['candidate_gate']['passes'])

    def test_hidden_action_claims_and_truncation_remain_failures(self):
        run = self.fixture()
        self.response(run,'hand_focus_2fps',1,'rub_palms',1536)
        self.response(run,'hand_focus_2fps',7,'insufficient_visibility',1536)
        result = compare(run,self.folder,self.reference)
        summary = result['conditions']['hand_focus_2fps']['summary']
        self.assertEqual(summary['hidden_correct_abstentions'],0)
        self.assertEqual(summary['hidden_action_credit_excerpts'],1)
        self.assertEqual(summary['valid_responses'],7)
        self.assertFalse(result['candidate_gate']['passes'])

    def test_rejects_input_geometry_pixels_native_and_protocol_drift(self):
        run = self.fixture()
        for mutation in ('transform','native','tokens','shape','prompt','source','analysis','plan','schedule','resource','path','probe'):
            with self.subTest(mutation=mutation):
                bad = copy.deepcopy(run)
                row = bad['conditions']['hand_focus_2fps']['excerpts'][0]
                if mutation == 'transform': row['input_transform']['roi_xyxy'][0] += 1
                if mutation == 'native': row['native_rgb_sha256'][0] = '0'*64
                if mutation == 'tokens': row['input_tokens'] += 1
                if mutation == 'shape': row['processed_video_shape'][2] += 32
                if mutation == 'prompt': row['prompt'] += 'crop hint'
                if mutation == 'source': bad['source_files_sha256'][SOURCES[0]] = '0'*64
                if mutation == 'analysis': bad['analysis_files_sha256'][ANALYSIS_SOURCES[0]] = '0'*64
                if mutation == 'plan': bad['crop_plan']['excerpts'][0]['roi_xyxy'][0] += 1
                if mutation == 'schedule': bad['execution_schedule'].reverse()
                if mutation == 'resource': bad['conditions']['hand_focus_2fps']['generation_seconds_total'] += 1
                if mutation == 'path': row['input_images'][0]['path'] = '/unexpected/input.png'
                if mutation == 'probe': bad['native_probe']['native_frame_index'] += 1
                with self.assertRaises(ValueError): compare(bad,self.folder,self.reference)

    def test_rejects_png_tamper_even_with_updated_hashes(self):
        run = self.fixture()
        row = run['conditions']['hand_focus_2fps']['excerpts'][0]
        item = row['input_images'][0]
        path = self.folder/item['path']
        with Image.open(path) as image:
            changed = image.copy()
        changed.putpixel((0,100),(255,0,0))
        changed.save(path)
        with self.assertRaises(ValueError): compare(run,self.folder,self.reference)
        item['file_sha256'],item['rgb_sha256'] = sha256(path),rgb_hash(changed)
        row['frame_rgb_sha256'][0] = item['rgb_sha256']
        with self.assertRaisesRegex(ValueError,'padding'): compare(run,self.folder,self.reference)

    def test_rejects_pass_through_pixel_changes(self):
        run = self.fixture()
        row = run['conditions']['hand_focus_2fps']['excerpts'][1]
        item = row['input_images'][0]
        path = self.folder/item['path']
        changed = Image.new('RGB',(576,320),(40,50,60))
        changed.save(path)
        item['file_sha256'],item['rgb_sha256'] = sha256(path),rgb_hash(changed)
        row['frame_rgb_sha256'][0] = item['rgb_sha256']
        with self.assertRaisesRegex(ValueError,'Pass-through'): compare(run,self.folder,self.reference)

    def test_cli_scores_moved_folder_without_changing_received_files(self):
        run = self.fixture()
        for name,c in run['conditions'].items():
            for row in c['excerpts']: row['raw_response_path'] = f'/remote/run/{name}/{row["id"]}_response.txt'
        path = self.folder/'run.json'
        path.write_text(json.dumps(run,indent=2)+'\n')
        before = {str(p.relative_to(self.folder)):sha256(p) for p in self.folder.rglob('*') if p.is_file()}
        output = self.folder/'new-comparison'
        completed = subprocess.run([sys.executable,str(ROOT/'scripts/compare_who_crops.py'),
            '--run',str(path),'--output-dir',str(output)],capture_output=True,text=True)
        self.assertEqual(completed.returncode,0,completed.stderr)
        result = json.loads((output/'comparison.json').read_text())
        self.assertEqual(result['conditions']['hand_focus_2fps']['summary']['rubbing_correct'],5)
        self.assertEqual(result['input_sha256']['run'],before['run.json'])
        for name,digest in before.items(): self.assertEqual(sha256(self.folder/name),digest)


if __name__ == '__main__': unittest.main()
