"""CPU checks with synthetic responses; these are not GPU/model results."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from compare_who_sampling import compare, render
from qwen_who_sampling_experiment import (ROOT, PLAN_PATH, EXPERIMENT, CONDITIONS, SOURCES,
    sample_plan, load_plan, sampling_prompt, sampling_controls, schedule, preprocess,
    MODEL_CONFIG_SHA256, BASELINE_VERSIONS)
from qwen_who_resolution_experiment import sha256
from qwen_who_technique_excerpts import classification_prompt, finish_response


class SamplingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.plan = load_plan()
        self.reference = json.loads((ROOT/'data/annotations/who-technique-excerpts-reference.json').read_text())

    def fixture(self):
        conditions = {}
        for name, fps in CONDITIONS.items():
            directory = self.folder/name
            directory.mkdir(exist_ok=True)
            rows = []
            for planned in sample_plan(self.plan, fps):
                action = self.reference['expected'][planned['id']]['action']
                response = json.dumps({'action': action, 'visibility': 'insufficient' if action == 'insufficient_visibility' else 'clear',
                    'evidence': 'SYNTHETIC TEST ONLY', 'uncertainty': ''})
                raw = directory/f'{planned["id"]}_response.txt'
                raw.write_text(response+'\n')
                count = len(planned['indices'])
                rows.append({**planned, 'status': 'completed',
                    'frame_rgb_sha256': [hashlib.sha256(str(i).encode()).hexdigest() for i in planned['native_frame_indices']],
                    'processed_video_shape': [count, 3, 320, 576], 'video_grid_thw': [[count//2, 20, 36]],
                    'input_tokens': 1000, 'prompt': sampling_prompt(fps),
                    'prompt_sha256': sampling_controls(fps)['prompt_sha256'], 'generated_tokens': 100,
                    'raw_response': response, 'raw_response_sha256': sha256(raw),
                    **finish_response(response,100), 'generation_seconds': fps,
                    'preprocessing_seconds': 1, 'peak_allocated_gib': fps+10, 'peak_reserved_gib': fps+11})
            conditions[name] = {'controls': sampling_controls(fps), 'excerpts': rows,
                'generation_seconds_total': fps*9, 'preprocessing_seconds_total': 9,
                'peak_allocated_gib': fps+10, 'peak_reserved_gib': fps+11}
        return {'experiment': EXPERIMENT, 'video_sha256': self.plan['clip_sha256'],
            'training_approved': False, 'status': 'completed_unreviewed',
            'plan': self.plan, 'plan_sha256': sha256(PLAN_PATH),
            'model_config_sha256': MODEL_CONFIG_SHA256, 'versions': dict(BASELINE_VERSIONS),
            'source_files_sha256': {n: sha256(ROOT/'scripts'/n) for n in SOURCES},
            'execution_schedule': schedule(self.plan), 'model_load_seconds': 1, 'decode_seconds': 2,
            'gpu_name': 'SYNTHETIC GPU', 'conditions': conditions}

    def response(self, run, name, index, action, tokens=100):
        row = run['conditions'][name]['excerpts'][index]
        text = json.dumps({'action': action, 'visibility': 'insufficient' if action == 'insufficient_visibility' else 'clear',
                           'evidence': 'SYNTHETIC CHANGE', 'uncertainty': ''})
        raw = self.folder/name/f'{row["id"]}_response.txt'
        raw.write_text(text+'\n')
        row.update({'raw_response': text, 'raw_response_sha256': sha256(raw),
                    'generated_tokens': tokens, **finish_response(text,tokens)})
        run['status'] = 'completed_with_structure_errors' if any(
            r['structure_error'] for c in run['conditions'].values() for r in c['excerpts']) else 'completed_unreviewed'

    def test_native_subset_and_counts(self):
        low, high = sample_plan(self.plan,2), sample_plan(self.plan,8)
        self.assertEqual(sum(len(r['indices']) for r in low),48)
        self.assertEqual(sum(len(r['indices']) for r in high),192)
        for a,b in zip(low,high):
            self.assertEqual(a['native_frame_indices'],b['native_frame_indices'][::4])
            self.assertEqual(a['sampled_clip_seconds'],b['sampled_clip_seconds'][::4])
            self.assertEqual(a['metadata']['total_num_frames'], b['metadata']['total_num_frames'])
        self.assertEqual(high[0]['sampled_clip_seconds'][:5],[49,49.16,49.28,49.4,49.52])
        self.assertEqual([s['condition'] for s in schedule(self.plan)[:4]],
                         ['baseline_2fps','denser_8fps','denser_8fps','baseline_2fps'])

    def test_only_prompt_cadence_and_controls_differ(self):
        self.assertEqual(sampling_prompt(2),classification_prompt())
        self.assertEqual(sampling_prompt(8).replace('8 fps','2 fps'),classification_prompt())
        a,b = sampling_controls(2),sampling_controls(8)
        for key in ('fps','prompt_sha256'):
            a.pop(key); b.pop(key)
        self.assertEqual(a,b)
        for row in self.plan['excerpts']:
            self.assertNotIn(row['id'],sampling_prompt(8))
        with self.assertRaises(ValueError): sample_plan(self.plan,4)

    def test_improvement_gate_and_resource_comparison(self):
        run = self.fixture()
        self.response(run,'baseline_2fps',0,'rub_dorsum')
        self.response(run,'baseline_2fps',4,'rub_palms')
        self.response(run,'baseline_2fps',6,'rub_palms')
        result = compare(run,self.folder,self.reference)
        self.assertTrue(result['candidate_gate']['passes'])
        self.assertEqual(result['conditions']['baseline_2fps']['summary']['rubbing_correct'],2)
        self.assertEqual(result['conditions']['denser_8fps']['summary']['remaining_three_correct'],3)
        self.assertEqual(result['resource_comparison']['generation_seconds_total']['percent_change'],300)
        self.assertIn('SYNTHETIC TEST ONLY',render(result))
        self.assertFalse(result['training_approved'])

    def test_no_change_or_correct_excerpt_regression_fails_gate(self):
        run = self.fixture()
        self.assertFalse(compare(run,self.folder,self.reference)['candidate_gate']['passes'])
        self.response(run,'baseline_2fps',4,'rub_palms')
        self.response(run,'denser_8fps',2,'rub_dorsum')
        result = compare(run,self.folder,self.reference)
        self.assertTrue(result['candidate_gate']['checks']['remaining_three_improve'])
        self.assertFalse(result['candidate_gate']['checks']['no_correct_excerpt_regresses'])
        self.assertFalse(result['candidate_gate']['passes'])

    def test_hidden_credit_and_truncation_are_not_abstention(self):
        run = self.fixture()
        self.response(run,'denser_8fps',1,'rub_palms',1536)
        self.response(run,'denser_8fps',7,'insufficient_visibility',1536)
        result = compare(run,self.folder,self.reference)
        summary = result['conditions']['denser_8fps']['summary']
        self.assertEqual(summary['hidden_correct_abstentions'],0)
        self.assertEqual(summary['hidden_action_credit_excerpts'],1)
        self.assertEqual(summary['valid_responses'],7)
        self.assertFalse(result['candidate_gate']['passes'])

    def test_rejects_protocol_sampling_pixels_response_and_resource_drift(self):
        for change in ('prompt','controls','sampling','shape','grid','pixels','raw','prediction','sources',
                       'plan','package','missing','schedule','status','resources','nan'):
            with self.subTest(change=change):
                run = self.fixture()
                row = run['conditions']['denser_8fps']['excerpts'][0]
                if change == 'prompt': row['prompt'] += 'expected answer'
                if change == 'controls': run['conditions']['denser_8fps']['controls']['max_input_tokens'] += 1
                if change == 'sampling': row['sampled_clip_seconds'][0] += .04
                if change == 'shape': row['processed_video_shape'][0] -= 2
                if change == 'grid': row['video_grid_thw'][0][0] -= 1
                if change == 'pixels': row['frame_rgb_sha256'][0] = '0'*64
                if change == 'raw': (self.folder/'denser_8fps/E01_response.txt').write_text('tampered')
                if change == 'prediction': row['prediction']['action'] = 'rub_palms'
                if change == 'sources': run['source_files_sha256'][SOURCES[0]] = '0'*64
                if change == 'plan': run['plan'] = copy.deepcopy(run['plan']); run['plan']['excerpts'][0]['end'] = 53
                if change == 'package': run['versions']['transformers'] = 'other'
                if change == 'missing': run['conditions']['denser_8fps']['excerpts'].pop()
                if change == 'schedule': run['execution_schedule'].reverse()
                if change == 'status': run['status'] = 'failed'
                if change == 'resources': run['conditions']['denser_8fps']['generation_seconds_total'] += 1
                if change == 'nan': row['generation_seconds'] = float('nan')
                with self.assertRaises(ValueError): compare(run,self.folder,self.reference)

    def test_preprocessor_preserves_dense_frame_count_and_native_timing(self):
        window = sample_plan(self.plan,8)[7]
        test = self
        class Processor:
            def apply_chat_template(self,messages,**kwargs):
                test.assertEqual(messages[0]['content'][0]['sample_fps'],8)
                test.assertEqual(messages[0]['content'][1]['text'],sampling_prompt(8))
                return 'formatted'
            def __call__(self,**kwargs):
                test.assertFalse(kwargs['do_sample_frames'])
                test.assertFalse(kwargs['do_resize'])
                test.assertEqual(kwargs['video_metadata'],[window['metadata']])
                return {'input_ids':SimpleNamespace(shape=[1,1000]),
                        'video_grid_thw':SimpleNamespace(tolist=lambda:[[4,20,36]])}
        def vision(messages,**kwargs):
            test.assertEqual(len(messages[0]['content'][0]['video']),8)
            return None,[(SimpleNamespace(shape=[8,3,320,576]),None)],{}
        cache = {i:None for i in window['native_frame_indices']}
        _,info = preprocess(Processor(),vision,cache,window,8)
        self.assertEqual(info['processed_video_shape'],[8,3,320,576])
        def resampled(messages,**kwargs):
            return None,[(SimpleNamespace(shape=[2,3,320,576]),None)],{}
        with self.assertRaises(ValueError): preprocess(Processor(),resampled,cache,window,8)

    def test_cli_scores_relocated_folder_and_keeps_inputs_unchanged(self):
        run = self.fixture()
        # Recorded absolute remote paths need not exist after transfer.
        for name,condition in run['conditions'].items():
            for row in condition['excerpts']:
                row['raw_response_path'] = f'/remote/original/{name}/{row["id"]}_response.txt'
        run_path = self.folder/'run.json'
        run_path.write_text(json.dumps(run,indent=2)+'\n')
        original = sha256(run_path)
        output = self.folder/'rescored'
        completed = subprocess.run([sys.executable,str(ROOT/'scripts/compare_who_sampling.py'),
            '--run',str(run_path),'--output-dir',str(output)],capture_output=True,text=True)
        self.assertEqual(completed.returncode,0,completed.stderr)
        result = json.loads((output/'comparison.json').read_text())
        self.assertEqual(result['conditions']['denser_8fps']['summary']['rubbing_correct'],5)
        self.assertEqual(result['input_sha256']['run'],original)
        self.assertEqual(sha256(run_path),original)
        self.assertTrue((output/'report.md').is_file())


if __name__ == '__main__':
    unittest.main()
