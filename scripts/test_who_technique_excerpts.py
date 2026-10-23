"""CPU protocol/scoring tests; synthetic outputs are not model results."""
import copy
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from evaluate_who_technique_excerpts import evaluate_run, validate_reference
from qwen_who_resolution_experiment import sha256
from qwen_who_technique_excerpts import (ROOT, PLAN_PATH, load_plan, classification_prompt,
    controls, excerpt_windows, finish_response, validate_classification, preprocess,
    MODEL_CONFIG_SHA256, BASELINE_VERSIONS)


class ExcerptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.reference = json.loads((ROOT/'data/annotations/who-technique-excerpts-reference.json').read_text())
        self.plan = load_plan()

    def fixture(self):
        rows = []
        for planned in self.plan['excerpts']:
            start, end = planned['start'], planned['end']
            indices = list(range(start*2, end*2))
            seconds = [math.ceil(i*25/2)/25 for i in indices]
            action = self.reference['expected'][planned['id']]['action']
            response = json.dumps({'action': action, 'visibility': 'insufficient' if action == 'insufficient_visibility' else 'clear',
                                   'evidence': 'SYNTHETIC TEST FIXTURE', 'uncertainty': ''})
            raw = self.folder/f'{planned["id"]}_response.txt'
            raw.write_text(response+'\n')
            rows.append({**planned, 'status': 'completed', 'indices': indices, 'sampled_clip_seconds': seconds,
                'metadata': {'fps': 25.0, 'frames_indices': [round(t*25)-start*25 for t in seconds],
                             'total_num_frames': (end-start)*25, 'video_backend': 'pyav'},
                'processed_video_shape': [len(indices),3,320,576],
                'video_grid_thw': [[len(indices)//2,20,36]], 'input_tokens': 1200,
                'prompt': classification_prompt(), 'prompt_sha256': controls()['prompt_sha256'],
                'raw_response': response, 'raw_response_sha256': sha256(raw), 'generated_tokens': 100,
                **finish_response(response,100), 'generation_seconds': 1})
        return {'experiment': self.plan['experiment'], 'video_sha256': self.plan['clip_sha256'],
                'status': 'completed_unreviewed', 'training_approved': False, 'plan': self.plan,
                'plan_sha256': sha256(PLAN_PATH), 'controls': controls(), 'model_config_sha256': MODEL_CONFIG_SHA256,
                'versions': BASELINE_VERSIONS, 'source_files_sha256': {n: sha256(ROOT/'scripts'/n) for n in
                  ('qwen_who_technique_excerpts.py','qwen_who_resolution_experiment.py',
                   'qwen_label_who_pilot.py','qwen_video_smoke_test.py')},
                'excerpts': rows, 'model_load_seconds': 1, 'generation_seconds_total': 9,
                'peak_allocated_gib': 1, 'peak_reserved_gib': 1}

    def replace_response(self, run, index, response, tokens=100):
        row = run['excerpts'][index]
        raw = self.folder/f'{row["id"]}_response.txt'
        raw.write_text(response+'\n')
        row.update({'raw_response': response, 'raw_response_sha256': sha256(raw), 'generated_tokens': tokens,
                    **finish_response(response,tokens)})
        run['status'] = 'completed_with_structure_errors' if any(r['structure_error'] for r in run['excerpts']) else 'completed_unreviewed'

    def test_reference_stays_inside_supported_intervals(self):
        path = ROOT/'data/annotations/who-reviewer-return.json'
        validate_reference(self.plan,self.reference,json.loads(path.read_text()),path)
        bad = copy.deepcopy(self.plan)
        bad['excerpts'][0]['end'] = 54
        with self.assertRaises(ValueError):
            validate_reference(bad,self.reference,json.loads(path.read_text()),path)

    def test_perfect_synthetic_scoring_and_relocation(self):
        result = evaluate_run(self.fixture(),self.folder,self.reference)
        self.assertEqual(result['summary']['rubbing_correct'],5)
        self.assertEqual(result['summary']['previously_missed_techniques_correct'],4)
        self.assertEqual(result['summary']['hidden_correct_abstentions'],2)
        self.assertEqual(result['summary']['hidden_action_credit_excerpts'],0)

    def test_wrong_technique_and_hidden_action_are_distinct_errors(self):
        run = self.fixture()
        raw = json.dumps({'action':'rub_palms','visibility':'clear','evidence':'SYNTHETIC WRONG LABEL','uncertainty':''})
        self.replace_response(run,0,raw)
        self.replace_response(run,1,raw)
        summary = evaluate_run(run,self.folder,self.reference)['summary']
        self.assertEqual(summary['previously_missed_techniques_correct'],3)
        self.assertEqual(summary['hidden_correct_abstentions'],1)
        self.assertEqual(summary['hidden_action_credit_excerpts'],1)

    def test_invalid_and_truncated_outputs_are_not_correct(self):
        run = self.fixture()
        self.replace_response(run,0,'broken JSON')
        self.replace_response(run,1,run['excerpts'][1]['raw_response'],1536)
        summary = evaluate_run(run,self.folder,self.reference)['summary']
        self.assertEqual(summary['valid_responses'],7)
        self.assertEqual(summary['hidden_correct_abstentions'],1)

    def test_rejects_control_sampling_and_raw_drift(self):
        for mutation in ('prompt','sampling','resolution','packages','missing','raw'):
            with self.subTest(mutation=mutation):
                run = self.fixture()
                if mutation == 'prompt': run['excerpts'][0]['prompt'] += 'hint'
                if mutation == 'sampling': run['excerpts'][0]['sampled_clip_seconds'][0] += .04
                if mutation == 'resolution': run['excerpts'][0]['processed_video_shape'][2] = 640
                if mutation == 'packages': run['versions'] = {**BASELINE_VERSIONS,'transformers':'another version'}
                if mutation == 'missing': run['excerpts'].pop()
                if mutation == 'raw': (self.folder/'E01_response.txt').write_text('tampered')
                with self.assertRaises(ValueError): evaluate_run(run,self.folder,self.reference)

    def test_schema_and_visibility_consistency(self):
        valid = {'action':'insufficient_visibility','visibility':'insufficient','evidence':'Hands hidden','uncertainty':''}
        self.assertEqual(validate_classification('```json\n'+json.dumps(valid)+'\n```'),valid)
        for changed in ({**valid,'visibility':'clear'}, {**valid,'action':'idle'},
                        {**valid,'action':'invented'}, {**valid,'evidence':''}, {**valid,'timestamps':[]}):
            with self.assertRaises(ValueError): validate_classification(json.dumps(changed))

    def test_sampling_matches_baseline_and_prompt_has_no_answers(self):
        source = [{'indices': list(range(142)), 'sampled_clip_seconds': [math.ceil(i*25/2)/25 for i in range(142)]}]
        windows = excerpt_windows(source,self.plan)
        self.assertEqual(sum(len(w['indices']) for w in windows),48)
        self.assertEqual(windows[0]['sampled_clip_seconds'],[49,49.52,50,50.52,51,51.52])
        prompt = classification_prompt()
        for excerpt in self.plan['excerpts']: self.assertNotIn(excerpt['id'],prompt)
        source[0]['sampled_clip_seconds'][98] += .04
        with self.assertRaises(ValueError): excerpt_windows(source,self.plan)

    def test_preprocessing_keeps_short_hidden_excerpt_and_native_metadata(self):
        run = self.fixture()
        window = run['excerpts'][7]
        test = self
        class Processor:
            def apply_chat_template(self, messages, **kwargs):
                test.assertEqual(messages[0]['content'][1]['text'], classification_prompt())
                return 'formatted'
            def __call__(self, **kwargs):
                test.assertFalse(kwargs['do_sample_frames'])
                test.assertFalse(kwargs['do_resize'])
                test.assertEqual(kwargs['video_metadata'], [window['metadata']])
                return {'input_ids': SimpleNamespace(shape=[1,1000]),
                        'video_grid_thw': SimpleNamespace(tolist=lambda:[[1,20,36]])}
        def vision(messages, **kwargs):
            test.assertEqual(len(messages[0]['content'][0]['video']),2)
            return None, [(SimpleNamespace(shape=[2,3,320,576]),None)], {}
        _, info = preprocess(Processor(),vision,[None]*142,window)
        self.assertEqual(info['processed_video_shape'],[2,3,320,576])
        def changed_vision(messages, **kwargs):
            return None, [(SimpleNamespace(shape=[4,3,320,576]),None)], {}
        with self.assertRaises(ValueError): preprocess(Processor(),changed_vision,[None]*142,window)


if __name__ == '__main__':
    unittest.main()
