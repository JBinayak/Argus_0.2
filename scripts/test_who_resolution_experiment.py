"""CPU-only checks of the paired protocol and comparator using synthetic output."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from compare_who_resolution import compare, validate_experiment
from evaluate_who_qwen import PHASE_MAP
from qwen_label_who_pilot import make_windows, map_segments, prepare, prompt_for
from qwen_who_resolution_experiment import (
    CONDITIONS, MIN_PIXELS, MAX_NEW_TOKENS, finish_window, make_messages,
    prepare_pair, prompt_hash, validate_processed)

ROOT = Path(__file__).resolve().parents[1]


def fixture():
    reference = json.loads((ROOT / 'data/annotations/who-reviewer-return.json').read_text())
    historical = json.loads((ROOT / 'data/annotations/who-qwen-terminal-proposals.json').read_text())
    plan = []
    for start, end in make_windows():
        indices = list(range(start * 2, end * 2))
        native = [(i * 25 + 1) // 2 for i in indices]
        plan.append({'start': start, 'end': end, 'indices': indices,
                     'sampled_clip_seconds': [i / 25 for i in native],
                     'metadata': {'fps': 25, 'frames_indices': [i - start * 25 for i in native],
                                  'total_num_frames': (end - start) * 25, 'video_backend': 'pyav'}})
    controls = {'fps': 2, 'min_pixels_per_frame': MIN_PIXELS, 'same_model_instance': True,
                'quantization': 'NF4 double quantization, BF16 compute', 'dtype': 'bfloat16',
                'device_map': {'': 0}, 'attention': 'sdpa',
                'generation': {'max_new_tokens': MAX_NEW_TOKENS, 'do_sample': False},
                'original_seconds_offset': 10, 'conditions_order': list(CONDITIONS), 'window_plan': plan}
    conditions = []
    for name, settings in CONDITIONS.items():
        windows = []
        for shared, previous in zip(plan, historical['windows']):
            start, end = shared['start'], shared['end']
            # Baseline fixture is the saved run. Higher fixture is an artificial
            # perfect labeler solely to check scoring direction, not model output.
            if name == 'baseline':
                source = [(s['start_seconds'], s['end_seconds'], s['action']) for s in previous['segments']]
            else:
                source = [(max(start, s['clip_start_seconds']), min(end, s['clip_end_seconds']),
                           PHASE_MAP.get(s['proposed_action'], s['proposed_action'])) for s in reference['segments']
                          if s['clip_start_seconds'] < end and s['clip_end_seconds'] > start]
            segments = map_segments([{'start_seconds': a - start, 'end_seconds': b - start, 'action': action,
                                     'side': 'unknown', 'visibility': 'insufficient' if action == 'insufficient_visibility' else 'clear',
                                     'evidence': 'SYNTHETIC TEST FIXTURE', 'uncertainty': ''} for a, b, action in source], start, end)
            width, height = settings['frame_size']
            prompt = prompt_for(end - start)
            windows.append({**copy.deepcopy(shared), 'segments': segments, 'status': 'completed',
                            'structure_error': None, 'token_limit_reached': False,
                            'prompt': prompt, 'prompt_sha256': prompt_hash(prompt),
                            'processed_video_shape': [len(shared['indices']), 3, height, width],
                            'video_grid_thw': [[len(shared['indices']) // 2, height // 16, width // 16]],
                            'input_tokens': 2400 if name == 'baseline' else 7800})
        conditions.append({'name': name, 'settings': settings, 'status': 'completed_unreviewed',
                           'windows': windows, 'generation_seconds_total': 1,
                           'condition_wall_seconds': 2, 'peak_allocated_gib': 3, 'peak_reserved_gib': 4})
    run = {'experiment': 'who_resolution_v1', 'status': 'completed_unreviewed',
           'video_sha256': reference['clip_sha256'], 'video': 'synthetic.mp4', 'controls': controls,
           'conditions': conditions, 'model_load_seconds': 1}
    return reference, historical, json.loads(json.dumps(run))


class ProtocolTests(unittest.TestCase):
    def test_only_spatial_message_controls_change(self):
        frame = object()
        window = {'start': 0, 'end': 10, 'indices': [0]}
        messages = [make_messages([frame], window, name) for name in CONDITIONS]
        a, b = [m[0]['content'] for m in messages]
        self.assertEqual(a[1], b[1])
        for key in ('type', 'video', 'sample_fps', 'min_pixels'):
            self.assertEqual(a[0][key], b[0][key])
        self.assertEqual(b[0]['max_pixels'], a[0]['max_pixels'] * 4)
        low, high = (CONDITIONS[n]['frame_size'] for n in CONDITIONS)
        self.assertEqual(high, tuple(v * 2 for v in low))

    def test_frame_drift_between_decodes_is_rejected(self):
        _, _, run = fixture()
        plan = run['controls']['window_plan']
        altered = copy.deepcopy(plan)
        altered[0]['sampled_clip_seconds'][1] += 0.04
        with patch('qwen_who_resolution_experiment.prepare', side_effect=[([], plan), ([], altered)]):
            with self.assertRaisesRegex(ValueError, 'different frames'):
                prepare_pair(Path('unused.mp4'))

    def test_wrong_resolution_frame_count_or_grid_is_rejected(self):
        window = {'indices': list(range(20))}
        validate_processed([20, 3, 640, 1152], [[10, 40, 72]], window, 'higher_resolution')
        for shape, grid in [([20, 3, 320, 576], [[10, 20, 36]]),
                            ([18, 3, 640, 1152], [[9, 40, 72]]),
                            ([20, 3, 640, 1152], [[20, 40, 72]])]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                validate_processed(shape, grid, window, 'higher_resolution')
        with self.assertRaises(ValueError):
            prepare(Path('unused'), frame_size=(100, 64))

    def test_truncated_and_malformed_responses_are_not_clean_results(self):
        window = {'start': 8, 'end': 18}
        raw = json.dumps({'segments': [{'start_seconds': 0, 'end_seconds': 10, 'action': 'rub_palms',
                                       'side': 'unknown', 'visibility': 'clear', 'evidence': 'fixture', 'uncertainty': ''}]})
        row = finish_window(raw, MAX_NEW_TOKENS, window)
        self.assertTrue(row['token_limit_reached'])
        self.assertIsNotNone(row['structure_error'])
        self.assertEqual(row['segments'][0]['clip_start_seconds'], 8)
        self.assertFalse(row['segments'][0]['training_approved'])
        self.assertIsNotNone(finish_window('invalid JSON', 4, window)['structure_error'])


class ComparisonTests(unittest.TestCase):
    def test_known_baseline_and_synthetic_perfect_output_score_as_expected(self):
        reference, historical, run = fixture()
        result = compare(reference, run, Path('/tmp/synthetic/run.json'), historical)
        self.assertEqual(result['summary']['baseline']['unanimous_label_match_seconds'], 27.4)
        self.assertEqual(result['summary']['higher_resolution']['unanimous_label_match_seconds'], 71)
        self.assertEqual(result['summary']['higher_resolution']['four_technique_unanimous_match_seconds'], 28.1)
        self.assertEqual(result['summary']['higher_resolution']['hidden_any_action_credit_seconds'], 0)
        self.assertTrue(result['candidate_improvement_under_declared_rule'])

    def test_changed_protocol_failed_or_incomplete_runs_cannot_be_scored(self):
        _, _, original = fixture()
        for change in ('prompt', 'sampling', 'resolution', 'truncated', 'window', 'quantization', 'failed'):
            run = copy.deepcopy(original)
            window = run['conditions'][1]['windows'][0]
            if change == 'prompt': window['prompt'] += 'extra hints'
            if change == 'sampling': window['sampled_clip_seconds'][1] += 0.04
            if change == 'resolution': window['processed_video_shape'][2] = 320
            if change == 'truncated': window['token_limit_reached'] = True
            if change == 'window': run['conditions'][1]['windows'].pop()
            if change == 'quantization': run['controls']['quantization'] = 'other'
            if change == 'failed': run['status'] = 'failed'
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_experiment(run)

    def test_valid_response_gaps_remain_unlabelled_and_block_adoption(self):
        reference, historical, run = fixture()
        # Remove one complete first-window interval. Other windows do not cover
        # this interval, so its 3.8 seconds remain genuinely uncovered.
        run['conditions'][1]['windows'][0]['segments'].pop(0)
        result = compare(reference, run, Path('/tmp/synthetic/run.json'), historical)
        self.assertEqual(result['summary']['higher_resolution']['uncovered_clip_seconds'], 3.8)
        self.assertEqual(result['summary']['higher_resolution']['window_gap_seconds'], 3.8)
        self.assertFalse(result['candidate_improvement_under_declared_rule'])
        self.assertTrue(result['caveats'])


if __name__ == '__main__':
    unittest.main()
