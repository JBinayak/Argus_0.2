"""CPU protocol/integrity tests. Synthetic predictions are not inference results."""
import copy
import json
import shutil
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from compare_who_models import compare, validate_run
from qwen_label_who_pilot import prepare
from qwen_who_model_experiment import CONTROLS, MODELS, preprocess, save
from qwen_who_resolution_experiment import finish_window, prompt_hash
from test_who_resolution_experiment import fixture


class ModelComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reference, _, original = fixture()
        self.runs, self.folders = {}, {}
        for name, source in zip(MODELS, original['conditions']):
            condition = copy.deepcopy(source)
            condition.update(name=name, structure_error_count=0)
            for index, row in enumerate(condition['windows'], 1):
                raw = json.dumps({'segments': [{k: s[k] for k in
                    ('start_seconds', 'end_seconds', 'action', 'side', 'visibility', 'evidence', 'uncertainty')}
                    for s in row['segments']]})
                row.update(finish_window(raw, 100, row))
                row.update(raw_response=raw, raw_response_path=f'window_{index:02d}_response.txt',
                           raw_response_sha256=prompt_hash(raw + '\n'), generation_seconds=1,
                           chat_template_kwargs={'enable_thinking': False} if name == 'qwen35' else {})
                row['input_tokens'] = 2400
                row['processed_video_shape'] = [len(row['indices']), 3, 320, 576]
                row['video_grid_thw'] = [[len(row['indices']) // 2, 20, 36]]
            condition['generation_seconds_total'] = len(condition['windows'])
            run = {'experiment': 'who_model_comparison_v1', 'status': 'completed_unreviewed',
                   'training_approved': False, 'video_sha256': self.reference['clip_sha256'],
                   'video': 'SYNTHETIC.mp4', 'model_id': MODELS[name]['model_id'],
                   'model_class': MODELS[name]['model_class'],
                   'controls': {**copy.deepcopy(CONTROLS), 'window_plan': original['controls']['window_plan']},
                   'condition': condition, 'source_files_sha256': {'fixture': 'synthetic'},
                   'gpu_name': 'SYNTHETIC GPU', 'gpu_total_gib': 32,
                   'versions': {k: 'SYNTHETIC' for k in
                                ('torch', 'torchvision', 'bitsandbytes', 'qwen-vl-utils', 'av', 'transformers')},
                   'model_load_seconds': 1}
            folder = self.root / name
            folder.mkdir()
            for row in condition['windows']:
                (folder / row['raw_response_path']).write_text(row['raw_response'] + '\n')
            save(folder, run)
            self.runs[name], self.folders[name] = run, folder

    def test_synthetic_perfect_candidate_scores_better_than_known_baseline(self):
        result = compare(self.reference, self.runs, self.folders)
        self.assertEqual(result['summary']['baseline']['unanimous_label_match_seconds'], 27.4)
        self.assertEqual(result['summary']['qwen35']['unanimous_label_match_seconds'], 71)
        self.assertEqual(result['summary']['qwen35']['four_technique_unanimous_match_seconds'], 28.1)
        self.assertTrue(result['candidate_improvement_under_declared_rule'])
        self.assertFalse(result['training_approved'])

    def test_altered_raw_text_cannot_be_scored(self):
        (self.folders['qwen35'] / 'window_01_response.txt').write_text('tampered')
        with self.assertRaisesRegex(ValueError, 'integrity'):
            compare(self.reference, self.runs, self.folders)

    def test_altered_parsed_label_cannot_be_scored(self):
        self.runs['qwen35']['condition']['windows'][0]['segments'][0]['action'] = 'idle'
        with self.assertRaisesRegex(ValueError, 'parsed predictions'):
            compare(self.reference, self.runs, self.folders)

    def test_failed_or_truncated_runs_and_control_drift_are_rejected(self):
        for change in ('status', 'sampling', 'prompt', 'thinking', 'grid', 'truncated', 'dependency'):
            runs = copy.deepcopy(self.runs)
            run = runs['qwen35']
            row = run['condition']['windows'][0]
            if change == 'status': run['status'] = 'failed'
            if change == 'sampling': row['metadata']['frames_indices'][0] += 1
            if change == 'prompt': row['prompt'] += 'Hints'
            if change == 'thinking': row['chat_template_kwargs'] = {}
            if change == 'grid': row['video_grid_thw'][0][1] += 1
            if change == 'truncated': row['token_limit_reached'] = True
            if change == 'dependency': run['versions']['torch'] = 'different'
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(self.reference, runs, self.folders)

    def test_transformers_version_difference_is_recorded_and_allowed(self):
        self.runs['qwen35']['versions']['transformers'] = 'candidate-version'
        result = compare(self.reference, self.runs, self.folders)
        self.assertEqual(result['versions']['qwen35']['transformers'], 'candidate-version')

    def test_archive_can_move_hosts_without_rewriting_recorded_paths(self):
        moved = self.root / 'downloaded'
        folders = {name: moved / name for name in self.folders}
        for name, folder in folders.items():
            shutil.copytree(self.folders[name], folder)
        result = compare(self.reference, self.runs, folders)
        self.assertEqual(result['evaluations']['baseline']['model_run'],
                         str(self.folders['baseline'] / 'baseline'))

    def test_relocation_does_not_accept_another_conditions_path(self):
        path = self.folders['qwen35'] / 'proposals.json'
        exported = json.loads(path.read_text())
        exported['model_run'] = '/home/other/baseline/baseline'
        path.write_text(json.dumps(exported))
        with self.assertRaisesRegex(ValueError, 'recorded inference path'):
            compare(self.reference, self.runs, self.folders)

    def test_false_improvement_with_more_hidden_action_credit(self):
        # Preserve correct technique recovery, but invent rubbing during hidden hands.
        run = self.runs['qwen35']
        for index, row in enumerate(run['condition']['windows'], 1):
            segments = [{k: s[k] for k in ('start_seconds', 'end_seconds', 'action', 'side', 'visibility', 'evidence', 'uncertainty')}
                        for s in row['segments']]
            for s in segments:
                if s['action'] == 'insufficient_visibility':
                    s['action'] = 'rub_palms'
            raw = json.dumps({'segments': segments})
            row.update(finish_window(raw, 100, row), raw_response=raw,
                       raw_response_sha256=prompt_hash(raw + '\n'))
            (self.folders['qwen35'] / f'window_{index:02d}_response.txt').write_text(raw + '\n')
        save(self.folders['qwen35'], run)
        self.assertFalse(compare(self.reference, self.runs, self.folders)['candidate_improvement_under_declared_rule'])


class PreprocessingTests(unittest.TestCase):
    def test_thinking_disabled_and_metadata_mutation_does_not_change_plan(self):
        _, _, original = fixture()
        window = original['controls']['window_plan'][0]
        before = copy.deepcopy(window)
        processor = Mock()
        processor.apply_chat_template.return_value = 'fixture<think>\n\n</think>\n\n'
        grid = Mock()
        grid.tolist.return_value = [[10, 20, 36]]
        ids = Mock(shape=[1, 2400])
        def process(**kwargs):
            kwargs['video_metadata'][0]['fps'] = 999
            return {'input_ids': ids, 'video_grid_thw': grid}
        processor.side_effect = process
        video = Mock(shape=[20, 3, 320, 576])
        vision = Mock(return_value=(None, [(video, {})], {}))
        _, info = preprocess(processor, vision, [object()] * 142, window, 'qwen35')
        self.assertEqual(window, before)
        self.assertFalse(processor.apply_chat_template.call_args.kwargs['enable_thinking'])
        self.assertEqual(info['chat_template_kwargs'], {'enable_thinking': False})
        processor.apply_chat_template.return_value = '<think>\n'
        with self.assertRaisesRegex(ValueError, 'disable thinking'):
            preprocess(processor, vision, [object()] * 142, window, 'qwen35')

    def test_real_verified_clip_decodes_to_all_nine_windows(self):
        try:
            import av
            import PIL
        except ImportError:
            self.skipTest('Optional decoding libraries unavailable')
        clip = Path(__file__).resolve().parents[1] / 'videos/trimmed/pilot/01_who_handwash.mp4'
        if not clip.exists():
            self.skipTest('Pilot clip unavailable in this bundle')
        frames, windows = prepare(clip)
        self.assertEqual(len(frames), 142)
        self.assertEqual(len(windows), 9)
        self.assertTrue(all(frame.size == (576, 320) for frame in frames))
        self.assertEqual(windows[-1]['end'], 71)


if __name__ == '__main__':
    unittest.main()
