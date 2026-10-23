"""Guard reference provenance, ambiguous overlap, native sampling and scoring."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image
from pilot_adjudication import ROOT, SEED_PATH, digest, validate_return, verify_frozen
from jhu_reviewed_excerpts import SOURCES, controls, make_plan, sample_windows, verify_packet
from evaluate_jhu_reviewed_excerpts import evaluate_run
from qwen_who_technique_excerpts import (
    BASELINE_VERSIONS, MODEL_CONFIG_SHA256, classification_prompt, finish_response,
)


REFERENCE = ROOT / 'data/annotations/pilot-adjudicated-v1'
PACKET = ROOT / 'outputs/hopper/jhu-reviewed-excerpts-v1'


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.seed = json.loads(SEED_PATH.read_text())
        self.review = json.loads((REFERENCE / 'review-return.json').read_text())

    def test_assistant_provenance_is_preserved(self):
        self.assertTrue(validate_return(self.review, self.seed)['ready'])
        refs = verify_frozen(REFERENCE)
        for ref in refs.values():
            self.assertFalse(ref['training_approved'])
            self.assertTrue(all(r['assistant_reviewed'] and not r['human_confirmed']
                                for r in ref['segments']))
        del self.review['user_authorization']
        self.assertFalse(validate_return(self.review, self.seed)['ready'])

    def test_missing_coverage_and_lost_dual_label_are_rejected(self):
        missing = copy.deepcopy(self.review)
        missing['videos'][0]['segments'].pop(0)
        self.assertFalse(validate_return(missing, self.seed)['ready'])
        jhu = self.review['videos'][1]
        jhu['segments'] = [r for r in jhu['segments'] if not (
            r['action'] == 'rub_interlaced_palms' and r['start_seconds'] == 28)]
        errors = validate_return(self.review, self.seed)['errors']
        self.assertTrue(any('preserve confirmed dual actions' in e for e in errors))

    def test_native_samples_retain_margins_and_exclude_overlap(self):
        ref = verify_frozen(REFERENCE)['jhu']
        plan, expected, excluded = make_plan(ref)
        self.assertEqual(len(plan['excerpts']), 13)
        self.assertEqual(sum(len(w['indices']) for w in sample_windows(plan)), 44)
        self.assertEqual(len({e['action'] for e in expected if e['group'] == 'rubbing'}), 6)
        self.assertTrue(any(e['reason'] == 'multi-label overlap' for e in excluded))
        for w, exp in zip(sample_windows(plan), expected):
            self.assertFalse(w['start'] < 19.4 and w['end'] > 18.4)
            self.assertEqual(len(w['indices']) % 2, 0)
            for t in w['sampled_clip_seconds']:
                self.assertLessEqual(w['start'], t)
                self.assertLess(t, w['end'])
            row = next(r for r in ref['segments'] if r['id'] == exp['reference_segment'])
            margin = 0 if exp['group'] == 'hidden' else .5
            self.assertGreaterEqual(w['start'] + 1e-8, row['start_seconds'] + margin)
            self.assertLessEqual(w['end'], row['end_seconds'] - margin + 1e-8)


@unittest.skipUnless(PACKET.exists(), 'Prepare the frozen packet before running scorer integration tests')
class ScorerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        plan, expected, _ = make_plan(verify_frozen(REFERENCE)['jhu'])
        self.run = dict(experiment=plan['experiment'], video_sha256=plan['video_sha256'],
            status='completed_unreviewed', training_approved=False, plan=plan,
            plan_sha256=digest(PACKET/'data/experiments/jhu-reviewed-excerpts-v1.json'),
            controls=controls(), model_config_sha256=MODEL_CONFIG_SHA256,
            versions=BASELINE_VERSIONS, packet_manifest_sha256=verify_packet(PACKET),
            source_files_sha256={n:digest(PACKET/'scripts'/n) for n in SOURCES},
            model_load_seconds=1, generation_seconds_total=13,
            preprocessing_seconds_total=13, peak_allocated_gib=1, peak_reserved_gib=1,
            excerpts=[])
        im = Image.new('RGB', (576,320), (37,83,121))
        rgb = hashlib.sha256(im.tobytes()).hexdigest()
        for w, exp in zip(sample_windows(plan), expected):
            row = dict(w, status='completed', prompt=classification_prompt(),
                prompt_sha256=controls()['prompt_sha256'],
                processed_video_shape=[len(w['indices']),3,320,576],
                video_grid_thw=[[len(w['indices'])//2,20,36]], input_tokens=1000,
                generated_tokens=50, native_rgb_sha256=[rgb]*len(w['indices']),
                frame_rgb_sha256=[rgb]*len(w['indices']), input_pngs=[],
                generation_seconds=1, preprocessing_seconds=1)
            for j in range(len(w['indices'])):
                path = self.folder/f'{w["id"]}_{j:02d}_input.png'
                im.save(path)
                row['input_pngs'].append(dict(name=path.name,sha256=digest(path)))
            self.set_response(row, json.dumps(dict(action=exp['action'],
                visibility='insufficient' if exp['group']=='hidden' else 'clear',
                evidence='Synthetic test fixture', uncertainty='')))
            self.run['excerpts'].append(row)

    def set_response(self, row, raw):
        path = self.folder/f'{row["id"]}_response.txt'
        path.write_text(raw+'\n')
        row.update(finish_response(raw,row['generated_tokens']))
        row.update(raw_response=raw,raw_response_path=path.name,raw_response_sha256=digest(path))

    def score(self):
        (self.folder/'run.json').write_text(json.dumps(self.run))
        return evaluate_run(self.run,self.folder,REFERENCE,PACKET)

    def test_valid_fixture_and_invalid_hidden_output(self):
        self.assertEqual(self.score()['summary']['correct'],13)
        hidden = self.run['excerpts'][-1]
        self.set_response(hidden,'not JSON')
        self.run['status']='completed_with_structure_errors'
        summary=self.score()['summary']
        self.assertEqual(summary['correct'],12)
        self.assertEqual(summary['valid_responses'],12)
        self.assertEqual(summary['hidden_correct_abstentions'],0)

    def test_raw_output_and_captured_pixels_are_verified(self):
        raw=self.folder/'J01_response.txt'
        original=raw.read_text()
        raw.write_text('tampered\n')
        with self.assertRaisesRegex(ValueError,'Raw output checksum'):
            self.score()
        raw.write_text(original)
        path=self.folder/'J01_00_input.png'
        Image.new('RGB',(576,320),'red').save(path)
        # Even if the file checksum is updated, the recorded inference pixels disagree.
        self.run['excerpts'][0]['input_pngs'][0]['sha256']=digest(path)
        with self.assertRaisesRegex(ValueError,'pixels differ'):
            self.score()


if __name__ == '__main__':
    unittest.main()
