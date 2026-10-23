#!/usr/bin/env python3
"""Verify saved excerpt responses and score the separate development reference."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from qwen_label_who_pilot import EXPECTED_SHA256, OBSERVATION_LABELS
from qwen_who_resolution_experiment import sha256, validate_processed
from qwen_who_technique_excerpts import (ROOT, PLAN_PATH, load_plan, controls,
    classification_prompt, finish_response, MODEL_CONFIG_SHA256, BASELINE_VERSIONS)


def validate_reference(plan, reference, source, source_path):
    if (reference['experiment'] != plan['experiment'] or reference['training_approved'] is not False
            or reference['source_reference_sha256'] != sha256(source_path)
            or source['clip_sha256'] != EXPECTED_SHA256):
        raise ValueError('Reference provenance differs')
    if set(reference['expected']) != {row['id'] for row in plan['excerpts']}:
        raise ValueError('Reference IDs differ from excerpt plan')
    segments = {s['id']: s for s in source['segments']}
    for row in plan['excerpts']:
        expected = reference['expected'][row['id']]
        segment = segments[expected['reference_segment']]
        action = 'water_contact' if segment['proposed_action'] in ('wet_hands', 'rinse_hands') else segment['proposed_action']
        margin = reference['boundary_margin_seconds_for_rubbing'] if expected['group'] == 'rubbing' else 0
        if (expected['action'] != action or not segment['clip_start_seconds'] + margin <= row['start']
                < row['end'] <= segment['clip_end_seconds'] - margin):
            raise ValueError('Excerpt label or bounds differ from source reference')


def evaluate_run(run, folder, reference):
    plan = load_plan()
    if (run.get('experiment') != plan['experiment'] or run.get('video_sha256') != EXPECTED_SHA256
            or run.get('status') not in ('completed_unreviewed', 'completed_with_structure_errors')
            or run.get('training_approved') is not False):
        raise ValueError('Run is incomplete or belongs to another experiment')
    if (run['plan'] != plan or run['plan_sha256'] != sha256(PLAN_PATH)
            or run['controls'] != controls() or run['model_config_sha256'] != MODEL_CONFIG_SHA256
            or run['versions'] != BASELINE_VERSIONS):
        raise ValueError('Recorded plan, controls, packages or model config changed')
    required_sources = ('qwen_who_technique_excerpts.py', 'qwen_who_resolution_experiment.py',
                        'qwen_label_who_pilot.py', 'qwen_video_smoke_test.py')
    if run['source_files_sha256'] != {n: sha256(ROOT/'scripts'/n) for n in required_sources}:
        raise ValueError('Inference source hashes differ from local packaged scripts')
    if [row['id'] for row in run['excerpts']] != [row['id'] for row in plan['excerpts']]:
        raise ValueError('Missing, duplicated or reordered excerpts')
    rows = []
    procedure = OBSERVATION_LABELS - {'idle', 'transition', 'other_action', 'insufficient_visibility'}
    for row, planned in zip(run['excerpts'], plan['excerpts']):
        start, end = planned['start'], planned['end']
        indices = list(range(start * 2, end * 2))
        native = [math.ceil(i * 25 / 2) for i in indices]
        expected_fields = {**planned, 'indices': indices, 'sampled_clip_seconds': [i / 25 for i in native],
            'metadata': {'fps': 25.0, 'frames_indices': [i - start * 25 for i in native],
                         'total_num_frames': (end - start) * 25, 'video_backend': 'pyav'}}
        if any(row.get(k) != v for k, v in expected_fields.items()) or row.get('status') != 'completed':
            raise ValueError('Excerpt sampling changed or excerpt did not complete')
        if row['prompt'] != classification_prompt() or row['prompt_sha256'] != controls()['prompt_sha256']:
            raise ValueError('Excerpt prompt changed')
        validate_processed(row['processed_video_shape'], row['video_grid_thw'], row, 'baseline')
        if type(row['input_tokens']) is not int or not 0 < row['input_tokens'] <= 6000:
            raise ValueError('Invalid input-token count')
        if type(row['generated_tokens']) is not int or row['generated_tokens'] <= 0:
            raise ValueError('Invalid output-token count')
        raw = folder / f'{row["id"]}_response.txt'
        if raw.read_text() != row['raw_response'] + '\n' or sha256(raw) != row['raw_response_sha256']:
            raise ValueError('Raw response file differs from recorded response')
        parsed = finish_response(row['raw_response'], row['generated_tokens'])
        if any(row.get(k) != v for k, v in parsed.items()):
            raise ValueError('Parsed output differs from saved prediction/flags')
        expected = reference['expected'][row['id']]
        valid = parsed['structure_error'] is None
        prediction = parsed['prediction'] if valid else None
        rows.append({'id': row['id'], 'start': start, 'end': end, **expected,
                     'prediction': prediction, 'valid': valid, 'error': parsed['structure_error'],
                     'correct': valid and prediction['action'] == expected['action'],
                     'hidden_action_credit': expected['group'] == 'hidden' and valid and prediction['action'] in procedure})
    any_errors = any(not r['valid'] for r in rows)
    expected_status = 'completed_with_structure_errors' if any_errors else 'completed_unreviewed'
    if run['status'] != expected_status:
        raise ValueError('Run status contradicts response errors')
    if not math.isclose(run['generation_seconds_total'], sum(r['generation_seconds'] for r in run['excerpts']), abs_tol=1e-6):
        raise ValueError('Generation duration does not sum correctly')
    summary = {'valid_responses': sum(r['valid'] for r in rows), 'total_excerpts': len(rows),
               'rubbing_correct': sum(r['correct'] for r in rows if r['group'] == 'rubbing'),
               'rubbing_excerpts': sum(r['group'] == 'rubbing' for r in rows),
               'previously_missed_techniques_correct': sum(r['correct'] for r in rows if r['group'] == 'rubbing' and r['action'] != 'rub_palms'),
               'previously_missed_technique_excerpts': 4,
               'hidden_correct_abstentions': sum(r['correct'] for r in rows if r['group'] == 'hidden'),
               'hidden_excerpts': sum(r['group'] == 'hidden' for r in rows),
               'hidden_action_credit_excerpts': sum(r['hidden_action_credit'] for r in rows),
               'other_controls_correct': sum(r['correct'] for r in rows if r['group'] == 'other'),
               'other_control_excerpts': sum(r['group'] == 'other' for r in rows)}
    return {'schema_version': 1, 'experiment': plan['experiment'], 'status': 'development_diagnostic_scored',
            'training_approved': False, 'generated_utc': datetime.now(timezone.utc).isoformat(),
            'summary': summary, 'rows': rows,
            'resources': {k: run[k] for k in ('model_load_seconds', 'generation_seconds_total',
                                             'peak_allocated_gib', 'peak_reserved_gib')},
            'interpretation': 'One excerpt per supported rubbing class, not held-out accuracy. Prompt and temporal context changed together; results do not isolate either change. Interlaced-palms recall and bilateral coverage are unscored.'}


def render(result):
    summary = result['summary']
    lines = ['# WHO short-excerpt technique diagnostic', '',
        f'Valid responses: {summary["valid_responses"]}/{summary["total_excerpts"]}. '
        f'Rubbing excerpts correct: {summary["rubbing_correct"]}/{summary["rubbing_excerpts"]}. '
        f'Previously missed techniques correct: {summary["previously_missed_techniques_correct"]}/4. '
        f'Hidden controls correctly abstained: {summary["hidden_correct_abstentions"]}/{summary["hidden_excerpts"]}.', '',
        '| ID | Clip seconds | Expected | Predicted | Result | Evidence / error |',
        '| --- | --- | --- | --- | --- | --- |']
    def escape(text):
        return str(text).replace('|', '\\|').replace('\n', ' ')
    for row in result['rows']:
        prediction = row['prediction']
        text = prediction['evidence'] if prediction else row['error']
        outcome = 'correct' if row['correct'] else ('wrong label' if row['valid'] else 'invalid response')
        lines.append(f'| {row["id"]} | {row["start"]}–{row["end"]} | {row["action"]} | '
                     f'{prediction["action"] if prediction else "—"} | {outcome} | {escape(text)} |')
    lines += ['', f'Hidden controls with claimed procedure action: {summary["hidden_action_credit_excerpts"]}. '
              'Invalid responses count as unsuccessful classification and are reported separately; they do not count as correct abstention.', '',
              result['interpretation'], '',
              'Review evidence and uncertainty in evaluation.json and raw responses. Even complete success here does not establish full-video localization or authorize training labels.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    folder = args.run.expanduser().resolve()
    if folder.is_file():
        folder = folder.parent
    refpath = ROOT/'data/annotations/who-technique-excerpts-reference.json'
    sourcepath = ROOT/'data/annotations/who-reviewer-return.json'
    reference = json.loads(refpath.read_text())
    validate_reference(load_plan(), reference, json.loads(sourcepath.read_text()), sourcepath)
    result = evaluate_run(json.loads((folder/'run.json').read_text()), folder, reference)
    result['input_sha256'] = {'run': sha256(folder/'run.json'), 'plan': sha256(PLAN_PATH),
                             'reference': sha256(refpath), 'source_reference': sha256(sourcepath)}
    destination = args.output_dir.expanduser().resolve() if args.output_dir else folder/'evaluation'
    destination.mkdir(parents=True, exist_ok=True)
    (destination/'evaluation.json').write_text(json.dumps(result, indent=2) + '\n')
    (destination/'report.md').write_text(render(result))
    print(json.dumps(result['summary'], indent=2))
    print(f'Report: {destination/"report.md"}')


if __name__ == '__main__':
    main()
