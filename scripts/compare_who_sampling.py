#!/usr/bin/env python3
"""Verify and compare saved paired-cadence responses; no model or CUDA needed."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path

from evaluate_who_technique_excerpts import validate_reference
from qwen_who_sampling_experiment import (ROOT, PLAN_PATH, load_plan, EXPERIMENT, CONDITIONS,
    SOURCES, sampling_controls, sampling_prompt, sample_plan, schedule,
    MODEL_CONFIG_SHA256, BASELINE_VERSIONS)
from qwen_label_who_pilot import EXPECTED_SHA256, OBSERVATION_LABELS
from qwen_who_resolution_experiment import sha256, validate_processed
from qwen_who_technique_excerpts import finish_response


def nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def score_condition(condition, folder, reference, plan, fps):
    if condition['controls'] != sampling_controls(fps):
        raise ValueError('Condition controls changed')
    planned_rows = sample_plan(plan, fps)
    if [r['id'] for r in condition['excerpts']] != [r['id'] for r in planned_rows]:
        raise ValueError('Missing, duplicated or reordered excerpts')
    rows = []
    procedure = OBSERVATION_LABELS - {'idle', 'transition', 'other_action', 'insufficient_visibility'}
    for row, planned in zip(condition['excerpts'], planned_rows):
        if row.get('status') != 'completed' or any(row.get(k) != v for k, v in planned.items()):
            raise ValueError('Excerpt sampling changed or did not complete')
        hashes = row['frame_rgb_sha256']
        if len(hashes) != len(planned['indices']) or any(
                not isinstance(h, str) or len(h) != 64 or any(c not in '0123456789abcdef' for c in h) for h in hashes):
            raise ValueError('Missing or invalid frame hashes')
        if row['prompt'] != sampling_prompt(fps) or row['prompt_sha256'] != sampling_controls(fps)['prompt_sha256']:
            raise ValueError('Excerpt prompt changed')
        validate_processed(row['processed_video_shape'], row['video_grid_thw'], row, 'baseline')
        if type(row['input_tokens']) is not int or not 0 < row['input_tokens'] <= sampling_controls(fps)['max_input_tokens']:
            raise ValueError('Invalid input tokens')
        if type(row['generated_tokens']) is not int or row['generated_tokens'] <= 0:
            raise ValueError('Invalid output tokens')
        raw = folder/f'{row["id"]}_response.txt'
        if raw.read_text() != row['raw_response'] + '\n' or sha256(raw) != row['raw_response_sha256']:
            raise ValueError('Raw response file differs')
        parsed = finish_response(row['raw_response'], row['generated_tokens'])
        if any(row.get(k) != v for k, v in parsed.items()):
            raise ValueError('Prediction or flags differ from reparsed raw response')
        for key in ('generation_seconds', 'preprocessing_seconds', 'peak_allocated_gib', 'peak_reserved_gib'):
            if not nonnegative(row[key]):
                raise ValueError('Invalid resource measurements')
        if row['peak_reserved_gib'] < row['peak_allocated_gib']:
            raise ValueError('Reserved GPU memory is smaller than allocated memory')
        expected = reference['expected'][row['id']]
        valid = parsed['structure_error'] is None
        prediction = parsed['prediction'] if valid else None
        # Keep malformed/truncated action claims visible; invalid outputs never count as abstention.
        claimed = parsed['prediction']
        rows.append({'id': row['id'], 'start': row['start'], 'end': row['end'], **expected,
            'prediction': prediction, 'parsed_prediction': claimed, 'valid': valid,
            'error': parsed['structure_error'], 'correct': valid and prediction['action'] == expected['action'],
            'hidden_action_credit': expected['group'] == 'hidden' and claimed is not None and claimed['action'] in procedure})
    for total, item in (('generation_seconds_total', 'generation_seconds'),
                        ('preprocessing_seconds_total', 'preprocessing_seconds')):
        if not nonnegative(condition[total]) or not math.isclose(
                condition[total], sum(r[item] for r in condition['excerpts']), abs_tol=1e-6):
            raise ValueError('Resource totals differ from per-excerpt measurements')
    for key in ('peak_allocated_gib', 'peak_reserved_gib'):
        if condition[key] != max(r[key] for r in condition['excerpts']):
            raise ValueError('Peak GPU memory differs from recorded per-excerpt peaks')
    summary = {'valid_responses': sum(r['valid'] for r in rows), 'total_excerpts': len(rows),
        'rubbing_correct': sum(r['correct'] for r in rows if r['group'] == 'rubbing'), 'rubbing_excerpts': 5,
        'previously_missed_techniques_correct': sum(r['correct'] for r in rows if r['group'] == 'rubbing' and r['action'] != 'rub_palms'),
        'previously_missed_technique_excerpts': 4,
        'remaining_three_correct': sum(r['correct'] for r in rows if r['action'] in ('rub_thumb', 'rub_finger_backs', 'rub_fingertips')),
        'hidden_correct_abstentions': sum(r['correct'] for r in rows if r['group'] == 'hidden'),
        'hidden_excerpts': 2, 'hidden_action_credit_excerpts': sum(r['hidden_action_credit'] for r in rows),
        'other_controls_correct': sum(r['correct'] for r in rows if r['group'] == 'other'), 'other_control_excerpts': 2}
    return {'summary': summary, 'rows': rows, 'resources': {k: condition[k] for k in
        ('generation_seconds_total', 'preprocessing_seconds_total', 'peak_allocated_gib', 'peak_reserved_gib')}}


def compare(run, folder, reference):
    plan = load_plan()
    if (run.get('experiment') != EXPERIMENT or run.get('video_sha256') != EXPECTED_SHA256
            or run.get('training_approved') is not False
            or run.get('status') not in ('completed_unreviewed', 'completed_with_structure_errors')):
        raise ValueError('Run is incomplete or belongs to another experiment')
    if (run['plan'] != plan or run['plan_sha256'] != sha256(PLAN_PATH)
            or run['model_config_sha256'] != MODEL_CONFIG_SHA256 or run['versions'] != BASELINE_VERSIONS
            or run['source_files_sha256'] != {n: sha256(ROOT/'scripts'/n) for n in SOURCES}
            or run['execution_schedule'] != schedule(plan) or set(run['conditions']) != set(CONDITIONS)):
        raise ValueError('Plan, model, packages, sources, schedule or conditions changed')
    if any(not nonnegative(run[k]) for k in ('model_load_seconds', 'decode_seconds')):
        raise ValueError('Invalid shared resource measurements')
    results = {name: score_condition(run['conditions'][name], folder/name, reference, plan, fps)
               for name, fps in CONDITIONS.items()}
    baseline, denser = (run['conditions'][n] for n in CONDITIONS)
    for low, high in zip(baseline['excerpts'], denser['excerpts']):
        high_hashes = dict(zip(high['native_frame_indices'], high['frame_rgb_sha256']))
        if any(high_hashes.get(index) != digest for index, digest in zip(low['native_frame_indices'], low['frame_rgb_sha256'])):
            raise ValueError('Shared native-frame pixels differ between conditions')
    any_errors = any(not row['valid'] for c in results.values() for row in c['rows'])
    if run['status'] != ('completed_with_structure_errors' if any_errors else 'completed_unreviewed'):
        raise ValueError('Run status contradicts response errors')
    base, dense = (results[n]['summary'] for n in CONDITIONS)
    checks = {
        'all_responses_valid': base['valid_responses'] == dense['valid_responses'] == 9,
        'remaining_three_improve': dense['remaining_three_correct'] > base['remaining_three_correct'],
        'no_correct_excerpt_regresses': all(not b['correct'] or d['correct']
            for b, d in zip(results['baseline_2fps']['rows'], results['denser_8fps']['rows'])),
        'both_hidden_controls_abstain': dense['hidden_correct_abstentions'] == 2,
        'no_hidden_action_credit': dense['hidden_action_credit_excerpts'] == 0}
    resources = {}
    for key in ('generation_seconds_total', 'preprocessing_seconds_total', 'peak_allocated_gib', 'peak_reserved_gib'):
        a, b = (results[n]['resources'][key] for n in CONDITIONS)
        resources[key] = {'baseline': a, 'denser': b, 'difference': b-a,
                          'percent_change': (b/a-1)*100 if a else None}
    return {'schema_version': 1, 'experiment': EXPERIMENT, 'training_approved': False,
        'status': 'development_diagnostic_scored', 'generated_utc': datetime.now(timezone.utc).isoformat(),
        'conditions': results, 'candidate_gate': {'checks': checks, 'passes': all(checks.values()),
            'meaning': 'Passing supports testing this cadence on another reviewed performance; it does not approve annotation or training.'},
        'resource_comparison': resources,
        'shared_resources': {k: run[k] for k in ('model_load_seconds', 'decode_seconds', 'gpu_name')},
        'limitations': 'One example per supported rubbing class on a previously inspected development performance. Approximate reference bounds remain pending adjudication. Interlaced-palms recall, bilateral coverage, wetting/rinsing phase and full-video localization are unscored. Single alternating runs are not repeatable latency estimates. Frame hashes verify recorded cross-condition consistency; saved input tensors and remote weights are not independently inspected.'}


def render(result):
    def cell(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    lines = ['# WHO paired 2 fps / 8 fps excerpt comparison', '',
        '| ID | Expected | 2 fps | 8 fps | 2 fps evidence/error | 8 fps evidence/error |',
        '| --- | --- | --- | --- | --- | --- |']
    for a, b in zip(*(result['conditions'][n]['rows'] for n in CONDITIONS)):
        values = [a['id'], a['action']]
        values += [r['prediction']['action'] if r['valid'] else 'INVALID' for r in (a, b)]
        values += [r['prediction']['evidence'] if r['valid'] else r['error'] for r in (a, b)]
        lines.append('| ' + ' | '.join(cell(v) for v in values) + ' |')
    lines += ['', '| Measure | 2 fps | 8 fps |', '| --- | ---: | ---: |']
    for key in result['conditions']['baseline_2fps']['summary']:
        lines.append('| ' + key + ' | ' + ' | '.join(str(result['conditions'][n]['summary'][key]) for n in CONDITIONS) + ' |')
    for key, values in result['resource_comparison'].items():
        lines.append(f'| {key} | {values["baseline"]:.3f} | {values["denser"]:.3f} |')
    gate = result['candidate_gate']
    lines += ['', f'Candidate gate: {"PASS" if gate["passes"] else "FAIL"}. {gate["meaning"]}', '']
    lines += [f'- {key}: {"pass" if value else "fail"}' for key, value in gate['checks'].items()]
    lines += ['', result['limitations'], '',
        'Generation excludes shared model loading, decoding and CPU preprocessing. Inspect raw responses and uncertainty fields before drawing conclusions. Training approval remains false.', '']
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
    result = compare(json.loads((folder/'run.json').read_text()), folder, reference)
    result['input_sha256'] = {'run': sha256(folder/'run.json'), 'plan': sha256(PLAN_PATH),
                             'reference': sha256(refpath), 'source_reference': sha256(sourcepath)}
    destination = args.output_dir.expanduser().resolve() if args.output_dir else folder/'comparison'
    destination.mkdir(parents=True, exist_ok=True)
    (destination/'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    (destination/'report.md').write_text(render(result))
    print(json.dumps({n: r['summary'] for n, r in result['conditions'].items()}, indent=2))
    print(f'Candidate gate: {result["candidate_gate"]["passes"]}; report: {destination/"report.md"}')


if __name__ == '__main__':
    main()
