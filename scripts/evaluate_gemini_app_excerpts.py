#!/usr/bin/env python3
"""Validate captured Gemini app JSON and compare with the frozen Qwen diagnostic."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from evaluate_who_technique_excerpts import validate_reference
from qwen_label_who_pilot import OBSERVATION_LABELS
from qwen_who_resolution_experiment import sha256
from qwen_who_technique_excerpts import classification_prompt, load_plan, validate_classification

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    folder = args.run.resolve()
    manifest = json.loads((folder / 'manifest.json').read_text())
    captured = json.loads((folder / 'responses.json').read_text())
    plan = load_plan()
    refpath = ROOT / 'data/annotations/who-technique-excerpts-reference.json'
    sourcepath = ROOT / 'data/annotations/who-reviewer-return.json'
    baselinepath = ROOT / 'data/evaluations/who-technique-excerpts-rci526ug-evaluation.json'
    reference = json.loads(refpath.read_text())
    validate_reference(plan, reference, json.loads(sourcepath.read_text()), sourcepath)
    baseline = json.loads(baselinepath.read_text())
    assert manifest['training_approved'] is False
    assert manifest['source_video_sha256'] == plan['clip_sha256']
    assert manifest['source_plan_sha256'] == sha256(ROOT / 'data/experiments/who-technique-excerpts-v1.json')
    assert (folder / 'prompt.txt').read_text() == classification_prompt()
    assert manifest['prompt_sha256'] == sha256(folder / 'prompt.txt')
    assert [r['id'] for r in captured['responses']] == [r['id'] for r in plan['excerpts']]
    assert [r['id'] for r in manifest['excerpts']] == [r['id'] for r in plan['excerpts']]
    assert len(baseline['rows']) == len(plan['excerpts'])
    old = {r['id']: r for r in baseline['rows']}
    procedure = OBSERVATION_LABELS - {'idle', 'transition', 'other_action', 'insufficient_visibility'}
    rows = []
    for result, exported, planned in zip(captured['responses'], manifest['excerpts'], plan['excerpts']):
        assert all(exported[k] == v for k, v in planned.items())
        assert sha256(folder / exported['file']) == exported['sha256']
        rawpath = folder / f'{result["id"]}_response.txt'
        assert rawpath.read_text() == result['raw'] + '\n'
        assert result['model_selector'] == 'Pro'
        expected = reference['expected'][result['id']]
        assert old[result['id']]['action'] == expected['action']
        prediction, error = None, None
        try:
            prediction = validate_classification(result['raw'])
        except (ValueError, TypeError) as exc:
            error = str(exc)
        correct = prediction is not None and prediction['action'] == expected['action']
        rows.append({**planned, **expected, 'prediction': prediction, 'valid': error is None,
            'error': error, 'correct': correct, 'raw_response_sha256': sha256(rawpath),
            'qwen_prediction': old[result['id']]['prediction'], 'qwen_correct': old[result['id']]['correct'],
            'hidden_action_credit': expected['group'] == 'hidden' and prediction is not None
                and prediction['action'] in procedure})
    summary = {
        'valid_responses': sum(r['valid'] for r in rows), 'total_excerpts': len(rows),
        'rubbing_correct': sum(r['correct'] for r in rows if r['group'] == 'rubbing'),
        'rubbing_excerpts': sum(r['group'] == 'rubbing' for r in rows),
        'remaining_three_correct': sum(r['correct'] for r in rows if r['id'] in ('E01', 'E05', 'E07')),
        'hidden_correct_abstentions': sum(r['correct'] for r in rows if r['group'] == 'hidden'),
        'hidden_excerpts': sum(r['group'] == 'hidden' for r in rows),
        'hidden_action_credit_excerpts': sum(r['hidden_action_credit'] for r in rows),
        'other_controls_correct': sum(r['correct'] for r in rows if r['group'] == 'other'),
        'other_control_excerpts': sum(r['group'] == 'other' for r in rows),
        'total_correct': sum(r['correct'] for r in rows),
        'recovered_excerpt_ids': [r['id'] for r in rows if r['correct'] and not r['qwen_correct']],
        'regressed_excerpt_ids': [r['id'] for r in rows if not r['correct'] and r['qwen_correct']],
    }
    output = {'schema_version': 1, 'experiment': manifest['experiment'],
        'reviewed_client_date': '2026-10-08', 'generated_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'app_responses_validated_development_diagnostic_scored', 'training_approved': False,
        'model': captured['model'], 'summary': summary, 'qwen_summary': baseline['summary'], 'rows': rows,
        'input_sha256': {name: sha256(path) for name, path in {
            'manifest': folder / 'manifest.json', 'responses': folder / 'responses.json',
            'prompt': folder / 'prompt.txt', 'reference': refpath, 'source_reference': sourcepath,
            'qwen_evaluation': baselinepath, 'evaluator': Path(__file__)}.items()},
        'limitations': manifest['limitations'] + [
            'Local RGB samples differ from recorded Hopper RGB hashes; exact cross-machine pixels remain unresolved.',
            'Responses captured from app accessibility text, not a server API export.',
            'One prior-inspected development example per supported rubbing class; references pending adjudication.',
            'No latency, cost or GPU-memory comparison; app/backend resource measurements unavailable.',
            'Interlaced-palms recall, bilateral coverage and full-video timing are unscored.'
        ]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
