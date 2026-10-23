#!/usr/bin/env python3
"""Score frozen Gemini observer and adjudicator app captures without calling Gemini."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from evaluate_who_technique_excerpts import validate_reference
from qwen_label_who_pilot import OBSERVATION_LABELS
from qwen_who_technique_excerpts import load_plan, validate_classification

ROOT = Path(__file__).resolve().parents[1]
IDS = [f'E{i:02}' for i in range(1, 10)]
ROLES = ['observer_1', 'observer_2', 'observer_3', 'adjudicator']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_fingerprint(text):
    value = 14695981039346656037
    for character in text:
        value = ((value ^ ord(character)) * 1099511628211) & ((1 << 64) - 1)
    return {'characters': len(text), 'fnv1a64': f'{value:016x}'}


def parse_response(raw):
    text = raw.strip()
    if text.startswith('```') and text.endswith('```'):
        text = '\n'.join(text.splitlines()[1:-1])
    data = json.loads(text)
    if not isinstance(data, list) or len(data) != len(IDS):
        raise ValueError('Expected nine classifications')
    if [row.get('id') for row in data if isinstance(row, dict)] != IDS:
        raise ValueError('Missing, duplicated or reordered IDs')
    result = {}
    for row in data:
        if set(row) != {'id', 'action', 'visibility', 'evidence', 'uncertainty'}:
            raise ValueError('Unexpected classification fields')
        result[row['id']] = validate_classification(json.dumps(
            {key: value for key, value in row.items() if key != 'id'}))
    return result


def majority_action(votes):
    """Missing/invalid votes are None; two real matching votes are required."""
    counts = Counter(vote for vote in votes if vote is not None)
    winners = [action for action, count in counts.items() if count >= 2]
    return winners[0] if len(winners) == 1 else 'insufficient_visibility'


def score(actions, expected):
    procedure = OBSERVATION_LABELS - {
        'idle', 'transition', 'other_action', 'insufficient_visibility'}
    rows = [{'id': key, **expected[key], 'prediction': actions[key],
             'correct': actions[key] == expected[key]['action']} for key in actions]
    return {
        'total_correct': sum(row['correct'] for row in rows), 'total': len(rows),
        'rubbing_correct': sum(row['correct'] for row in rows if row['group'] == 'rubbing'),
        'rubbing_total': sum(row['group'] == 'rubbing' for row in rows),
        'hidden_correct_abstentions': sum(row['correct'] for row in rows if row['group'] == 'hidden'),
        'hidden_total': sum(row['group'] == 'hidden' for row in rows),
        'hidden_action_credit': sum(row['prediction'] in procedure for row in rows if row['group'] == 'hidden'),
        'rows': rows,
    }


def evaluate_followup(folder, expected):
    plan = json.loads((folder / 'plan.json').read_text())
    if plan['experiment'] != 'who_gemini_multi_agent_single_clip_followup_v1' or plan['training_approved'] is not False:
        raise ValueError('Wrong follow-up experiment')
    if digest(folder / 'observer_prompt.txt') != plan['prompt_sha256']:
        raise ValueError('Follow-up prompt changed')
    captures = json.loads((folder / 'captures.json').read_text())
    for name in ['observer_prompt.txt', 'E07_adjudicator_prompt.txt', 'E02_adjudicator_prompt.txt']:
        if text_fingerprint((folder / name).read_text()) != captures['ui_prompts'][name]:
            raise ValueError('Follow-up prompt differs from UI text')
    ids = plan['clip_ids']
    required = [(key, role) for key in ids for role in ROLES]
    if [(row['id'], row['role']) for row in captures['responses']] != required:
        raise ValueError('Follow-up needs all roles on all clips in frozen order')
    actions = {role: {} for role in ROLES}
    predictions = {role: {} for role in ROLES}
    for row in captures['responses']:
        path = folder / f'{row["id"]}_{row["role"]}.txt'
        raw = path.read_text()
        if digest(path) != row['sha256'] or text_fingerprint(raw) != row['ui_fingerprint']:
            raise ValueError('Follow-up capture differs from UI or saved hash')
        prediction = validate_classification(raw)
        predictions[row['role']][row['id']] = prediction
        actions[row['role']][row['id']] = prediction['action']
    actions['majority'] = {key: majority_action([actions[role][key] for role in ROLES[:3]]) for key in ids}
    return {'plan': plan, 'predictions': predictions, 'capture_metadata': captures,
            'scores': {role: score(values, expected) for role, values in actions.items()},
            'plan_sha256': digest(folder / 'plan.json'), 'captures_sha256': digest(folder / 'captures.json')}


def evaluate(folder):
    plan = json.loads((folder / 'plan.json').read_text())
    if plan['experiment'] != 'who_gemini_multi_agent_app_v1' or plan['training_approved'] is not False:
        raise ValueError('Wrong experiment or training approval')
    if digest(folder / 'observer_prompt.txt') != plan['observer_prompt_sha256']:
        raise ValueError('Frozen prompt changed')
    if [row['id'] for row in plan['inputs']] != IDS:
        raise ValueError('Input IDs differ')
    old_manifest = json.loads((ROOT / 'outputs/gemini/who-app-excerpts-2026-10-08/manifest.json').read_text())
    original = {row['id']: row for row in old_manifest['excerpts']}
    for row in plan['inputs']:
        if row['sha256'] != original[row['id']]['sha256'] or digest(folder / 'inputs' / row['file']) != row['sha256']:
            raise ValueError('Frozen video changed')
    captures = json.loads((folder / 'captures.json').read_text())
    for name in ['observer_prompt.txt', 'adjudicator_prompt.txt']:
        if text_fingerprint((folder / name).read_text()) != captures['ui_prompts'][name]:
            raise ValueError('Batch prompt differs from UI text')
    if list(captures['roles']) != ROLES:
        raise ValueError('Missing roles or wrong order')
    parsed, hashes = {}, {}
    for role in ROLES:
        capture = captures['roles'][role]
        path = folder / 'captures' / f'{role}.txt'
        if digest(path) != capture['response_sha256']:
            raise ValueError(f'{role}: capture changed')
        if text_fingerprint(path.read_text()) != {
                'characters': capture['ui_text_characters'],
                'fnv1a64': capture['ui_text_fnv1a64']}:
            raise ValueError(f'{role}: transcription differs from UI fingerprint')
        parsed[role] = parse_response(path.read_text())
        hashes[role] = digest(path)
    # Labels are read only here, after all four inference captures exist.
    reference_path = ROOT / 'data/annotations/who-technique-excerpts-reference.json'
    source_path = ROOT / 'data/annotations/who-reviewer-return.json'
    reference = json.loads(reference_path.read_text())
    validate_reference(load_plan(), reference, json.loads(source_path.read_text()), source_path)
    actions = {role: {key: parsed[role][key]['action'] for key in IDS} for role in ROLES}
    actions['majority'] = {key: majority_action([actions[role][key] for role in ROLES[:3]]) for key in IDS}
    scores = {role: score(values, reference['expected']) for role, values in actions.items()}
    disagreements = [key for key in IDS if len({actions[role][key] for role in ROLES[:3]}) > 1]
    result = {
        'schema_version': 1, 'experiment': plan['experiment'], 'training_approved': False,
        'generated_utc': datetime.now(timezone.utc).isoformat(),
        'scores': scores, 'observer_disagreement_ids': disagreements,
        'predictions': parsed, 'capture_metadata': captures,
        'adjudicator_changes_from_majority': [key for key in IDS if actions['adjudicator'][key] != actions['majority'][key]],
        'hashes': {'plan': digest(folder / 'plan.json'), 'observer_prompt': digest(folder / 'observer_prompt.txt'),
                   'adjudicator_prompt': digest(folder / 'adjudicator_prompt.txt'),
                   'captures_manifest': digest(folder / 'captures.json'), 'responses': hashes,
                   'reference': digest(reference_path), 'reference_source': digest(source_path),
                   'evaluator': digest(Path(__file__))},
        'limitations': plan['limitations'],
    }
    followup = folder / 'single-clip-followup'
    if (followup / 'captures.json').exists():
        result['single_clip_followup'] = evaluate_followup(followup, reference['expected'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.run.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({role: {key: value for key, value in score.items() if key != 'rows'}
                      for role, score in report['scores'].items()}, indent=2))
    if 'single_clip_followup' in report:
        print('Single-clip follow-up:')
        print(json.dumps({role: {key: value for key, value in score.items() if key != 'rows'}
                          for role, score in report['single_clip_followup']['scores'].items()}, indent=2))


if __name__ == '__main__':
    main()
