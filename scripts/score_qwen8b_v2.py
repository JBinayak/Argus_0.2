#!/usr/bin/env python3
"""Independently score exact action responses; invalid outputs count as failures."""
import argparse
from collections import Counter
import json
from pathlib import Path
from qwen8b_v2_common import PLAN, acceptance, metrics, parse_prediction, verify_packet


def align(rows, records):
    ids = [r['id'] for r in records]
    if len(ids) != len(set(ids)) or set(ids) != {r['id'] for r in rows}:
        raise ValueError('Missing, duplicate or foreign prediction ID')
    by_id = {r['id']: parse_prediction(r['raw_response']) for r in records}
    return [by_id[r['id']] for r in rows]


def grouped(rows, predictions):
    report = {}
    targets = [r['action'] for r in rows]
    for field in ['source_collection', 'performance_group']:
        report[field] = {}
        for value in sorted({r[field] for r in rows}):
            indices = [i for i, r in enumerate(rows) if r[field] == value]
            report[field][value] = metrics([targets[i] for i in indices], [predictions[i] for i in indices])
    episodes = list(report['performance_group'].values())
    report['episode_macro_accuracy'] = sum(m['accuracy'] for m in episodes)/len(episodes)
    return report


def score(data_root, run):
    data = verify_packet(data_root)
    rows = [r for r in data['segments'] if r['split'] == 'validation_development']
    targets = [r['action'] for r in rows]
    base = align(rows, json.loads((run/'base-predictions.json').read_text()))
    candidate = align(rows, json.loads((run/'selected-predictions.json').read_text()))
    counts = Counter(r['action'] for r in data['segments'] if r['split'] == 'train_development')
    majority_label = sorted(counts, key=lambda k: (-counts[k], k))[0]
    baseline = metrics(targets, base); selected = metrics(targets, candidate)
    majority = metrics(targets, [majority_label]*len(rows))
    selection = json.loads((run/'selection.json').read_text())
    history = json.loads((run/'history.json').read_text())
    if ([r['epoch'] for r in history] != list(range(PLAN['epochs']+1))
            or any(not isinstance(r['validation_loss'], (int, float)) for r in history)):
        raise ValueError('Invalid checkpoint history')
    import math
    if any(not math.isfinite(r['validation_loss']) for r in history):
        raise ValueError('Non-finite checkpoint loss')
    best = min(history, key=lambda r: r['validation_loss'])
    if selection['selected_epoch'] != best['epoch'] or selection['selected_validation_loss'] != best['validation_loss']:
        raise ValueError('Checkpoint selection differs from fixed rule')
    parent = json.loads((data_root/'parent/dataset.json').read_text())
    original_ids = {r['id'] for r in parent['segments'] if r['split']=='validation_development'}
    cohorts = {}
    for name, indices in [('original_19',[i for i,r in enumerate(rows) if r['id'] in original_ids]),
                          ('added_38',[i for i,r in enumerate(rows) if r['id'] not in original_ids])]:
        cohort_rows = [rows[i] for i in indices]
        cohorts[name] = {'base':metrics([targets[i] for i in indices],[base[i] for i in indices]),
                         'selected':metrics([targets[i] for i in indices],[candidate[i] for i in indices]),
                         'majority':metrics([targets[i] for i in indices],[majority_label]*len(indices)),
                         'ids':[r['id'] for r in cohort_rows]}
    return {'cohorts':cohorts, 'base': baseline, 'selected': selected, 'majority_label': majority_label, 'majority': majority,
            'selected_by_source_episode': grouped(rows, candidate), 'base_by_source_episode': grouped(rows, base),
            'acceptance': acceptance(selected, baseline, majority, selection['selected_epoch']),
            'unrepresented_validation_classes': [c for c, v in selected['per_class'].items() if not v['support']],
            'reserved_test_accessed': False}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True); p.add_argument('--run', type=Path, required=True)
    a = p.parse_args(); print(json.dumps(score(a.data, a.run), indent=2))
