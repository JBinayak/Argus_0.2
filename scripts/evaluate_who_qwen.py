#!/usr/bin/env python3
"""Reproduce a diagnostic WHO comparison without merging conflicting windows."""
import argparse
from collections import defaultdict
from datetime import date
from fractions import Fraction
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The narrative describes this saved baseline, not arbitrary future runs.
BASELINE_INPUT_HASHES = {
    'reference': '8d0697705a173f8529ab6efe0849554088c8603c23fe50829b7a0f5d1378437b',
    'proposals': '0649ab01beb4ed5227358ff2acb78291a842d9e2a0f20703dd43d2aec10ed08b',
}
PHASE_MAP = {'wet_hands': 'water_contact', 'rinse_hands': 'water_contact'}
TECHNIQUES = ('rub_dorsum', 'rub_finger_backs', 'rub_thumb', 'rub_fingertips')
CREDIT_ACTIONS = {'water_contact', 'apply_soap', 'rub_palms', *TECHNIQUES,
                  'rub_interlaced_palms', 'dry_hands', 'close_tap_with_towel'}


def time(value):
    return Fraction(str(value))


def number(value):
    return round(float(value), 6)


def normalize(action):
    return PHASE_MAP.get(action, action)


def validate_partition(segments, start, end, allow_gaps=False):
    previous = start
    for segment in segments:
        a, b = segment['a'], segment['b']
        if (a < previous or (not allow_gaps and a != previous)
                or not start <= a < b <= end):
            raise ValueError('Intervals must form an ordered, positive, complete partition')
        previous = b
    if not allow_gaps and previous != end:
        raise ValueError('Intervals do not cover their declared duration')


def components(atoms, action):
    """Union support from any window, including support in conflicts."""
    result = []
    for atom in atoms:
        if action not in atom['actions']:
            continue
        a, b = atom['a'], atom['b']
        if result and result[-1][1] == a:
            result[-1][1] = b
        else:
            result.append([a, b])
    return result


def evaluate(reference, proposals, allow_prediction_gaps=False):
    for key in ('clip_sha256', 'duration_seconds', 'original_seconds_offset'):
        if reference[key] != proposals[key]:
            raise ValueError(f'Reference/model mismatch: {key}')
    duration = time(reference['duration_seconds'])
    ref = [{'a': time(s['clip_start_seconds']), 'b': time(s['clip_end_seconds']),
            'action': s['proposed_action'], 'id': s['id']} for s in reference['segments']]
    validate_partition(ref, time(0), duration)
    predictions = []
    windows = []
    for window in proposals['windows']:
        start, end = time(window['start_seconds']), time(window['end_seconds'])
        if not time(0) <= start < end <= duration:
            raise ValueError('Window outside clip')
        if window['window_id'] in [w['id'] for w in windows]:
            raise ValueError('Duplicate window ID')
        segments = [{'a': time(s['start_seconds']), 'b': time(s['end_seconds']),
                     'action': s['action'], 'window_id': window['window_id'],
                     'visibility': s.get('visibility')} for s in window['segments']]
        validate_partition(segments, start, end, allow_gaps=allow_prediction_gaps)
        predictions.extend(segments)
        windows.append({'id': window['window_id'], 'a': start, 'b': end})

    bounds = sorted({time(0), duration} | {s[k] for s in ref + predictions for k in ('a', 'b')})
    atoms = []
    totals = defaultdict(Fraction)
    per_action = {}
    weighted_confusion = defaultdict(lambda: defaultdict(Fraction))
    window_agreement = defaultdict(Fraction)
    for a, b in zip(bounds, bounds[1:]):
        mid, length = (a + b) / 2, b - a
        target = next(s for s in ref if s['a'] <= mid < s['b'])
        active = [s for s in predictions if s['a'] <= mid < s['b']]
        actions = sorted({s['action'] for s in active})
        matched = normalize(target['action']) in actions
        status = ('uncovered' if not active else
                  'conflict_match_available' if len(actions) > 1 and matched else
                  'conflict_no_match' if len(actions) > 1 else
                  'unanimous_match' if matched else 'unanimous_mismatch')
        atom = {'a': a, 'b': b, 'reference': target, 'active': active,
                'actions': actions, 'status': status}
        atoms.append(atom)
        totals[status] += length
        totals['covered_seconds'] += length if active else 0
        totals['overlap_seconds'] += length if len(active) > 1 else 0
        row = per_action.setdefault(target['action'], defaultdict(Fraction))
        row['reference_seconds'] += length
        row['match_available_seconds'] += length if matched else 0
        row['unanimous_match_seconds'] += length if status == 'unanimous_match' else 0
        for s in active:
            weighted_confusion[target['action']][s['action']] += length / len(active)
            if normalize(target['action']) == s['action']:
                window_agreement[s['window_id']] += length
        if not active:
            weighted_confusion[target['action']]['uncovered'] += length

    def encode_atom(atom):
        return {'clip_start_seconds': number(atom['a']), 'clip_end_seconds': number(atom['b']),
                'reference_id': atom['reference']['id'], 'reference_action': atom['reference']['action'],
                'comparison_reference_action': normalize(atom['reference']['action']),
                'status': atom['status'], 'model_actions': atom['actions'],
                'predictions': [{'window_id': s['window_id'], 'action': s['action'],
                                 'visibility': s['visibility']} for s in atom['active']]}

    hidden = []
    hidden_totals = defaultdict(Fraction)
    for target in ref:
        if target['action'] != 'insufficient_visibility':
            continue
        parts = [a for a in atoms if a['reference']['id'] == target['id']]
        credit = sum((a['b'] - a['a'] for a in parts if CREDIT_ACTIONS.intersection(a['actions'])), Fraction())
        abstention = sum((a['b'] - a['a'] for a in parts if 'insufficient_visibility' in a['actions']), Fraction())
        hidden_totals['reference_seconds'] += target['b'] - target['a']
        hidden_totals['any_action_credit_seconds'] += credit
        hidden_totals['any_abstention_seconds'] += abstention
        hidden.append({'clip_start_seconds': number(target['a']), 'clip_end_seconds': number(target['b']),
                       'any_action_credit_seconds': number(credit), 'any_abstention_seconds': number(abstention),
                       'intervals': [encode_atom(a) for a in parts]})

    boundaries = []
    for target in ref:
        if target['action'] not in ('wet_hands', 'apply_soap', 'rub_palms', 'rinse_hands', 'dry_hands', 'close_tap_with_towel'):
            continue
        support = components(atoms, normalize(target['action']))
        overlaps = [(max(Fraction(), min(b, target['b']) - max(a, target['a'])), a, b) for a, b in support]
        candidates = [x for x in overlaps if x[0] > 0]
        candidate = max(candidates) if candidates else None
        boundaries.append({'reference_action': target['action'],
                           'reference_start_seconds': number(target['a']), 'reference_end_seconds': number(target['b']),
                           'model_comparison_action': normalize(target['action']),
                           'model_union_support': [[number(a), number(b)] for a, b in support],
                           'overlapping_candidate': None if candidate is None else {
                               'start_seconds': number(candidate[1]), 'end_seconds': number(candidate[2]),
                               'start_delta_seconds': number(candidate[1] - target['a']),
                               'end_delta_seconds': number(candidate[2] - target['b'])}})

    core_seconds, core_matches = Fraction(), Fraction()
    margin = time('0.5')
    for target in ref:
        if target['action'] not in TECHNIQUES:
            continue
        for atom in atoms:
            if atom['reference']['id'] != target['id']:
                continue
            length = max(Fraction(), min(atom['b'], target['b'] - margin) - max(atom['a'], target['a'] + margin))
            core_seconds += length
            core_matches += length if target['action'] in atom['actions'] else 0

    return {'schema_version': 1, 'report_kind': 'provisional_single_clip_diagnostic',
            'reference_annotation_id': reference['annotation_id'], 'model_annotation_id': proposals['annotation_id'],
            'model_run': proposals['model_run'], 'clip_sha256': reference['clip_sha256'],
            'duration_seconds': number(duration), 'training_approved': False,
            'method': {'intervals': '[start, end), exact rational integration over all boundaries; no sampled-frame scoring',
                       'phase_mapping': PHASE_MAP,
                       'unique_time': 'Each clip second is counted once; disagreeing windows remain conflicts. No voting or priority rule.',
                       'confusion_weighting': 'Each second is divided equally among active windows. Rows sum to unique reference duration.',
                       'boundary_candidates': 'Union support from any window; choose component with greatest reference overlap. This is an envelope diagnostic, not reconciled output.',
                       'tolerance': 'Boundary deltas have no tolerance. The separate 0.5-second core check is an illustrative sensitivity check, not a confidence interval.'},
            'coverage': {**{k: number(totals[k]) for k in ('covered_seconds', 'overlap_seconds', 'uncovered', 'unanimous_match', 'unanimous_mismatch', 'conflict_match_available', 'conflict_no_match')},
                         'window_count': len(windows), 'window_duration_sum_seconds': number(sum((w['b'] - w['a'] for w in windows), Fraction())),
                         'window_prediction_sum_seconds': number(sum((s['b'] - s['a'] for s in predictions), Fraction())),
                         'window_gap_seconds': number(sum((w['b'] - w['a'] for w in windows), Fraction()) - sum((s['b'] - s['a'] for s in predictions), Fraction()))},
            'per_reference_action': {action: {k: number(v) for k, v in values.items()} for action, values in per_action.items()},
            'weighted_confusion_seconds': {action: {label: number(v) for label, v in values.items()} for action, values in weighted_confusion.items()},
            'model_label_union_seconds': {label: number(sum((b - a for a, b in components(atoms, label)), Fraction())) for label in sorted({s['action'] for s in predictions})},
            'window_agreement': [{'window_id': w['id'], 'start_seconds': number(w['a']), 'end_seconds': number(w['b']),
                                  'compared_seconds': number(w['b'] - w['a']), 'matching_seconds': number(window_agreement[w['id']])} for w in windows],
            'hidden_hands': {'totals': {k: number(v) for k, v in hidden_totals.items()}, 'segments': hidden},
            'boundary_diagnostics': boundaries,
            'technique_core_check': {'margin_each_end_seconds': number(margin), 'techniques': list(TECHNIQUES),
                                     'compared_seconds': number(core_seconds), 'any_matching_prediction_seconds': number(core_matches)},
            'conflicts': [encode_atom(a) for a in atoms if len(a['actions']) > 1],
            'interval_comparison': [encode_atom(a) for a in atoms]}


def render_report(result):
    c = result['coverage']
    rows = result['per_reference_action']
    confusion = result['weighted_confusion_seconds']
    f = lambda value: f'{value:.1f}'
    lines = ['# Video 1: Qwen error report', '', f'Generated {result["generated"]}. Provisional comparison against the user-supplied reviewer timestamps.', '',
             'Qwen collapses dorsum, finger-back, thumb and fingertip rubbing into palm rubbing. It produces none of those four technique labels, never abstains for insufficient visibility, and misses towel-mediated tap closure. Water contact and soap application fare better, but their timing is imperfect.', '',
             '## Sources and scope', '',
             '- Reference: [24 reviewer intervals](../data/annotations/who-reviewer-return.json), covering the complete 71-second WHO trim.',
             '- Predictions: [nine saved Qwen windows](../data/annotations/who-qwen-terminal-proposals.json), run `who_full_pilot_odaga2ci`. These are terminal transcriptions; the remote raw JSON, explanations and confidence scores are unavailable.',
             '- Machine-readable results: [interval comparisons and totals](../data/evaluations/who-qwen-error-report.json).',
             '- All times are trimmed-clip seconds. Add 10 seconds for the original source. Reference/model clip identity, duration and offset agree.', '',
             'The reviewer had access to existing proposals, timestamps remain approximate, and this footage already informed debugging. These results describe this run on this clip; they are not an independent accuracy benchmark. Anatomical side coverage, phase recognition, technique quality and clinical correctness are not scored.', '',
             '## How overlap and labels are handled', '',
             'The nine windows span 87 window-seconds, but the clip has only 71 seconds. Integration uses every reference/prediction boundary with half-open intervals. Each second is counted once. When windows agree, their label is compared with the reference; when they disagree, the interval remains a conflict without selecting a winner.', '',
             'For action comparison only, reference `wet_hands` and `rinse_hands` map to `water_contact`, the broader observation label Qwen was asked to emit. This credits visible contact agreement and cannot establish that Qwen distinguished wetting from rinsing. All other action names are compared directly. `transition`, `idle` and `insufficient_visibility` remain distinct.', '',
             '| Unique clip time | Seconds |', '| --- | ---: |',
             f'| Windows unanimously match the comparison label | {f(c["unanimous_match"])} |',
             f'| Windows unanimously disagree with the comparison label | {f(c["unanimous_mismatch"])} |',
             f'| Windows conflict; at least one matches | {f(c["conflict_match_available"])} |',
             f'| Windows conflict; none matches | {f(c["conflict_no_match"])} |',
             f'| Uncovered | {f(c["uncovered"])} |',
             f'| Total | {f(result["duration_seconds"])} |', '',
             f'{f(c["overlap_seconds"])} unique seconds have two active windows. Conflict durations total {f(c["conflict_match_available"] + c["conflict_no_match"])} seconds. These agreement totals are a descriptive diagnostic under the stated label mapping, not general model accuracy.', '',
             '## Technique errors', '',
             '| Reviewer technique | Clip interval | Reference seconds | Any correct prediction | Duration-weighted Qwen labels |', '| --- | --- | ---: | ---: | --- |']
    intervals = {'rub_palms': '15.4–20.2', 'rub_dorsum': '20.2–29.5', 'rub_finger_backs': '33.3–40.5', 'rub_thumb': '41.0–47.3', 'rub_fingertips': '47.8–53.1'}
    for action, interval in intervals.items():
        labels = '; '.join(f'`{label}` {f(seconds)} s' for label, seconds in confusion[action].items())
        lines.append(f'| `{action}` | {interval} | {f(rows[action]["reference_seconds"])} | {f(rows[action]["match_available_seconds"])} s | {labels} |')
    lines += ['',
              'The four missed techniques occupy 28.1 seconds: 28.0 seconds are labeled palm rubbing, and the final 0.1 second of fingertip rubbing is labeled water contact. Their correct-label coverage is zero even if any overlapping window could earn a match. Excluding the first and last 0.5 second of each of these four segments leaves 24.1 seconds, still with zero correct-label coverage. Thus, this failure persists away from approximate boundaries.', '',
              'Qwen emits palm rubbing across union intervals 14.0–29.8 and 32.0–53.0: 36.8 unique seconds, of which only 4.8 coincide with reviewer palm rubbing. The remaining 32.0 seconds include other techniques, hidden hands and transitions. Union support includes a disputed palm/idle prediction at 32–33 seconds.', '',
              'Neither the reference nor Qwen contains `rub_interlaced_palms`. That class has no reference support here, so its recall is undefined. Dorsum rubbing with interlaced fingers does not establish interlaced palm-to-palm rubbing; a camera cut does not establish an omitted step.', '',
              '## Hidden-hands errors', '',
              '| Reviewer unclear/hidden interval | Qwen output within interval | Seconds with any claimed procedure action |', '| --- | --- | ---: |']
    for segment in result['hidden_hands']['segments']:
        parts = '; '.join(f'{f(a["clip_start_seconds"])}–{f(a["clip_end_seconds"])}: {" / ".join(a["model_actions"])}' for a in segment['intervals'])
        lines.append(f'| {f(segment["clip_start_seconds"])}–{f(segment["clip_end_seconds"])} | {parts} | {f(segment["any_action_credit_seconds"])} |')
    lines += ['',
              'No window predicts `insufficient_visibility` anywhere in the 7.7 seconds marked unclear/hidden. At least one window claims rubbing or drying during 4.8 of those seconds. The remaining hidden time is labeled transition; the palm/idle conflict at 32.0–32.8 remains part of the 4.8 seconds with a claimed action. No positive coverage is established by those predictions. Clear/partial visibility outside these reference intervals is not scored because the reviewer supplied no such ratings.', '',
              '## Timing and missed events', '',
              'The following compares each reference event with the overlapping component of the model label’s union support. A negative delta means early; positive means late. This union is a diagnostic envelope across windows, including conflicting support; it is not a merged final prediction. Pure water-contact envelopes do not identify the wetting/rinsing phase.', '',
              '| Reference event | Reference interval | Model envelope | Start delta | End delta |', '| --- | --- | --- | ---: | ---: |']
    for row in result['boundary_diagnostics']:
        candidate = row['overlapping_candidate']
        model = 'Not predicted' if candidate is None else f'{f(candidate["start_seconds"])}–{f(candidate["end_seconds"])}'
        start = '—' if candidate is None else f'{candidate["start_delta_seconds"]:+.1f} s'
        end = '—' if candidate is None else f'{candidate["end_delta_seconds"]:+.1f} s'
        lines.append(f'| `{row["reference_action"]}` | {f(row["reference_start_seconds"])}–{f(row["reference_end_seconds"])} | {model} | {start} | {end} |')
    lines += ['',
              '- Water-contact onset is 0.6 seconds early for initial wetting and 0.5 seconds early for rinsing. Initial contact continues through a window conflict near withdrawal; the apparent union end at 10.0 is not a unanimous prediction.',
              '- Soap is predicted at 11.0–13.0 versus reference 10.8–13.3, shortening the interval by 0.5 seconds.',
              '- Palm rubbing starts 1.4 seconds before reviewer-visible palm rubbing, covers later dorsum rubbing, and is emitted again from 32.0–53.0. The large end difference reflects label collapse, not just boundary jitter.',
              '- Drying begins 4.2 seconds early, absorbing withdrawal, hidden-hands time and towel retrieval. It ends 0.2 seconds late.',
              '- Towel-mediated closure at 68.8–69.7 is never predicted: 68.8–69.0 is labeled drying and 69.0–69.7 other action. No closure-specific timing error can be estimated without a closure detection.', '',
              '## Conflicts between windows', '',
              '| Clip interval | Reference | Active predictions | Any matching label? |', '| --- | --- | --- | --- |']
    for atom in result['conflicts']:
        labels = '; '.join(f'window {p["window_id"]}: `{p["action"]}`' for p in atom['predictions'])
        lines.append(f'| {f(atom["clip_start_seconds"])}–{f(atom["clip_end_seconds"])} | `{atom["reference_action"]}` | {labels} | {"Yes" if atom["status"] == "conflict_match_available" else "No"} |')
    lines += ['', '## Complete duration-weighted label comparison', '',
              'For the table below only, each unique second is divided equally among active windows. When all active windows agree, their repeated label contributes one second in total; conflicting predictions split the second among windows. Each row sums to its reviewer duration. This exposes all label confusions without arbitrarily resolving conflicts.', '',
              '| Reviewer action | Reference seconds | Qwen label contributions |', '| --- | ---: | --- |']
    for action, row in rows.items():
        labels = '; '.join(f'`{label}` {f(seconds)} s' for label, seconds in confusion[action].items())
        lines.append(f'| `{action}` | {f(row["reference_seconds"])} | {labels} |')
    lines += ['', '## Decision and next experiment', '',
              'This configuration remains unsuitable for automatic fine-grained training labels. Prioritize distinguishing the four missed techniques and abstaining when hands are unobservable. The report does not establish whether the cause is image detail, temporal sampling, the prompt, or the model.', '',
              'Keep this report as the baseline. First finalize the small boundary questions and receiving-hand metadata. Then choose a single change to test on the WHO clip, retaining the full frame alongside any hand crop and preserving hidden intervals. Freeze that setup before evaluating another performance. Video 2 can support the next development comparison, but its annotations have already been inspected and it must not be presented as an untouched final test set. Reserve an unexamined performance for that purpose.', '',
              'Compare technique-specific coverage, unsupported action credit during hidden intervals, event timing and window conflicts. Side coverage stays unscored until the reference identifies receiving hands. Preserve raw per-window output for the next run.', '',
              '## Reproduction', '', 'From the repository root:', '', '```bash', 'python3 scripts/evaluate_who_qwen.py', 'python3 -m unittest discover -s scripts -p "test_evaluate_who_qwen.py"', '```', '',
              'The generator uses only the Python standard library, checks source/clip metadata agreement and complete per-window/reference coverage, verifies the local clip checksum when present, and writes this report plus the machine-readable results. The narrative is specific to this saved baseline, so the generator requires the recorded input file hashes and rejects changed annotations/predictions until the narrative is updated. It does not run Qwen or alter annotations.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=ROOT / 'data/annotations/who-reviewer-return.json')
    parser.add_argument('--proposals', type=Path, default=ROOT / 'data/annotations/who-qwen-terminal-proposals.json')
    parser.add_argument('--report', type=Path, default=ROOT / 'docs/who-qwen-error-report.md')
    parser.add_argument('--results', type=Path, default=ROOT / 'data/evaluations/who-qwen-error-report.json')
    args = parser.parse_args()
    for name, path in [('reference', args.reference), ('proposals', args.proposals)]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != BASELINE_INPUT_HASHES[name]:
            raise ValueError(f'{name} changed from the saved baseline; update the report narrative before regeneration')
    reference, proposals = json.loads(args.reference.read_text()), json.loads(args.proposals.read_text())
    result = evaluate(reference, proposals)
    result['generated'] = date.today().isoformat()
    result['inputs'] = {name: {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
                        for name, path in [('reference', args.reference), ('proposals', args.proposals)]}
    clip = ROOT / reference['clip_path']
    result['local_clip_checksum_verified'] = False
    if clip.exists():
        with clip.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != reference['clip_sha256']:
                raise ValueError('Local clip checksum differs from reference')
        result['local_clip_checksum_verified'] = True
    for path in (args.report, args.results):
        path.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(result, indent=2) + '\n')
    args.report.write_text(render_report(result))
    print(f'Created {args.report} and {args.results}')
    print(json.dumps(result['coverage'], indent=2))


if __name__ == '__main__':
    main()
