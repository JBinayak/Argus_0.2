#!/usr/bin/env python3
"""Score completed paired resolution runs against the preserved WHO reference."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from evaluate_who_qwen import evaluate, TECHNIQUES
from qwen_label_who_pilot import EXPECTED_SHA256, OBSERVATION_LABELS, make_windows, prompt_for
from qwen_video_smoke_test import validate_response
from qwen_who_resolution_experiment import (CONDITIONS, MIN_PIXELS, MAX_NEW_TOKENS,
                                            condition_proposals, prompt_hash, validate_processed)

ROOT = Path(__file__).resolve().parents[1]


def validate_experiment(run):
    if run.get('experiment') != 'who_resolution_v1' or run.get('video_sha256') != EXPECTED_SHA256:
        raise ValueError('Expected the verified WHO resolution experiment')
    if run.get('status') != 'completed_unreviewed':
        raise ValueError(f'Run is incomplete or contains structure errors: {run.get("status")}; {run.get("failure", "")}')
    controls = run['controls']
    expected = {'fps': 2, 'min_pixels_per_frame': MIN_PIXELS, 'same_model_instance': True,
                'quantization': 'NF4 double quantization, BF16 compute', 'dtype': 'bfloat16',
                'device_map': {'': 0}, 'attention': 'sdpa',
                'generation': {'max_new_tokens': MAX_NEW_TOKENS, 'do_sample': False},
                'original_seconds_offset': 10, 'conditions_order': list(CONDITIONS)}
    for key, value in expected.items():
        if controls.get(key) != value:
            raise ValueError(f'Experimental control differs: {key}')
    plan = controls['window_plan']
    if [(w['start'], w['end']) for w in plan] != make_windows():
        raise ValueError('Experimental window plan changed')
    if [c['name'] for c in run['conditions']] != list(CONDITIONS):
        raise ValueError('Both ordered conditions are required')
    for condition in run['conditions']:
        name = condition['name']
        if condition['status'] != 'completed_unreviewed' or len(condition['windows']) != len(plan):
            raise ValueError(f'{name} did not complete all nine windows successfully')
        expected_settings = {**CONDITIONS[name], 'frame_size': list(CONDITIONS[name]['frame_size'])}
        if condition['settings'] != expected_settings:
            raise ValueError(f'{name} resolution settings changed')
        for window, shared in zip(condition['windows'], plan):
            for key in ('start', 'end', 'indices', 'metadata', 'sampled_clip_seconds'):
                if window[key] != shared[key]:
                    raise ValueError(f'{name} changed the sampled frame plan: {key}')
            if window.get('status') != 'completed' or window.get('structure_error') or window.get('token_limit_reached'):
                raise ValueError(f'{name} has a failed or truncated window')
            expected_prompt = prompt_for(window['end'] - window['start'])
            if window.get('prompt') != expected_prompt or window.get('prompt_sha256') != prompt_hash(expected_prompt):
                raise ValueError(f'{name} prompt differs from the existing WHO prompt')
            validate_processed(window['processed_video_shape'], window['video_grid_thw'], shared, name)
            validate_response(json.dumps({'segments': window['segments']}),
                              duration=window['end'] - window['start'], labels=OBSERVATION_LABELS)
            for segment in window['segments']:
                if (segment['clip_start_seconds'] != round(window['start'] + segment['start_seconds'], 6)
                        or segment['clip_end_seconds'] != round(window['start'] + segment['end_seconds'], 6)):
                    raise ValueError(f'{name} segment time mapping changed')


def metrics(score):
    coverage, hidden = score['coverage'], score['hidden_hands']['totals']
    return {'unanimous_label_match_seconds': coverage['unanimous_match'],
            'conflict_seconds': round(coverage['conflict_match_available'] + coverage['conflict_no_match'], 6),
            'uncovered_clip_seconds': coverage['uncovered'], 'window_gap_seconds': coverage['window_gap_seconds'],
            'four_technique_unanimous_match_seconds': round(sum(score['per_reference_action'][t]['unanimous_match_seconds'] for t in TECHNIQUES), 6),
            'four_technique_any_match_seconds': round(sum(score['per_reference_action'][t]['match_available_seconds'] for t in TECHNIQUES), 6),
            'four_technique_core_any_match_seconds': score['technique_core_check']['any_matching_prediction_seconds'],
            'hidden_any_action_credit_seconds': hidden.get('any_action_credit_seconds', 0),
            'hidden_any_abstention_seconds': hidden.get('any_abstention_seconds', 0)}


def compare(reference, run, run_path, historical):
    validate_experiment(run)
    evaluations, summaries, resources = {}, {}, {}
    for condition in run['conditions']:
        name = condition['name']
        proposals = condition_proposals(run, condition, run_path.parent)
        score = evaluate(reference, proposals, allow_prediction_gaps=True)
        evaluations[name], summaries[name] = score, metrics(score)
        resources[name] = {key: condition[key] for key in (
            'generation_seconds_total', 'condition_wall_seconds', 'peak_allocated_gib', 'peak_reserved_gib')}
        resources[name]['input_tokens_per_window'] = [w['input_tokens'] for w in condition['windows']]
    historical_score = evaluate(reference, historical)
    baseline, higher = summaries['baseline'], summaries['higher_resolution']
    caveats = []
    for name, value in summaries.items():
        if value['window_gap_seconds']:
            caveats.append(f'{name} leaves {value["window_gap_seconds"]:.3f} window-seconds without a proposal; gaps were kept unlabelled.')
    changed_metrics = [k for k, v in metrics(historical_score).items() if baseline[k] != v]
    if changed_metrics:
        caveats.append('The fresh baseline differs from the historical run on: ' + ', '.join(changed_metrics) + '. Use the fresh paired baseline for the resolution comparison.')
    improvement = (higher['four_technique_unanimous_match_seconds'] > baseline['four_technique_unanimous_match_seconds']
                   and higher['hidden_any_action_credit_seconds'] <= baseline['hidden_any_action_credit_seconds']
                   and higher['uncovered_clip_seconds'] == baseline['uncovered_clip_seconds'] == 0
                   and higher['window_gap_seconds'] == baseline['window_gap_seconds'] == 0)
    return {'schema_version': 1, 'status': 'completed_provisional_comparison', 'training_approved': False,
            'generated_utc': datetime.now(timezone.utc).isoformat(),
            'clip_sha256': reference['clip_sha256'], 'run_path': str(run_path),
            'controlled_change': '576x320 to 1152x640 full-frame input, with fourfold maximum per-frame pixel budget',
            'summary': summaries, 'resources': resources, 'shared_model_load_seconds': run['model_load_seconds'],
            'delta_higher_minus_baseline': {k: round(higher[k] - baseline[k], 6) for k in higher},
            'historical_summary': metrics(historical_score), 'caveats': caveats,
            'candidate_improvement_under_declared_rule': improvement,
            'improvement_rule': 'More unanimous correct coverage of the four missed techniques, no increase in hidden action credit, complete clip coverage and zero per-window proposal gaps in both conditions. Window conflicts, event boundaries and resource costs still require inspection.',
            'evaluations': evaluations}


def render(result):
    names = ('baseline', 'higher_resolution')
    lines = ['# WHO resolution experiment comparison', '',
             'The primary comparison is the fresh 576 × 320 control against 1152 × 640 input in the same model process. Each clip second is counted once; disagreeing windows remain conflicts. Reference wetting/rinsing map to the broader water-contact label for comparison only.', '',
             '| Metric | Fresh baseline | Higher resolution | Change |', '| --- | ---: | ---: | ---: |']
    for key, value in result['summary']['baseline'].items():
        lines.append(f'| {key.replace("_", " ")} | {value:.2f} s | {result["summary"]["higher_resolution"][key]:.2f} s | {result["delta_higher_minus_baseline"][key]:+.2f} s |')
    lines += ['', '## Technique coverage', '',
              'Unanimous correct seconds are the conservative measure. Any-match seconds can include conflicting predictions and are provided separately.', '',
              '| Technique | Reference seconds | Baseline unanimous / any match | Higher unanimous / any match |', '| --- | ---: | ---: | ---: |']
    for technique in ('rub_palms', *TECHNIQUES):
        rows = [result['evaluations'][n]['per_reference_action'][technique] for n in names]
        lines.append(f'| `{technique}` | {rows[0]["reference_seconds"]:.2f} | {rows[0]["unanimous_match_seconds"]:.2f} / {rows[0]["match_available_seconds"]:.2f} s | {rows[1]["unanimous_match_seconds"]:.2f} / {rows[1]["match_available_seconds"]:.2f} s |')
    lines += ['', '## Runtime and GPU memory', '',
              f'The shared model load took {result["shared_model_load_seconds"]:.2f} seconds. It is excluded from both condition timings. Condition wall time includes CPU preprocessing and generation, but excludes initial decoding and the shared model load. CUDA peaks are reset before each condition with unused cache released.', '',
              '| Measure | Fresh baseline | Higher resolution |', '| --- | ---: | ---: |']
    for key, unit in [('generation_seconds_total', 's'), ('condition_wall_seconds', 's'),
                       ('peak_allocated_gib', 'GiB'), ('peak_reserved_gib', 'GiB')]:
        lines.append(f'| {key.replace("_", " ")} | {result["resources"]["baseline"][key]:.2f} {unit} | {result["resources"]["higher_resolution"][key]:.2f} {unit} |')
    lines += ['', '## Event timing', '',
              'Intervals below are the overlapping union-support component for the relevant model label. They can include conflicting windows and do not constitute merged final predictions. Water-contact envelopes do not establish phase recognition. Missing events have no timing estimate.', '',
              '| Reference event | Reference interval | Baseline envelope / deltas | Higher envelope / deltas |', '| --- | --- | --- | --- |']
    boundary_rows = [result['evaluations'][n]['boundary_diagnostics'] for n in names]
    for baseline, higher in zip(*boundary_rows):
        def cell(row):
            c = row['overlapping_candidate']
            return 'Not predicted' if c is None else (f'{c["start_seconds"]:.2f}–{c["end_seconds"]:.2f}; '
                                                       f'start {c["start_delta_seconds"]:+.2f}s, end {c["end_delta_seconds"]:+.2f}s')
        lines.append(f'| `{baseline["reference_action"]}` | {baseline["reference_start_seconds"]:.2f}–{baseline["reference_end_seconds"]:.2f} | {cell(baseline)} | {cell(higher)} |')
    for name in names:
        score = result['evaluations'][name]
        lines += ['', f'## {name.replace("_", " ").title()}: label confusions', '',
                  'Each second is divided equally among active windows only in this table. Rows sum to unique reference time. Gaps remain unlabelled.', '',
                  '| Reference label | Seconds | Model contributions |', '| --- | ---: | --- |']
        for action, labels in score['weighted_confusion_seconds'].items():
            cells = '; '.join(f'`{label}` {seconds:.2f}s' for label, seconds in labels.items())
            lines.append(f'| `{action}` | {score["per_reference_action"][action]["reference_seconds"]:.2f} | {cells} |')
        lines += ['', '### Hidden intervals', '', '| Clip interval | Any action credit | Any abstention |', '| --- | ---: | ---: |']
        for row in score['hidden_hands']['segments']:
            lines.append(f'| {row["clip_start_seconds"]:.2f}–{row["clip_end_seconds"]:.2f} | {row["any_action_credit_seconds"]:.2f}s | {row["any_abstention_seconds"]:.2f}s |')
        lines += ['', '### Window conflicts', '', '| Clip interval | Reference | Model labels |', '| --- | --- | --- |']
        if not score['conflicts']:
            lines.append('| None | — | — |')
        for row in score['conflicts']:
            lines.append(f'| {row["clip_start_seconds"]:.2f}–{row["clip_end_seconds"]:.2f} | `{row["reference_action"]}` | {", ".join(row["model_actions"])} |')
    lines += ['', '## Interpretation', '',
              ('The higher-resolution condition meets the declared candidate-improvement rule. Inspect the boundary tables, conflicts and resource costs before freezing settings for another performance.'
               if result['candidate_improvement_under_declared_rule'] else
               'The higher-resolution condition does not meet the declared candidate-improvement rule. Inspect individual technique and visibility changes rather than automatically adopting it.'), '',
              result['improvement_rule'], '',
              'This is a provisional development comparison on one already-inspected performance. Unknown hand sides are not scored; approximate reference boundaries remain unchanged. Neither condition is approved for training. The historical run is a reproducibility check rather than the paired control. Full interval evidence and historical metrics are in `comparison.json`.', '']
    for caveat in result['caveats']:
        lines.append('- ' + caveat)
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Experiment directory or its run.json')
    parser.add_argument('--reference', type=Path, default=ROOT / 'data/annotations/who-reviewer-return.json')
    parser.add_argument('--historical', type=Path, default=ROOT / 'data/annotations/who-qwen-terminal-proposals.json')
    args = parser.parse_args()
    path = args.run.expanduser().resolve()
    if path.is_dir():
        path /= 'run.json'
    run, reference, historical = [json.loads(p.read_text()) for p in (path, args.reference, args.historical)]
    result = compare(reference, run, path, historical)
    result['input_sha256'] = {label: hashlib.sha256(p.read_bytes()).hexdigest()
                              for label, p in [('run', path), ('reference', args.reference), ('historical', args.historical)]}
    folder = path.parent / 'comparison'
    folder.mkdir(exist_ok=True)
    (folder / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    (folder / 'report.md').write_text(render(result))
    print(f'Comparison saved to {folder / "report.md"}')
    print(json.dumps(result['delta_higher_minus_baseline'], indent=2))


if __name__ == '__main__':
    main()
