#!/usr/bin/env python3
"""Compare both completed model runs; reject protocol drift and altered raw output."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path, PurePosixPath

from compare_who_resolution import metrics
from evaluate_who_qwen import TECHNIQUES, evaluate
from qwen_label_who_pilot import EXPECTED_SHA256, make_windows, prompt_for
from qwen_who_model_experiment import CONTROLS, MODELS
from qwen_who_resolution_experiment import condition_proposals, finish_window, prompt_hash, sha256, validate_processed

ROOT = Path(__file__).resolve().parents[1]


def validate_run(run, name, folder):
    if (run.get('experiment') != 'who_model_comparison_v1' or run.get('video_sha256') != EXPECTED_SHA256
            or run.get('status') != 'completed_unreviewed'):
        raise ValueError(f'{name}: incomplete, invalid or structurally failed run')
    if run.get('training_approved') is not False or run.get('model_id') != MODELS[name]['model_id']:
        raise ValueError(f'{name}: wrong model identity or training status')
    if run.get('model_class') != MODELS[name]['model_class']:
        raise ValueError(f'{name}: wrong model loader')
    for key, value in CONTROLS.items():
        if run['controls'].get(key) != value:
            raise ValueError(f'{name}: control drift: {key}')
    plan = run['controls']['window_plan']
    if [(w['start'], w['end']) for w in plan] != make_windows():
        raise ValueError(f'{name}: window plan drift')
    condition = run['condition']
    if (condition['name'] != name or condition['status'] != 'completed_unreviewed'
            or condition['structure_error_count'] != 0 or len(condition['windows']) != len(plan)):
        raise ValueError(f'{name}: all nine successful windows required')
    for number, (row, window) in enumerate(zip(condition['windows'], plan), 1):
        for key in ('start', 'end', 'indices', 'metadata', 'sampled_clip_seconds'):
            if row[key] != window[key]:
                raise ValueError(f'{name}: sampling drift: {key}')
        if (row['status'] != 'completed' or row.get('structure_error') or row.get('token_limit_reached')
                or not 0 < row['generated_tokens'] < CONTROLS['generation']['max_new_tokens']):
            raise ValueError(f'{name}: failed/truncated window')
        prompt = prompt_for(window['end'] - window['start'])
        if row['prompt'] != prompt or row['prompt_sha256'] != prompt_hash(prompt):
            raise ValueError(f'{name}: prompt drift')
        template = {'enable_thinking': False} if name == 'qwen35' else {}
        if row['chat_template_kwargs'] != template:
            raise ValueError(f'{name}: thinking/template control drift')
        validate_processed(row['processed_video_shape'], row['video_grid_thw'], window, 'baseline')
        if not 0 < row['input_tokens'] <= 6000:
            raise ValueError(f'{name}: input token budget drift')
        raw_path = folder / f'window_{number:02d}_response.txt'
        if row['raw_response_path'] != raw_path.name:
            raise ValueError(f'{name}: unexpected raw response filename')
        if raw_path.read_text() != row['raw_response'] + '\n' or sha256(raw_path) != row['raw_response_sha256']:
            raise ValueError(f'{name}: raw response integrity failure')
        parsed = finish_window(row['raw_response'], row['generated_tokens'], window)
        if any(row[key] != parsed[key] for key in parsed):
            raise ValueError(f'{name}: parsed predictions differ from raw response')
    proposals = condition_proposals(run, condition, folder)
    proposals['review_type'] = 'unreviewed_model_comparison_predictions'
    exported = json.loads((folder / 'proposals.json').read_text())
    # Keep the recorded inference-host path when an archive moves to another host.
    # This metadata is not a local file to open; all substantive fields still match.
    origin = PurePosixPath(exported.get('model_run', ''))
    if (not origin.is_absolute() or '..' in origin.parts
            or origin.parts[-2:] != (folder.name, name)):
        raise ValueError(f'{name}: invalid recorded inference path')
    proposals['model_run'] = exported['model_run']
    if exported != proposals:
        raise ValueError(f'{name}: proposals differ from recorded predictions')
    total = sum(w['generation_seconds'] for w in condition['windows'])
    if abs(total - condition['generation_seconds_total']) > 1e-6:
        raise ValueError(f'{name}: generation timing sum differs')
    return proposals


def compare(reference, runs, folders):
    proposals = {name: validate_run(runs[name], name, folders[name]) for name in MODELS}
    baseline, candidate = runs['baseline'], runs['qwen35']
    if baseline['controls'] != candidate['controls']:
        raise ValueError('The two models received different frame/timestamp/window plans')
    if baseline['source_files_sha256'] != candidate['source_files_sha256']:
        raise ValueError('Inference source files changed between runs')
    if any(baseline[k] != candidate[k] for k in ('gpu_name', 'gpu_total_gib')):
        raise ValueError('The two runs used different GPU hardware')
    for package in ('torch', 'torchvision', 'bitsandbytes', 'qwen-vl-utils', 'av'):
        if baseline['versions'][package] != candidate['versions'][package]:
            raise ValueError(f'Non-Transformers dependency changed: {package}')
    scores = {name: evaluate(reference, p, allow_prediction_gaps=True) for name, p in proposals.items()}
    summaries = {name: metrics(score) for name, score in scores.items()}
    a, b = summaries['baseline'], summaries['qwen35']
    improvement = (b['four_technique_unanimous_match_seconds'] > a['four_technique_unanimous_match_seconds']
                   and b['hidden_any_action_credit_seconds'] <= a['hidden_any_action_credit_seconds']
                   and a['uncovered_clip_seconds'] == b['uncovered_clip_seconds'] == 0
                   and a['window_gap_seconds'] == b['window_gap_seconds'] == 0)
    resources = {name: {**{k: run['condition'][k] for k in
        ('generation_seconds_total', 'condition_wall_seconds', 'peak_allocated_gib', 'peak_reserved_gib')},
        'model_load_seconds': run['model_load_seconds'],
        'input_tokens_per_window': [w['input_tokens'] for w in run['condition']['windows']]}
        for name, run in runs.items()}
    return {'schema_version': 1, 'status': 'completed_provisional_model_comparison', 'training_approved': False,
            'generated_utc': datetime.now(timezone.utc).isoformat(), 'summary': summaries, 'resources': resources,
            'delta_qwen35_minus_baseline': {k: round(b[k] - a[k], 6) for k in a},
            'candidate_improvement_under_declared_rule': improvement, 'evaluations': scores,
            'versions': {name: run['versions'] for name, run in runs.items()},
            'caveats': ['Model, tokenizer, chat template, processor normalization and Transformers version may differ. This compares deployable configurations, rather than isolating weights alone.',
                        'Qwen3.5 thinking is explicitly disabled for this first comparison.',
                        'Sequential single runs: runtime differences are diagnostic and require repetition for reliable speed estimates.',
                        'One previously inspected development clip with approximate reviewer timestamps. Validate a separately reviewed performance before adoption.'],
            'improvement_rule': 'More unanimous correct seconds for dorsum, finger-back, thumb and fingertip rubbing; no increase in hidden action credit; complete clip coverage and zero per-window gaps in both runs. Inspect timing and conflicts separately.'}


def render(result):
    names = list(MODELS)
    lines = ['# WHO model comparison', '',
             'Qwen3-VL-32B-Instruct versus Qwen3.5-27B, both NF4/BF16, at 2 fps and 576 × 320. Overlaps remain separate; conflicting windows are not reconciled. Wetting/rinsing map to water contact for comparison only.', '',
             '| Metric | Qwen3-VL-32B | Qwen3.5-27B | Change |', '| --- | ---: | ---: | ---: |']
    for key, value in result['summary']['baseline'].items():
        lines.append(f'| {key.replace("_", " ")} | {value:.2f}s | {result["summary"]["qwen35"][key]:.2f}s | {result["delta_qwen35_minus_baseline"][key]:+.2f}s |')
    lines += ['', '| Technique | Reference | Baseline unanimous / any | Qwen3.5 unanimous / any |', '| --- | ---: | ---: | ---: |']
    for technique in ('rub_palms', *TECHNIQUES):
        a, b = [result['evaluations'][n]['per_reference_action'][technique] for n in names]
        lines.append(f'| {technique} | {a["reference_seconds"]:.2f}s | {a["unanimous_match_seconds"]:.2f} / {a["match_available_seconds"]:.2f}s | {b["unanimous_match_seconds"]:.2f} / {b["match_available_seconds"]:.2f}s |')
    lines += ['', '| Resource | Baseline | Qwen3.5 |', '| --- | ---: | ---: |']
    for key, unit in [('model_load_seconds', 's'), ('generation_seconds_total', 's'),
                      ('condition_wall_seconds', 's'), ('peak_allocated_gib', 'GiB'), ('peak_reserved_gib', 'GiB')]:
        lines.append(f'| {key.replace("_", " ")} | {result["resources"]["baseline"][key]:.2f} {unit} | {result["resources"]["qwen35"][key]:.2f} {unit} |')
    lines += ['', 'Candidate-improvement rule met: ' + str(result['candidate_improvement_under_declared_rule']), '',
              result['improvement_rule'], '', 'All outputs remain unapproved for training. Full interval comparisons, event timing, conflicts and hidden-hand diagnostics are in comparison.json.', '']
    lines += ['- ' + c for c in result['caveats']]
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Folder containing baseline/ and qwen35/')
    parser.add_argument('--reference', type=Path, default=ROOT / 'data/annotations/who-reviewer-return.json')
    parser.add_argument('--output-dir', type=Path, help='Separate destination when verifying a downloaded archive')
    args = parser.parse_args()
    root = args.run.expanduser().resolve()
    folders = {name: root / name for name in MODELS}
    runs = {name: json.loads((folder / 'run.json').read_text()) for name, folder in folders.items()}
    result = compare(json.loads(args.reference.read_text()), runs, folders)
    result['input_sha256'] = {'reference': sha256(args.reference), **{n: sha256(p / 'run.json') for n, p in folders.items()}}
    folder = args.output_dir.expanduser().resolve() if args.output_dir else root / 'comparison'
    folder.mkdir(parents=True, exist_ok=True)
    (folder / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
    (folder / 'report.md').write_text(render(result))
    print(render(result))
    print(f'Comparison saved to {folder}')


if __name__ == '__main__':
    main()
