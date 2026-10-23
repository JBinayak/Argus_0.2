#!/usr/bin/env python3
"""Offline verification of frozen v2 results; does not replay the 8B model."""
import argparse
import ast
from datetime import datetime
import json
import math
from pathlib import Path
import re
import zipfile

from qwen8b_v2_common import PLAN, child, sha256, verify_packet, write_json
from score_qwen8b_v2 import score


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def verify_manifest(folder):
    manifest = read(folder/'result-manifest.json')
    actual = {p.relative_to(folder).as_posix() for p in folder.rglob('*')
              if p.is_file() and p != folder/'result-manifest.json'}
    require(actual == set(manifest['files_sha256']), 'Missing or unexpected result file')
    for name, expected in manifest['files_sha256'].items():
        require(sha256(child(folder, name)) == expected, 'Result checksum differs: '+name)
    return {'files_verified': len(actual), 'manifest_sha256': sha256(folder/'result-manifest.json')}


def verify_adapter(folder, model_record):
    import numpy as np
    from safetensors import safe_open
    config = read(folder/'adapter_config.json')
    expected = {'r': PLAN['lora_rank'], 'lora_alpha': PLAN['lora_alpha'],
                'lora_dropout': PLAN['lora_dropout'], 'target_modules': PLAN['target_modules'],
                'bias': 'none', 'peft_type': 'LORA', 'task_type': 'CAUSAL_LM', 'modules_to_save': None}
    require(all(config.get(k) == v for k, v in expected.items()), 'Adapter controls differ')
    require(Path(config['base_model_name_or_path']).name == PLAN['model_revision'], 'Adapter base revision differs')
    expected_names = {n.replace('.default.', '.') for n in model_record['trainable_names']}
    shapes = {}; total = 0
    with safe_open(folder/'adapter_model.safetensors', framework='np') as tensors:
        require(set(tensors.keys()) == expected_names, 'Saved adapter tensors differ from trainable parameter names')
        for name in tensors.keys():
            value = tensors.get_tensor(name)
            require('.language_model.' in name and '.lora_' in name and '.visual.' not in name,
                    'Unexpected saved parameter')
            require(np.isfinite(value).all(), 'Non-finite adapter weights')
            require(value.ndim == 2 and PLAN['lora_rank'] in value.shape, 'Unexpected adapter rank')
            total += value.size; shapes[name] = list(value.shape)
    require(total == model_record['trainable_parameters'], 'Adapter parameter count differs')
    return {'sha256': sha256(folder/'adapter_model.safetensors'), 'parameters': total,
            'tensors': len(shapes), 'all_finite': True, 'shapes': shapes}


def verify(run, data_root, packet, preparation, terminal_review=None):
    data = verify_packet(data_root, pixels=True)
    require(sha256(packet) == preparation['archive_sha256'], 'Original launch archive differs')
    prefix = 'argus-qwen8b-v2/'
    with zipfile.ZipFile(packet) as z:
        import hashlib
        packet_sha = hashlib.sha256(z.read(prefix+'packet-manifest.json')).hexdigest()
        frozen_plan = json.loads(z.read(prefix+'experiment-plan.json'))
        plan_sha = hashlib.sha256(z.read(prefix+'experiment-plan.json')).hexdigest()
    require(frozen_plan == PLAN, 'Verifier plan differs from frozen launch')
    require(plan_sha == preparation['plan_sha256'], 'Frozen plan checksum differs')
    require(packet_sha == preparation['packet_manifest_sha256'], 'Launch manifest differs')
    require(sha256(data_root/'manifest.json') == preparation['data_manifest_sha256'], 'Prepared inputs differ')
    manifests = {stage: verify_manifest(run/stage) for stage in ['smoke', 'training']}
    stages = {stage: read(run/stage/'run.json') for stage in ['smoke', 'training']}
    smoke = stages['smoke']; training = stages['training']
    for stage, record in stages.items():
        require(record['status'] == 'completed' and record['command'] == ('train' if stage == 'training' else stage),
                'Stage not completed')
        require(record['reserved_test_accessed'] is False, 'Unexpected reserved-test access flag')
        runtime = record['runtime']
        require(runtime['packet_manifest_sha256'] == packet_sha, 'Runtime launch packet differs')
        require(runtime['data_manifest_sha256'] == sha256(data_root/'manifest.json'), 'Runtime data differs')
        require(runtime['plan_sha256'] == preparation['plan_sha256'], 'Runtime plan differs')
        require(runtime['versions'] == {'torch':'2.11.0+cu128','torchvision':'0.26.0+cu128',
                'transformers':'4.57.6','peft':'0.17.1','bitsandbytes':'0.50.2',
                'accelerate':'1.11.0','numpy':'2.2.6','Pillow':'11.3.0'}, 'Runtime versions differ')
        require(runtime['cuda'] == '12.8' and runtime['gpu'] == 'NVIDIA GeForce RTX 5090',
                'GPU/CUDA runtime differs')
        require(runtime['free_gpu_bytes'] >= 20*1024**3, 'Free memory preflight differs')
        require(record['peak_reserved_bytes'] >= record['peak_allocated_bytes'] > 0, 'Invalid memory measurements')
    require(smoke['runtime'] == training['runtime'], 'Smoke/training runtime differs')
    smoke_result = smoke['result']
    require(smoke_result['passed'] is True, 'GPU smoke did not pass')
    require(math.isfinite(smoke_result['saved_loss']) and math.isclose(smoke_result['saved_loss'],
            smoke_result['reloaded_loss'], rel_tol=1e-5, abs_tol=1e-5), 'Smoke saved/reloaded loss mismatch')
    stress = next(r for r in data['segments'] if r['id'] == smoke_result['stress_clip'])
    require(stress['split'] == 'train_development', 'Smoke used evaluation data')
    require(datetime.fromisoformat(smoke['completed_utc']) < datetime.fromisoformat(training['started_utc']),
            'Training started before smoke completed')
    models = {stage: read(run/stage/'model.json') for stage in stages}
    require(models['smoke'] == models['training'], 'Smoke and training base/parameter records differ')
    model = models['training']
    require(model['model_revision'] == PLAN['model_revision'] and len(model['weights_sha256']) == 4,
            'Unexpected base revision/shard records')
    require(model['trainable_parameters'] == 21823488, 'Unexpected 8B trainable parameter count')
    require(len(model['trainable_names']) == len(set(model['trainable_names'])), 'Duplicate trainable names')
    adapters = {'smoke': verify_adapter(run/'smoke/smoke-adapter', model)}
    for epoch in range(1, PLAN['epochs']+1):
        adapters[f'epoch-{epoch:02d}'] = verify_adapter(run/'training'/f'epoch-{epoch:02d}', model)
    adapters['selected'] = verify_adapter(run/'training/selected-adapter', model)
    selection = read(run/'training/selection.json')
    require(training['result'] == selection, 'Training result/selection differs')
    require(selection['reserved_test_accessed'] is False, 'Selection test-access flag differs')
    require(selection['optimizer_updates'] == PLAN['epochs'] * math.ceil(PLAN['expected_counts']['train_development']/PLAN['gradient_accumulation']),
            'Optimizer update count differs')
    history = read(run/'training/history.json')
    require(selection['base_validation_loss'] == history[0]['validation_loss'], 'Base loss/history differs')
    require(adapters['selected']['sha256'] == adapters[f"epoch-{selection['selected_epoch']:02d}"]['sha256'],
            'Selected adapter is not the selected epoch')
    require(len({adapters[f'epoch-{i:02d}']['sha256'] for i in range(1,PLAN['epochs']+1)}) == PLAN['epochs'], 'Epoch adapters did not change')
    metrics = score(data_root, run/'training')
    require(metrics == read(run/'training/metrics.json'), 'Stored metrics differ from local recomputation')
    require(metrics == read(run/'rescored-metrics.json'), 'Hopper rescored metrics differ')
    # Logs are outside the stage manifests: bind their printed predictions and epoch summaries separately.
    logs = {name: sha256(run/name) for name in ['smoke.log', 'training.log', 'rescored-metrics.json']}
    lines = (run/'training.log').read_text().splitlines()
    printed = [{'id': m[1], 'raw_response': ast.literal_eval(m[2])} for line in lines
               if (m := re.fullmatch(r'PREDICTED (\S+) (.+)', line))]
    saved = read(run/'training/base-predictions.json') + read(run/'training/selected-predictions.json')
    require(printed == [{k:r[k] for k in ['id','raw_response']} for r in saved], 'Log/saved predictions differ')
    epochs = [(int(m[1]), float(m[2]), int(m[3])) for line in lines
              if (m := re.fullmatch(r'EPOCH (\d+) validation_loss (\S+) selected (\d+)', line))]
    require(epochs == [(r['epoch'], r['validation_loss'], r['epoch']) for r in history[1:]],
            'Log/history summaries differ for this run')
    updates = [(int(m[1]),int(m[2]),float(m[3]),float(m[4])) for line in lines
               if (m := re.fullmatch(r'UPDATE (\d+) (\d+) mean_loss (\S+) grad_norm (\S+)',line))]
    per_epoch = math.ceil(PLAN['expected_counts']['train_development']/PLAN['gradient_accumulation'])
    require([(e,u) for e,u,_,_ in updates] == [(e,(e-1)*per_epoch+i)
            for e in range(1,PLAN['epochs']+1) for i in range(1,per_epoch+1)], 'Log update sequence differs')
    require(all(math.isfinite(loss) and math.isfinite(norm) and norm>=0 for _,_,loss,norm in updates),
            'Invalid logged loss/gradient norm')
    if terminal_review:
        previous = read(terminal_review)
        for key in ['base', 'selected', 'majority', 'acceptance', 'base_by_source_episode', 'selected_by_source_episode']:
            require(metrics[key] == previous[key], 'Saved results differ from provisional terminal review')
        for cohort in ['original_19','added_38']:
            for key in ['base','selected','majority']:
                require(metrics['cohorts'][cohort][key] == previous['cohorts'][cohort][key],
                        'Cohort scores differ from provisional terminal review')
        for stage in ['base','selected']:
            predictions = read(run/f'training/{stage}-predictions.json')
            require([{k:r[k] for k in ['id','raw_response']} for r in predictions]
                    == previous[f'printed_{stage}_predictions'], 'Terminal/saved prediction IDs or labels differ')
    elapsed = (datetime.fromisoformat(training['completed_utc']) - datetime.fromisoformat(training['started_utc'])).total_seconds()
    report = {'experiment': PLAN['experiment'], 'run': 'run-001', 'status': 'artifacts_and_scores_verified',
              'manifests': manifests, 'root_file_sha256': logs, 'packet_manifest_sha256': packet_sha,
              'data_manifest_sha256': sha256(data_root/'manifest.json'),
              'model_revision': model['model_revision'], 'trainer_recorded_base_weight_hashes': model['weights_sha256'],
              'adapters': {k:{f:v for f,v in a.items() if f!='shapes'} for k,a in adapters.items()},
              'selection': selection, 'history': history, 'metrics': metrics,
              'runtime': training['runtime'], 'training_elapsed_seconds': elapsed,
              'training_peak_allocated_gib': training['peak_allocated_bytes']/1024**3,
              'training_peak_reserved_gib': training['peak_reserved_bytes']/1024**3,
              'smoke_saved_loss': smoke_result['saved_loss'], 'smoke_reloaded_loss': smoke_result['reloaded_loss'],
              'reserved_test_access_during_verification': False,
              'scope': 'Local hashes, finite adapter tensors, recorded controls/selection, logs and scores verified. Full pretrained 8B weights were not downloaded or rehashed locally; model inference and smoke parity were not independently replayed.'}
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True); p.add_argument('--data', type=Path, required=True)
    p.add_argument('--packet', type=Path, required=True); p.add_argument('--preparation', type=Path, required=True)
    p.add_argument('--terminal-review', type=Path); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    report = verify(a.run, a.data, a.packet, read(a.preparation), a.terminal_review)
    write_json(a.output, report)
    print(json.dumps({'status': report['status'], 'selected_epoch': report['selection']['selected_epoch'],
                     'correct': report['metrics']['selected']['correct'],
                     'gate_passed': report['metrics']['acceptance']['passed'],
                     'peak_reserved_gib': report['training_peak_reserved_gib'], 'report': str(a.output)}, indent=2))
