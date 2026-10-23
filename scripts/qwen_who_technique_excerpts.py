#!/usr/bin/env python3
"""Classify fixed WHO excerpts with the existing Qwen3-VL baseline on Hopper."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from qwen_label_who_pilot import EXPECTED_SHA256, OBSERVATION_LABELS, prepare, prompt_for
from qwen_who_resolution_experiment import MIN_PIXELS, MAX_NEW_TOKENS, sha256, prompt_hash, validate_processed

ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT / 'data/experiments/who-technique-excerpts-v1.json'
MODEL_NAME = 'Qwen3-VL-32B-Instruct'
MODEL_CONFIG_SHA256 = 'd2dd0c60d01b9e195d9447c52da61c7302d28828524914c044d9c6e1b81d0427'
BASELINE_VERSIONS = {'torch': '2.11.0+cu128', 'torchvision': '0.26.0+cu128',
                     'transformers': '4.57.6', 'bitsandbytes': '0.50.2',
                     'qwen-vl-utils': '0.0.14', 'av': '18.1.0'}


def load_plan(path=PLAN_PATH):
    plan = json.loads(path.read_text())
    if plan.get('experiment') != 'who_technique_excerpts_v1' or plan.get('clip_sha256') != EXPECTED_SHA256:
        raise ValueError('Wrong experiment or source video')
    ids = set()
    for row in plan['excerpts']:
        if set(row) != {'id', 'start', 'end'} or row['id'] in ids:
            raise ValueError('Invalid excerpt ID or unexpected fields in inference plan')
        ids.add(row['id'])
        a, b = row['start'], row['end']
        if any(type(t) is not int for t in (a, b)) or not 0 <= a < b <= 71:
            raise ValueError('Excerpts require whole-second bounds within the WHO trim')
    if len(ids) != 9:
        raise ValueError('Expected nine fixed excerpts')
    return plan


def classification_prompt():
    # Preserve the complete existing vocabulary and definitions, not an expected sequence.
    definitions = prompt_for(3).split('Definitions (not an expected sequence):\n', 1)[1]
    return f'''Classify only the visible action in this short video excerpt. Observations are
sampled at about 2 fps. Do not find timestamps or reconstruct a procedure sequence.
Ignore captions. Do not infer unseen actions from soap foam, context, or order.
Choose exactly one action. If relevant hands or discriminating contact/motion are
hidden or ambiguous, use insufficient_visibility. Use other_action for a visible
action outside the defined techniques. Do not treat hidden hands as idle.
Return JSON only with exactly these fields:
{{"action": "one allowed label", "visibility": "clear, partial, or insufficient",
 "evidence": "brief visible contact/motion supporting the choice",
 "uncertainty": "brief, or empty"}}
Allowed action values: {', '.join(sorted(OBSERVATION_LABELS))}.
Visibility insufficient must pair with action insufficient_visibility, and vice versa.
Definitions (not an expected sequence):
{definitions}'''


def controls():
    return {'model_name': MODEL_NAME, 'frame_size': [576, 320], 'fps': 2,
            'min_pixels_per_frame': MIN_PIXELS, 'max_pixels_per_frame': 192 * 32 * 32,
            'max_input_tokens': 6000, 'quantization': 'NF4 double quantization, BF16 compute',
            'dtype': 'bfloat16', 'device_map': {'': 0}, 'attention': 'sdpa',
            'generation': {'max_new_tokens': MAX_NEW_TOKENS, 'do_sample': False},
            'original_seconds_offset': 10, 'prompt_sha256': prompt_hash(classification_prompt()),
            'task': 'one action per excerpt; no boundary discovery'}


def excerpt_windows(windows, plan):
    samples = {}
    for window in windows:
        for index, second in zip(window['indices'], window['sampled_clip_seconds']):
            if index in samples and samples[index] != second:
                raise ValueError('Inconsistent source-frame mapping')
            samples[index] = second
    result = []
    for excerpt in plan['excerpts']:
        start, end = excerpt['start'], excerpt['end']
        indices = sorted(i for i, t in samples.items() if start <= t < end)
        seconds = [samples[i] for i in indices]
        native = [round(t * 25) for t in seconds]
        if (len(indices) != 2 * (end - start) or any(
                not math.isclose(t, math.ceil((start + j / 2) * 25) / 25, abs_tol=1e-6)
                for j, t in enumerate(seconds))):
            raise ValueError('Excerpt does not retain the baseline native sampling cadence')
        result.append({**excerpt, 'indices': indices, 'sampled_clip_seconds': seconds,
                       'metadata': {'fps': 25.0, 'frames_indices': [n - start * 25 for n in native],
                                    'total_num_frames': (end - start) * 25, 'video_backend': 'pyav'}})
    return result


def make_messages(frames, window):
    return [{'role': 'user', 'content': [
        {'type': 'video', 'video': [frames[i] for i in window['indices']], 'sample_fps': 2,
         'min_pixels': MIN_PIXELS, 'max_pixels': 192 * 32 * 32},
        {'type': 'text', 'text': classification_prompt()}]}]


def preprocess(processor, vision, frames, window):
    messages = make_messages(frames, window)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, items, kwargs = vision(messages, image_patch_size=16,
                                   return_video_kwargs=True, return_video_metadata=True)
    if not items or len(items) != 1:
        raise ValueError('Expected one video excerpt')
    videos, _ = zip(*items)
    kwargs['do_sample_frames'] = False
    inputs = processor(text=[text], images=images, videos=list(videos),
                       video_metadata=[window['metadata']], do_resize=False,
                       return_tensors='pt', **kwargs)
    shape, grid = list(videos[0].shape), inputs['video_grid_thw'].tolist()
    validate_processed(shape, grid, window, 'baseline')
    tokens = inputs['input_ids'].shape[1]
    if tokens > controls()['max_input_tokens']:
        raise ValueError('Unexpectedly large excerpt input')
    return inputs, {'processed_video_shape': shape, 'video_grid_thw': grid, 'input_tokens': tokens,
                    'prompt': classification_prompt(), 'prompt_sha256': prompt_hash(classification_prompt())}


def validate_classification(response):
    text = response.strip()
    if text.startswith('```') and text.endswith('```'):
        text = '\n'.join(text.splitlines()[1:-1])
    data = json.loads(text)
    if not isinstance(data, dict) or set(data) != {'action', 'visibility', 'evidence', 'uncertainty'}:
        raise ValueError('Expected exactly one action, visibility, evidence and uncertainty')
    if data['action'] not in OBSERVATION_LABELS or data['visibility'] not in ('clear', 'partial', 'insufficient'):
        raise ValueError('Unknown action or visibility')
    if (data['action'] == 'insufficient_visibility') != (data['visibility'] == 'insufficient'):
        raise ValueError('Inconsistent abstention and visibility')
    if any(not isinstance(data[k], str) for k in ('evidence', 'uncertainty')) or not data['evidence'].strip():
        raise ValueError('Evidence must be nonempty text and uncertainty must be text')
    return data


def finish_response(response, tokens):
    prediction, error = None, None
    try:
        prediction = validate_classification(response)
    except (ValueError, TypeError, KeyError) as exc:
        error = str(exc)
    truncated = tokens >= MAX_NEW_TOKENS
    if truncated:
        error = (error + '; ' if error else '') + 'Generation reached token limit'
    return {'prediction': prediction, 'structure_error': error, 'token_limit_reached': truncated}


def save(destination, report):
    pending = destination / 'run.json.tmp'
    pending.write_text(json.dumps(report, indent=2) + '\n')
    pending.replace(destination / 'run.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'argus-qwen')
    parser.add_argument('--evaluate', action='store_true', help='Run the separate evaluator after inference completes')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only', action='store_true')
    modes.add_argument('--preprocess-only', action='store_true')
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    video, model_path = root / 'pilot/01_who_handwash.mp4', root / 'models'/MODEL_NAME
    plan = load_plan()
    frames, source_windows = prepare(video)
    windows = excerpt_windows(source_windows, plan)
    if args.prepare_only:
        print(json.dumps({'controls': controls(), 'excerpts': windows}, indent=2))
        return
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    versions = {name: importlib.metadata.version(name) for name in BASELINE_VERSIONS}
    if versions != BASELINE_VERSIONS or sha256(model_path/'config.json') != MODEL_CONFIG_SHA256:
        raise ValueError('Baseline packages or model config changed; use the original .venv and model')
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    if args.preprocess_only:
        for window in windows:
            inputs, info = preprocess(processor, process_vision_info, frames, window)
            print(json.dumps({'id': window['id'], **{k: v for k, v in info.items() if k != 'prompt'}}), flush=True)
            del inputs
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Run inference in Hopper’s existing CUDA environment')
    parent = root / 'outputs'
    parent.mkdir(parents=True, exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix='who_technique_excerpts_', dir=parent))
    gpu = torch.cuda.get_device_properties(0)
    report = {'schema_version': 1, 'experiment': plan['experiment'], 'status': 'loading_model',
              'training_approved': False, 'created_utc': datetime.now(timezone.utc).isoformat(),
              'video': str(video), 'video_sha256': EXPECTED_SHA256, 'model': str(model_path),
              'model_config_sha256': sha256(model_path/'config.json'), 'gpu_name': gpu.name,
              'gpu_total_gib': gpu.total_memory / 2**30, 'controls': controls(), 'plan': plan,
              'plan_sha256': sha256(PLAN_PATH), 'excerpts': [],
              'versions': versions,
              'source_files_sha256': {n: sha256(Path(__file__).with_name(n)) for n in
                  ('qwen_who_technique_excerpts.py', 'qwen_who_resolution_experiment.py',
                   'qwen_label_who_pilot.py', 'qwen_video_smoke_test.py')}}
    save(destination, report)
    print(f'Results: {destination}', flush=True)
    try:
        torch.cuda.synchronize()
        began = time.monotonic()
        model = Qwen3VLForConditionalGeneration.from_pretrained(str(model_path), local_files_only=True,
            device_map={'': 0}, dtype=torch.bfloat16, attn_implementation='sdpa',
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)).eval()
        torch.cuda.synchronize()
        report['model_load_seconds'] = time.monotonic() - began
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        report['status'] = 'running'
        for window in windows:
            row = {**window, 'status': 'preprocessing'}
            report['excerpts'].append(row)
            save(destination, report)
            inputs, info = preprocess(processor, process_vision_info, frames, window)
            row.update(info)
            row['status'] = 'generating'
            save(destination, report)
            inputs = inputs.to('cuda')
            torch.cuda.synchronize()
            began = time.monotonic()
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - began
            tokens = output.shape[1] - info['input_tokens']
            response = processor.decode(output[0, info['input_tokens']:], skip_special_tokens=True)
            raw_path = destination / f'{window["id"]}_response.txt'
            raw_path.write_text(response + '\n')
            row.update(finish_response(response, tokens))
            row.update({'status': 'completed', 'raw_response': response,
                        'raw_response_path': str(raw_path), 'raw_response_sha256': sha256(raw_path),
                        'generated_tokens': tokens, 'generation_seconds': elapsed})
            save(destination, report)
            print(f'{window["id"]}: {row["prediction"]}; error={row["structure_error"]}', flush=True)
            del inputs, output
        report.update({'status': 'completed_with_structure_errors' if any(
            r['structure_error'] for r in report['excerpts']) else 'completed_unreviewed',
            'generation_seconds_total': sum(r['generation_seconds'] for r in report['excerpts']),
            'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
            'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30})
        save(destination, report)
    except (Exception, KeyboardInterrupt) as exc:
        report['status'] = 'failed'
        report['failure'] = {'type': type(exc).__name__, 'message': str(exc)}
        save(destination, report)
        print(f'Failure retained at {destination}', flush=True)
        raise
    print(f'Finished: {destination}. Predictions require review.', flush=True)
    if args.evaluate:
        subprocess.run([sys.executable, str(Path(__file__).with_name('evaluate_who_technique_excerpts.py')),
                        '--run', str(destination)], check=True)


if __name__ == '__main__':
    main()
