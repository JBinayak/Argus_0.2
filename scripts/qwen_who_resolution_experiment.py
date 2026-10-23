#!/usr/bin/env python3
"""Paired WHO input-resolution experiment using Hopper's existing local model."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import time

from qwen_label_who_pilot import (CLIP_SECONDS, EXPECTED_SHA256, ORIGINAL_OFFSET,
                                  OBSERVATION_LABELS, map_segments, prepare, prompt_for)
from qwen_video_smoke_test import validate_response

CONDITIONS = {
    'baseline': {'frame_size': (576, 320), 'max_pixels': 192 * 32 * 32, 'max_input_tokens': 6000},
    'higher_resolution': {'frame_size': (1152, 640), 'max_pixels': 768 * 32 * 32, 'max_input_tokens': 24000},
}
MIN_PIXELS = 128 * 32 * 32
MAX_NEW_TOKENS = 1536


def sha256(path):
    with path.open('rb') as stream:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
        return hasher.hexdigest()


def prompt_hash(prompt):
    return hashlib.sha256(prompt.encode()).hexdigest()


def prepare_pair(video):
    caches, shared_windows = {}, None
    for name, settings in CONDITIONS.items():
        frames, windows = prepare(video, frame_size=settings['frame_size'])
        if shared_windows is not None and windows != shared_windows:
            raise ValueError('Conditions decoded different frames/timestamps or windows')
        shared_windows = windows
        caches[name] = frames
    return caches, shared_windows


def make_messages(frames, window, name):
    prompt = prompt_for(window['end'] - window['start'])
    return [{'role': 'user', 'content': [
        {'type': 'video', 'video': [frames[i] for i in window['indices']],
         'sample_fps': 2, 'min_pixels': MIN_PIXELS, 'max_pixels': CONDITIONS[name]['max_pixels']},
        {'type': 'text', 'text': prompt}]}]


def validate_processed(shape, grid, window, name):
    width, height = CONDITIONS[name]['frame_size']
    expected = [len(window['indices']), 3, height, width]
    expected_grid = [[len(window['indices']) // 2, height // 16, width // 16]]
    if list(shape) != expected or grid != expected_grid:
        raise ValueError(f'Preprocessor changed resolution/frame count: {list(shape)}, grid {grid}; '
                         f'expected {expected}, {expected_grid}')


def preprocess(processor, process_vision_info, frames, window, name):
    messages = make_messages(frames, window, name)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, items, kwargs = process_vision_info(
        messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
    if not items or len(items) != 1:
        raise ValueError('Expected one processed video per window')
    videos, _ = zip(*items)
    kwargs['do_sample_frames'] = False
    inputs = processor(text=[text], images=images, videos=list(videos),
                       video_metadata=[window['metadata']], do_resize=False,
                       return_tensors='pt', **kwargs)
    grid = inputs['video_grid_thw'].tolist()
    shape = list(videos[0].shape)
    validate_processed(shape, grid, window, name)
    tokens = inputs['input_ids'].shape[1]
    if tokens > CONDITIONS[name]['max_input_tokens']:
        raise ValueError(f'Unexpected input size for {name}: {tokens} tokens')
    return inputs, {'processed_video_shape': shape, 'video_grid_thw': grid,
                    'input_tokens': tokens, 'prompt': messages[0]['content'][1]['text'],
                    'prompt_sha256': prompt_hash(messages[0]['content'][1]['text'])}


def condition_proposals(report, condition, destination):
    return {'schema_version': 1, 'annotation_id': f'{destination.name}-{condition["name"]}',
            'review_type': 'unreviewed_resolution_experiment_predictions', 'training_approved': False,
            'clip_path': report['video'], 'clip_sha256': report['video_sha256'],
            'duration_seconds': CLIP_SECONDS, 'original_seconds_offset': ORIGINAL_OFFSET,
            'model_run': str(destination / condition['name']),
            'status': condition['status'],
            'windows': [{'window_id': i, 'start_seconds': w['start'], 'end_seconds': w['end'],
                         'structure_error': w.get('structure_error'),
                         'segments': [{'start_seconds': s['clip_start_seconds'],
                                       'end_seconds': s['clip_end_seconds'],
                                       'action': s['action'], 'side': s['side'],
                                       'visibility': s['visibility'], 'evidence': s['evidence'],
                                       'uncertainty': s['uncertainty']} for s in w.get('segments', [])]}
                        for i, w in enumerate(condition['windows'], 1)]}


def save(destination, report):
    # Write a replacement file first so interruption cannot leave truncated JSON.
    pending = destination / 'run.json.tmp'
    pending.write_text(json.dumps(report, indent=2) + '\n')
    pending.replace(destination / 'run.json')
    for condition in report['conditions']:
        path = destination / condition['name']
        path.mkdir(exist_ok=True)
        pending = path / 'proposals.json.tmp'
        pending.write_text(json.dumps(condition_proposals(report, condition, destination), indent=2) + '\n')
        pending.replace(path / 'proposals.json')


def finish_window(response, generated_tokens, window):
    segments, error = [], None
    try:
        parsed = validate_response(response, duration=window['end'] - window['start'], labels=OBSERVATION_LABELS)
        segments = map_segments(parsed['segments'], window['start'], window['end'])
    except (ValueError, KeyError, TypeError) as exc:
        error = str(exc)
    truncated = generated_tokens >= MAX_NEW_TOKENS
    if truncated:
        error = (error + '; ' if error else '') + 'Generation reached token limit; inspect raw response'
    return {'segments': segments, 'structure_error': error, 'token_limit_reached': truncated,
            'generated_tokens': generated_tokens}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'argus-qwen')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true', help='Verify sampling and both CPU frame caches without Qwen')
    mode.add_argument('--preprocess-only', action='store_true', help='Check processor shapes/tokens for both conditions without loading model weights')
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    video, model_path = root / 'pilot/01_who_handwash.mp4', root / 'models/Qwen3-VL-32B-Instruct'
    print('Verifying WHO trim and decoding each resolution directly from native frames...', flush=True)
    caches, windows = prepare_pair(video)
    plan = {'clip_sha256': EXPECTED_SHA256, 'conditions': CONDITIONS, 'windows': windows,
            'prompts_sha256': {str(w['end'] - w['start']): prompt_hash(prompt_for(w['end'] - w['start'])) for w in windows}}
    if args.prepare_only:
        print(json.dumps(plan, indent=2))
        return
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    if args.preprocess_only:
        for name in CONDITIONS:
            for window in windows:
                inputs, info = preprocess(processor, process_vision_info, caches[name], window, name)
                print(json.dumps({'condition': name, 'start': window['start'], 'end': window['end'],
                                  **{k: v for k, v in info.items() if k != 'prompt'}}), flush=True)
                del inputs
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; run this experiment in Hopper’s existing environment')
    parent = root / 'outputs'
    parent.mkdir(parents=True, exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix='who_resolution_', dir=parent))
    gpu = torch.cuda.get_device_properties(0)
    report = {'schema_version': 1, 'status': 'loading_model', 'training_approved': False,
              'experiment': 'who_resolution_v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'video': str(video), 'video_sha256': EXPECTED_SHA256,
              'model': str(model_path), 'model_config_sha256': sha256(model_path / 'config.json'),
              'gpu_name': gpu.name, 'gpu_total_gib': gpu.total_memory / 2**30,
              'versions': {name: importlib.metadata.version(name) for name in
                           ('torch', 'torchvision', 'transformers', 'bitsandbytes', 'qwen-vl-utils', 'av')},
              'controls': {'fps': 2, 'min_pixels_per_frame': MIN_PIXELS, 'window_plan': windows,
                           'prompt_sha256_by_duration': plan['prompts_sha256'],
                           'quantization': 'NF4 double quantization, BF16 compute',
                           'dtype': 'bfloat16', 'device_map': {'': 0}, 'attention': 'sdpa',
                           'generation': {'max_new_tokens': MAX_NEW_TOKENS, 'do_sample': False},
                           'same_model_instance': True, 'conditions_order': list(CONDITIONS),
                           'original_seconds_offset': ORIGINAL_OFFSET},
              'source_files_sha256': {name: sha256(Path(__file__).with_name(name)) for name in
                                      ('qwen_who_resolution_experiment.py', 'qwen_label_who_pilot.py', 'qwen_video_smoke_test.py')},
              'conditions': []}
    save(destination, report)
    print(f'Results: {destination}', flush=True)
    current = None
    try:
        torch.cuda.synchronize()
        began = time.monotonic()
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            str(model_path), local_files_only=True, device_map={'': 0}, dtype=torch.bfloat16,
            attn_implementation='sdpa', quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)).eval()
        torch.cuda.synchronize()
        report['model_load_seconds'] = time.monotonic() - began
        report['status'] = 'running'
        for name, settings in CONDITIONS.items():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            current = {'name': name, 'status': 'running', 'settings': settings,
                       'windows': [], 'generation_seconds_total': 0}
            report['conditions'].append(current)
            save(destination, report)
            began_condition = time.monotonic()
            for number, window in enumerate(windows, 1):
                row = {**window, 'status': 'preprocessing', 'segments': [], 'structure_error': None}
                current['windows'].append(row)
                save(destination, report)
                inputs, info = preprocess(processor, process_vision_info, caches[name], window, name)
                row.update(info)
                row['status'] = 'generating'
                save(destination, report)
                print(f'{name} {number}/{len(windows)}: clip {window["start"]}–{window["end"]}; '
                      f'{info["processed_video_shape"]}; {info["input_tokens"]} input tokens', flush=True)
                inputs = inputs.to('cuda')
                torch.cuda.synchronize()
                began = time.monotonic()
                with torch.inference_mode():
                    output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
                torch.cuda.synchronize()
                elapsed = time.monotonic() - began
                generated = output.shape[1] - info['input_tokens']
                response = processor.decode(output[0, info['input_tokens']:], skip_special_tokens=True)
                raw_path = destination / name / f'window_{number:02d}_response.txt'
                raw_path.write_text(response + '\n')
                row.update(finish_window(response, generated, window))
                row.update({'status': 'completed', 'generation_seconds': elapsed,
                            'raw_response': response, 'raw_response_path': str(raw_path),
                            'peak_allocated_gib_so_far': torch.cuda.max_memory_allocated() / 2**30,
                            'peak_reserved_gib_so_far': torch.cuda.max_memory_reserved() / 2**30})
                current['generation_seconds_total'] += elapsed
                save(destination, report)
                if row['structure_error']:
                    print(f'  REVIEW REQUIRED: {row["structure_error"]}', flush=True)
                for segment in row['segments']:
                    print(f'  {segment["clip_start_seconds"]:.2f}–{segment["clip_end_seconds"]:.2f}: '
                          f'{segment["action"]} | {segment["side"]} | {segment["visibility"]}', flush=True)
                del inputs, output
            current['condition_wall_seconds'] = time.monotonic() - began_condition
            current['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
            current['peak_reserved_gib'] = torch.cuda.max_memory_reserved() / 2**30
            failures = sum(w['structure_error'] is not None for w in current['windows'])
            current['status'] = 'completed_with_structure_errors' if failures else 'completed_unreviewed'
            current['structure_error_count'] = failures
            save(destination, report)
        report['status'] = ('completed_unreviewed' if all(c['structure_error_count'] == 0 for c in report['conditions'])
                            else 'completed_with_structure_errors')
        save(destination, report)
    except (Exception, KeyboardInterrupt) as exc:
        report['status'] = 'failed'
        report['failure'] = {'type': type(exc).__name__, 'message': str(exc)}
        if current is not None:
            current['status'] = 'failed'
            current['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
            current['peak_reserved_gib'] = torch.cuda.max_memory_reserved() / 2**30
        save(destination, report)
        print(f'Experiment stopped; diagnostic outputs retained at {destination}', flush=True)
        raise
    print(f'Finished. All outputs require review. Results: {destination}', flush=True)
    for condition in report['conditions']:
        print(f'{condition["name"]}: {condition["generation_seconds_total"]:.1f}s generation; '
              f'{condition["peak_allocated_gib"]:.1f} GiB peak allocated; '
              f'{condition["structure_error_count"]} structure errors', flush=True)


if __name__ == '__main__':
    main()
