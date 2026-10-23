#!/usr/bin/env python3
"""Paired 2/8 fps WHO excerpt diagnostic in Hopper's frozen baseline environment."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from qwen_who_technique_excerpts import (
    ROOT, PLAN_PATH, load_plan, classification_prompt, controls, finish_response,
    MODEL_NAME, MODEL_CONFIG_SHA256, BASELINE_VERSIONS, save)
from qwen_label_who_pilot import EXPECTED_SHA256
from qwen_who_resolution_experiment import sha256, prompt_hash, validate_processed, MAX_NEW_TOKENS

EXPERIMENT = 'who_sampling_experiment_v1'
CONDITIONS = {'baseline_2fps': 2, 'denser_8fps': 8}
SOURCES = ('qwen_who_sampling_experiment.py', 'qwen_who_technique_excerpts.py',
           'qwen_who_resolution_experiment.py', 'qwen_label_who_pilot.py',
           'qwen_video_smoke_test.py')


def sampling_prompt(fps):
    if fps not in CONDITIONS.values():
        raise ValueError('Only the paired 2 fps and 8 fps conditions are supported')
    return classification_prompt().replace('sampled at about 2 fps.', f'sampled at about {fps} fps.')


def sampling_controls(fps):
    return {**controls(), 'fps': fps, 'prompt_sha256': prompt_hash(sampling_prompt(fps))}


def sample_plan(plan, fps):
    sampling_prompt(fps)
    result = []
    for excerpt in plan['excerpts']:
        start, end = excerpt['start'], excerpt['end']
        indices = list(range(start * fps, end * fps))
        native = [math.ceil(i * 25 / fps) for i in indices]
        result.append({**excerpt, 'indices': indices, 'native_frame_indices': native,
            'sampled_clip_seconds': [i / 25 for i in native],
            'metadata': {'fps': 25.0, 'frames_indices': [i - start * 25 for i in native],
                         'total_num_frames': (end - start) * 25, 'video_backend': 'pyav'}})
    return result


def schedule(plan):
    # Alternate which cadence goes first; both conditions retain the fixed excerpt order.
    names = list(CONDITIONS)
    return [{'id': row['id'], 'condition': name}
            for i, row in enumerate(plan['excerpts'])
            for name in (names if i % 2 == 0 else names[::-1])]


def prepare_pair(video, plan):
    import av
    if sha256(video) != EXPECTED_SHA256:
        raise ValueError('Expected the verified WHO trim')
    windows = {name: sample_plan(plan, fps) for name, fps in CONDITIONS.items()}
    required = {i for rows in windows.values() for row in rows for i in row['native_frame_indices']}
    frames = {}
    with av.open(str(video)) as container:
        if not container.streams.video:
            raise ValueError('Missing video stream')
        stream = container.streams.video[0]
        if float(stream.average_rate or 0) != 25:
            raise ValueError('Expected the verified 25 fps CFR source')
        origin = None
        for index, frame in enumerate(container.decode(stream)):
            if frame.time is None:
                raise ValueError('Missing native timestamp')
            if origin is None:
                origin = frame.time
            if not math.isclose(frame.time - origin, index / 25, abs_tol=0.001):
                raise ValueError('Native timestamps are not the expected CFR cadence')
            if index in required:
                # Decode only the required images, resizing directly from the native source.
                frames[index] = frame.to_image().resize((576, 320))
            if index >= max(required):
                break
    if set(frames) != required:
        raise ValueError('Not all requested native frames decoded')
    hashes = {i: hashlib.sha256(image.tobytes()).hexdigest() for i, image in frames.items()}
    for rows in windows.values():
        for row in rows:
            row['frame_rgb_sha256'] = [hashes[i] for i in row['native_frame_indices']]
    return frames, windows


def make_messages(frames, window, fps):
    c = sampling_controls(fps)
    return [{'role': 'user', 'content': [
        {'type': 'video', 'video': [frames[i] for i in window['native_frame_indices']],
         'sample_fps': fps, 'min_pixels': c['min_pixels_per_frame'],
         'max_pixels': c['max_pixels_per_frame']},
        {'type': 'text', 'text': sampling_prompt(fps)}]}]


def preprocess(processor, vision, frames, window, fps):
    messages = make_messages(frames, window, fps)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, items, kwargs = vision(messages, image_patch_size=16,
                                   return_video_kwargs=True, return_video_metadata=True)
    if not items or len(items) != 1:
        raise ValueError('Expected one video excerpt')
    videos, _ = zip(*items)
    kwargs['do_sample_frames'] = False
    inputs = processor(text=[text], images=images, videos=list(videos),
        video_metadata=[window['metadata']], do_resize=False, return_tensors='pt', **kwargs)
    shape, grid = list(videos[0].shape), inputs['video_grid_thw'].tolist()
    validate_processed(shape, grid, window, 'baseline')
    tokens = inputs['input_ids'].shape[1]
    if not 0 < tokens <= sampling_controls(fps)['max_input_tokens']:
        raise ValueError('Unexpected input-token count; no automatic fallback')
    return inputs, {'processed_video_shape': shape, 'video_grid_thw': grid, 'input_tokens': tokens,
                    'prompt': sampling_prompt(fps), 'prompt_sha256': prompt_hash(sampling_prompt(fps))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'argus-qwen')
    parser.add_argument('--video', type=Path, help='Local override for CPU preparation only')
    parser.add_argument('--evaluate', action='store_true')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--preprocess-only', action='store_true')
    args = parser.parse_args()
    if args.video and not args.prepare_only:
        parser.error('--video is only supported with --prepare-only')
    root = args.root.expanduser().resolve()
    video = args.video.expanduser().resolve() if args.video else root / 'pilot/01_who_handwash.mp4'
    model_path = root / 'models' / MODEL_NAME
    plan = load_plan()
    began = time.monotonic()
    frames, windows = prepare_pair(video, plan)
    decode_seconds = time.monotonic() - began
    if args.prepare_only:
        print(json.dumps({'experiment': EXPERIMENT, 'training_approved': False,
            'video_sha256': EXPECTED_SHA256, 'plan_sha256': sha256(PLAN_PATH),
            'decode_seconds': decode_seconds, 'execution_schedule': schedule(plan),
            'conditions': {name: {'controls': sampling_controls(fps), 'excerpts': windows[name]}
                           for name, fps in CONDITIONS.items()}}, indent=2))
        return
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    versions = {name: importlib.metadata.version(name) for name in BASELINE_VERSIONS}
    if versions != BASELINE_VERSIONS or sha256(model_path/'config.json') != MODEL_CONFIG_SHA256:
        raise ValueError('Use the frozen original .venv and Qwen3-VL model')
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    if args.preprocess_only:
        for name, fps in CONDITIONS.items():
            for window in windows[name]:
                inputs, info = preprocess(processor, process_vision_info, frames, window, fps)
                print(json.dumps({'condition': name, 'id': window['id'],
                                 **{k: v for k, v in info.items() if k != 'prompt'}}), flush=True)
                del inputs
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Run inference in Hopper’s existing CUDA environment')
    parent = root/'outputs'
    parent.mkdir(parents=True, exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix='who_sampling_', dir=parent))
    gpu = torch.cuda.get_device_properties(0)
    report = {'schema_version': 1, 'experiment': EXPERIMENT, 'status': 'loading_model',
        'training_approved': False, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'video': str(video), 'video_sha256': EXPECTED_SHA256, 'model': str(model_path),
        'model_config_sha256': MODEL_CONFIG_SHA256, 'versions': versions,
        'gpu_name': gpu.name, 'gpu_total_gib': gpu.total_memory / 2**30,
        'plan': plan, 'plan_sha256': sha256(PLAN_PATH), 'decode_seconds': decode_seconds,
        'execution_schedule': schedule(plan),
        'source_files_sha256': {n: sha256(ROOT/'scripts'/n) for n in SOURCES},
        'conditions': {name: {'controls': sampling_controls(fps), 'excerpts': [],
                             'peak_allocated_gib': 0, 'peak_reserved_gib': 0}
                       for name, fps in CONDITIONS.items()}}
    for name in CONDITIONS:
        (destination/name).mkdir()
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
        report['status'] = 'running'
        lookup = {name: {row['id']: row for row in rows} for name, rows in windows.items()}
        for task in report['execution_schedule']:
            name, identifier = task['condition'], task['id']
            condition = report['conditions'][name]
            row = {**lookup[name][identifier], 'status': 'preprocessing'}
            condition['excerpts'].append(row)
            save(destination, report)
            began = time.monotonic()
            inputs, info = preprocess(processor, process_vision_info, frames, row, CONDITIONS[name])
            row.update(info)
            row['preprocessing_seconds'] = time.monotonic() - began
            row['status'] = 'generating'
            save(destination, report)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            inputs = inputs.to('cuda')
            torch.cuda.synchronize()
            began = time.monotonic()
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - began
            tokens = output.shape[1] - info['input_tokens']
            response = processor.decode(output[0, info['input_tokens']:], skip_special_tokens=True)
            raw = destination/name/f'{identifier}_response.txt'
            raw.write_text(response + '\n')
            row.update(finish_response(response, tokens))
            row.update({'status': 'completed', 'raw_response': response, 'raw_response_path': str(raw),
                'raw_response_sha256': sha256(raw), 'generated_tokens': tokens,
                'generation_seconds': elapsed, 'peak_allocated_gib': torch.cuda.max_memory_allocated()/2**30,
                'peak_reserved_gib': torch.cuda.max_memory_reserved()/2**30})
            for key in ('peak_allocated_gib', 'peak_reserved_gib'):
                condition[key] = max(condition[key], row[key])
            save(destination, report)
            print(f'{name} {identifier}: {row["prediction"]}; error={row["structure_error"]}', flush=True)
            del inputs, output
        for condition in report['conditions'].values():
            condition['generation_seconds_total'] = sum(r['generation_seconds'] for r in condition['excerpts'])
            condition['preprocessing_seconds_total'] = sum(r['preprocessing_seconds'] for r in condition['excerpts'])
        report['status'] = 'completed_with_structure_errors' if any(
            r['structure_error'] for c in report['conditions'].values() for r in c['excerpts']) else 'completed_unreviewed'
        save(destination, report)
    except (Exception, KeyboardInterrupt) as exc:
        report['status'] = 'failed'
        report['failure'] = {'type': type(exc).__name__, 'message': str(exc)}
        save(destination, report)
        print(f'Failure retained at {destination}; no fallback.', flush=True)
        raise
    print(f'Finished: {destination}. Predictions require review.', flush=True)
    if args.evaluate:
        subprocess.run([sys.executable, str(Path(__file__).with_name('compare_who_sampling.py')),
                        '--run', str(destination)], check=True)


if __name__ == '__main__':
    main()
