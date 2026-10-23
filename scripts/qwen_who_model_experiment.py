#!/usr/bin/env python3
"""Run one side of the WHO Qwen3-VL versus Qwen3.5 comparison, offline."""
import argparse
import copy
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import time

from qwen_label_who_pilot import EXPECTED_SHA256, ORIGINAL_OFFSET, prepare
from qwen_who_resolution_experiment import (
    MAX_NEW_TOKENS, MIN_PIXELS, condition_proposals, finish_window,
    make_messages, prompt_hash, sha256, validate_processed)

MODELS = {
    'baseline': {'directory': 'Qwen3-VL-32B-Instruct', 'model_id': 'Qwen/Qwen3-VL-32B-Instruct',
                 'model_class': 'Qwen3VLForConditionalGeneration', 'model_type': 'qwen3_vl'},
    'qwen35': {'directory': 'Qwen3.5-27B', 'model_id': 'Qwen/Qwen3.5-27B',
               'model_class': 'Qwen3_5ForConditionalGeneration', 'model_type': 'qwen3_5'},
}
CONTROLS = {
    'fps': 2, 'frame_size': [576, 320], 'min_pixels_per_frame': MIN_PIXELS,
    'max_pixels_per_frame': 192 * 32 * 32,
    'quantization': 'NF4 double quantization, BF16 compute', 'dtype': 'bfloat16',
    'device_map': {'': 0}, 'attention': 'sdpa',
    'generation': {'max_new_tokens': MAX_NEW_TOKENS, 'do_sample': False},
    'original_seconds_offset': ORIGINAL_OFFSET,
}


def preprocess(processor, process_vision_info, frames, window, condition):
    messages = make_messages(frames, window, 'baseline')
    template_kwargs = {'enable_thinking': False} if condition == 'qwen35' else {}
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         **template_kwargs)
    if condition == 'qwen35' and not text.endswith('<think>\n\n</think>\n\n'):
        raise ValueError('Qwen3.5 chat template did not disable thinking as requested')
    images, items, kwargs = process_vision_info(
        messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
    if not items or len(items) != 1:
        raise ValueError('Expected one processed video')
    videos, _ = zip(*items)
    kwargs['do_sample_frames'] = False
    inputs = processor(text=[text], images=images, videos=list(videos),
                       video_metadata=[copy.deepcopy(window['metadata'])], do_resize=False,
                       return_tensors='pt', **kwargs)
    shape, grid = list(videos[0].shape), inputs['video_grid_thw'].tolist()
    validate_processed(shape, grid, window, 'baseline')
    tokens = inputs['input_ids'].shape[1]
    if tokens > 6000:
        raise ValueError(f'Unexpected input size: {tokens} tokens')
    prompt = messages[0]['content'][1]['text']
    return inputs, {'processed_video_shape': shape, 'video_grid_thw': grid, 'input_tokens': tokens,
                    'prompt': prompt, 'prompt_sha256': prompt_hash(prompt),
                    'rendered_prompt_sha256': prompt_hash(text), 'chat_template_kwargs': template_kwargs}


def validate_model_config(model_path, condition):
    config = json.loads((model_path / 'config.json').read_text())
    expected = MODELS[condition]
    if (config.get('model_type') != expected['model_type']
            or expected['model_class'] not in config.get('architectures', [])):
        raise ValueError(f'Model configuration does not match {expected["model_id"]}')
    vision = config['vision_config']
    for key, value in {'patch_size': 16, 'temporal_patch_size': 2, 'spatial_merge_size': 2}.items():
        if vision.get(key) != value:
            raise ValueError(f'Unsupported vision configuration: {key}')
    if condition == 'qwen35':
        record = json.loads((model_path / 'argus-download.json').read_text())
        if record.get('repo_id') != expected['model_id'] or record.get('status') != 'downloaded_sizes_verified':
            raise ValueError('Qwen3.5 official checkpoint download is incomplete or unverified')


def save(destination, report):
    pending = destination / 'run.json.tmp'
    pending.write_text(json.dumps(report, indent=2) + '\n')
    pending.replace(destination / 'run.json')
    proposals = condition_proposals(report, report['condition'], destination)
    proposals['review_type'] = 'unreviewed_model_comparison_predictions'
    pending = destination / 'proposals.json.tmp'
    pending.write_text(json.dumps(proposals, indent=2) + '\n')
    pending.replace(destination / 'proposals.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'argus-qwen')
    parser.add_argument('--condition', choices=MODELS, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--preprocess-only', action='store_true')
    args = parser.parse_args()
    if not (args.prepare_only or args.preprocess_only) and args.output_dir is None:
        parser.error('--output-dir is required for inference')
    root = args.root.expanduser().resolve()
    video = root / 'pilot/01_who_handwash.mp4'
    model_path = root / 'models' / MODELS[args.condition]['directory']
    frames, windows = prepare(video)
    plan = {'clip_sha256': EXPECTED_SHA256, 'controls': CONTROLS, 'window_plan': windows}
    if args.prepare_only:
        print(json.dumps(plan, indent=2))
        return
    validate_model_config(model_path, args.condition)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    import transformers
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, BitsAndBytesConfig
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    if args.preprocess_only:
        for window in windows:
            inputs, info = preprocess(processor, process_vision_info, frames, window, args.condition)
            print(json.dumps({'condition': args.condition, 'start': window['start'], 'end': window['end'],
                              **{k: v for k, v in info.items() if k != 'prompt'}}), flush=True)
            del inputs
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; run inference on Hopper')
    model_class = getattr(transformers, MODELS[args.condition]['model_class'])
    destination = args.output_dir.expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=False)
    gpu = torch.cuda.get_device_properties(0)
    provenance = model_path / 'argus-download.json'
    report = {'schema_version': 1, 'experiment': 'who_model_comparison_v1',
              'status': 'loading_model', 'training_approved': False,
              'created_utc': datetime.now(timezone.utc).isoformat(), 'video': str(video),
              'video_sha256': EXPECTED_SHA256, 'model': str(model_path),
              'model_id': MODELS[args.condition]['model_id'],
              'model_class': MODELS[args.condition]['model_class'],
              'model_config_sha256': sha256(model_path / 'config.json'),
              'download_provenance': json.loads(provenance.read_text()) if provenance.exists() else None,
              'model_weight_files': [{'name': p.name, 'bytes': p.stat().st_size}
                                     for p in sorted(model_path.glob('*.safetensors'))],
              'gpu_name': gpu.name, 'gpu_total_gib': gpu.total_memory / 2**30,
              'versions': {name: importlib.metadata.version(name) for name in
                           ('torch', 'torchvision', 'transformers', 'bitsandbytes', 'qwen-vl-utils', 'av')},
              'controls': {**CONTROLS, 'window_plan': windows},
              'source_files_sha256': {p.name: sha256(p) for p in
                  [Path(__file__), *[Path(__file__).with_name(n) for n in
                    ('qwen_label_who_pilot.py', 'qwen_video_smoke_test.py', 'qwen_who_resolution_experiment.py')]]},
              'condition': {'name': args.condition, 'status': 'running', 'windows': [],
                            'generation_seconds_total': 0}}
    condition = report['condition']
    save(destination, report)
    print(f'{args.condition} results: {destination}', flush=True)
    torch.cuda.reset_peak_memory_stats()
    try:
        torch.cuda.synchronize()
        began = time.monotonic()
        model = model_class.from_pretrained(
            str(model_path), local_files_only=True, device_map={'': 0}, dtype=torch.bfloat16,
            attn_implementation='sdpa', quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16)).eval()
        torch.cuda.synchronize()
        report['model_load_seconds'] = time.monotonic() - began
        report['status'] = 'running'
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        began_condition = time.monotonic()
        for number, window in enumerate(windows, 1):
            row = {**copy.deepcopy(window), 'status': 'preprocessing', 'segments': [], 'structure_error': None}
            condition['windows'].append(row)
            save(destination, report)
            inputs, info = preprocess(processor, process_vision_info, frames, window, args.condition)
            row.update(info)
            row['status'] = 'generating'
            save(destination, report)
            print(f'{args.condition} {number}/{len(windows)}: {window["start"]}–{window["end"]}s, '
                  f'{info["input_tokens"]} tokens', flush=True)
            inputs = inputs.to('cuda')
            torch.cuda.synchronize()
            began = time.monotonic()
            with torch.inference_mode():
                output = model.generate(**inputs, **CONTROLS['generation'])
            torch.cuda.synchronize()
            elapsed = time.monotonic() - began
            generated = output.shape[1] - info['input_tokens']
            response = processor.decode(output[0, info['input_tokens']:], skip_special_tokens=True)
            raw_path = destination / f'window_{number:02d}_response.txt'
            raw_path.write_text(response + '\n')
            row.update(finish_window(response, generated, window))
            row.update({'status': 'completed', 'generation_seconds': elapsed,
                        'raw_response': response, 'raw_response_sha256': prompt_hash(response + '\n'),
                        'raw_response_path': raw_path.name})
            condition['generation_seconds_total'] += elapsed
            save(destination, report)
            if row['structure_error']:
                print(f'  REVIEW REQUIRED: {row["structure_error"]}', flush=True)
            for segment in row['segments']:
                print(f'  {segment["clip_start_seconds"]:.2f}–{segment["clip_end_seconds"]:.2f}: '
                      f'{segment["action"]} | {segment["visibility"]}', flush=True)
            del inputs, output
        condition['condition_wall_seconds'] = time.monotonic() - began_condition
        condition['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
        condition['peak_reserved_gib'] = torch.cuda.max_memory_reserved() / 2**30
        condition['structure_error_count'] = sum(w['structure_error'] is not None for w in condition['windows'])
        report['status'] = condition['status'] = ('completed_with_structure_errors'
            if condition['structure_error_count'] else 'completed_unreviewed')
        save(destination, report)
    except (Exception, KeyboardInterrupt) as exc:
        report['status'] = condition['status'] = 'failed'
        report['failure'] = {'type': type(exc).__name__, 'message': str(exc)}
        condition['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
        condition['peak_reserved_gib'] = torch.cuda.max_memory_reserved() / 2**30
        save(destination, report)
        raise
    print(f'Finished {args.condition}: {condition["generation_seconds_total"]:.2f}s generation; '
          f'{condition["peak_allocated_gib"]:.2f} GiB; {condition["structure_error_count"]} structure errors', flush=True)
    if condition['structure_error_count']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
