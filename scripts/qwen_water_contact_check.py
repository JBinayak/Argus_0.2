#!/usr/bin/env python3
"""Inspect water-contact evidence in seven frames, at two image resolutions.

Run beside qwen_video_smoke_test.py on Hopper. This diagnostic is not an
annotation exporter and does not infer wetting/rinsing phases from still images.
Image processing follows https://github.com/QwenLM/Qwen3-VL#process-images.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import time

from qwen_video_smoke_test import decode_sampled_frames

TIMES = (3.52, 4.52, 5.52, 6.52, 8.52, 11.52, 13.52)
BUDGETS = (('video_resolution', 192 * 32 * 32), ('higher_resolution', 512 * 32 * 32))
PROMPT = '''Inspect this single image. Is a visible hand actually contacting
running water? Ignore captions and any expected washing sequence. A running tap,
a hand near a tap, foam, or an apparently wet hand alone does not establish contact.
Do not infer movement, earlier/later actions, wetting, rinsing or procedure completion.
Return one JSON object with these fields:
"hands_visibility": "clear", "partial", or "insufficient";
"water_contact": "yes", "no", or "unclear";
"evidence": a brief description of visible evidence only.
Use yes only when hand-water contact is visible. Use no when the relevant hands
and water region are visible enough to establish no contact. Use unclear when
framing, occlusion or ambiguity prevents a decision. Hands outside the image
require unclear, not no. Return JSON only.'''


def validate_contact(text):
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = '\n'.join(text.splitlines()[1:-1])
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError('Expected an object')
    if result.get('water_contact') not in ('yes', 'no', 'unclear'):
        raise ValueError('Invalid water_contact value')
    if result.get('hands_visibility') not in ('clear', 'partial', 'insufficient'):
        raise ValueError('Invalid hands_visibility value')
    if not isinstance(result.get('evidence'), str) or not result['evidence'].strip():
        raise ValueError('Missing visible evidence description')
    return result


def select_frames(video_path):
    frames, metadata, seconds = decode_sampled_frames(video_path)
    selected = []
    for target in TIMES:
        index = min(range(len(seconds)), key=lambda i: abs(seconds[i] - target))
        if abs(seconds[index] - target) > 0.001:
            raise ValueError('Diagnostic requires the original 25fps WHO pilot clip')
        selected.append((seconds[index], frames[index]))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', type=Path, metavar='VIDEO',
                        help='Check frame selection without importing torch or loading Qwen')
    args = parser.parse_args()
    if args.prepare_only:
        selected = select_frames(args.prepare_only)
        print(json.dumps([{'seconds': t, 'image_size': frame.size} for t, frame in selected], indent=2))
        return

    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    root = Path.home() / 'argus-qwen'
    model_path = root / 'models/Qwen3-VL-32B-Instruct'
    video_path = root / 'pilot/01_who_handwash.mp4'
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    print('Selecting seven frames with PyAV...', flush=True)
    selected = select_frames(video_path)
    parent = root / 'outputs'
    parent.mkdir(exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix='who_water_contact_', dir=parent))
    with video_path.open('rb') as stream:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
    report = {
        'status': 'diagnostic_unreviewed', 'training_approved': False,
        'video': str(video_path), 'video_sha256': hasher.hexdigest(),
        'model': str(model_path), 'quantization': 'NF4, BF16 compute',
        'prompt': PROMPT, 'source_seconds_offset': 10, 'cases': [],
        'versions': {name: importlib.metadata.version(name) for name in
                     ('torch', 'torchvision', 'transformers', 'bitsandbytes', 'qwen-vl-utils', 'av')},
    }
    for seconds, frame in selected:
        frame.save(destination / f'frame_{seconds:.2f}.png')
    (destination / 'run.json').write_text(json.dumps(report, indent=2) + '\n')
    print('Loading Qwen once for all 14 image checks...', flush=True)
    torch.cuda.reset_peak_memory_stats()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_path), local_files_only=True, device_map={'': 0},
        dtype=torch.bfloat16, attn_implementation='sdpa',
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16),
    ).eval()
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    for seconds, frame in selected:
        for condition, max_pixels in BUDGETS:
            # Independent requests: no preceding images, answers or expected labels.
            messages = [{'role': 'user', 'content': [
                {'type': 'image', 'image': frame,
                 'min_pixels': 128 * 32 * 32, 'max_pixels': max_pixels},
                {'type': 'text', 'text': PROMPT},
            ]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            images, _ = process_vision_info(messages, image_patch_size=16)
            inputs = processor(text=[text], images=images, do_resize=False, return_tensors='pt').to('cuda')
            tokens = inputs['input_ids'].shape[1]
            torch.cuda.synchronize()
            began = time.monotonic()
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=256, do_sample=False)
            torch.cuda.synchronize()
            response = processor.decode(output[0, tokens:], skip_special_tokens=True)
            result, error = None, None
            try:
                result = validate_contact(response)
            except (ValueError, TypeError) as exc:
                error = str(exc)
            row = {'clip_seconds': seconds, 'condition': condition,
                   'processed_image_size': list(images[0].size),
                   'input_tokens': tokens, 'max_pixels': max_pixels,
                   'generation_seconds': time.monotonic() - began,
                   'raw_response': response, 'parsed': result, 'structure_error': error,
                   'token_limit_reached': output.shape[1] - tokens >= 256}
            report['cases'].append(row)
            (destination / 'run.json').write_text(json.dumps(report, indent=2) + '\n')
            print(f'{seconds:.2f}s | {condition} | {json.dumps(result) if result else response}', flush=True)
            del inputs, output
    report['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
    report['peak_reserved_gib'] = torch.cuda.max_memory_reserved() / 2**30
    (destination / 'run.json').write_text(json.dumps(report, indent=2) + '\n')
    print('\nWater contact summary (clip seconds | video resolution | higher resolution):', flush=True)
    for seconds, _ in selected:
        values = [(row['parsed']['water_contact'] if row['parsed'] else 'FORMAT_ERROR')
                  for row in report['cases'] if row['clip_seconds'] == seconds]
        print(f'{seconds:5.2f} | {values[0]:12} | {values[1]}', flush=True)
    print(f"Peak allocated: {report['peak_allocated_gib']:.1f} GiB; results: {destination}", flush=True)


if __name__ == '__main__':
    main()
