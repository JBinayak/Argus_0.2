#!/usr/bin/env python3
"""Propose labels for the verified WHO pilot in overlapping 10-second windows.

Run beside qwen_video_smoke_test.py on Hopper. Outputs require human review;
overlap proposals are kept separate and no training-ready labels are produced.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import time

from qwen_video_smoke_test import LABELS, MAX_PIXELS, decode_sampled_frames, validate_response

CLIP_SECONDS = 71
ORIGINAL_OFFSET = 10
EXPECTED_SHA256 = '30369859b3e149105ff5f70ce796892d7029d37e5d2d7d9fd360e4ecbd78230a'
OBSERVATION_LABELS = (LABELS - {'wet_hands', 'rinse_hands'}) | {'water_contact'}


def make_windows(duration=CLIP_SECONDS, length=10, overlap=2):
    if not 0 <= overlap < length or duration <= 0:
        raise ValueError('Invalid window duration or overlap')
    result, start = [], 0
    while True:
        end = min(start + length, duration)
        result.append((start, end))
        if end == duration:
            return result
        start += length - overlap


def window_indices(seconds, start, end):
    return [i for i, second in enumerate(seconds) if start <= second < end]


def map_segments(segments, start, end):
    """Add provenance while preserving the model's proposed relative timestamps."""
    return [{**segment,
             'clip_start_seconds': round(start + segment['start_seconds'], 6),
             'clip_end_seconds': round(start + segment['end_seconds'], 6),
             'original_start_seconds': round(ORIGINAL_OFFSET + start + segment['start_seconds'], 6),
             'original_end_seconds': round(ORIGINAL_OFFSET + start + segment['end_seconds'], 6),
             'window_start_seconds': start, 'window_end_seconds': end,
             'review_status': 'pending', 'training_approved': False}
            for segment in segments]


def prepare(video, frame_size=(576, 320)):
    if (len(frame_size) != 2 or any(type(value) is not int or value <= 0 or value % 32
                                  for value in frame_size)):
        raise ValueError('Frame dimensions must be positive multiples of 32')
    with video.open('rb') as stream:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
    if hasher.hexdigest() != EXPECTED_SHA256:
        raise ValueError('This runner expects the verified 71-second 01_who_handwash.mp4 trim')
    frames, metadata, seconds = decode_sampled_frames(video, duration=CLIP_SECONDS, sample_fps=2)
    # Bound the persistent CPU image cache after decoding. Qwen's checked video
    # dimensions default to 576x320; originals on disk are never changed.
    # Each condition resizes directly from native decoded frames.
    for i, frame in enumerate(frames):
        frames[i] = frame.resize(frame_size)
    windows = []
    for start, end in make_windows():
        indices = window_indices(seconds, start, end)
        if len(indices) != 2 * (end - start):
            raise ValueError(f'Unexpected sample count for window {start}-{end}')
        window_metadata = {
            'fps': metadata['fps'],
            'frames_indices': [metadata['frames_indices'][i] - round(start * metadata['fps']) for i in indices],
            'total_num_frames': round((end - start) * metadata['fps']),
            'video_backend': 'pyav',
        }
        windows.append({'start': start, 'end': end, 'indices': indices,
                        'metadata': window_metadata,
                        'sampled_clip_seconds': [seconds[i] for i in indices]})
    return frames, windows


def prompt_for(duration):
    return f'''Describe only visible actions in this video window, from 0 to {duration} seconds.
Ignore captions and the expected procedure order. Do not infer unseen actions
or assume that a camera cut proves an action was skipped. Approximate boundaries
from the displayed timestamps; observations are sampled at about 2 fps.
Return JSON only: {{"segments": [...]}}. Segments must be chronological and
non-overlapping within 0 to {duration}. Each segment needs start_seconds,
end_seconds, action, side, visibility, evidence (brief), uncertainty (brief or empty).
Allowed action values: {', '.join(sorted(OBSERVATION_LABELS))}.
Allowed side values: left, right, both, unknown, not_applicable. Side is anatomical;
screen position alone cannot establish it. Prefer unknown when not identifiable.
Allowed visibility values: clear, partial, insufficient.

Definitions (not an expected sequence):
- water_contact: visible hands actually touching a visible water stream. Turning
  a tap or a hand merely near a stream does not establish contact. Do not label
  wetting or rinsing; that phase will be reviewed from wider procedure context.
- apply_soap: observed dispensing/application and receiving hand; foam alone
  is not evidence that application is occurring in this window.
- rub_palms: opposing palm contact with visible rubbing motion.
- rub_dorsum: palm rubbing the other hand's back, fingers interlaced.
- rub_interlaced_palms: palms together with interlaced fingers and rubbing motion.
- rub_finger_backs: backs of bent fingers rubbed against the opposing palm.
- rub_thumb: rotating/rubbing around the other hand's thumb.
- rub_fingertips: fingertips rubbing or rotating against the opposing palm.
- dry_hands: visible towel-hand interaction with drying motion.
- close_tap_with_towel: visible towel-mediated handle operation with evidence
  of closure; a towel near a tap is insufficient.
- other_action: another visible action, such as tap operation or reaching.
- transition: visible change between actions.
- idle: adequate visibility to establish no target action is taking place.
- insufficient_visibility: relevant hands/actions are hidden or ambiguous;
  do not infer inactivity or completion when hands leave the image.
State uncertainty for ambiguous technique, side, or event evidence. Do not
assess full-procedure correctness, timing compliance, or omitted steps.
'''


def save_report(destination, report):
    (destination / 'run.json').write_text(json.dumps(report, indent=2) + '\n')
    # Overlapping proposals are intentionally not stitched or counted as durations.
    (destination / 'review_proposals.json').write_text(json.dumps({
        'status': 'unreviewed_overlapping_proposals', 'training_approved': False,
        'note': 'Overlaps are alternate proposals. Review boundaries and conflicts; assign water-contact phase manually.',
        'windows': [{'start': row['start'], 'end': row['end'],
                     'structure_error': row['structure_error'], 'segments': row['segments']}
                    for row in report['windows']],
    }, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', type=Path, metavar='VIDEO')
    args = parser.parse_args()
    if args.prepare_only:
        _, windows = prepare(args.prepare_only)
        print(json.dumps(windows, indent=2))
        return
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    root = Path.home() / 'argus-qwen'
    video = root / 'pilot/01_who_handwash.mp4'
    model_path = root / 'models/Qwen3-VL-32B-Instruct'
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    print('Verifying and sampling the complete 71-second WHO trim...', flush=True)
    frames, windows = prepare(video)
    parent = root / 'outputs'
    parent.mkdir(exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix='who_full_pilot_', dir=parent))
    report = {'status': 'running', 'training_approved': False,
              'video': str(video), 'video_sha256': EXPECTED_SHA256,
              'model': str(model_path), 'quantization': 'NF4 double quantization, BF16 compute',
              'fps': 2, 'max_pixels_per_frame': MAX_PIXELS,
              'original_seconds_offset': ORIGINAL_OFFSET, 'windows': [],
              'versions': {name: importlib.metadata.version(name) for name in
                           ('torch', 'torchvision', 'transformers', 'bitsandbytes', 'qwen-vl-utils', 'av')}}
    save_report(destination, report)
    print(f'Loading Qwen once for {len(windows)} windows. Results: {destination}', flush=True)
    torch.cuda.reset_peak_memory_stats()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_path), local_files_only=True, device_map={'': 0},
        dtype=torch.bfloat16, attn_implementation='sdpa',
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16),
    ).eval()
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    for number, window in enumerate(windows, 1):
        start, end = window['start'], window['end']
        prompt = prompt_for(end - start)
        messages = [{'role': 'user', 'content': [
            {'type': 'video', 'video': [frames[i] for i in window['indices']],
             'sample_fps': 2, 'min_pixels': 128 * 32 * 32, 'max_pixels': MAX_PIXELS},
            {'type': 'text', 'text': prompt},
        ]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, video_items, kwargs = process_vision_info(
            messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
        videos, _ = zip(*video_items)
        if len(videos) != 1 or videos[0].shape[0] != len(window['indices']):
            raise ValueError('Video preprocessing changed the expected frame count')
        kwargs['do_sample_frames'] = False
        inputs = processor(text=[text], images=images, videos=list(videos),
                           video_metadata=[window['metadata']], do_resize=False,
                           return_tensors='pt', **kwargs)
        tokens = inputs['input_ids'].shape[1]
        if tokens > 6000:
            raise ValueError(f'Unexpectedly large input: {tokens} tokens')
        inputs = inputs.to('cuda')
        print(f'Window {number}/{len(windows)}: clip {start}-{end}s; {tokens} input tokens', flush=True)
        torch.cuda.synchronize()
        began = time.monotonic()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=1536, do_sample=False)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - began
        response = processor.decode(output[0, tokens:], skip_special_tokens=True)
        (destination / f'window_{number:02d}_response.txt').write_text(response + '\n')
        segments, error = [], None
        try:
            parsed = validate_response(response, duration=end-start, labels=OBSERVATION_LABELS)
            segments = map_segments(parsed['segments'], start, end)
        except (ValueError, KeyError, TypeError) as exc:
            error = str(exc)
        truncated = output.shape[1] - tokens >= 1536
        if truncated:
            error = (error + '; ' if error else '') + 'Generation reached token limit; inspect raw response'
        report['windows'].append({**window, 'input_tokens': tokens, 'prompt': prompt,
                                  'generation_seconds': elapsed, 'raw_response': response,
                                  'segments': segments, 'structure_error': error,
                                  'token_limit_reached': truncated})
        save_report(destination, report)
        if error:
            print(f'  REVIEW REQUIRED: {error}', flush=True)
        for segment in segments:
            print(f"  {segment['clip_start_seconds']:.2f}-{segment['clip_end_seconds']:.2f}s "
                  f"{segment['action']} | {segment['side']} | {segment['visibility']}", flush=True)
        del inputs, output
    failures = sum(row['structure_error'] is not None for row in report['windows'])
    report['status'] = 'completed_with_structure_errors' if failures else 'completed_unreviewed'
    report['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
    report['peak_reserved_gib'] = torch.cuda.max_memory_reserved() / 2**30
    save_report(destination, report)
    print(f'Finished {len(windows)} windows; {failures} structure errors. All labels require review.', flush=True)
    print(f"Peak allocated: {report['peak_allocated_gib']:.1f} GiB; results: {destination}", flush=True)


if __name__ == '__main__':
    main()
