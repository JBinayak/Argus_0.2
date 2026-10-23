#!/usr/bin/env python3
"""Hopper video smoke test. Uses local Qwen weights; never approves training labels.

Run from ~/argus-qwen after copying this file there. The decoding/processor flow
follows https://github.com/QwenLM/Qwen3-VL#process-videos.
"""
import hashlib
import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import tempfile
import time

LABELS = {
    'wet_hands', 'apply_soap', 'rub_palms', 'rub_dorsum',
    'rub_interlaced_palms', 'rub_finger_backs', 'rub_thumb',
    'rub_fingertips', 'rinse_hands', 'dry_hands', 'close_tap_with_towel',
    'idle', 'transition', 'other_action', 'insufficient_visibility',
}
DURATION = 16.0
FPS = 2.0
MAX_PIXELS = 192 * 32 * 32


def decode_sampled_frames(video_path, duration=DURATION, sample_fps=FPS):
    """Decode a bounded CFR excerpt with PyAV, retaining native frame timestamps.

    Qwen receives a list of PIL frames so qwen-vl-utils never invokes the removed
    torchvision.io.read_video API. Native indices/fps replace the frame-list
    helper's synthetic metadata; a non-CFR source fails rather than mistiming it.
    """
    import av

    if not all(math.isfinite(value) and value > 0 for value in (duration, sample_fps)):
        raise ValueError('Duration and sampling rate must be positive finite numbers')
    count = round(duration * sample_fps)
    if count < 2 or count % 2 or not math.isclose(count, duration * sample_fps):
        raise ValueError('The test requires an even, integral number of sampled frames')
    frames, indices, seconds = [], [], []
    with av.open(str(video_path)) as container:
        if not container.streams.video:
            raise ValueError('The input has no video stream')
        stream = container.streams.video[0]
        native_fps = float(stream.average_rate or 0)
        if not math.isfinite(native_fps) or native_fps < sample_fps:
            raise ValueError('Video frame rate is missing or lower than the sample rate')
        origin = None
        for index, frame in enumerate(container.decode(stream)):
            if frame.time is None:
                raise ValueError('Decoded frame is missing a presentation timestamp')
            if origin is None:
                origin = frame.time
            elapsed = frame.time - origin
            if elapsed >= duration:
                break
            if elapsed + 1e-9 < len(frames) / sample_fps:
                continue
            if not math.isclose(elapsed, index / native_fps, abs_tol=0.001):
                raise ValueError('This smoke test requires constant-frame-rate timestamps')
            if elapsed - len(frames) / sample_fps > 1 / native_fps + 0.001:
                raise ValueError('Missing frames prevent the requested sampling cadence')
            frames.append(frame.to_image())
            indices.append(index)
            seconds.append(elapsed)
            if len(frames) == count:
                break
        if len(frames) != count:
            raise ValueError(f'Video too short: decoded {len(frames)} of {count} requested samples')
        metadata = {'fps': native_fps, 'frames_indices': indices,
                    'total_num_frames': stream.frames or indices[-1] + 1,
                    'video_backend': 'pyav'}
    return frames, metadata, seconds


def validate_response(text, duration=DURATION, labels=LABELS):
    """Normalize the JSON wrapper and check structure, never visual correctness.

    A top-level array is accepted as the segments list. Its labels, timestamps,
    evidence and uncertainties are preserved verbatim; raw output is saved too.
    """
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = '\n'.join(text.splitlines()[1:-1])
    data = json.loads(text)
    if isinstance(data, list):
        data = {'segments': data}
    if not isinstance(data, dict) or not isinstance(data.get('segments'), list):
        raise ValueError('Expected an object containing a segments list')
    if not data['segments']:
        raise ValueError('No segments returned')
    previous_end = 0.0
    for segment in data['segments']:
        if not isinstance(segment, dict):
            raise ValueError('Each segment must be an object')
        start, end = segment['start_seconds'], segment['end_seconds']
        if any(type(t) not in (int, float) or not math.isfinite(t) for t in (start, end)):
            raise ValueError('Timestamps must be finite numbers')
        if not 0 <= start < end <= duration or start < previous_end:
            raise ValueError('Timestamps are outside the test window, unordered, or overlapping')
        if segment['action'] not in labels:
            raise ValueError('Unknown action label')
        if segment['side'] not in ('left', 'right', 'both', 'unknown', 'not_applicable'):
            raise ValueError('Unknown side value')
        if segment['visibility'] not in ('clear', 'partial', 'insufficient'):
            raise ValueError('Unknown visibility value')
        for field in ('evidence', 'uncertainty'):
            if not isinstance(segment[field], str):
                raise ValueError(f'{field} must be text')
        previous_end = end
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--decode-only', type=Path, metavar='VIDEO',
                        help='Check real video decoding/timestamps without loading Qwen or CUDA')
    parser.add_argument('--validate-only', type=Path, metavar='RESPONSE',
                        help='Normalize/check a saved response without loading Qwen or CUDA')
    args = parser.parse_args()
    if args.decode_only and args.validate_only:
        parser.error('Choose either --decode-only or --validate-only')
    if args.validate_only:
        print(json.dumps(validate_response(args.validate_only.read_text()), indent=2))
        return
    if args.decode_only:
        frames, metadata, seconds = decode_sampled_frames(args.decode_only)
        print(json.dumps({'sampled_frames': len(frames), 'frame_size': frames[0].size,
                          'metadata': metadata, 'sampled_seconds': seconds}, indent=2))
        return
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    root = Path.home() / 'argus-qwen'
    model_path = root / 'models/Qwen3-VL-32B-Instruct'
    video_path = root / 'pilot/01_who_handwash.mp4'
    if not (model_path / 'config.json').is_file() or not video_path.is_file():
        raise FileNotFoundError('Expected local model and pilot/01_who_handwash.mp4 under ~/argus-qwen')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this Python environment')
    versions = {}
    for package in ('torch', 'torchvision', 'transformers', 'accelerate', 'bitsandbytes', 'qwen-vl-utils', 'av'):
        versions[package] = importlib.metadata.version(package)
    print('Package versions:', json.dumps(versions), flush=True)
    free, total = torch.cuda.mem_get_info()
    print(f'GPU: {torch.cuda.get_device_name(0)}; free {free / 2**30:.1f}/{total / 2**30:.1f} GiB', flush=True)

    prompt = '''Inspect only the visible actions in this short video excerpt.
Ignore captions, titles and your knowledge of the expected handwashing sequence.
Do not invent earlier/later actions, judge a complete procedure, or infer a
skipped action from a cut. Soap/foam alone does not establish soap application.
Use anatomical left/right only when visible; otherwise use unknown.
Return exactly one JSON object with this outer shape: {"segments": [...]}.
Put segment objects in the list in time order, without overlaps.
Use seconds relative to the supplied video excerpt, within 0 to 16 seconds.
Use approximate boundaries; frames are sampled at about 2 fps.
Each segment must contain: start_seconds, end_seconds, action, side,
visibility, evidence (brief visible evidence), uncertainty (brief or empty).
Allowed actions: ''' + ', '.join(sorted(LABELS)) + '''.
Allowed side values: left, right, both, unknown, not_applicable.
Allowed visibility values: clear, partial, insufficient.
Use insufficient_visibility where the action cannot be resolved visually.
Action distinctions:
- wet_hands: visible hands actually contacting water in the initial wetting phase.
- rinse_hands: visible washing-off under water following observed soap/rubbing;
  use the visible context and note uncertainty when the phase cannot be established.
- Turning on a tap alone is other_action; it is not evidence of wet_hands.
- apply_soap requires visible dispenser/application interaction; assign the side
  to the receiving hand only if anatomical sidedness can be established.
- rub_palms requires visible palm contact and rubbing motion, even away from water.
- Use transition for visible changes between actions. If hands leave the frame,
  use insufficient_visibility; do not invent inactivity or departure from the room.
- idle requires adequate visibility to establish that no target action is occurring.
These are definitions, not instructions to include any particular action.
'''
    print('Decoding the first 16 seconds with PyAV before loading the model...', flush=True)
    frames, native_metadata, sampled_seconds = decode_sampled_frames(video_path)
    print(f'Decoded {len(frames)} frames; timestamps '
          f'{sampled_seconds[0]:.2f}-{sampled_seconds[-1]:.2f}s', flush=True)
    messages = [{'role': 'user', 'content': [
        {'type': 'video', 'video': frames, 'sample_fps': FPS,
         'min_pixels': 128 * 32 * 32, 'max_pixels': MAX_PIXELS},
        {'type': 'text', 'text': prompt},
    ]}]
    processor = AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, video_items, video_kwargs = process_vision_info(
        messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True,
    )
    videos, _ = zip(*video_items)
    # The utility's frame-list metadata assumes perfectly uniform sample times.
    # Use real native frame indices (e.g. 0.52s, not 0.50s, for a 25fps source).
    metadata = [native_metadata]
    shapes = [list(video.shape) for video in videos]
    if len(videos) != 1 or shapes[0][0] != len(frames) or len(frames) != 32:
        raise ValueError(f'Unexpected sampled frame count: {shapes}')
    video_kwargs['do_sample_frames'] = False
    inputs = processor(text=[text], images=images, videos=list(videos),
                       video_metadata=list(metadata), do_resize=False,
                       return_tensors='pt', **video_kwargs)
    token_count = inputs['input_ids'].shape[1]
    if token_count > 6000:
        raise ValueError(f'Unexpectedly large smoke-test input: {token_count} tokens')
    print(f'Sampled video shape: {shapes}; input tokens: {token_count}', flush=True)
    torch.cuda.reset_peak_memory_stats()
    began = time.monotonic()
    print('Loading existing Qwen weights in 4-bit mode...', flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_path), local_files_only=True, device_map={'': 0},
        dtype=torch.bfloat16, attn_implementation='sdpa',
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16),
    ).eval()
    load_seconds = time.monotonic() - began
    inputs = inputs.to('cuda')
    print('Generating draft video annotations...', flush=True)
    torch.cuda.synchronize()
    began = time.monotonic()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
    torch.cuda.synchronize()
    generation_seconds = time.monotonic() - began
    generated = output[0, token_count:]
    response = processor.decode(generated, skip_special_tokens=True)
    print(response, flush=True)

    runs = root / 'outputs'
    runs.mkdir(exist_ok=True)
    destination = Path(tempfile.mkdtemp(prefix='who_video_smoke_', dir=runs))
    (destination / 'response.txt').write_text(response + '\n')
    error = None
    try:
        annotations = validate_response(response)
        (destination / 'draft_annotations.json').write_text(json.dumps(annotations, indent=2) + '\n')
    except (ValueError, KeyError, TypeError) as exc:
        error = str(exc)
    with video_path.open('rb') as stream:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
        digest = hasher.hexdigest()
    frame_indices = metadata[0]['frames_indices']
    if hasattr(frame_indices, 'tolist'):
        frame_indices = frame_indices.tolist()
    report = {
        'status': 'unreviewed_model_output', 'training_approved': False,
        'prompt_version': '2_action_definitions',
        'model': str(model_path), 'quantization': 'NF4 double quantization, BF16 compute',
        'video': str(video_path), 'video_sha256': digest,
        'trimmed_video_start_seconds': 0, 'trimmed_video_end_seconds': DURATION,
        'original_source_start_seconds': 10, 'original_source_end_seconds': 26,
        'timestamp_mapping': 'original seconds = output seconds + 10; human review required',
        'sample_fps_requested': FPS, 'max_pixels_per_frame': MAX_PIXELS,
        'sampled_shapes': shapes, 'sampled_seconds_in_trimmed_video': [
            index / metadata[0]['fps'] for index in frame_indices],
        'decoder': 'pyav', 'decoded_presentation_seconds': sampled_seconds,
        'input_tokens': token_count, 'generated_tokens': len(generated),
        'generation_token_limit_reached': len(generated) >= 1024,
        'load_seconds': load_seconds, 'generation_seconds': generation_seconds,
        'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30,
        'peak_reserved_gib': torch.cuda.max_memory_reserved() / 2**30,
        'schema_validation_error': error, 'versions': versions, 'prompt': prompt,
    }
    (destination / 'run.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"Peak GPU memory: {report['peak_allocated_gib']:.1f} GiB allocated; "
          f"{report['peak_reserved_gib']:.1f} GiB reserved", flush=True)
    print(f'Generation time: {generation_seconds:.1f}s; results: {destination}', flush=True)
    print(f'Structure check: {error or "passed; visual review still required"}', flush=True)


if __name__ == '__main__':
    main()
