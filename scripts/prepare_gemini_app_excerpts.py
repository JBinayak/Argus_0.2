#!/usr/bin/env python3
"""Export the frozen WHO 2 fps samples as neutral files for a Gemini app test.

Requires PyAV and Pillow. Does not read scoring references or upload files.
"""
import argparse
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path

from qwen_label_who_pilot import prepare
from qwen_who_technique_excerpts import classification_prompt, excerpt_windows, load_plan

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    import av
    import PIL

    destination = args.output_dir.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    video = ROOT / 'videos/trimmed/pilot/01_who_handwash.mp4'
    frames, windows = prepare(video)
    excerpts = excerpt_windows(windows, load_plan())
    prompt = classification_prompt()
    (destination / 'prompt.txt').write_text(prompt)
    manifest = {
        'schema_version': 1, 'experiment': 'who_gemini_app_excerpts_v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'training_approved': False, 'source_video_sha256': digest(video),
        'source_plan_sha256': digest(ROOT / 'data/experiments/who-technique-excerpts-v1.json'),
        'preparation_script_sha256': digest(Path(__file__)),
        'prompt_sha256': digest(destination / 'prompt.txt'),
        'versions': {'av': av.__version__, 'Pillow': PIL.__version__},
        'controls': {'frame_size': [576, 320], 'fps': 2, 'audio': False,
                     'crop': None, 'codec': 'libx264', 'pixel_format': 'yuv420p', 'crf': 0,
                     'task': 'one action per excerpt; one fresh chat per file'},
        'limitations': [
            'App video sampling, resizing, model revision and generation settings are opaque.',
            'RGB to YUV420 conversion changes pixels; MP4 inputs are not Qwen input tensors.',
            'Compare selected development examples, not held-out accuracy or isolated model quality.'
        ],
        'excerpts': [],
    }
    for window in excerpts:
        path = destination / f'{window["id"]}.mp4'
        images = [frames[i] for i in window['indices']]
        with av.open(str(path), 'w', options={'movflags': '+faststart'}) as out:
            stream = out.add_stream('libx264', rate=2)
            stream.width, stream.height = 576, 320
            stream.pix_fmt = 'yuv420p'
            stream.options = {'crf': '0', 'preset': 'medium'}
            for index, img in enumerate(images):
                frame = av.VideoFrame.from_image(img)
                frame.pts, frame.time_base = index, Fraction(1, 2)
                for packet in stream.encode(frame):
                    out.mux(packet)
            for packet in stream.encode():
                out.mux(packet)
        with av.open(str(path)) as check:
            assert len(check.streams) == 1 and check.streams.video[0].average_rate == 2
            decoded = list(check.decode(video=0))
            assert len(decoded) == len(images)
            assert all((f.width, f.height) == (576, 320) for f in decoded)
            assert [f.time for f in decoded] == [i / 2 for i in range(len(images))]
            assert float(check.duration / av.time_base) == window['end'] - window['start']
        manifest['excerpts'].append({
            **window, 'file': path.name, 'sha256': digest(path), 'size_bytes': path.stat().st_size,
            'full_decode_check': 'passed',
            'source_rgb_sha256': [hashlib.sha256(img.tobytes()).hexdigest() for img in images],
            'decoded_rgb_sha256': [hashlib.sha256(f.to_image().tobytes()).hexdigest() for f in decoded],
        })
    (destination / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'Verified {len(excerpts)} excerpts, {sum(len(w["indices"]) for w in excerpts)} frames: {destination}')


if __name__ == '__main__':
    main()
