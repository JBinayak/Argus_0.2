#!/usr/bin/env python3
"""Export reviewed trims without changing originals. Requires an FFmpeg executable."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ffmpeg', default=shutil.which('ffmpeg'))
    args = parser.parse_args()
    if not args.ffmpeg:
        parser.error('Supply --ffmpeg /absolute/path/to/ffmpeg')
    manifest = json.loads((ROOT / 'data/sources/qwen-pilot-trims.json').read_text())
    inventory = json.loads((ROOT / manifest['source_inventory']).read_text())
    sources = {v['number']: v for v in inventory['videos']}
    report = {'manifest': 'data/sources/qwen-pilot-trims.json', 'clips': []}
    for clip in manifest['clips']:
        source = sources[clip['number']]
        src = ROOT / source['local_path']
        dst = ROOT / clip['output_path']
        if dst.exists():
            raise FileExistsError(f'Refusing to overwrite {dst}')
        original_hash = sha256(src)
        if original_hash != source['sha256']:
            raise ValueError(f'Source checksum mismatch: {src}')
        dst.parent.mkdir(parents=True, exist_ok=True)
        duration = clip['source_end_seconds'] - clip['source_start_seconds']
        command = [args.ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-n',
                   '-ss', str(clip['source_start_seconds']), '-i', str(src),
                   '-t', str(duration), '-map', '0:v:0', '-map', '0:a:0?',
                   '-map_metadata', '-1', '-map_chapters', '-1',
                   '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '18',
                   '-threads', '4', '-fps_mode', 'passthrough',
                   '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', str(dst)]
        subprocess.run(command, check=True)
        subprocess.run([args.ffmpeg, '-v', 'error', '-xerror', '-i', str(dst),
                        '-map', '0:v:0', '-map', '0:a:0?', '-f', 'null', '-'], check=True)
        if sha256(src) != original_hash:
            raise ValueError(f'Source changed during processing: {src}')
        report['clips'].append({
            **clip, 'source_path': source['local_path'], 'source_sha256': original_hash,
            'source_unchanged': True, 'output_sha256': sha256(dst),
            'output_size_bytes': dst.stat().st_size, 'full_decode_check': 'passed'
        })
        (ROOT / 'videos/trimmed/verification.json').write_text(json.dumps(report, indent=2) + '\n')
        print(f"Verified video {clip['number']}: {duration:g}s -> {clip['output_path']}", flush=True)


if __name__ == '__main__':
    main()
