#!/usr/bin/env python3
"""Download the official model at a recorded immutable revision for the pilot."""
import argparse
from datetime import datetime, timezone
import fnmatch
import json
from pathlib import Path
import shutil

REPO = 'Qwen/Qwen3.5-27B'
PATTERNS = ['*.json', '*.jinja', '*.txt', '*.safetensors']


def main():
    from huggingface_hub import HfApi, snapshot_download
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home() / 'argus-qwen')
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    path = root / 'models/Qwen3.5-27B'
    record = path / 'argus-download.json'
    prior = json.loads(record.read_text()) if record.exists() else None
    if prior and prior['repo_id'] != REPO:
        raise ValueError('Existing model provenance is for another repository')
    if not prior and path.exists() and any(path.glob('*.safetensors')):
        raise ValueError('Existing Qwen3.5 weights have no recorded revision; use a separate root or record their provenance first')
    info = HfApi().model_info(REPO, revision=prior['revision'] if prior else 'main', files_metadata=True)
    files = [{'name': f.rfilename, 'bytes': f.size} for f in info.siblings
             if any(fnmatch.fnmatch(f.rfilename, p) for p in PATTERNS)]
    total = sum(f['bytes'] or 0 for f in files)
    remaining = sum(max(0, (f['bytes'] or 0) - ((path / f['name']).stat().st_size
                     if (path / f['name']).exists() else 0)) for f in files)
    root.mkdir(parents=True, exist_ok=True)
    # Downloaded checkpoints are BF16 on disk; 4-bit quantization happens at load.
    if shutil.disk_usage(root).free < remaining + 5 * 2**30:
        raise RuntimeError(f'Need approximately {remaining / 2**30 + 5:.1f} GiB free for weights plus download headroom')
    path.mkdir(parents=True, exist_ok=True)
    metadata = {'repo_id': REPO, 'revision': info.sha,
                'created_utc': datetime.now(timezone.utc).isoformat(), 'expected_files': files,
                'checkpoint_bytes': total, 'status': 'downloading'}
    record.write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Downloading {REPO} revision {info.sha}; {total / 2**30:.1f} GiB checkpoint', flush=True)
    snapshot_download(REPO, revision=info.sha, local_dir=str(path), allow_patterns=PATTERNS)
    for file in files:
        target = path / file['name']
        if not target.is_file() or (file['bytes'] is not None and target.stat().st_size != file['bytes']):
            raise ValueError(f'Incomplete download: {file["name"]}')
    metadata['status'] = 'downloaded_sizes_verified'
    record.write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'Official model downloaded to {path}', flush=True)


if __name__ == '__main__':
    main()
