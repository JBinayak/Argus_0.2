#!/usr/bin/env python3
"""Package and checksum the self-contained WHO model comparison handoff."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    'scripts/qwen_who_model_experiment.py', 'scripts/compare_who_models.py',
    'scripts/download_qwen35.py', 'scripts/hopper/setup_qwen35.sh',
    'scripts/bootstrap_qwen35_env.py', 'scripts/test_qwen35_setup.py',
    'scripts/hopper/run_qwen35_comparison.sh', 'scripts/hopper/qwen35-requirements.txt',
    'scripts/qwen_label_who_pilot.py', 'scripts/qwen_video_smoke_test.py',
    'scripts/qwen_who_resolution_experiment.py', 'scripts/compare_who_resolution.py',
    'scripts/evaluate_who_qwen.py', 'scripts/test_who_model_experiment.py',
    'scripts/test_who_resolution_experiment.py',
    'data/annotations/who-reviewer-return.json', 'data/annotations/who-qwen-terminal-proposals.json',
    'data/annotations/who-model-WaOHiF1B-terminal-proposals.json',
    'data/evaluations/who-model-WaOHiF1B-terminal-review.json',
    'data/evaluations/who-model-WaOHiF1B-comparison.json',
    'data/evaluations/who-model-WaOHiF1B-verified-review.json',
    'docs/who-model-experiment.md', 'docs/who-model-terminal-review.md', 'docs/who-model-review.md',
)


def main():
    contents = {name: (ROOT / name).read_bytes() for name in FILES}
    contents['README.md'] = contents['docs/who-model-experiment.md']
    manifest = {'bundle': 'who-model-v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'files_sha256': {n: hashlib.sha256(data).hexdigest() for n, data in contents.items()}}
    contents['manifest.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
    output = ROOT / 'outputs/hopper/who-model-experiment.zip'
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(f'who-model-v1/{name}', data)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP integrity check failed')
        for name, digest in manifest['files_sha256'].items():
            if hashlib.sha256(archive.read(f'who-model-v1/{name}')).hexdigest() != digest:
                raise ValueError(f'Bundle checksum mismatch: {name}')
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix('.zip.sha256').write_text(f'{digest}  {output.name}\n')
    print(f'Created and verified {output}: {len(contents)} files, {output.stat().st_size} bytes')


if __name__ == '__main__':
    main()
