#!/usr/bin/env python3
"""Create and verify the isolated Hopper sampling diagnostic bundle."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'who-sampling-v1'
FILES = (
    'scripts/qwen_who_sampling_experiment.py', 'scripts/compare_who_sampling.py',
    'scripts/qwen_who_technique_excerpts.py', 'scripts/evaluate_who_technique_excerpts.py',
    'scripts/qwen_who_resolution_experiment.py', 'scripts/qwen_label_who_pilot.py',
    'scripts/qwen_video_smoke_test.py', 'scripts/test_who_sampling_experiment.py',
    'scripts/test_who_technique_excerpts.py', 'scripts/hopper/run_who_sampling_experiment.sh',
    'data/experiments/who-technique-excerpts-v1.json',
    'data/annotations/who-technique-excerpts-reference.json',
    'data/annotations/who-reviewer-return.json',
    'data/evaluations/who-sampling-preparation.json', 'docs/who-sampling-experiment.md')


def main():
    contents = {name: (ROOT/name).read_bytes() for name in FILES}
    contents['README.md'] = b'''# WHO paired 2 fps / 8 fps sampling diagnostic

Prepared for Hopper's original .venv and Qwen3-VL-32B-Instruct weights.
After extracting this new who-sampling-v1 directory under ~/argus-qwen/experiments:

```bash
cd ~/argus-qwen
source .venv/bin/activate
bash experiments/who-sampling-v1/scripts/hopper/run_who_sampling_experiment.sh
```

The wrapper checks actual preprocessing of both conditions before loading weights,
runs 18 classifications with one shared model load, then compares saved responses
in a separate process. GPU inference has not been run during local preparation.
See docs/who-sampling-experiment.md for checks, transfer, outputs and decision rule.
No footage or weights are included. Tests use synthetic responses, not model results.
'''
    manifest = {'bundle': PREFIX, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'files_sha256': {n: hashlib.sha256(b).hexdigest() for n,b in contents.items()}}
    contents['manifest.json'] = (json.dumps(manifest,indent=2)+'\n').encode()
    output = ROOT/'outputs/hopper/who-sampling-experiment.zip'
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,data in contents.items():
            archive.writestr(PREFIX+'/'+name,data)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP corruption')
        for name,digest in manifest['files_sha256'].items():
            if hashlib.sha256(archive.read(PREFIX+'/'+name)).hexdigest() != digest:
                raise ValueError('Bundle checksum mismatch')
    output.with_suffix('.zip.sha256').write_text(hashlib.sha256(output.read_bytes()).hexdigest()+'  '+output.name+'\n')
    print(f'Created and verified {output}: {len(contents)} files, {output.stat().st_size} bytes')


if __name__ == '__main__':
    main()
