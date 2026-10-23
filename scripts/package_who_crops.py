#!/usr/bin/env python3
"""Create and verify the isolated hand-focused input diagnostic bundle."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'who-hand-crops-v1'
FILES = (
    'scripts/qwen_who_crop_experiment.py', 'scripts/who_crop_inputs.py', 'scripts/compare_who_crops.py',
    'scripts/qwen_who_sampling_experiment.py', 'scripts/compare_who_sampling.py',
    'scripts/qwen_who_technique_excerpts.py', 'scripts/evaluate_who_technique_excerpts.py',
    'scripts/qwen_who_resolution_experiment.py', 'scripts/qwen_label_who_pilot.py',
    'scripts/qwen_video_smoke_test.py', 'scripts/test_who_crop_experiment.py',
    'scripts/test_who_sampling_experiment.py', 'scripts/test_who_technique_excerpts.py',
    'scripts/hopper/run_who_crop_experiment.sh', 'data/experiments/who-hand-crops-v1.json',
    'data/experiments/who-technique-excerpts-v1.json',
    'data/annotations/who-technique-excerpts-reference.json',
    'data/annotations/who-reviewer-return.json',
    'data/evaluations/who-hand-crops-preparation.json', 'docs/who-hand-crops-experiment.md')


def main():
    contents = {name:(ROOT/name).read_bytes() for name in FILES}
    contents['README.md'] = b'''# WHO hand-focused input diagnostic at 2 fps

Prepared for Hopper's original .venv and Qwen3-VL-32B-Instruct weights.
After extracting the new who-hand-crops-v1 directory under ~/argus-qwen/experiments:

```bash
cd ~/argus-qwen
source .venv/bin/activate
bash experiments/who-hand-crops-v1/scripts/hopper/run_who_crop_experiment.sh
```

The wrapper checks actual preprocessing before loading weights, runs 18 paired
classifications, and compares saved responses in a separate process. GPU inference
has not been run during local preparation. Input PNGs and one native probe are
captured for inspection and must be retained with the run for comparison scoring.
See docs/who-hand-crops-experiment.md for VS Code transfer/run commands, frozen
geometry, checks and decision rule. No footage, weights or earlier outputs are
included. Tests use synthetic responses and images, not model results.
'''
    manifest = {'bundle':PREFIX,'created_utc':datetime.now(timezone.utc).isoformat(),
                'files_sha256':{n:hashlib.sha256(b).hexdigest() for n,b in contents.items()}}
    contents['manifest.json'] = (json.dumps(manifest,indent=2)+'\n').encode()
    output = ROOT/'outputs/hopper/who-hand-crops-experiment.zip'
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,data in contents.items(): archive.writestr(PREFIX+'/'+name,data)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None: raise ValueError('ZIP corruption')
        for name,digest in manifest['files_sha256'].items():
            if hashlib.sha256(archive.read(PREFIX+'/'+name)).hexdigest() != digest:
                raise ValueError('Bundle checksum mismatch')
    output.with_suffix('.zip.sha256').write_text(hashlib.sha256(output.read_bytes()).hexdigest()+'  '+output.name+'\n')
    print(f'Created and verified {output}: {len(contents)} files, {output.stat().st_size} bytes')


if __name__ == '__main__': main()
