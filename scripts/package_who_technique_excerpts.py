#!/usr/bin/env python3
"""Package the WHO excerpt diagnostic; excludes videos and weights."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    'scripts/qwen_who_technique_excerpts.py', 'scripts/evaluate_who_technique_excerpts.py',
    'scripts/qwen_who_resolution_experiment.py', 'scripts/qwen_label_who_pilot.py',
    'scripts/qwen_video_smoke_test.py', 'scripts/test_who_technique_excerpts.py',
    'scripts/hopper/run_who_technique_excerpts.sh',
    'data/experiments/who-technique-excerpts-v1.json',
    'data/annotations/who-technique-excerpts-reference.json',
    'data/annotations/who-reviewer-return.json',
    'data/evaluations/who-technique-excerpts-preparation.json', 'docs/who-technique-excerpts.md')


def main():
    contents = {name: (ROOT/name).read_bytes() for name in FILES}
    contents['README.md'] = b'''# WHO short-excerpt diagnostic

Use the existing baseline .venv and Qwen3-VL-32B-Instruct weights on Hopper.
After extracting into ~/argus-qwen/experiments, run:

```bash
cd ~/argus-qwen
source .venv/bin/activate
bash experiments/who-technique-excerpts-v1/scripts/hopper/run_who_technique_excerpts.sh
```

The wrapper preflights preprocessing, runs nine excerpts, then evaluates the
saved responses. Expected labels are read by the evaluator after inference.
See docs/who-technique-excerpts.md for controls, outputs and limitations.
No videos or weights are included. Tests use synthetic outputs, not model results.
'''
    manifest = {'bundle':'who-technique-excerpts-v1','created_utc':datetime.now(timezone.utc).isoformat(),
                'files_sha256':{n:hashlib.sha256(b).hexdigest() for n,b in contents.items()}}
    contents['manifest.json'] = (json.dumps(manifest,indent=2)+'\n').encode()
    output = ROOT/'outputs/hopper/who-technique-excerpts.zip'
    output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,data in contents.items(): archive.writestr('who-technique-excerpts-v1/'+name,data)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None: raise ValueError('ZIP corruption')
        for name,digest in manifest['files_sha256'].items():
            if hashlib.sha256(archive.read('who-technique-excerpts-v1/'+name)).hexdigest()!=digest:
                raise ValueError('Bundle checksum mismatch')
    output.with_suffix('.zip.sha256').write_text(hashlib.sha256(output.read_bytes()).hexdigest()+'  '+output.name+'\n')
    print(f'Created and verified {output}: {len(contents)} files, {output.stat().st_size} bytes')


if __name__ == '__main__': main()
