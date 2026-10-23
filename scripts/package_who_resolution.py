#!/usr/bin/env python3
"""Build a self-contained Hopper handoff without videos or model weights."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    'scripts/qwen_who_resolution_experiment.py',
    'scripts/qwen_label_who_pilot.py',
    'scripts/qwen_video_smoke_test.py',
    'scripts/compare_who_resolution.py',
    'scripts/evaluate_who_qwen.py',
    'scripts/test_who_resolution_experiment.py',
    'scripts/test_evaluate_who_qwen.py',
    'scripts/test_qwen_label_who_pilot.py',
    'data/annotations/who-reviewer-return.json',
    'data/annotations/who-qwen-terminal-proposals.json',
    'docs/who-resolution-experiment.md',
    'docs/who-qwen-error-report.md',
    'data/evaluations/who-qwen-error-report.json',
)
README = '''# WHO input-resolution experiment for Hopper

Extract this folder into ~/argus-qwen/experiments/ and use the existing environment:

```bash
cd ~/argus-qwen
source .venv/bin/activate
python -u experiments/who-resolution-v1/scripts/qwen_who_resolution_experiment.py --preprocess-only
python -u experiments/who-resolution-v1/scripts/qwen_who_resolution_experiment.py
```

Then compare the completed run (replace RUN_DIRECTORY with the printed path):

```bash
python experiments/who-resolution-v1/scripts/compare_who_resolution.py --run RUN_DIRECTORY
```

See [the full guide](docs/who-resolution-experiment.md) for controls and outputs.
No model weights, source video, or reference PDF are included. Inference uses
the existing ~/argus-qwen/pilot/01_who_handwash.mp4 and local Qwen model weights.
The reviewer annotations are used only by the comparison tool, never by inference.
CPU tests use synthetic outputs and do not demonstrate GPU feasibility or accuracy.

Run packaged tests from this extracted folder:

```bash
python -m unittest discover -s scripts -p 'test_who_resolution_experiment.py'
python -m unittest discover -s scripts -p 'test_evaluate_who_qwen.py'
python -m unittest discover -s scripts -p 'test_qwen_label_who_pilot.py'
```
'''


def main():
    contents = {name: (ROOT / name).read_bytes() for name in FILES}
    contents['README.md'] = README.encode()
    manifest = {'bundle': 'who-resolution-v1', 'created_utc': datetime.now(timezone.utc).isoformat(),
                'files_sha256': {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}}
    contents['manifest.json'] = (json.dumps(manifest, indent=2) + '\n').encode()
    output = ROOT / 'outputs/hopper/who-resolution-experiment.zip'
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in contents.items():
            archive.writestr(f'who-resolution-v1/{name}', data)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise ValueError('ZIP integrity check failed')
        for name, digest in manifest['files_sha256'].items():
            if hashlib.sha256(archive.read(f'who-resolution-v1/{name}')).hexdigest() != digest:
                raise ValueError(f'Bundle checksum mismatch: {name}')
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_suffix('.zip.sha256').write_text(f'{digest}  {output.name}\n')
    print(f'Created and verified {output}: {len(contents)} files, {output.stat().st_size} bytes')


if __name__ == '__main__':
    main()
