#!/usr/bin/env python3
"""After the active v3 run finishes, replay it and create a stable transfer archive."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def finish(root):
    base=Path.home()/'argus-qwen';run=root/'run-001'
    deadline=time.monotonic()+1800
    while time.monotonic()<deadline:
        try:
            record=json.loads((run/'run.json').read_text())
            if record['status']=='failed':raise RuntimeError(record.get('error','Training failed'))
            if (record['status']=='completed' and (run/'result-manifest.json').exists()
                    and 'CHOICES_COMPLETED train' in (root/'pipeline-001.log').read_text()):break
        except (FileNotFoundError,json.JSONDecodeError):pass
        time.sleep(10)
    else:raise TimeoutError('Training did not finish within the bounded follow-through window')
    time.sleep(3)
    subprocess.run([sys.executable,'-u',str(root/'replay_choices.py'),'--packet',str(base/'experiments/qwen8b-v2-prep/argus-qwen8b-v2'),
        '--driver',str(root/'refine_choices_v3.py'),'--run',str(run),'--cache',str(base/'weights/hf-qwen8b'),
        '--output',str(root/'replay-001')],check=True)
    files={p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*'))
           if p.is_file() and p.name not in ['follow-through-001.log','snapshot-manifest.json'] and '__pycache__' not in p.parts}
    (root/'snapshot-manifest.json').write_text(json.dumps({'files_sha256':files},indent=2)+'\n')
    archive=root.parent/'qwen8b-refinement-v3-run-001.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for name in sorted(files):z.write(root/name,root.name+'/'+name)
        z.write(root/'snapshot-manifest.json',root.name+'/snapshot-manifest.json')
        if z.testzip() is not None:raise ValueError('ZIP integrity check failed')
    digest=sha(archive)
    archive.with_suffix('.zip.sha256').write_text(digest+'  '+archive.name+'\n')
    ready={'archive_sha256':digest,'archive_bytes':archive.stat().st_size,
           'snapshot_manifest_sha256':sha(root/'snapshot-manifest.json'),'fresh_gpu_replay_passed':True}
    (root.parent/'qwen8b-refinement-v3-ready.json').write_text(json.dumps(ready,indent=2)+'\n')
    print('V3_ARCHIVE_READY',json.dumps(ready),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    finish(p.parse_args().root)
