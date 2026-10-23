#!/usr/bin/env python3
"""Run the bounded v4 paired experiment serially; replay both arms, then package results."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def sha(path):
    value=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1048576),b''):value.update(block)
    return value.hexdigest()


def main(root):
    base=Path.home()/'argus-qwen';v3=base/'experiments/qwen8b-refinement-v3'
    packet=base/'experiments/qwen8b-v2-prep/argus-qwen8b-v2'
    environment=os.environ.copy();environment.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
        TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_DISABLED='true',OMP_NUM_THREADS='4')
    environment.pop('PYTHONPATH',None)
    for arm in ['language','vision']:
        common=[sys.executable,'-u',str(root/'refine_vision_v4.py'),'--arm',arm,'--packet',str(packet),
            '--driver',str(v3/'refine_choices_v3.py'),'--incumbent-run',str(v3/'run-001'),
            '--cache',str(base/'weights/hf-qwen8b')]
        for stage in ['smoke','train','replay']:
            output=root/(arm+'-'+stage+'-001');command=common+[stage,'--output',str(output)]
            if stage=='train':command+=['--smoke',str(root/(arm+'-smoke-001/run.json'))]
            if stage=='replay':command+=['--run',str(root/(arm+'-train-001'))]
            print('STARTING',arm,stage,flush=True)
            with (root/(arm+'-'+stage+'.log')).open('x') as log:
                subprocess.run(command,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)
            print('FINISHED',arm,stage,flush=True)
    reports={a:json.loads((root/(a+'-train-001/metrics.json')).read_text()) for a in ['language','vision']}
    incumbent=reports['language']['baseline'];control=reports['language']['selected'];candidate=reports['vision']['selected']
    if incumbent!=reports['vision']['baseline']:raise ValueError('Paired baseline mismatch')
    checks={'beats_incumbent_correct':candidate['correct']>incumbent['correct'],
        'beats_control_correct':candidate['correct']>control['correct'],
        'beats_incumbent_macro_f1':candidate['macro_f1']>incumbent['macro_f1'],
        'beats_control_macro_f1':candidate['macro_f1']>control['macro_f1'],
        'all_nine_classes_correct':all(v['correct']>0 for v in candidate['per_class'].values())}
    summary={'incumbent':incumbent,'language':control,'vision':candidate,'vision_gate':{'passed':all(checks.values()),'checks':checks},
        'reserved_test_accessed':False,'scope':'Repeated development split; one paired seed, no untouched test or deployment claim.'}
    (root/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    files={p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    (root/'snapshot-manifest.json').write_text(json.dumps({'files_sha256':files},indent=2)+'\n')
    archive=root.parent/'qwen8b-vision-v4-pair-001.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as bundle:
        for name in sorted(files):bundle.write(root/name,root.name+'/'+name)
        bundle.write(root/'snapshot-manifest.json',root.name+'/snapshot-manifest.json')
        if bundle.testzip() is not None:raise ValueError('ZIP CRC failure')
    ready={'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,
        'snapshot_manifest_sha256':sha(root/'snapshot-manifest.json'),'both_fresh_gpu_replays_passed':True}
    archive.with_suffix('.zip.sha256').write_text(ready['archive_sha256']+'  '+archive.name+'\n')
    (root.parent/'qwen8b-vision-v4-ready.json').write_text(json.dumps(ready,indent=2)+'\n')
    print('V4_READY',json.dumps(ready),flush=True)
    print('V4_COMPARISON',json.dumps({k:summary[k]['correct'] for k in ['incumbent','language','vision']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    main(parser.parse_args().root)
