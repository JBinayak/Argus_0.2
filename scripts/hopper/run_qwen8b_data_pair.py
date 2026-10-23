#!/usr/bin/env python3
"""Run the v5 data comparison with matched updates and independent fresh replays."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1048576),b''):digest.update(block)
    return digest.hexdigest()


def gate(incumbent,control,candidate):
    checks={'beats_incumbent_correct':candidate['correct']>incumbent['correct'],
        'beats_control_correct':candidate['correct']>control['correct'],
        'beats_incumbent_macro_f1':candidate['macro_f1']>incumbent['macro_f1'],
        'beats_control_macro_f1':candidate['macro_f1']>control['macro_f1'],
        'all_nine_classes_correct':len(candidate['per_class'])==9 and all(v['correct']>0 for v in candidate['per_class'].values())}
    return {'passed':all(checks.values()),'checks':checks}


def main(root):
    base=Path.home()/'argus-qwen';v3=base/'experiments/qwen8b-refinement-v3';v4=base/'experiments/qwen8b-vision-v4'
    packet=base/'experiments/qwen8b-v2-prep/argus-qwen8b-v2'
    environment=os.environ.copy();environment.update(PYTHONNOUSERSITE='1',PYTHONDONTWRITEBYTECODE='1',
        TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',WANDB_DISABLED='true',OMP_NUM_THREADS='4')
    environment.pop('PYTHONPATH',None)
    common=[sys.executable,'-u',str(root/'refine_data_v5.py'),'--packet',str(packet),
        '--v3-driver',str(v3/'refine_choices_v3.py'),'--v4-driver',str(v4/'refine_vision_v4.py'),
        '--incumbent-run',str(v4/'vision-train-001'),'--overlay',str(base/'experiments/qwen8b-train-v3-review'),
        '--selection',str(root/'selection.json'),'--approval',str(root/'approval.json'),
        '--cache',str(base/'weights/hf-qwen8b')]
    with (root/'cpu.log').open('x') as log:
        subprocess.run(common+['cpu-check','--arm','old','--output',str(root/'cpu-001')],env=environment,
            stdout=log,stderr=subprocess.STDOUT,check=True)
    proof=json.loads((root/'cpu-001/cpu-check.json').read_text())
    if proof!=json.loads((root/'local-cpu-check.json').read_text()):raise ValueError('Local/Hopper CPU proofs differ')
    print('LOCAL_HOPPER_INPUTS_EXACT',proof['examples'],flush=True)
    for arm in ['old','added']:
        for stage in ['smoke','train','replay']:
            output=root/(arm+'-'+stage+'-001')
            command=common+[stage,'--arm',arm,'--output',str(output),'--cpu-check',str(root/'cpu-001/cpu-check.json')]
            if stage=='train':command+=['--smoke',str(root/(arm+'-smoke-001/run.json'))]
            if stage=='replay':command+=['--run',str(root/(arm+'-train-001'))]
            print('STARTING',arm,stage,flush=True)
            with (root/(arm+'-'+stage+'.log')).open('x') as log:
                subprocess.run(command,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True)
            print('FINISHED',arm,stage,flush=True)
    reports={a:json.loads((root/(a+'-train-001/metrics.json')).read_text()) for a in ['old','added']}
    incumbent=reports['old']['baseline'];control=reports['old']['selected'];candidate=reports['added']['selected']
    if incumbent!=reports['added']['baseline']:raise ValueError('Paired baseline mismatch')
    summary={'incumbent':incumbent,'old':control,'added':candidate,'added_gate':gate(incumbent,control,candidate),
        'reserved_test_accessed':False,'validation_changes':False,
        'scope':'One matched seed with repeated development validation. New labels have sampled assistant review; no untouched-test or deployment claim.'}
    (root/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    files={p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}
    (root/'snapshot-manifest.json').write_text(json.dumps({'files_sha256':files},indent=2)+'\n')
    archive=root.parent/'qwen8b-data-v5-pair-001.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as bundle:
        for name in sorted(files):bundle.write(root/name,root.name+'/'+name)
        bundle.write(root/'snapshot-manifest.json',root.name+'/snapshot-manifest.json')
        if bundle.testzip() is not None:raise ValueError('ZIP CRC failure')
    ready={'archive_sha256':sha(archive),'archive_bytes':archive.stat().st_size,
        'snapshot_manifest_sha256':sha(root/'snapshot-manifest.json'),'both_fresh_gpu_replays_passed':True,
        'local_hopper_cpu_inputs_exact':True}
    archive.with_suffix('.zip.sha256').write_text(ready['archive_sha256']+'  '+archive.name+'\n')
    (root.parent/'qwen8b-data-v5-ready.json').write_text(json.dumps(ready,indent=2)+'\n')
    print('V5_READY',json.dumps(ready),flush=True)
    print('V5_COMPARISON',json.dumps({k:summary[k]['correct'] for k in ['incumbent','old','added']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    main(parser.parse_args().root)
