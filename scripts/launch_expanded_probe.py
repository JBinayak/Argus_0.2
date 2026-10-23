#!/usr/bin/env python3
"""Run one fixed follow-up on Hopper using existing verified assets and runtime."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path,PurePosixPath
import re
import shutil
import stat
import subprocess
import zipfile
from train_pilot_expanded import PLAN,CLASSES,sha256,write_json


def extract(archive,folder,expected):
    if sha256(archive)!=expected: raise ValueError('Input archive checksum differs')
    if folder.exists(): return
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if len(names)!=len(set(names)): raise ValueError('Duplicate ZIP members')
        if sum(i.file_size for i in z.infolist())>3_000_000_000: raise ValueError('Unexpected expansion size')
        for i in z.infolist():
            p=PurePosixPath(i.filename)
            if p.is_absolute() or '..' in p.parts or '\\' in i.filename or p.parts[0]!=archive.stem:
                raise ValueError('Unsafe ZIP member')
            if stat.S_ISLNK(i.external_attr>>16): raise ValueError('ZIP symlink')
        folder.mkdir(parents=True)
        z.extractall(folder)


def main(workspace,run_id):
    if not re.fullmatch(r'run-[0-9]{3}',run_id): raise ValueError('Unexpected run ID')
    scripts=Path(__file__).resolve().parent
    launch=json.loads((scripts/'launch-manifest.json').read_text())
    for name,sha in launch['files_sha256'].items():
        if Path(name).name!=name or sha256(scripts/name)!=sha: raise ValueError('Launcher changed')
    assert json.loads((scripts/'plan.json').read_text())==dict(PLAN,classes=CLASSES)
    root=workspace/'experiments/argus-supervised-expanded-v1';root.mkdir(parents=True,exist_ok=True)
    run=root/run_id
    if run.exists(): raise ValueError('Run already exists; preserve prior work')
    old=workspace/'experiments/argus-supervised-v1'
    repo=old/'source/vjepa2-204698b45b3712590f06245fbfba32d3be539812'
    checkpoint=old/'vjepa2_1_vitb_dist_vitG_384.pt';previous=old/'run-002/classifier.pt'
    for p in [repo,checkpoint,previous,old/'upstream.json',old/'runtime']:
        if not p.exists(): raise ValueError('Missing existing runtime asset: '+str(p))
    if shutil.disk_usage(root).free<4_000_000_000: raise ValueError('Need 4 GB free for preparation and outputs')
    extract(workspace/'outputs/pilot-text-clean-v1-trainval.zip',root/'base-inputs',PLAN['trainval_archive_sha256'])
    extract(workspace/'outputs/pilot-expansion-v1-trainval.zip',root/'expansion-inputs',PLAN['expansion_archive_sha256'])
    base=root/'base-inputs/pilot-text-clean-v1-trainval';expansion=root/'expansion-inputs/pilot-expansion-v1-trainval'
    python=workspace/'.venv/bin/python'
    command=[str(python),str(scripts/'train_pilot_expanded.py'),'--bundle',str(base),
             '--expansion',str(expansion),'--repo',str(repo),'--checkpoint',str(checkpoint),
             '--upstream',str(old/'upstream.json'),'--previous-head',str(previous),
             '--plan',str(scripts/'plan.json'),'--output',str(run)]
    environment=dict(os.environ);environment['PYTHONPATH']=str(old/'runtime')
    record={'experiment':PLAN['experiment'],'run':run_id,'status':'started',
            'started_utc':datetime.now(timezone.utc).isoformat(),'plan_sha256':sha256(scripts/'plan.json'),
            'launch_manifest_sha256':sha256(scripts/'launch-manifest.json'),'command':command,
            'reserved_test_accessed':False,'hyperparameter_search':False}
    write_json(root/(run_id+'-launch-record.json'),record)
    print('FIXED_PROBE_STARTED',run,flush=True)
    with (root/(run_id+'-training.log')).open('w') as log:
        subprocess.run(command,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True,cwd=workspace)
    verifier=[str(python),str(scripts/'verify_pilot_expanded_result.py'),str(run),'--replay',
              '--previous-head',str(previous),'--base',str(base),'--expansion',str(expansion)]
    with (root/(run_id+'-verification.json')).open('w') as log:
        subprocess.run(verifier,env=environment,stdout=log,stderr=subprocess.STDOUT,check=True,cwd=workspace)
    record['status']='completed_verified';record['completed_utc']=datetime.now(timezone.utc).isoformat()
    write_json(root/(run_id+'-launch-record.json'),record)
    archive=workspace/'outputs/pilot-supervised-expanded-v1-result.zip'
    if archive.exists(): raise ValueError('Result archive already exists')
    prefix='pilot-supervised-expanded-v1-result/'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(run.iterdir()):
            if p.is_file():z.write(p,prefix+p.name)
        for suffix in ['training.log','verification.json','launch-record.json']:
            z.write(root/(run_id+'-'+suffix),prefix+suffix)
        for p in sorted(scripts.iterdir()):
            if p.is_file():z.write(p,prefix+'source/'+p.name)
        assert z.testzip() is None
    archive.with_suffix('.zip.sha256').write_text(sha256(archive)+'  '+archive.name+'\n')
    result=json.loads((run/'result.json').read_text())
    summary={k:result[k] for k in ['selected_epoch','acceptance','elapsed_seconds']}
    summary.update(training_correct=result['training']['correct'],validation_correct=result['validation']['correct'],
                   previous_correct=result['previous_head_validation']['correct'],majority_correct=result['majority_baseline_validation']['correct'])
    print('FOLLOWUP_COMPLETE',archive,sha256(archive),archive.stat().st_size,json.dumps(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workspace',type=Path,default=Path.cwd());p.add_argument('--run-id',default='run-001')
    a=p.parse_args();main(a.workspace.resolve(),a.run_id)
