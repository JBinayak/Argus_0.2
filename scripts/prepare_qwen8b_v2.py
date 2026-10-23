#!/usr/bin/env python3
"""Package the fixed reviewed dataset and v2 trainer; preserve all v1 artifacts."""
import argparse
import json
from pathlib import Path
import shutil
import zipfile

from qwen8b_v2_common import PLAN,sha256,write_json,verify_packet


def build(repo,output):
    data=repo/'outputs/datasets/qwen8b-reviewed-v2'
    verify_packet(data,pixels=True)
    if output.exists():raise ValueError('Use a fresh launch packet directory')
    output.mkdir(parents=True)
    shutil.copytree(data,output/'data')
    write_json(output/'experiment-plan.json',PLAN)
    (output/'scripts/hopper').mkdir(parents=True)
    for name in ['qwen8b_common.py','qwen8b_v2_common.py','verify_reviewed_expansion.py',
                 'run_qwen8b_v2.py','score_qwen8b_v2.py','test_qwen8b_v2.py']:
        shutil.copy2(repo/'scripts'/name,output/'scripts'/name)
    for name in ['setup_qwen8b_v2.sh','run_qwen8b_v2.sh','qwen8b-requirements.txt']:
        shutil.copy2(repo/'scripts/hopper'/name,output/'scripts/hopper'/name)
    (output/'processor').mkdir()
    reference=json.loads((data/'processor-check.json').read_text())['processor_files_sha256']
    for name,expected in reference.items():
        source=repo/'outputs/models/qwen8b-processor'/name
        if sha256(source)!=expected:raise ValueError('Reviewed processor asset changed')
        shutil.copy2(source,output/'processor'/name)
    shutil.copy2(repo/'docs/qwen8b-v2-launch.md',output/'README.md')
    write_json(output/'packet-manifest.json',{'files_sha256':{p.relative_to(output).as_posix():sha256(p)
              for p in sorted(output.rglob('*')) if p.is_file()}})
    print('BUILT',output,flush=True)


def archive(packet,destination):
    from run_qwen8b_v2 import verify_source
    verify_source(packet);verify_packet(packet/'data',pixels=True)
    check=json.loads((packet.parent/'argus-qwen8b-v2-cpu-check.json').read_text())
    if not check['passed'] or check['packet_manifest_sha256']!=sha256(packet/'packet-manifest.json'):
        raise ValueError('CPU check must pass on this packet before packaging')
    if destination.exists() or destination.with_suffix('.zip.sha256').exists():raise ValueError('Archive exists')
    with zipfile.ZipFile(destination,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(packet.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:z.write(p,packet.name+'/'+p.relative_to(packet).as_posix())
        if z.testzip() is not None:raise ValueError('ZIP integrity failure')
    destination.with_suffix('.zip.sha256').write_text(sha256(destination)+'  '+destination.name+'\n')
    print('PACKAGED',destination,sha256(destination),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['build','package'])
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--packet',type=Path,default=Path('outputs/hopper/argus-qwen8b-v2'))
    p.add_argument('--archive',type=Path,default=Path('outputs/hopper/argus-qwen8b-v2.zip'))
    a=p.parse_args()
    if a.command=='build':build(a.repo.resolve(),a.packet.resolve())
    else:archive(a.packet.resolve(),a.archive.resolve())
