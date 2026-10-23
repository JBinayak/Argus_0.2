#!/usr/bin/env python3
"""Freeze and package the caption/visibility diagnostic before GPU inference."""
import argparse
import json
from pathlib import Path
import shutil
import zipfile
from pilot_adjudication import ROOT,digest,verify_frozen
from jhu_caption_visibility import SOURCES,specification,load_inputs,PRIOR_RUN_NAME


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=ROOT/'outputs/hopper/jhu-caption-visibility-v1')
    args=p.parse_args();out=args.output_dir.resolve();archive=out.with_suffix('.zip')
    if out.exists() or archive.exists():raise ValueError('Use a fresh packet path')
    verify_frozen(ROOT/'data/annotations/pilot-adjudicated-v1')
    load_inputs(ROOT/'outputs/hopper'/PRIOR_RUN_NAME)
    spec=specification();spec_path=ROOT/'data/experiments/jhu-caption-visibility-v1.json'
    if spec_path.exists() and json.loads(spec_path.read_text())!=spec:raise ValueError('Specification already differs')
    spec_path.write_text(json.dumps(spec,indent=2)+'\n');out.mkdir(parents=True)
    for rel in [*('scripts/'+n for n in SOURCES),'scripts/hopper/run_jhu_caption_visibility.sh',
            'data/experiments/jhu-caption-visibility-v1.json','data/experiments/jhu-reviewed-excerpts-v1.json',
            'data/annotations/pilot-adjudication-seed-v1.json']:
        dest=out/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,dest)
    shutil.copytree(ROOT/'data/annotations/pilot-adjudicated-v1',out/'reference')
    (out/'README.md').write_text('# Caption / visibility diagnostic\n\n'
        'Use original Hopper .venv and existing outputs/jhu_reviewed_excerpts_7fkt36ng inputs.\n'
        'Run bash experiments/jhu-caption-visibility-v1/scripts/hopper/run_jhu_caption_visibility.sh from ~/argus-qwen.\n'
        'Four frozen conditions, 13 excerpts, 52 responses. Expected labels are read only by the post-inference scorer.\n')
    manifest={'training_approved':False,'files_sha256':{str(f.relative_to(out)):digest(f) for f in sorted(out.rglob('*')) if f.is_file()}}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file():z.write(f,out.name+'/'+str(f.relative_to(out)))
    with zipfile.ZipFile(archive) as z:
        if z.testzip():raise ValueError('ZIP corruption')
    archive.with_suffix('.zip.sha256').write_text(digest(archive)+'  '+archive.name+'\n')
    print(json.dumps({'archive':str(archive),'sha256':digest(archive),'bytes':archive.stat().st_size,
        'manifest_sha256':digest(out/'manifest.json')},indent=2))
