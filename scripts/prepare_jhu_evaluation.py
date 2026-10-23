#!/usr/bin/env python3
"""Package the baseline diagnostic only after a reviewed reference is frozen."""
import argparse
import json
import shutil
import zipfile
from pathlib import Path
from pilot_adjudication import ROOT, SEED_PATH, digest, verify_frozen
from jhu_reviewed_excerpts import make_plan, SOURCES, prepare_video, PLAN_PATH


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'outputs/hopper/jhu-reviewed-excerpts-v1')
    args=parser.parse_args()
    reference_dir=args.reference_dir.expanduser().resolve(); refs=verify_frozen(reference_dir)
    # Verify local public clip bytes before packaging; inference later rechecks.
    if digest(ROOT/refs['jhu']['video_path'])!=refs['jhu']['video_sha256']: raise ValueError('Local JHU trim differs')
    plan,expected,excluded=make_plan(refs['jhu'])
    if PLAN_PATH.exists() and json.loads(PLAN_PATH.read_text())!=plan:
        raise ValueError('The versioned plan already exists with different contents')
    PLAN_PATH.write_text(json.dumps(plan,indent=2)+'\n')
    frames,windows=prepare_video(ROOT/refs['jhu']['video_path'],plan)
    out=args.output_dir.expanduser().resolve()
    if out.exists(): raise ValueError('Use a fresh output directory')
    out.mkdir(parents=True)
    for rel in (*('scripts/'+n for n in SOURCES),'scripts/evaluate_jhu_reviewed_excerpts.py',
                'scripts/hopper/run_jhu_reviewed_excerpts.sh','data/annotations/pilot-adjudication-seed-v1.json'):
        dest=out/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,dest)
    shutil.copytree(reference_dir,out/'reference')
    (out/'data/experiments').mkdir(parents=True)
    (out/'data/experiments/jhu-reviewed-excerpts-v1.json').write_text(json.dumps(plan,indent=2)+'\n')
    (out/'local-preparation.json').write_text(json.dumps({'training_approved':False,
        'reference_sha256':digest(reference_dir/'jhu-reference.json'),'expected':expected,'excluded_spans':excluded,
        'local_sample_windows':windows,'sampled_frame_count':len(frames),
        'hidden_control_excerpts':sum(r['group']=='hidden' for r in expected),
        'note':'Local decoding checked; actual Qwen preprocessing and GPU inference remain pending. No expected labels in the inference plan.'},indent=2)+'\n')
    preview=ROOT/'videos/review/jhu-reviewed-excerpts-v1'
    preview.mkdir(parents=True,exist_ok=True)
    from PIL import Image, ImageDraw
    for row in windows:
        sheet=Image.new('RGB',(576*len(row['indices']),344),'white');draw=ImageDraw.Draw(sheet)
        for j,(i,t) in enumerate(zip(row['indices'],row['sampled_clip_seconds'])):
            sheet.paste(frames[i],(576*j,24));draw.text((576*j+8,5),f'{row["id"]}: clip {t:.3f}s / original {t+9.6:.3f}s',fill='black')
        sheet.save(preview/(row['id']+'.jpg'),quality=92)
    (out/'README.md').write_text('# Reviewed Johns Hopkins baseline diagnostic\n\n'
        'Use the original Hopper .venv and Qwen3-VL-32B-Instruct. Upload the verified '\
        '02_johns_hopkins.mp4 trim to ~/argus-qwen/pilot/. Run:\n\n'
        '```bash\ncd ~/argus-qwen\nsource .venv/bin/activate\nbash experiments/jhu-reviewed-excerpts-v1/scripts/hopper/run_jhu_reviewed_excerpts.sh\n```\n\n'
        'The label-free plan is frozen from adjudicated annotations before inference. '\
        'Overlap is retained in the reference and excluded from this single-action task. '\
        'Absent hidden controls cannot establish abstention. This is development evaluation, not training approval.\n')
    files={str(p.relative_to(out)):digest(p) for p in out.rglob('*') if p.is_file()}
    (out/'manifest.json').write_text(json.dumps({'files_sha256':files,'training_approved':False},indent=2)+'\n')
    archive=out.with_suffix('.zip')
    if archive.exists(): raise ValueError('Bundle exists; use a fresh output path')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file(): z.write(p,out.name+'/'+str(p.relative_to(out)))
    with zipfile.ZipFile(archive) as z:
        if z.testzip(): raise ValueError('Bundle corruption')
    archive.with_suffix('.zip.sha256').write_text(digest(archive)+'  '+archive.name+'\n')
    print(f'Prepared {len(expected)} reviewed excerpts, {len(frames)} native samples: {archive}')


if __name__=='__main__':main()
