#!/usr/bin/env python3
"""Build and package approved expansion-v2 frames, preserving all v1 inputs."""
import argparse
from collections import Counter
from datetime import datetime,timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from qwen8b_common import sha256,write_json,verify_packet,sample_indices
from prepare_qwen8b import fit
from verify_reviewed_expansion import verify

ROOT=Path(__file__).resolve().parents[1]
META=ROOT/'data/training/pilot-expansion-v2'
BASE=ROOT/'outputs/datasets/qwen8b-lora-v1'


def manifest(root):
    write_json(root/'manifest.json',{'files_sha256':{p.relative_to(root).as_posix():sha256(p)
               for p in sorted(root.rglob('*')) if p.is_file() and p!=root/'manifest.json'}})


def build(output):
    import av
    from PIL import Image,ImageDraw
    if output.exists():raise ValueError('Use a fresh draft directory')
    parent=verify_packet(BASE,pixels=True)
    review=json.loads((META/'visual-review.json').read_text())
    rubbing=json.loads((META/'review-draft.json').read_text())
    manual=json.loads((META/'manual-draft.json').read_text())
    if review['draft_sha256']!=sha256(META/'review-draft.json') or review['manual_draft_sha256']!=sha256(META/'manual-draft.json'):
        raise ValueError('Reviewed draft changed')
    all_candidates=rubbing['selected']+manual['selected']
    if set(review['clips'])!={r['clip_id'] for r in all_candidates}:raise ValueError('Review coverage differs')
    added=[r for r in all_candidates if review['clips'][r['clip_id']]['decision']=='accept']
    output.mkdir(parents=True);shutil.copytree(BASE/'frames',output/'frames')
    (output/'parent').mkdir()
    for name in ['dataset.json','manifest.json','plan.json','ATTRIBUTION.md']:shutil.copy2(BASE/name,output/'parent'/name)
    for name in ['visual-review.json','plan.json','acquisition.json','review-draft.json','manual-draft.json','additional-source.json']:
        shutil.copy2(META/name,output/('source-'+name if name!='visual-review.json' else name))
    shutil.copy2(ROOT/'scripts/verify_reviewed_expansion.py',output/'verify_reviewed_expansion.py')
    shutil.copy2(ROOT/'scripts/check_reviewed_expansion_processor.py',output/'check_reviewed_expansion_processor.py')
    (output/'provenance').mkdir()
    for source in ['data/sources/edi-handwash-v2/5808789-record.json',
                   'data/sources/edi-handwash-v2/4537209-record.json',
                   'data/sources/cdc-fight-germs-v1/source-page.html',
                   'data/sources/cdc-fight-germs-v1/reuse-policy.html']:
        shutil.copy2(ROOT/source,output/'provenance'/Path(source).name)
    rows=list(parent['segments']);native_verified=0;cached_path=None;cache={};post=[]
    # Group by source so every source is decoded once, verifying every added interval frame.
    for r in sorted(added,key=lambda r:(r['media_path'],r['start_frame'])):
        if cached_path!=r['media_path']:
            cached_path=r['media_path'];cache={}
            related=[x for x in added if x['media_path']==cached_path]
            if sha256(Path(cached_path))!=r['media_sha256']:raise ValueError('Source media changed')
            wanted={i for x in related for i in range(x['start_frame'],x['end_frame'])}
            sampled={x['start_frame']+i for x in related for i in sample_indices(x['end_frame']-x['start_frame'])}
            with av.open(cached_path) as v:
                count=0
                for i,f in enumerate(v.decode(video=0)):
                    count+=1
                    if i in wanted:
                        im=f.to_image();cache[i]=(hashlib.sha256(im.tobytes()).hexdigest(),float(f.pts*f.time_base),im if i in sampled else None)
            if count!=r['reported_frames'] or set(cache)!=wanted:raise ValueError('Native source decoding differs')
        start,end=r['start_frame'],r['end_frame'];n=end-start;indices=sample_indices(n)
        hashes=[cache[i][0] for i in range(start,end)];times=[cache[i][1] for i in range(start,end)]
        if hashes!=r['native_rgb_sha256'] or times!=r['source_pts_seconds']:raise ValueError('Native review audit differs')
        frames=[]
        for index in indices:
            original=cache[start+index][2];prepared=fit(original)
            rel=f"frames/{r['split']}/{r['clip_id']}/{index:05d}.png";target=output/rel;target.parent.mkdir(parents=True,exist_ok=True)
            prepared.save(target)
            frames.append({'path':rel,'native_index':index,'source_frame_index':start+index,
                           'seconds':times[index]-times[0],'source_rgb_sha256':hashes[index],
                           'rgb_sha256':hashlib.sha256(prepared.tobytes()).hexdigest()})
        audit=f"audits/{r['clip_id']}.json";(output/'audits').mkdir(exist_ok=True)
        write_json(output/audit,[{'source_frame_index':start+i,'source_pts_seconds':t,'rgb_sha256':h} for i,(t,h) in enumerate(zip(times,hashes))])
        rows.append({'id':r['clip_id'],'split':r['split'],'action':r['action'],'source_collection':r['collection'],
                     'performance_group':r['performance_group'],'source_media_sha256':r['media_sha256'],
                     'training_approved':r['split']=='train_development','native_frame_count':n,
                     'native_fps':float(Fraction(r['rate'])),'native_indices':indices,'frames':frames,
                     'source_id':r['id'],'source_start_frame':start,'source_end_frame':end,'frame_audit_path':audit,
                     'target_provenance':r.get('target_provenance','publisher-code consensus plus direct assistant visual review'),
                     'publisher_source_code':r.get('code'),'publisher_annotator_count':r.get('annotator_count',len(r['annotations'])),
                     'source_annotation_sha256':[a['sha256'] for a in r['annotations']],
                     'assistant_reviewed':True,'human_confirmed':False,'side_target':None,'side_loss_enabled':False,
                     'license':'CC-BY-4.0' if r['collection']=='metc' else ('CC-BY-SA-4.0' if r['collection']=='pskus' else r['license']),
                     'processor_timing':'Use exact frame.seconds via timestamp metadata; native indices alone need not be uniformly timed.'})
        native_verified+=n
        # One prepared midpoint per addition supports a second visual check after fitting.
        tile=Image.new('RGB',(576,344),'white');ImageDraw.Draw(tile).text((5,4),r['clip_id']+' '+r['action'],fill='black')
        with Image.open(output/frames[8]['path']) as im:tile.paste(im,(0,24))
        post.append(tile)
        print('BUILT',r['clip_id'],r['action'],flush=True)
    counts={s:dict(Counter(r['action'] for r in rows if r['split']==s)) for s in ['train_development','validation_development']}
    write_json(output/'dataset.json',{'dataset_id':'qwen8b-reviewed-v2','kind':'reviewed_pixel_trainval',
               'segments':rows,'counts':counts,'parent_manifest_sha256':sha256(BASE/'manifest.json'),
               'reserved_test_accessed':False,'native_addition_frames_verified':native_verified,
               'model_input_policy':'RGB frames, clip-relative native presentation timestamps and constant prompt only; labels and source/order metadata excluded.'})
    write_json(output/'approval.json',{'status':'prepared_pending_pixel_review','decision_author':'assistant_under_user_authorization',
               'accepted_addition_ids':[r['clip_id'] for r in added],'visual_review_sha256':sha256(output/'visual-review.json'),
               'scope':'Nine action labels only; no side, duration, quality or compliance supervision.'})
    attribution=(BASE/'ATTRIBUTION.md').read_text()+('\n\nSource: CDC, Fight Germs. Wash Your Hands! (2016), '
        'https://archive.cdc.gov/www_cdc_gov/digital-social-media-tools/cdctv/fight-germs-wash-hands/fight-germs-wash-hands.html . '
        'Original material is available without charge from CDC. Selected excerpts are used for internal action-recognition development; '
        'they are not a complete WHO technique/compliance reference. CDC/HHS/the U.S. Government do not endorse Argus, its models, or this dataset. '
        'Agency reuse policy: https://www.cdc.gov/other/agencymaterials.html . '
        'No CDC title/logo frames or promotional identity are selected as model inputs.\n')
    (output/'ATTRIBUTION.md').write_text(attribution)
    (output/'README.md').write_text('Reviewed dataset v2; see dataset.json, approval.json and ATTRIBUTION.md. '
        '137 training and 57 development-validation clips; 113 additions and 81 preserved inputs. '
        '16 ordered RGB frames per clip, 576x320; use exact frame.seconds with the pinned Qwen timestamp adapter. '
        'Only train_development may be fitted. '
        'Validation remains development data. Preserve parent inputs. All nine classes are represented, but non-rubbing validation remains small. '
        'New labels are assistant-reviewed, not newly human-confirmed. See dataset-card.md for scope and limitations. '
        'Old v1 trainer counts/controls are frozen and cannot consume this release unchanged. '
        'Run: python verify_reviewed_expansion.py .\n')
    shutil.copy2(ROOT/'docs/pilot-dataset-expansion-v2.md',output/'dataset-card.md')
    preview=ROOT/'outputs/experiments/expansion-v2-review/prepared';preview.mkdir(exist_ok=True)
    for start in range(0,len(post),6):
        sheet=Image.new('RGB',(1728,688),'white')
        for i,im in enumerate(post[start:start+6]):sheet.paste(im,((i%3)*576,(i//3)*344))
        sheet.save(preview/f'page-{start//6+1:02d}.jpg',quality=96)
    manifest(output);result=verify(output,pixels=True,require_released=False)
    write_json(META/'draft-verification.json',result)
    print('DRAFT_VERIFIED',json.dumps(result),flush=True)


def publish(draft,output):
    if output.exists():raise ValueError('Release directory already exists')
    review=json.loads((META/'pixel-review.json').read_text())
    if review['decision']!='approve' or review['draft_manifest_sha256']!=sha256(draft/'manifest.json'):
        raise ValueError('Prepared-pixel review not approved for this draft')
    processor=json.loads((draft/'processor-check.json').read_text())
    data=json.loads((draft/'dataset.json').read_text())
    parent=json.loads((draft/'parent/dataset.json').read_text())
    if (processor['passed'] is not True or processor['dataset_json_sha256']!=sha256(draft/'dataset.json')
            or processor['examples']!=len(data['segments'])
            or processor['parent_inputs_equivalent']!=len(parent['segments'])):
        raise ValueError('Processor check does not cover this dataset')
    verify(draft,pixels=True,require_released=False)
    shutil.copytree(draft,output)
    shutil.copy2(META/'pixel-review.json',output/'pixel-review.json')
    approval=json.loads((output/'approval.json').read_text());approval['status']='released_after_pixel_review'
    approval['released_utc']=datetime.now(timezone.utc).isoformat();approval['pixel_review_sha256']=sha256(output/'pixel-review.json')
    write_json(output/'approval.json',approval);manifest(output)
    result=verify(output,pixels=True)
    archive=output.with_suffix('.zip')
    if archive.exists():raise ValueError('Release archive already exists')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file():z.write(p,output.name+'/'+p.relative_to(output).as_posix())
        if z.testzip() is not None:raise ValueError('ZIP integrity failed')
    archive.with_suffix('.zip.sha256').write_text(sha256(archive)+'  '+archive.name+'\n')
    with tempfile.TemporaryDirectory(prefix='qwen8b-v2-portable-') as temp:
        with zipfile.ZipFile(archive) as z:z.extractall(temp)
        replay=verify(Path(temp)/output.name,pixels=True)
        if replay!=result:raise ValueError('Portable verification differs')
    write_json(META/'release.json',dict(result,archive_sha256=sha256(archive),archive_bytes=archive.stat().st_size,
                                      archive_path=str(archive.relative_to(ROOT)),new_training_started=False))
    for name in ['dataset.json','approval.json']:
        shutil.copy2(output/name,META/name)
    print('RELEASED',json.dumps(result),archive,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['build','publish'])
    p.add_argument('--output',type=Path,required=True);p.add_argument('--draft',type=Path)
    a=p.parse_args()
    if a.command=='build':build(a.output.resolve())
    elif a.draft is None:p.error('--draft required')
    else:publish(a.draft.resolve(),a.output.resolve())
