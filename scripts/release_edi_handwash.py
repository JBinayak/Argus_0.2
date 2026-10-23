#!/usr/bin/env python3
"""Release only visually accepted clips, retaining source licensing and role locks."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import zipfile
from acquire_edi_handwash import digest,write,SOURCES
from verify_expansion_bundle import verify


def release(root,draft,decisions,output):
    if output.exists(): raise ValueError('Use a fresh release directory')
    review=json.loads(decisions.read_text()); data=json.loads((draft/'draft.json').read_text())
    assert review['draft_sha256']==digest(draft/'draft.json')
    assert review['decision_author']=='assistant_under_user_authorization'
    rows={r['clip_id']:r for r in data['selected']}
    assert set(review['clips'])==set(rows)
    assert all(v['decision'] in {'accept','exclude'} and v['reason'] for v in review['clips'].values())
    accepted=[rows[k] for k,v in review['clips'].items() if v['decision']=='accept']
    if not accepted: raise ValueError('Nothing visually approved')
    source_info=json.loads((root/'acquisition.json').read_text())
    assert [(s['id'],s['md5'],s['license'],s['split']) for s in source_info['sources']]==[(s['id'],s['md5'],s['license'],s['split']) for s in SOURCES]
    output.mkdir(parents=True)
    approval={'status':'approved_curated_subset','decision_author':'assistant_under_user_authorization',
              'reviewed_utc':datetime.now(timezone.utc).isoformat(),
              'training_scope':'six rubbing action labels only; no side, timing/compliance or automatic negative targets',
              'accepted_clip_ids':[r['clip_id'] for r in accepted],
              'draft_sha256':digest(draft/'draft.json'),'visual_decisions_sha256':digest(decisions),
              'review_method':review['review_method'],'limitations':review['limitations']}
    write(output/'approval.json',approval);shutil.copyfile(decisions,output/'visual-review.json')
    write(output/'sources.json',source_info)
    shutil.copyfile(root/'collection-roles.json',output/'collection-roles.json')
    (output/'ATTRIBUTION.md').write_text(
        '# Source attribution and licenses\n\n'
        'Source: EDI and Riga Stradins University, Elsts and colleagues. These adapted clips are trimmed, silent excerpts of the following datasets; original pixels and frame order are retained.\n\n'
        '- METC: Hand Washing Video Dataset — METC Subset (2021), DOI https://doi.org/10.5281/zenodo.5808789, CC BY 4.0: https://creativecommons.org/licenses/by/4.0/.\n'
        '- PSKUS: Hand Washing Video Dataset (2021), DOI https://doi.org/10.5281/zenodo.4537209, CC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/. PSKUS adapted clips retain CC BY-SA 4.0.\n\n'
        'Original annotations are publisher-supplied human labels; Argus selected and visually reviewed these interiors. This aggregate does not replace individual source licenses or imply endorsement. Existing Argus pilot media are not redistributed in this expansion archive.\n')
    segments=[]
    for r in accepted:
        assert digest(draft/r['prepared_path'])==r['prepared_sha256']
        relative=Path('clips')/r['split']/(r['clip_id']+'.mp4');path=output/relative;path.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(draft/r['prepared_path'],path)
        audit_path=Path('audits')/(r['clip_id']+'.json');(output/audit_path).parent.mkdir(exist_ok=True)
        audit=[{'source_frame_index':r['start_frame']+i,'source_pts_seconds':t,'rgb_sha256':h}
               for i,(t,h) in enumerate(zip(r['source_pts_seconds'],r['native_rgb_sha256']))]
        write(output/audit_path,audit)
        segments.append({'id':r['clip_id'],'collection':r['collection'],'split':r['split'],
                         'performance_group':r['performance_group'],'action':r['action'],
                         'media_path':str(relative),'media_sha256':digest(path),'frame_count':r['frame_count'],
                         'native_resolution':r['resolution'],'rate':r['rate'],
                         'source_id':r['id'],'source_media_sha256':r['media_sha256'],
                         'source_start_frame':r['start_frame'],'source_end_frame':r['end_frame'],
                         'source_code':r['code'],'annotator_count':r['annotator_count'],
                         'source_annotations_sha256':[a['sha256'] for a in r['annotations']],
                         'frame_audit_path':str(audit_path),'training_approved':r['split']=='train_development',
                         'side_target':None,'side_loss_enabled':False,
                         'license':'CC-BY-4.0' if r['collection']=='metc' else 'CC-BY-SA-4.0'})
    dataset={'kind':'trainval_expansion','dataset_id':'pilot-expansion-v1','base_dataset':'pilot-text-clean-v1',
             'base_release_sha256':'ea7c106e97febc40d1a99b4972aa9d070dd111634933d0981826b9fd134b2bae',
             'approval_sha256':digest(output/'approval.json'),
             'collection_roles':{'metc':'train_development','pskus':'validation_development'},
             'participant_identity_verified':False,'reserved_test_accessed':False,'segments':segments,
             'counts':{s:dict(Counter(r['action'] for r in segments if r['split']==s)) for s in ['train_development','validation_development']},
             'model_input_policy':'Decoded pixels only; labels, IDs, dates, source clock, annotation attributes and procedure order are not model inputs.'}
    write(output/'dataset.json',dataset)
    shutil.copyfile(Path(__file__).parent/'verify_expansion_bundle.py',output/'verify_expansion_bundle.py')
    manifest={'files_sha256':{str(p.relative_to(output)):digest(p) for p in sorted(output.rglob('*')) if p.is_file()}}
    write(output/'manifest.json',manifest)
    result=verify(output,decode=True);write(root/'release-verification.json',result)
    archive=root.parent.parent/'outputs/pilot-expansion-v1-trainval.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(output.rglob('*')):
            if p.is_file(): z.write(p,'pilot-expansion-v1-trainval/'+str(p.relative_to(output)))
        assert z.testzip() is None
    archive.with_suffix('.zip.sha256').write_text(digest(archive)+'  '+archive.name+'\n')
    print('EXPANSION_RELEASED',archive,digest(archive),json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['root','draft','decisions','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();release(a.root.resolve(),a.draft.resolve(),a.decisions.resolve(),a.output.resolve())
