#!/usr/bin/env python3
"""Portable verifier for the reviewed v2 pixel dataset; no model or network needed."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path, PurePosixPath

CLASSES=['dry_hands','insufficient_visibility','rub_dorsum','rub_finger_backs','rub_fingertips',
         'rub_interlaced_palms','rub_palms','rub_thumb','water_contact']
ROLES={'who':'train_development','jhu':'train_development','metc':'train_development',
       'safe_hands':'validation_development','pskus':'validation_development','cdc_fight_germs':'validation_development'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()


def child(root,name):
    p=PurePosixPath(name)
    if not name or p.is_absolute() or '..' in p.parts or '\\' in name:raise ValueError('Unsafe path')
    out=root/name
    if out.is_symlink() or not out.resolve().is_relative_to(root.resolve()):raise ValueError('Unsafe file')
    return out


def check_rows(rows):
    ids=set();groups={};sources={};pixels={};counts={s:Counter() for s in set(ROLES.values())}
    for r in rows:
        split=r['split']
        if (r['id'] in ids or ROLES.get(r['source_collection'])!=split or r['action'] not in CLASSES
                or r['training_approved']!=(split=='train_development')
                or r.get('side_target') is not None or r.get('side_loss_enabled',False)):
            raise ValueError('Duplicate ID, changed role, reserved input or unapproved target')
        ids.add(r['id']);counts[split][r['action']]+=1
        for mapping,key in [(groups,r['performance_group']),(sources,r['source_media_sha256'])]:
            if mapping.setdefault(key,split)!=split:raise ValueError('Source/performance crosses splits')
        n=r['native_frame_count'];indices=[i*(n-1)//15 for i in range(16)]
        if n<16 or r['native_indices']!=indices or len(r['frames'])!=16:raise ValueError('Sampling differs')
        if not math.isfinite(r['native_fps']) or r['native_fps']<=0:raise ValueError('Invalid source FPS')
        last=-1
        for index,f in zip(indices,r['frames']):
            expected=f"frames/{split}/{r['id']}/{index:05d}.png"
            if f['path']!=expected or f['native_index']!=index or not math.isfinite(f['seconds']) or f['seconds']<last:
                raise ValueError('Frame identity/order differs')
            last=f['seconds']
            if pixels.setdefault(f['rgb_sha256'],split)!=split:raise ValueError('Identical prepared frame crosses splits')
    return {s:dict(c) for s,c in counts.items()}


def verify(folder,pixels=True,require_released=True):
    folder=Path(folder)
    manifest=json.loads((folder/'manifest.json').read_text())
    actual={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file() and p!=folder/'manifest.json'}
    if actual!=set(manifest['files_sha256']):raise ValueError('Missing or extra dataset file')
    for name,expected in manifest['files_sha256'].items():
        if sha(child(folder,name))!=expected:raise ValueError('File checksum differs: '+name)
    data=json.loads((folder/'dataset.json').read_text());approval=json.loads((folder/'approval.json').read_text())
    if data['dataset_id']!='qwen8b-reviewed-v2' or data['reserved_test_accessed'] is not False:raise ValueError('Wrong dataset')
    if require_released and approval['status']!='released_after_pixel_review':raise ValueError('Pixel review not approved')
    counts=check_rows(data['segments'])
    if counts!=data['counts']:raise ValueError('Coverage differs')
    if any(set(c)!=set(CLASSES) for c in counts.values()):raise ValueError('Nine-class coverage incomplete')
    parent=json.loads((folder/'parent/dataset.json').read_text());parent_manifest=json.loads((folder/'parent/manifest.json').read_text())
    if sha(folder/'parent/manifest.json')!=data['parent_manifest_sha256']:raise ValueError('Parent binding changed')
    if sha(folder/'parent/dataset.json')!=parent_manifest['files_sha256']['dataset.json']:raise ValueError('Parent labels changed')
    by_id={r['id']:r for r in data['segments']}
    for r in parent['segments']:
        if by_id.get(r['id'])!=r:raise ValueError('Original clip labels/roles/input metadata changed')
        for f in r['frames']:
            if sha(child(folder,f['path']))!=parent_manifest['files_sha256'][f['path']]:raise ValueError('Original PNG bytes changed')
    added=[r for r in data['segments'] if r['id'] not in {p['id'] for p in parent['segments']}]
    review=json.loads((folder/'visual-review.json').read_text())
    if {r['id'] for r in added}!={k for k,v in review['clips'].items() if v['decision']=='accept'}:
        raise ValueError('Unapproved added clip')
    if set(approval['accepted_addition_ids'])!={r['id'] for r in added}:raise ValueError('Approval ID mismatch')
    for r in added:
        audit=json.loads(child(folder,r['frame_audit_path']).read_text())
        if len(audit)!=r['native_frame_count']:raise ValueError('Native audit count differs')
        if [a['source_frame_index'] for a in audit]!=list(range(r['source_start_frame'],r['source_end_frame'])):
            raise ValueError('Native audit indices differ')
        origin=audit[0]['source_pts_seconds']
        for index,f in zip(r['native_indices'],r['frames']):
            if (f['source_rgb_sha256']!=audit[index]['rgb_sha256'] or f['source_frame_index']!=audit[index]['source_frame_index']
                    or not math.isclose(f['seconds'],audit[index]['source_pts_seconds']-origin,abs_tol=1e-9)):
                raise ValueError('Native presentation timestamp/hash mapping differs')
    verified=0
    if pixels:
        from PIL import Image
        for r in data['segments']:
            for f in r['frames']:
                with Image.open(child(folder,f['path'])) as im:
                    if im.mode!='RGB' or im.size!=(576,320) or hashlib.sha256(im.tobytes()).hexdigest()!=f['rgb_sha256']:
                        raise ValueError('Prepared RGB differs')
                verified+=1
    return {'verified':True,'dataset_id':data['dataset_id'],'clips':len(data['segments']),
            'original_clips_preserved':len(parent['segments']),'added_clips':len(added),'counts':counts,
            'prepared_frames_verified':verified,'native_addition_frames_audited':sum(r['native_frame_count'] for r in added),
            'manifest_sha256':sha(folder/'manifest.json'),'reserved_test_accessed':False,
            'participant_independence_verified':False}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--hashes-only',action='store_true')
    a=p.parse_args();print(json.dumps(verify(a.folder,not a.hashes_only),indent=2))
