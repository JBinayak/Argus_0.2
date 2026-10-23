#!/usr/bin/env python3
"""Portable verification of the approved EDI/RSU expansion-only train/val bundle."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath

ROLES={'metc':'train_development','pskus':'validation_development'}
CODE_MAP={1:'rub_palms',2:'rub_dorsum',3:'rub_interlaced_palms',4:'rub_finger_backs',5:'rub_thumb',6:'rub_fingertips'}
CLASSES=set(CODE_MAP.values())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()


def child(folder,name):
    p=PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or '\\' in name: raise ValueError('Unsafe relative path')
    path=folder/name
    if path.is_symlink() or not path.resolve().is_relative_to(folder.resolve()): raise ValueError('Unsafe file')
    return path


def verify(folder,decode=False):
    manifest=json.loads((folder/'manifest.json').read_text())
    actual={str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file() and p!=folder/'manifest.json'}
    assert actual==set(manifest['files_sha256'])
    for name,expected in manifest['files_sha256'].items(): assert sha(child(folder,name))==expected
    data=json.loads((folder/'dataset.json').read_text())
    approval=json.loads((folder/'approval.json').read_text())
    review=json.loads((folder/'visual-review.json').read_text())
    assert data['kind']=='trainval_expansion' and data['dataset_id']=='pilot-expansion-v1'
    assert data['collection_roles']==ROLES and data['reserved_test_accessed'] is False
    assert approval['status']=='approved_curated_subset' and approval['decision_author']=='assistant_under_user_authorization'
    assert approval['training_scope']=='six rubbing action labels only; no side, timing/compliance or automatic negative targets'
    assert sha(folder/'approval.json')==data['approval_sha256']
    assert sha(folder/'visual-review.json')==approval['visual_decisions_sha256']
    assert review['draft_sha256']==approval['draft_sha256']
    assert review['decision_author']==approval['decision_author']
    ids=set();groups={}; media_hash_roles={};decoded=0
    rows=data['segments']
    assert set(approval['accepted_clip_ids'])=={r['id'] for r in rows}
    assert len(approval['accepted_clip_ids'])==len(rows)
    assert {k for k,v in review['clips'].items() if v['decision']=='accept'}=={r['id'] for r in rows}
    for r in rows:
        assert r['id'] not in ids; ids.add(r['id'])
        assert r['action'] in CLASSES and r['split']==ROLES[r['collection']]
        assert r['training_approved']==(r['split']=='train_development')
        assert r['side_target'] is None and r['side_loss_enabled'] is False
        group=r['performance_group'];old=groups.setdefault(group,r['split']);assert old==r['split']
        old=media_hash_roles.setdefault(r['source_media_sha256'],r['split']);assert old==r['split']
        assert r['annotator_count']>=(2 if r['split']=='validation_development' else 1)
        assert r['source_code'] in range(1,7)
        assert r['action']==CODE_MAP[r['source_code']]
        assert r['license']==('CC-BY-4.0' if r['collection']=='metc' else 'CC-BY-SA-4.0')
        media=child(folder,r['media_path']);assert sha(media)==r['media_sha256']
        audit=json.loads(child(folder,r['frame_audit_path']).read_text())
        assert len(audit)==r['frame_count']>=16
        assert [a['source_frame_index'] for a in audit]==list(range(r['source_start_frame'],r['source_end_frame']))
        if decode:
            import av
            with av.open(str(media)) as video:
                s=video.streams.video[0];assert [s.width,s.height]==r['native_resolution']
                assert len(video.streams.audio)==0
                hashes=[hashlib.sha256(f.to_image().tobytes()).hexdigest() for f in video.decode(video=0)]
            assert hashes==[a['rgb_sha256'] for a in audit]
            decoded+=len(hashes)
    counts={s:dict(Counter(r['action'] for r in rows if r['split']==s)) for s in set(ROLES.values())}
    assert counts==data['counts']
    return {'verified':True,'kind':data['kind'],'clips':len(rows),'counts':counts,
            'performance_counts':{s:len({r['performance_group'] for r in rows if r['split']==s}) for s in set(ROLES.values())},
            'decoded_frames':decoded,'decode_skipped':not decode,'reserved_test_accessed':False,
            'manifest_sha256':sha(folder/'manifest.json')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('--decode',action='store_true')
    a=p.parse_args();print(json.dumps(verify(a.folder,a.decode),indent=2))
