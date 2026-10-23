"""Validate reviewed training-only additions while keeping the parent release immutable."""
from collections import Counter
import hashlib
import json
from pathlib import Path,PurePosixPath


def sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1048576),b''):value.update(block)
    return value.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def child(root,name):
    part=PurePosixPath(name)
    if part.is_absolute() or '..' in part.parts or '\\' in name:raise ValueError('Unsafe overlay path')
    path=Path(root)/name
    if path.is_symlink() or not path.resolve().is_relative_to(Path(root).resolve()):raise ValueError('Overlay path escapes root')
    return path


def verify_draft(root,parent,selection_path,pixels=True):
    from PIL import Image
    manifest=read(root/'manifest.json');data=read(root/'dataset.json');selection=read(selection_path)
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=root/'manifest.json'}
    if actual!=set(manifest['files_sha256']):raise ValueError('Overlay inventory differs')
    for name,digest in manifest['files_sha256'].items():
        if sha(child(root,name))!=digest:raise ValueError('Overlay file changed: '+name)
    if data['selection_sha256']!=sha(selection_path) or data['parent_manifest_sha256']!=sha(parent/'manifest.json'):
        raise ValueError('Selection/parent binding differs')
    proof=data.get('source_member_proof')
    if proof is not None:
        range_path=selection_path.with_name('range-plan.json');ranges=read(range_path)
        if (proof['range_plan_sha256']!=sha(range_path) or proof['selection_sha256']!=sha(selection_path)
            or proof['source']!=selection['source'] or ranges['source']!=selection['source']):
            raise ValueError('Selective source acquisition binding differs')
        if [{k:v for k,v in r.items() if k!='method'} for r in proof['members']]!=ranges['members']:
            raise ValueError('Selective source member hashes differ')
    parent_rows=read(parent/'dataset.json')['segments'];old_ids={r['id'] for r in parent_rows}
    old_groups={r['performance_group'] for r in parent_rows};old_media={r.get('source_media_sha256') for r in parent_rows}
    val_pixels={f['rgb_sha256'] for r in parent_rows if r['split']=='validation_development' for f in r['frames']}
    expected={r['id']:r for r in selection['selected']};rows=data['selected']
    if len(rows)!=36 or len({r['id'] for r in rows})!=36 or set(expected)!={r['id'] for r in rows}:raise ValueError('Candidate IDs differ')
    if data['reserved_test_accessed'] or data['validation_changes']:raise ValueError('Evaluation scope changed')
    seen_frames=set()
    for row in rows:
        if any(row[k]!=v for k,v in expected[row['id']].items()):raise ValueError('Candidate metadata changed')
        if (row['id'] in old_ids or row['performance_group'] in old_groups or row['source_media_sha256'] in old_media
            or row['performance_group'] in selection['excluded_performance_groups']):raise ValueError('Existing source reused')
        if row['split']!='train_development' or row['source_collection']!='metc' or row['human_confirmed'] is not False:
            raise ValueError('Source/role/provenance differs')
        n=row['native_frame_count'];indices=[i*(n-1)//15 for i in range(16)]
        if n<16 or row['native_indices']!=indices or len(row['frames'])!=16:raise ValueError('Frame sampling differs')
        audit=row['native_frame_audit']
        if len(audit)!=n or [r['source_frame_index'] for r in audit]!=list(range(row['source_start_frame'],row['source_end_frame'])):
            raise ValueError('Native audit indices differ')
        times=[r['source_pts_seconds'] for r in audit]
        if any(b<=a for a,b in zip(times,times[1:])):raise ValueError('Native times are not strictly increasing')
        for frame,index in zip(row['frames'],indices):
            if (frame['native_index']!=index or frame['source_frame_index']!=row['source_start_frame']+index
                or frame['seconds']!=times[index]-times[0] or frame['source_rgb_sha256']!=audit[index]['rgb_sha256']):
                raise ValueError('Prepared-to-native frame mapping differs')
            if frame['path'] in seen_frames or frame['rgb_sha256'] in val_pixels:raise ValueError('Duplicate path or validation-pixel leakage')
            seen_frames.add(frame['path'])
            if pixels:
                with Image.open(child(root,frame['path'])) as image:
                    if image.mode!='RGB' or image.size!=(576,320) or hashlib.sha256(image.tobytes()).hexdigest()!=frame['rgb_sha256']:
                        raise ValueError('Prepared RGB pixels changed')
    return rows


def approved_rows(root,parent,selection_path,approval_path,pixels=True):
    rows=verify_draft(root,parent,selection_path,pixels=pixels);approval=read(approval_path)
    if (approval['status']!='approved_after_native_and_prepared_review' or approval['draft_manifest_sha256']!=sha(root/'manifest.json')
        or approval['selection_sha256']!=sha(selection_path) or approval['reserved_test_accessed'] or approval['validation_changes']):
        raise ValueError('No matching training-only approval')
    decisions=approval['clips']
    if set(decisions)!={r['id'] for r in rows} or any(d['decision'] not in ['accept','reject'] or not d['reason'] for d in decisions.values()):
        raise ValueError('Review does not cover every candidate')
    accepted=[r for r in rows if decisions[r['id']]['decision']=='accept']
    if not accepted:raise ValueError('No approved training additions')
    return accepted,{'draft_manifest_sha256':sha(root/'manifest.json'),'selection_sha256':sha(selection_path),
        'approval_sha256':sha(approval_path),'accepted_ids':[r['id'] for r in accepted],
        'counts':dict(Counter(r['action'] for r in accepted)),'parent_manifest_sha256':sha(parent/'manifest.json')}
