#!/usr/bin/env python3
"""Prepare and validate reviewer corrections; never infer human confirmation."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED_PATH = ROOT / 'data/annotations/pilot-adjudication-seed-v1.json'
LABELS = {'wet_hands', 'apply_soap', 'rub_palms', 'rub_dorsum', 'rub_interlaced_palms',
          'rub_finger_backs', 'rub_thumb', 'rub_fingertips', 'rinse_hands', 'dry_hands',
          'close_tap_with_towel', 'transition', 'other_action', 'idle', 'insufficient_visibility',
          'out_of_scope'}
SIDES = {'left', 'right', 'both', 'unknown', 'not_applicable'}
VISIBILITY = {'clear', 'partial', 'insufficient', 'not_applicable'}
ASYMMETRIC = {'rub_dorsum', 'rub_finger_backs', 'rub_thumb', 'rub_fingertips'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def seed_document():
    manifest = json.loads((ROOT/'data/sources/qwen-pilot-trims.json').read_text())
    videos = []
    for key, filename, title in [('who', 'who-reviewer-return.json', 'WHO · video 1'),
                                  ('jhu', 'johns-hopkins-reviewer-return.json', 'Johns Hopkins · video 2')]:
        path = ROOT/'data/annotations'/filename
        source = json.loads(path.read_text())
        trim = next(c for c in manifest['clips'] if c['number'] == source['source_video_number'])
        is_who = key == 'who'
        video_path = source['clip_path'] if is_who else source['source_video_path']
        offset = trim['source_start_seconds']
        video_sha = source['clip_sha256'] if is_who else source['source_video_sha256']
        if digest(ROOT/video_path) != video_sha: raise ValueError('Review video differs from submission')
        clip_sha = digest(ROOT/trim['output_path'])
        segments = []
        for row in source['segments']:
            a = row['clip_start_seconds'] if is_who else row['source_start_seconds']
            b = row['clip_end_seconds'] if is_who else row['source_end_seconds']
            candidate = row.get('interpretation_candidate')
            if candidate:
                a, b = candidate['source_start_seconds'], candidate['source_end_seconds']
            action = row['proposed_action'] or 'out_of_scope'
            segments.append({'id': row['id'], 'origin_id': row['id'], 'start_seconds': a,
                'end_seconds': b, 'action': action, 'side': row['side'], 'visibility': row['visibility'],
                'boundary_quality': 'approximate', 'review_status': 'pending', 'notes': '',
                'submitted_description': row['submitted_description'],
                'question': (candidate['note']+' Confirm from original-video playback. ' if candidate else '') +
                    ('Check contact and motion, boundaries and receiving-hand switches. ' if action in ASYMMETRIC else 'Check the visible action and boundaries. ') +
                    ('Confirm hidden hands; do not infer their action.' if action == 'insufficient_visibility' else 'Set visibility; leave side unknown when it cannot be established.')})
        issues = []
        if not is_who:
            for i,(a,b) in enumerate(((20,21),(52,53)),1):
                segments.append({'id': f'JHU-GAP-{i:02d}', 'origin_id': None, 'start_seconds': a,
                    'end_seconds': b, 'action': None, 'side': 'unknown', 'visibility': None,
                    'boundary_quality': 'approximate', 'review_status': 'pending', 'notes': '',
                    'submitted_description': 'No submitted action for this interval.',
                    'question': 'Review the gap and assign a visible action, transition or insufficient visibility. Do not fill from expected order.'})
            issues.append({'id': 'ambiguous_time_tokens', 'start_seconds': 9.5, 'status': 'pending',
                'note': '', 'question': 'Confirm/correct wetting boundaries from playback. The submission says 0:95 and 14:00; 9.5–14 s is only a navigation proposal.'})
            segments.sort(key=lambda r: (r['start_seconds'], r['end_seconds'], r['id']))
        videos.append({'id': key, 'title': title, 'review_video_path': video_path,
            'review_video_sha256': video_sha, 'video_url': f'media/{key}.mp4',
            'duration_seconds': 71 if is_who else 85.682, 'native_fps': 25 if is_who else 30000/1001,
            'clock': 'trimmed_clip_seconds' if is_who else 'original_video_seconds',
            'scope_seconds': [0,71] if is_who else [9.6,69.8],
            'trim_path': trim['output_path'], 'trim_sha256': clip_sha,
            'original_seconds_offset': offset, 'analysis_duration_seconds': round(trim['source_end_seconds']-offset,6),
            'submission_path': str(path.relative_to(ROOT)), 'submission_sha256': digest(path),
            'allowed_overlap': [] if is_who else [{'start_seconds':28,'end_seconds':29,
                'origin_ids':['JHU-RETURN-07','JHU-RETURN-08'],
                'actions':['rub_dorsum','rub_interlaced_palms'], 'confirmed_by':'user'}],
            'issues': issues, 'segments': segments})
    return {'schema_version':1, 'review_id':'pilot-adjudication-v1', 'status':'pending_human_adjudication',
            'training_approved':False, 'reviewer':'', 'videos':videos}


def timeline(video):
    """Partition scope into atomic spans; retain overlapping actions explicitly."""
    lo,hi = video['scope_seconds']
    points = {lo,hi}
    for r in video['segments']:
        if number(r['start_seconds']) and number(r['end_seconds']):
            if r['end_seconds'] > lo and r['start_seconds'] < hi:
                points.update((max(lo,r['start_seconds']),min(hi,r['end_seconds'])))
    points = sorted(points)
    spans = []
    for a,b in zip(points,points[1:]):
        rows = [r for r in video['segments'] if number(r['start_seconds']) and number(r['end_seconds'])
                and r['start_seconds'] <= a and r['end_seconds'] >= b]
        spans.append({'start_seconds':a,'end_seconds':b,'rows':rows})
    return spans


def validate_return(document, seed):
    errors = []
    if (document.get('schema_version') != 1 or document.get('review_id') != seed['review_id']
            or document.get('training_approved') is not False
            or not isinstance(document.get('reviewer'),str)):
        return {'ready':False,'errors':['Wrong review schema, identity, reviewer field or training flag.']}
    if document.get('review_type','human_review') not in ('human_review','assistant_adjudication'):
        errors.append('Unknown review provenance type.')
    if document.get('review_type')=='assistant_adjudication' and not document.get('user_authorization'):
        errors.append('Assistant adjudication must record the user authorization.')
    if not document['reviewer'].strip(): errors.append('Enter a reviewer name or alias.')
    if not isinstance(document.get('videos'),list) or [v.get('id') for v in document['videos']] != [v['id'] for v in seed['videos']]:
        return {'ready':False,'errors':errors+['Missing, duplicated or reordered video identities.']}
    counts = {}
    for v,original in zip(document['videos'],seed['videos']):
        vid = v['id']; count = 0
        for k,val in original.items():
            if k not in ('segments','issues') and v.get(k) != val: errors.append(f'{vid}: immutable {k} differs.')
        if not isinstance(v.get('segments'),list) or not v['segments']:
            errors.append(f'{vid}: missing segments.');continue
        ids = set(); origins = {r['id'] for r in original['segments']}
        safe_rows = True
        for r in v['segments']:
            if (not isinstance(r,dict) or not isinstance(r.get('id'),str) or not r['id'] or r['id'] in ids):
                errors.append(f'{vid}: invalid/duplicate segment ID.');safe_rows=False;continue
            ids.add(r['id']); label = f'{vid}/{r["id"]}'
            if r.get('origin_id') is not None and r.get('origin_id') not in origins: errors.append(f'{label}: unknown origin.')
            a,b = r.get('start_seconds'),r.get('end_seconds')
            if not number(a) or not number(b) or not 0 <= a < b <= v['duration_seconds']:
                errors.append(f'{label}: invalid bounds.');safe_rows=False;continue
            if not isinstance(r.get('notes'),str) or r.get('review_status') not in ('pending','confirmed','needs_help'):
                errors.append(f'{label}: invalid review fields.')
            lo,hi = original['scope_seconds']
            if b <= lo or a >= hi: continue
            count += 1
            if r.get('review_status') != 'confirmed': errors.append(f'{label}: adjudication pending.')
            if r.get('action') not in LABELS-{'out_of_scope'}: errors.append(f'{label}: choose an in-scope action.')
            if r.get('side') not in SIDES: errors.append(f'{label}: invalid side.')
            if r.get('visibility') not in VISIBILITY-{'not_applicable'}: errors.append(f'{label}: set visibility.')
            if r.get('boundary_quality') not in ('approximate','refined'): errors.append(f'{label}: mark boundary quality.')
            if (r.get('action') == 'insufficient_visibility') != (r.get('visibility') == 'insufficient'):
                errors.append(f'{label}: hidden-action/visibility mismatch.')
            if r.get('action') in ASYMMETRIC and r.get('side') == 'not_applicable': errors.append(f'{label}: asymmetric receiving side must be left/right/both/unknown.')
            if r.get('action') == 'insufficient_visibility' and r.get('side') not in ('unknown','not_applicable'):
                errors.append(f'{label}: hidden hands cannot establish side.')
        counts[vid] = count
        if safe_rows:
            for span in timeline(v):
                a,b,rows = span['start_seconds'],span['end_seconds'],span['rows']
                if not rows: errors.append(f'{vid}: uncovered {a:g}–{b:g} seconds.')
                if len(rows) > 1:
                    allowed = any(a >= p['start_seconds']-1e-8 and b <= p['end_seconds']+1e-8
                        and len(rows)==2 and {r.get('origin_id') for r in rows}==set(p['origin_ids'])
                        and {r.get('action') for r in rows}==set(p['actions']) for p in original['allowed_overlap'])
                    if not allowed: errors.append(f'{vid}: unsupported overlap {a:g}–{b:g} seconds.')
            for p in original['allowed_overlap']:
                for span in timeline(v):
                    if span['start_seconds'] < p['end_seconds'] and span['end_seconds'] > p['start_seconds']:
                        if {r.get('action') for r in span['rows']} != set(p['actions']):
                            errors.append(f'{vid}: preserve confirmed dual actions at {p["start_seconds"]}–{p["end_seconds"]} seconds.')
        if not isinstance(v.get('issues'),list) or [i.get('id') for i in v['issues']] != [i['id'] for i in original['issues']]:
            errors.append(f'{vid}: issue checklist differs.')
        else:
            for issue,frozen in zip(v['issues'],original['issues']):
                if any(issue.get(k) != frozen[k] for k in ('id','start_seconds','question')):
                    errors.append(f'{vid}: issue identity changed.')
                if issue.get('status') != 'resolved' or not isinstance(issue.get('note'),str) or not issue['note'].strip():
                    errors.append(f'{vid}/{issue["id"]}: resolve the question with a note.')
    return {'ready':not errors,'errors':errors,'in_scope_row_counts':counts}


def reference_documents(document, seed):
    check=validate_return(document,seed)
    if not check['ready']: raise ValueError('\n'.join(check['errors']))
    refs = {}
    for video in document['videos']:
        rows = []
        lo,hi = video['scope_seconds']; offset = video['original_seconds_offset']
        shift = 0 if video['clock']=='trimmed_clip_seconds' else offset
        for r in video['segments']:
            a,b = max(lo,r['start_seconds']),min(hi,r['end_seconds'])
            if a >= b: continue
            rows.append({k:r[k] for k in ('id','origin_id','action','side','visibility','boundary_quality','notes')} |
                {'start_seconds':round(a-shift,6),'end_seconds':round(b-shift,6),
                 'human_confirmed':document.get('review_type','human_review')=='human_review',
                 'assistant_reviewed':document.get('review_type')=='assistant_adjudication'})
        refs[video['id']] = {'schema_version':1,'reference_id':f'{video["id"]}-adjudicated-v1',
            'status':'adjudicated_development_reference','training_approved':False,
            'review_type':document.get('review_type','human_review'),
            'user_authorization':document.get('user_authorization'),
            'reviewer':document['reviewer'],'video_path':video['trim_path'],'video_sha256':video['trim_sha256'],
            'duration_seconds':round(video['analysis_duration_seconds'],6),'original_seconds_offset':offset,
            'submission_path':video['submission_path'],'submission_sha256':video['submission_sha256'],
            'segments':sorted(rows,key=lambda r:(r['start_seconds'],r['end_seconds'],r['id'])),
            'allowed_overlap':[{'start_seconds':round(p['start_seconds']-shift,6),'end_seconds':round(p['end_seconds']-shift,6),
                'actions':p['actions'],'confirmed_by':'user'} for p in video['allowed_overlap']],
            'limitations':'Reviewed development videos; side unknown does not establish bilateral coverage. Approximate boundaries remain approximate. Video 2 intentional overlap is multi-label. No automatic training approval.'}
    return refs


def freeze(document, seed, destination):
    refs=reference_documents(document,seed)
    destination=Path(destination)
    if destination.exists(): raise ValueError('Use a fresh output directory; frozen references are immutable.')
    destination.mkdir(parents=True)
    (destination/'review-return.json').write_text(json.dumps(document,indent=2)+'\n')
    for key,ref in refs.items():
        ref['review_return_sha256']=digest(destination/'review-return.json')
        (destination/f'{key}-reference.json').write_text(json.dumps(ref,indent=2)+'\n')
    manifest = {'frozen_utc':datetime.now(timezone.utc).isoformat(),'training_approved':False,
        'seed_sha256':digest(SEED_PATH),'files_sha256':{p.name:digest(p) for p in sorted(destination.glob('*.json'))}}
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return refs


def verify_frozen(folder, seed=None):
    folder=Path(folder)
    seed=json.loads(SEED_PATH.read_text()) if seed is None else seed
    manifest=json.loads((folder/'manifest.json').read_text())
    required={'review-return.json','who-reference.json','jhu-reference.json'}
    if (manifest.get('training_approved') is not False or set(manifest.get('files_sha256',{}))!=required
            or manifest['seed_sha256']!=digest(SEED_PATH)):
        raise ValueError('Frozen reference manifest differs')
    for name,h in manifest['files_sha256'].items():
        if digest(folder/name)!=h: raise ValueError('Frozen file changed: '+name)
    doc=json.loads((folder/'review-return.json').read_text())
    expected=reference_documents(doc,seed)
    for key,ref in expected.items():
        ref['review_return_sha256']=digest(folder/'review-return.json')
        if json.loads((folder/f'{key}-reference.json').read_text())!=ref:
            raise ValueError('Reference differs from adjudicated return')
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review',type=Path,required=True)
    parser.add_argument('--freeze-to',type=Path)
    args = parser.parse_args()
    seed=json.loads(SEED_PATH.read_text()); doc=json.loads(args.review.expanduser().read_text())
    check=validate_return(doc,seed);print(json.dumps(check,indent=2))
    if not check['ready']: raise SystemExit(1)
    if args.freeze_to:
        # The seed pins the original submissions and videos, checked again at import.
        for v in seed['videos']:
            for path,expected in ((v['submission_path'],v['submission_sha256']),
                                  (v['review_video_path'],v['review_video_sha256']),
                                  (v['trim_path'],v['trim_sha256'])):
                if digest(ROOT/path)!=expected: raise ValueError('Pinned input changed: '+path)
        freeze(doc,seed,args.freeze_to.expanduser())
        print('Frozen adjudicated development references with review provenance; training approval remains false.')


if __name__=='__main__': main()
