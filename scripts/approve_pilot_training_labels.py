#!/usr/bin/env python3
"""Export only reviewed interior labels approved for supervised development."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from pilot_adjudication import ROOT, digest, timeline, verify_frozen

MARGIN = 0.3
MIN_DURATION = 0.75
AUTHORIZATION = 'can you approve the training labels?\n\ncontinue with the next step too'
ALLOWED = {'rub_palms','rub_dorsum','rub_interlaced_palms','rub_finger_backs',
           'rub_thumb','rub_fingertips','wet_hands','rinse_hands','dry_hands',
           'insufficient_visibility'}


def curate(refs):
    rows, excluded = [], []
    for video_id, ref in sorted(refs.items()):
        spans = timeline({'scope_seconds':[0,ref['duration_seconds']], 'segments':ref['segments']})
        for span in spans:
            reason = None
            if len(span['rows']) != 1:
                reason = 'multi-label overlap or gap'
            else:
                r = span['rows'][0]
                if r['action'] not in ALLOWED:
                    reason = 'outside approved action vocabulary'
                elif r['visibility'] not in ('clear','insufficient'):
                    reason = 'partial visibility'
                elif span['end_seconds']-span['start_seconds']-2*MARGIN < MIN_DURATION-1e-8:
                    reason = 'too short after boundary margins'
            if reason:
                excluded.append({'video_id':video_id,'start_seconds':span['start_seconds'],
                    'end_seconds':span['end_seconds'],'reason':reason})
                continue
            action = 'water_contact' if r['action'] in ('wet_hands','rinse_hands') else r['action']
            rows.append({'id':f'{video_id}-{len(rows)+1:03d}', 'video_id':video_id,
                'performance_group':video_id, 'split':'train_development',
                'video_path':ref['video_path'], 'video_sha256':ref['video_sha256'],
                'start_seconds':round(span['start_seconds']+MARGIN,6),
                'end_seconds':round(span['end_seconds']-MARGIN,6),
                'action':action,'visibility':r['visibility'],
                'reference_segment':r['id'],'reference_action':r['action'],
                'side_target':None,'side_loss_enabled':False,
                'assistant_reviewed':True,'human_confirmed':False,'training_approved':True})
    return {'schema_version':1,'dataset_id':'pilot-curated-training-labels-v1',
        'status':'approved_supervised_development_labels','training_approved':True,
        'approval_scope':['single_action','visibility'],
        'automatic_model_predictions_approved':False,
        'side_labels_approved':False,'boundary_detection_labels_approved':False,
        'compliance_labels_approved':False,'boundary_margin_seconds':MARGIN,
        'minimum_duration_seconds':MIN_DURATION,
        'input_policy':'Remove instructional text before training. Preserve action evidence; discard an input if text masking obscures discriminating hand contact. Do not use captions, order, model-generated evidence or side labels as targets.',
        'split_policy':'Both complete source performances and all their derivatives belong to train_development once used for fitting. Prior scores remain development diagnostics. Never place excerpts from these performances in held-out validation/test splits.',
        'review_provenance':'Friend submissions plus assistant sampled visual adjudication; approximate boundaries. Approval is for the listed interior labels, not automatic labeling or deployment readiness.',
        'segments':rows,'excluded_spans':excluded}


def approve(reference_dir, destination):
    refs=verify_frozen(reference_dir)
    for ref in refs.values():
        if digest(ROOT/ref['video_path'])!=ref['video_sha256']:
            raise ValueError('Source video changed')
    labels=curate(refs)
    if destination.exists():raise ValueError('Use a fresh approval directory')
    destination.mkdir(parents=True)
    (destination/'labels.json').write_text(json.dumps(labels,indent=2)+'\n')
    approval={'approved_utc':datetime.now(timezone.utc).isoformat(),'approver':'Codex under explicit user authorization',
        'user_authorization':AUTHORIZATION,'training_approved':True,
        'scope':labels['approval_scope'],'label_file_sha256':digest(destination/'labels.json'),
        'reference_manifest_sha256':digest(reference_dir/'manifest.json'),
        'reference_files_sha256':{n:digest(reference_dir/n) for n in ('review-return.json','who-reference.json','jhu-reference.json')},
        'excluded_targets':['automatic predictions','partial/overlapping action labels','anatomical side','bilateral completion','precise boundaries','procedure compliance']}
    (destination/'approval.json').write_text(json.dumps(approval,indent=2)+'\n')
    manifest={'training_approved':True,'files_sha256':{n:digest(destination/n) for n in ('labels.json','approval.json')}}
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return labels


def verify_approval(folder, reference_dir):
    manifest=json.loads((folder/'manifest.json').read_text())
    if manifest.get('training_approved') is not True or set(manifest['files_sha256'])!={'labels.json','approval.json'}:
        raise ValueError('Wrong approval manifest')
    if any(digest(folder/n)!=h for n,h in manifest['files_sha256'].items()):raise ValueError('Approved file changed')
    approval=json.loads((folder/'approval.json').read_text())
    if approval['reference_manifest_sha256']!=digest(reference_dir/'manifest.json'):
        raise ValueError('Reference manifest changed')
    if any(digest(reference_dir/n)!=h for n,h in approval['reference_files_sha256'].items()):
        raise ValueError('Approval source changed')
    labels=json.loads((folder/'labels.json').read_text())
    if labels!=curate(verify_frozen(reference_dir)):raise ValueError('Approved labels differ from curation rule')
    if approval['label_file_sha256']!=digest(folder/'labels.json') or not approval['user_authorization']:
        raise ValueError('Approval provenance missing')
    return labels


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-dir',type=Path,default=ROOT/'data/annotations/pilot-adjudicated-v1')
    p.add_argument('--output-dir',type=Path,default=ROOT/'data/training/pilot-curated-v1')
    args=p.parse_args();labels=approve(args.reference_dir,args.output_dir)
    print(json.dumps({'approved_segments':len(labels['segments']),
        'seconds':round(sum(r['end_seconds']-r['start_seconds'] for r in labels['segments']),3),
        'classes':sorted({r['action'] for r in labels['segments']})},indent=2))
