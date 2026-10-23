#!/usr/bin/env python3
"""Verify paired pixels and raw responses, then score each diagnostic factor."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
import math
from pathlib import Path
from PIL import Image
from pilot_adjudication import ROOT,digest,number,verify_frozen
from jhu_reviewed_excerpts import make_plan,load_plan,verify_packet
from jhu_caption_visibility import (EXPERIMENT,SOURCES,CONDITIONS,specification,
    condition_controls,prompt,load_inputs,transform)
from qwen_who_technique_excerpts import BASELINE_VERSIONS,MODEL_CONFIG_SHA256,finish_response
from qwen_who_resolution_experiment import validate_processed


def evaluate(run,folder,prior,packet):
    spec=specification();packet_sha=verify_packet(packet)
    if json.loads((packet/'data/experiments/jhu-caption-visibility-v1.json').read_text())!=spec:
        raise ValueError('Packet specification changed')
    if (run.get('experiment')!=EXPERIMENT or run.get('training_approved') is not False
            or run.get('specification')!=spec or run.get('packet_manifest_sha256')!=packet_sha
            or run.get('versions')!=BASELINE_VERSIONS or run.get('model_config_sha256')!=MODEL_CONFIG_SHA256
            or run.get('source_files_sha256')!={n:digest(packet/'scripts'/n) for n in SOURCES}):
        raise ValueError('Run provenance or controls changed')
    refs=verify_frozen(packet/'reference');plan,expected,_=make_plan(refs['jhu'])
    if plan!=load_plan(packet/'data/experiments/jhu-reviewed-excerpts-v1.json'):
        raise ValueError('Plan differs from frozen reference')
    frames,windows=load_inputs(prior);by_id={w['id']:w for w in windows}
    targets={r['id']:r for r in expected};conditions={c['name']:c for c in CONDITIONS}
    if [{'id':r['id'],'condition':r['condition']} for r in run['cases']]!=spec['schedule']:
        raise ValueError('Missing, duplicate or reordered cases')
    rows=[]
    for r in run['cases']:
        w=by_id[r['id']];c=conditions[r['condition']]
        if any(r.get(k)!=v for k,v in w.items()) or r.get('status')!='completed':
            raise ValueError('Native sampling changed or case incomplete')
        if (r['controls']!=condition_controls(c) or r['prompt']!=prompt(c)
                or r['prompt_sha256']!=condition_controls(c)['prompt_sha256']):
            raise ValueError('Condition or prompt changed')
        validate_processed(r['processed_video_shape'],r['video_grid_thw'],r,'baseline')
        if type(r['input_tokens']) is not int or not 0<r['input_tokens']<=6000:
            raise ValueError('Invalid input token count')
        if type(r['generated_tokens']) is not int or r['generated_tokens']<=0:
            raise ValueError('Invalid generated token count')
        if len(r['input_pngs'])!=len(w['indices']) or len(r['frame_rgb_sha256'])!=len(w['indices']):
            raise ValueError('Captured frame count differs')
        for j,source in enumerate(frames[r['id']]):
            wanted=transform(source,c);rgb=hashlib.sha256(wanted.tobytes()).hexdigest()
            path=folder/c['name']/f'{r["id"]}_{j:02d}_input.png'
            if r['input_pngs'][j]!={'name':str(path.relative_to(folder)),'sha256':digest(path)}:
                raise ValueError('PNG file checksum differs')
            with Image.open(path) as im:
                if im.mode!='RGB' or im.size!=(576,320) or im.tobytes()!=wanted.tobytes() or r['frame_rgb_sha256'][j]!=rgb:
                    raise ValueError('Condition pixels differ from exact transform of prior Hopper input')
        path=folder/c['name']/f'{r["id"]}_response.txt'
        if (path.read_text()!=r['raw_response']+'\n' or digest(path)!=r['raw_response_sha256']
                or r['raw_response_path']!=str(path.relative_to(folder))):raise ValueError('Raw response changed')
        parsed=finish_response(r['raw_response'],r['generated_tokens'])
        if any(r.get(k)!=v for k,v in parsed.items()):raise ValueError('Response parsing changed')
        valid=parsed['structure_error'] is None;pred=parsed['prediction'] if valid else None
        exp=targets[r['id']]
        rows.append({'id':r['id'],'condition':c['name'],'start':w['start'],'end':w['end'],
            'expected':exp['action'],'group':exp['group'],'valid':valid,'prediction':pred,
            'error':parsed['structure_error'],'correct':valid and pred['action']==exp['action']})
    status='completed_unreviewed' if all(r['valid'] for r in rows) else 'completed_with_structure_errors'
    if run.get('status')!=status:raise ValueError('Run status contradicts raw outputs')
    for k in ('model_load_seconds','generation_seconds_total','preprocessing_seconds_total','peak_allocated_gib','peak_reserved_gib'):
        if not number(run[k]) or run[k]<0:raise ValueError('Invalid resource measurement')
    for k in ('generation_seconds','preprocessing_seconds'):
        if any(not number(r[k]) or r[k]<0 for r in run['cases']) or not math.isclose(
                sum(r[k] for r in run['cases']),run[k+'_total'],abs_tol=1e-6):raise ValueError('Resource totals differ')
    summaries={}
    for c in CONDITIONS:
        selected=[r for r in rows if r['condition']==c['name']]
        summaries[c['name']]={'valid':sum(r['valid'] for r in selected),'total':13,
            'correct':sum(r['correct'] for r in selected),
            'rubbing_correct':sum(r['correct'] for r in selected if r['group']=='rubbing'),'rubbing_total':9,
            'fingertips_correct':sum(r['correct'] for r in selected if r['expected']=='rub_fingertips'),'fingertips_total':2,
            'hidden_correct':sum(r['correct'] for r in selected if r['group']=='hidden'),'hidden_total':1,
            'other_correct':sum(r['correct'] for r in selected if r['group']=='other'),'other_total':3}
    pairs={}
    for name,a,b in [('mask_original','full_original','masked_original'),
            ('mask_visibility','full_visibility','masked_visibility'),
            ('prompt_full','full_original','full_visibility'),('prompt_masked','masked_original','masked_visibility')]:
        aa={r['id']:r for r in rows if r['condition']==a};bb={r['id']:r for r in rows if r['condition']==b}
        pairs[name]={'from':a,'to':b,'gained':[i for i in aa if not aa[i]['correct'] and bb[i]['correct']],
            'lost':[i for i in aa if aa[i]['correct'] and not bb[i]['correct']],
            'action_changed':[i for i in aa if aa[i]['prediction']!=bb[i]['prediction'] and
                (aa[i]['prediction'] is None or bb[i]['prediction'] is None or aa[i]['prediction']['action']!=bb[i]['prediction']['action'])]}
    old=json.loads((prior/'run.json').read_text())
    fresh={r['id']:r for r in rows if r['condition']=='full_original'}
    repeat=sum(r['valid'] and r['prediction']['action']==oldr['prediction']['action'] for oldr in old['excerpts'] for r in [fresh[oldr['id']]])
    return {'schema_version':1,'experiment':EXPERIMENT,'status':'verified_and_scored','training_approved':False,
        'generated_utc':datetime.now(timezone.utc).isoformat(),'summaries':summaries,'paired_changes':pairs,
        'fresh_control_action_matches_prior':repeat,'rows':rows,
        'resources':{k:run[k] for k in ('model_load_seconds','generation_seconds_total','preprocessing_seconds_total','peak_allocated_gib','peak_reserved_gib')},
        'input_sha256':{'run':digest(folder/'run.json'),'prior_run':digest(prior/'run.json'),
            'packet_manifest':packet_sha,'reference':digest(packet/'reference/jhu-reference.json')},
        'checks':{'raw_responses_verified':52,'captured_pngs_verified':176,'paired_pixels_exact':True},
        'limitations':spec['limitations']+' Invalid/truncated outputs never receive correct-label or abstention credit. No automatic-label approval, bilateral/compliance scoring or held-out accuracy.'}


def render(result):
    lines=['# Caption masking and visibility prompt diagnostic','',
        '| Condition | Valid | Correct | Rubbing | Fingertips | Hidden abstention | Other |',
        '| --- | --- | --- | --- | --- | --- | --- |']
    for name,s in result['summaries'].items():
        lines.append(f'| {name} | {s["valid"]}/13 | {s["correct"]}/13 | {s["rubbing_correct"]}/9 | {s["fingertips_correct"]}/2 | {s["hidden_correct"]}/1 | {s["other_correct"]}/3 |')
    lines+=['',f'Fresh full-frame original-prompt actions matching the prior run: {result["fresh_control_action_matches_prior"]}/13.','',
        '| ID | Condition | Expected | Predicted | Correct |','| --- | --- | --- | --- | --- |']
    for r in result['rows']:
        lines.append(f'| {r["id"]} | {r["condition"]} | {r["expected"]} | {r["prediction"]["action"] if r["prediction"] else "invalid"} | {r["correct"]} |')
    lines+=['',result['limitations'],'']
    return '\n'.join(lines)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True)
    p.add_argument('--prior-run',type=Path,required=True);p.add_argument('--packet-dir',type=Path,default=ROOT)
    args=p.parse_args();folder=args.run.resolve();packet=args.packet_dir.resolve()
    result=evaluate(json.loads((folder/'run.json').read_text()),folder,args.prior_run.resolve(),packet)
    out=folder/'evaluation';out.mkdir(exist_ok=True)
    (out/'evaluation.json').write_text(json.dumps(result,indent=2)+'\n');(out/'report.md').write_text(render(result))
    print(json.dumps(result['summaries'],indent=2));print('Report: '+str(out/'report.md'))
