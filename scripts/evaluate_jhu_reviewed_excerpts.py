#!/usr/bin/env python3
"""Verify raw responses and captured inputs before scoring the frozen JHU reference."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from pilot_adjudication import ROOT, digest, number, verify_frozen
from jhu_reviewed_excerpts import (EXPERIMENT, PLAN_PATH, SOURCES, controls, load_plan,
    make_plan, sample_windows, verify_packet)
from qwen_who_technique_excerpts import (MODEL_CONFIG_SHA256, BASELINE_VERSIONS,
    classification_prompt, finish_response)
from qwen_who_resolution_experiment import validate_processed
from qwen_label_who_pilot import OBSERVATION_LABELS


def evaluate_run(run,folder,reference_dir,packet):
    from PIL import Image
    packet_sha=verify_packet(packet)
    refs=verify_frozen(reference_dir);plan,expected,excluded=make_plan(refs['jhu'])
    plan_path=packet/'data/experiments/jhu-reviewed-excerpts-v1.json'
    if load_plan(plan_path)!=plan:raise ValueError('Inference plan differs from frozen reference')
    if (run.get('experiment')!=EXPERIMENT or run.get('video_sha256')!=plan['video_sha256']
            or run.get('status') not in ('completed_unreviewed','completed_with_structure_errors')
            or run.get('training_approved') is not False):raise ValueError('Wrong/incomplete run')
    if (run['plan']!=plan or run['plan_sha256']!=digest(plan_path) or run['controls']!=controls()
            or run['model_config_sha256']!=MODEL_CONFIG_SHA256 or run['versions']!=BASELINE_VERSIONS
            or run['packet_manifest_sha256']!=packet_sha):raise ValueError('Run controls or provenance changed')
    if run['source_files_sha256']!={n:digest(packet/'scripts'/n) for n in SOURCES}:
        raise ValueError('Inference source hashes changed')
    if [r['id'] for r in run['excerpts']]!=[r['id'] for r in plan['excerpts']]:
        raise ValueError('Missing, duplicate or reordered excerpt results')
    windows=sample_windows(plan);rows=[];procedures=OBSERVATION_LABELS-{'idle','transition','other_action','insufficient_visibility'}
    for r,w,exp in zip(run['excerpts'],windows,expected):
        if any(r.get(k)!=v for k,v in w.items()) or r.get('status')!='completed':
            raise ValueError('Sampling plan changed or excerpt incomplete')
        if r['prompt']!=classification_prompt() or r['prompt_sha256']!=controls()['prompt_sha256']:
            raise ValueError('Prompt differs from baseline')
        validate_processed(r['processed_video_shape'],r['video_grid_thw'],r,'baseline')
        if type(r['input_tokens']) is not int or not 0<r['input_tokens']<=6000:raise ValueError('Invalid input token count')
        if type(r['generated_tokens']) is not int or r['generated_tokens']<=0:raise ValueError('Invalid output token count')
        if len(r['input_pngs'])!=len(w['indices']):raise ValueError('Missing captured inputs')
        for name in ('native_rgb_sha256','frame_rgb_sha256'):
            if len(r[name])!=len(w['indices']) or any(len(h)!=64 or any(c not in '0123456789abcdef' for c in h) for h in r[name]):
                raise ValueError('Invalid decoded RGB hashes')
        for j,entry in enumerate(r['input_pngs']):
            path=folder/f'{r["id"]}_{j:02d}_input.png'
            if entry!={'name':path.name,'sha256':digest(path)}:raise ValueError('Captured PNG checksum differs')
            with Image.open(path) as im:
                if im.mode!='RGB' or im.size!=(576,320) or hashlib.sha256(im.tobytes()).hexdigest()!=r['frame_rgb_sha256'][j]:
                    raise ValueError('Captured PNG pixels differ from recorded inference frames')
        raw=folder/f'{r["id"]}_response.txt'
        if (raw.read_text()!=r['raw_response']+'\n' or digest(raw)!=r['raw_response_sha256']
                or r['raw_response_path']!=raw.name):raise ValueError('Raw output checksum differs')
        parsed=finish_response(r['raw_response'],r['generated_tokens'])
        if any(r.get(k)!=v for k,v in parsed.items()):raise ValueError('Recorded parsing flags differ')
        valid=parsed['structure_error'] is None;pred=parsed['prediction'] if valid else None
        rows.append({**w,**exp,'prediction':pred,'valid':valid,'error':parsed['structure_error'],
            'correct':valid and pred['action']==exp['action'],
            'hidden_action_credit':exp['group']=='hidden' and valid and pred['action'] in procedures})
    wanted='completed_unreviewed' if all(r['valid'] for r in rows) else 'completed_with_structure_errors'
    if run['status']!=wanted:raise ValueError('Status contradicts response errors')
    for key in ('model_load_seconds','generation_seconds_total','preprocessing_seconds_total','peak_allocated_gib','peak_reserved_gib'):
        if not number(run[key]) or run[key]<0:raise ValueError('Invalid resource measurement')
    for key in ('generation_seconds','preprocessing_seconds'):
        if any(not number(r[key]) or r[key]<0 for r in run['excerpts']) or not math.isclose(
                run[key+'_total'],sum(r[key] for r in run['excerpts']),abs_tol=1e-6):raise ValueError('Resource sum differs')
    summary={'valid_responses':sum(r['valid'] for r in rows),'total_excerpts':len(rows),
        'correct':sum(r['correct'] for r in rows),'rubbing_correct':sum(r['correct'] for r in rows if r['group']=='rubbing'),
        'rubbing_excerpts':sum(r['group']=='rubbing' for r in rows),'hidden_correct_abstentions':sum(r['correct'] for r in rows if r['group']=='hidden'),
        'hidden_excerpts':sum(r['group']=='hidden' for r in rows),'hidden_action_credit_excerpts':sum(r['hidden_action_credit'] for r in rows),
        'other_correct':sum(r['correct'] for r in rows if r['group']=='other'),'other_excerpts':sum(r['group']=='other' for r in rows)}
    per_class={act:{'correct':sum(r['correct'] for r in rows if r['action']==act),'excerpts':sum(r['action']==act for r in rows)}
               for act in sorted({r['action'] for r in rows})}
    return {'schema_version':1,'experiment':EXPERIMENT,'status':'verified_development_diagnostic_scored','training_approved':False,
        'generated_utc':datetime.now(timezone.utc).isoformat(),'reference_provenance':refs['jhu']['review_type'],
        'summary':summary,'per_class':per_class,'rows':rows,'excluded_spans':excluded,
        'resources':{k:run[k] for k in ('model_load_seconds','generation_seconds_total','preprocessing_seconds_total','peak_allocated_gib','peak_reserved_gib')},
        'input_sha256':{'run':digest(folder/'run.json'),'plan':digest(plan_path),'reference':digest(reference_dir/'jhu-reference.json'),
            'review_return':digest(reference_dir/'review-return.json'),'packet_manifest':packet_sha},
        'limitations':'Selected development footage with assistant-adjudicated reference; this is not held-out accuracy. Samples omit short transitions, some short actions/side intervals and the user-confirmed multi-label overlap. Wetting/rinsing are merged into water_contact by the unchanged classifier. Embedded instructions/captions remain in full-frame input; prompt asks to ignore them, but leakage cannot be excluded. Receiving side, bilateral coverage, full-video boundaries and procedure compliance are unscored. Cross-machine RGB equality is not assumed. No training approval.'}


def render(result):
    s=result['summary'];lines=['# Johns Hopkins reviewed baseline diagnostic','',
        f'Valid: {s["valid_responses"]}/{s["total_excerpts"]}. Correct: {s["correct"]}/{s["total_excerpts"]}. '
        f'Rubbing: {s["rubbing_correct"]}/{s["rubbing_excerpts"]}. Hidden abstentions: {s["hidden_correct_abstentions"]}/{s["hidden_excerpts"]}.','',
        '| ID | Clip seconds | Expected | Predicted | Result | Evidence / error |','| --- | --- | --- | --- | --- | --- |']
    for r in result['rows']:
        p=r['prediction'];note=p['evidence'] if p else r['error'];note=str(note).replace('|','\\|').replace('\n',' ')
        lines.append(f'| {r["id"]} | {r["start"]}–{r["end"]} | {r["action"]} | {p["action"] if p else "—"} | '
            f'{"correct" if r["correct"] else "wrong label" if r["valid"] else "invalid"} | {note} |')
    lines.extend(['',result['limitations'],'','Invalid responses count as unsuccessful classification and never as correct abstention.',''])
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--reference-dir',type=Path,required=True);parser.add_argument('--packet-dir',type=Path)
    parser.add_argument('--output-dir',type=Path);args=parser.parse_args()
    folder=args.run.expanduser().resolve();folder=folder.parent if folder.is_file() else folder
    packet=args.packet_dir.expanduser().resolve() if args.packet_dir else ROOT
    result=evaluate_run(json.loads((folder/'run.json').read_text()),folder,args.reference_dir.expanduser().resolve(),packet)
    destination=args.output_dir.expanduser().resolve() if args.output_dir else folder/'evaluation'
    destination.mkdir(parents=True,exist_ok=True)
    (destination/'evaluation.json').write_text(json.dumps(result,indent=2)+'\n');(destination/'report.md').write_text(render(result))
    print(json.dumps(result['summary'],indent=2));print('Report: '+str(destination/'report.md'))


if __name__=='__main__':main()
