#!/usr/bin/env python3
"""Audit the v5 matched-update trial from downloaded weights, inputs and raw logits."""
import argparse
from datetime import datetime
import math
from pathlib import Path

from qwen8b_v2_common import sha256,write_json,child,verify_packet,metrics
from qwen8b_training_overlay import approved_rows
from verify_qwen8b_v2_result import read,require,verify_manifest
from verify_qwen8b_choices_result import score_rows
from verify_qwen8b_vision_result import adapter
from refine_qwen8b_choices import rank_record
from refine_qwen8b_data import batches,experiment,BASE_SHA,V3_SHA,V4_SHA
from score_qwen8b_v2 import grouped


def close(a,b):return math.isclose(a,b,rel_tol=1e-5,abs_tol=1e-5)


def verify(root,data_root,v3,v4,overlay,metadata,local_cpu,source,helper,orchestrator):
    data=verify_packet(data_root,pixels=True)
    added,overlay_proof=approved_rows(overlay,data_root,metadata/'selection.json',metadata/'approval.json')
    snapshot=read(root/'snapshot-manifest.json')
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=root/'snapshot-manifest.json'}
    require(actual==set(snapshot['files_sha256']),'Snapshot inventory differs')
    for name,digest in snapshot['files_sha256'].items():require(sha256(child(root,name))==digest,'Snapshot checksum differs: '+name)
    code=sha256(source);helper_sha=sha256(helper)
    for local,name in [(source,'refine_data_v5.py'),(helper,'qwen8b_training_overlay.py'),(orchestrator,'run_pair.py')]:
        require(sha256(local)==sha256(root/name),'Installed source changed: '+name)
    for name in ['selection.json','approval.json','range-plan.json']:
        require(sha256(root/name)==sha256(metadata/name),'Review/source binding changed: '+name)
    require(sha256(v3/'refine_choices_v3.py')==V3_SHA and sha256(v4/'refine_vision_v4.py')==V4_SHA,'Frozen dependency differs')
    initial=v4/'vision-train-001';initial_file=initial/'selected-adapter/adapter_model.safetensors'
    require(sha256(initial_file)==BASE_SHA,'Incumbent weights changed')
    incumbent_model=read(initial/'model.json');v3_model=read(v3/'run-001/model.json')
    v3_file=v3/'run-001/selected-adapter/adapter_model.safetensors'
    incumbent_records=read(initial/'selected-predictions.json');runtime=read(initial/'run.json')['runtime']
    training=[r for r in data['segments'] if r['split']=='train_development']
    validation=[r for r in data['segments'] if r['split']=='validation_development']
    incumbent,_,_=score_rows(validation,incumbent_records)
    require(incumbent==read(initial/'metrics.json')['selected'],'Incumbent score differs')
    cpu=read(root/'cpu-001/cpu-check.json');verify_manifest(root/'cpu-001')
    require(cpu==read(local_cpu)==read(root/'local-cpu-check.json'),'Local/Hopper CPU proofs differ')
    expected_proof={'script_sha256':code,'overlay_verifier_sha256':helper_sha,'overlay':overlay_proof,
        'option_token_ids':list(range(32,41)),'passed':True,'examples':194+len(added),'parent_inputs_preserved':194}
    for key,value in expected_proof.items():require(cpu[key]==value,'CPU binding differs: '+key)
    require(read(root/'cpu-001/plan.json')==experiment('old',overlay_proof,code,helper_sha),'CPU plan differs')
    checks={r['id']:r for r in cpu['checks']};old_checks={r['id']:r for r in read(v3/'cpu-001/cpu-check.json')['checks']}
    pixels={r['id']:r for r in read(data_root/'processor-check.json')['checks']}
    require(len(checks)==len(cpu['checks'])==194+len(added) and set(checks)=={r['id'] for r in data['segments']+added},'CPU coverage differs')
    for row in data['segments']:
        key=row['id']
        require(checks[key]['input_ids_sha256']==old_checks[key]['input_ids_sha256'] and checks[key]['tokens']==old_checks[key]['tokens']
            and checks[key]['normalized_video_sha256']==pixels[key]['normalized_video_sha256'],'Parent inputs changed')
    arms={};reports={};arm_records={}
    for arm in ['old','added']:
        records={};manifests={};model=None;frozen=experiment(arm,overlay_proof,code,helper_sha)
        for command in ['smoke','train','replay']:
            folder=root/(arm+'-'+command+'-001');manifests[command]=verify_manifest(folder)
            record=read(folder/'run.json');records[command]=record
            require(read(folder/'plan.json')==frozen,'Stage plan differs')
            require(record['status']=='completed' and record['command']==command and record['arm']==arm,'Stage incomplete')
            require(record['script_sha256']==code and record['plan_sha256']==sha256(folder/'plan.json')
                and record['cpu_check_sha256']==sha256(root/'cpu-001/cpu-check.json'),'Stage binding differs')
            require(record['reserved_test_accessed'] is False,'Reserved test accessed')
            for key in ['versions','cuda','gpu','packet_manifest_sha256','data_manifest_sha256']:
                require(record['runtime'][key]==runtime[key],'Runtime/input drift: '+key)
            model=read(folder/'model.json');require(model==incumbent_model,'Model controls changed')
            require(record['peak_reserved_bytes']>=record['peak_allocated_bytes']>0,'Memory record invalid')
        require(datetime.fromisoformat(records['smoke']['completed_utc'])<datetime.fromisoformat(records['train']['started_utc'])
            and datetime.fromisoformat(records['train']['completed_utc'])<datetime.fromisoformat(records['replay']['started_utc']),
            'Fresh stages are not serial')
        arm_records[arm]=records
        smoke=records['smoke']['result']
        require(smoke['passed'] and smoke['training_clip'] in {r['id'] for r in added}
            and checks[smoke['training_clip']]['tokens']==max(checks[r['id']]['tokens'] for r in added),'Wrong smoke clip')
        require(set(smoke['gradient_groups'])=={'language_model','visual'} and all(v>0 for v in smoke['gradient_groups'].values()),'Gradient groups differ')
        require(len(smoke['saved_logits'])==len(smoke['reloaded_logits'])==9 and all(math.isclose(a,b,rel_tol=1e-4,abs_tol=1e-4)
            for a,b in zip(smoke['saved_logits'],smoke['reloaded_logits'])),'Smoke reload differs')
        weights={'smoke':adapter(root/(arm+'-smoke-001/smoke-adapter'),model,'vision',v3_model,v3_file)}
        run=root/(arm+'-train-001');pool=training+(added if arm=='added' else [])
        require(read(run/'training-schedule.json')==[[r['id'] for r in batch] for batch in batches(pool)],'Matched training schedule differs')
        history=read(run/'history.json');require([r['epoch'] for r in history]==[0,1,2,3]
            and [r['step'] for r in history]==[0,18,36,54],'Checkpoint schedule differs')
        require(read(run/'step-000-predictions.json')==incumbent_records,'Initial raw logits differ')
        from safetensors import safe_open
        import numpy as np
        with safe_open(run/'step-000/adapter_model.safetensors',framework='np') as a,safe_open(initial_file,framework='np') as b:
            require(set(a.keys())==set(b.keys()) and all(np.array_equal(a.get_tensor(k),b.get_tensor(k)) for k in a.keys()),
                'Full v4 initialization differs')
        best=history[0]
        for entry in history:
            name=f"step-{entry['step']:03d}";score,loss,_=score_rows(validation,read(run/(name+'-predictions.json')))
            require(score==entry['validation'] and close(loss,entry['validation_loss']),'Checkpoint score/loss differs')
            weights[name]=adapter(run/name,model,'vision',v3_model,v3_file)
            if rank_record(entry)>rank_record(best):best=entry
        require(len({weights[f'step-{step:03d}']['sha256'] for step in [0,18,36,54]})==4,'Weights did not change at every checkpoint')
        selected_records=read(run/'selected-predictions.json')
        require(selected_records==read(run/f"step-{best['step']:03d}-predictions.json"),'Selected raw logits differ')
        score,loss,predictions=score_rows(validation,selected_records)
        old_score,old_loss,_=score_rows(training,read(run/'original-training-predictions.json'))
        new_score,new_loss,_=score_rows(added,read(run/'new-training-probe-predictions.json'))
        report=read(run/'metrics.json');reports[arm]=report
        for key,value in {'baseline':incumbent,'selected':score,'selected_step':best['step'],
            'original_training':old_score,'new_training_probe':new_score,'training_pool_ids':[r['id'] for r in pool],
            'optimizer_updates':54,'clip_presentations':432,'reserved_test_accessed':False,'validation_changes':False}.items():
            require(report[key]==value,'Report differs: '+key)
        require(close(loss,report['selected_validation_loss']) and close(old_loss,report['original_training_loss'])
            and close(new_loss,report['new_training_probe_loss']),'Fit/validation loss differs')
        require(records['train']['result']==report,'Run result differs')
        weights['selected']=adapter(run/'selected-adapter',model,'vision',v3_model,v3_file)
        require(weights['selected']['sha256']==weights[f"step-{best['step']:03d}"]['sha256'],'Selected weights differ')
        replay=records['replay']['result'];observed=read(root/(arm+'-replay-001/replayed-predictions.json'))
        require(replay['passed'] and replay['examples']==57 and replay['all_saved_logits_matched'] and observed==selected_records
            and replay['metrics']==score and replay['adapter_sha256']==weights['selected']['sha256'],'Fresh GPU replay differs')
        original={r['id'] for r in read(data_root/'parent/dataset.json')['segments'] if r['split']=='validation_development'}
        cohorts={}
        for name,is_original in [('original_19',True),('added_38',False)]:
            indices=[i for i,row in enumerate(validation) if (row['id'] in original)==is_original]
            cohorts[name]=metrics([validation[i]['action'] for i in indices],[predictions[i] for i in indices])
        arms[arm]={'manifests':manifests,'adapters':weights,'history':history,'metrics':report,'cohorts':cohorts,
            'by_source_episode':grouped(validation,predictions),'fresh_gpu_replay':replay,
            'elapsed_seconds':(datetime.fromisoformat(records['train']['completed_utc'])-datetime.fromisoformat(records['train']['started_utc'])).total_seconds(),
            'peak_reserved_gib':records['train']['peak_reserved_bytes']/1024**3}
    require(datetime.fromisoformat(arm_records['old']['replay']['completed_utc'])<datetime.fromisoformat(arm_records['added']['smoke']['started_utc']),
        'Arms did not run serially')
    control=reports['old']['selected'];candidate=reports['added']['selected']
    checks={'beats_incumbent_correct':candidate['correct']>incumbent['correct'],
        'beats_control_correct':candidate['correct']>control['correct'],
        'beats_incumbent_macro_f1':candidate['macro_f1']>incumbent['macro_f1'],
        'beats_control_macro_f1':candidate['macro_f1']>control['macro_f1'],
        'all_nine_classes_correct':len(candidate['per_class'])==9 and all(v['correct']>0 for v in candidate['per_class'].values())}
    comparison=read(root/'comparison.json')
    for key,value in {'incumbent':incumbent,'old':control,'added':candidate,'added_gate':{'passed':all(checks.values()),'checks':checks},
        'reserved_test_accessed':False,'validation_changes':False}.items():require(comparison[key]==value,'Comparison differs: '+key)
    changes=[]
    saved={arm:{r['id']:r['raw_response'] for r in read(root/(arm+'-train-001/selected-predictions.json'))} for arm in ['old','added']}
    base={r['id']:r['raw_response'] for r in incumbent_records}
    for row in validation:
        key=row['id'];a=base[key];b=saved['old'][key];c=saved['added'][key]
        if len({a,b,c})>1:changes.append({'id':key,'target':row['action'],'incumbent':a,'old':b,'added':c})
    return {'status':'paired_data_trial_artifacts_logits_and_fresh_gpu_replays_verified','experiment':'qwen8b-data-v5',
        'script_sha256':code,'snapshot_manifest_sha256':sha256(root/'snapshot-manifest.json'),'overlay':overlay_proof,
        'arms':arms,'comparison':comparison,'changed_predictions':changes,'reserved_test_accessed':False,'validation_changes':False,
        'scope':'Downloaded inventory, hashes and finite adapters verified; full incumbent initialization, input preservation, matched schedules, checkpoint selection and all raw-logit scores recomputed; exact fresh GPU replays checked. Pretrained 8B shards were not rehashed locally.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['root','data','v3','v4','overlay','metadata','local-cpu','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path(__file__).with_name('refine_qwen8b_data.py'))
    p.add_argument('--helper',type=Path,default=Path(__file__).with_name('qwen8b_training_overlay.py'))
    p.add_argument('--orchestrator',type=Path,default=Path(__file__).parent/'hopper/run_qwen8b_data_pair.py')
    a=p.parse_args();result=verify(a.root,a.data,a.v3,a.v4,a.overlay,a.metadata,a.local_cpu,a.source,a.helper,a.orchestrator)
    write_json(a.output,result)
    print(result['status'],{k:result['comparison'][k]['correct'] for k in ['incumbent','old','added']},result['comparison']['added_gate'])
