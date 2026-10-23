#!/usr/bin/env python3
"""Offline audit of the paired v4 artifacts, raw logits, controls and exact GPU replays."""
import argparse
from datetime import datetime
import math
from pathlib import Path

from qwen8b_v2_common import sha256,write_json,child,verify_packet
from verify_qwen8b_v2_result import read,require,verify_manifest
from verify_qwen8b_choices_result import score_rows
from refine_qwen8b_choices import rank_record
from refine_qwen8b_vision import plan,INCUMBENT_SHA,DRIVER_SHA
from score_qwen8b_v2 import grouped


def adapter(folder,model,arm,incumbent_model,incumbent_file,initial=False):
    import numpy as np
    from safetensors import safe_open
    config=read(folder/'adapter_config.json');frozen=plan(arm)
    for key,value in {'r':8,'lora_alpha':16,'lora_dropout':.05,'target_modules':frozen['target_modules'],
        'bias':'none','task_type':'CAUSAL_LM','peft_type':'LORA','modules_to_save':None}.items():
        require(config.get(key)==value,'Adapter setting differs: '+key)
    require(Path(config['base_model_name_or_path']).name==incumbent_model['model_revision'],'Adapter base changed')
    expected=set(incumbent_model['trainable_names'])
    if arm=='vision':
        expected|={f'base_model.model.model.visual.blocks.{block}.attn.{module}.lora_{matrix}.default.weight'
            for block in range(27) for module in ['qkv','proj'] for matrix in ['A','B']}
    require(set(model['trainable_names'])==expected and len(model['trainable_names'])==len(expected),'Trainable module set changed')
    total=0;visual=0
    with safe_open(folder/'adapter_model.safetensors',framework='np') as state,safe_open(incumbent_file,framework='np') as old:
        require(set(state.keys())=={n.replace('.default.','.') for n in expected},'Saved tensor set differs')
        for name in state.keys():
            value=state.get_tensor(name);total+=value.size
            require(value.ndim==2 and 8 in value.shape and np.isfinite(value).all(),'Invalid rank/finite tensor')
            if '.visual.' in name:
                visual+=value.size
                shape=(8,1152) if '.lora_A.' in name else ((3456,8) if '.qkv.' in name else (1152,8))
                require(value.shape==shape,'Vision tensor shape differs')
                if initial and '.lora_B.' in name:require(not np.count_nonzero(value),'Initial vision function changed')
            else:
                require(value.shape==old.get_tensor(name).shape,'Language shape changed')
                if initial:require(np.array_equal(value,old.get_tensor(name)),'Warm-start language tensor changed')
    require(total==model['trainable_parameters']==21823488+(1492992 if arm=='vision' else 0),'Parameter count differs')
    require(visual==(1492992 if arm=='vision' else 0),'Vision adapter count differs')
    return {'sha256':sha256(folder/'adapter_model.safetensors'),'parameters':total,'tensors':len(expected),
        'visual_parameters':visual,'all_finite':True}


def verify(root,data_root,v3,source,orchestrator):
    data=verify_packet(data_root,pixels=True);snapshot=read(root/'snapshot-manifest.json')
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=root/'snapshot-manifest.json'}
    require(actual==set(snapshot['files_sha256']),'Snapshot inventory differs')
    for name,digest in snapshot['files_sha256'].items():require(sha256(child(root,name))==digest,'Snapshot checksum differs: '+name)
    code=sha256(source);require(code==sha256(root/'refine_vision_v4.py'),'Driver changed')
    require(sha256(orchestrator)==sha256(root/'run_pair.py'),'Orchestrator changed')
    require(sha256(v3/'refine_choices_v3.py')==DRIVER_SHA,'Incumbent driver changed')
    incumbent_file=v3/'run-001/selected-adapter/adapter_model.safetensors'
    require(sha256(incumbent_file)==INCUMBENT_SHA,'Incumbent weights changed')
    incumbent_model=read(v3/'run-001/model.json');incumbent_predictions=read(v3/'run-001/selected-predictions.json')
    incumbent=read(v3/'run-001/metrics.json')['selected'];runtime=read(v3/'run-001/run.json')['runtime']
    training=[r for r in data['segments'] if r['split']=='train_development']
    validation=[r for r in data['segments'] if r['split']=='validation_development']
    reports={};arms={}
    for arm in ['language','vision']:
        records={};models={};manifests={}
        for command in ['smoke','train','replay']:
            folder=root/(arm+'-'+command+'-001');manifests[command]=verify_manifest(folder)
            record=read(folder/'run.json');records[command]=record;model=read(folder/'model.json');models[command]=model
            require(read(folder/'plan.json')==plan(arm),'Frozen plan differs')
            require(record['status']=='completed' and record['command']==command and record['arm']==arm,'Stage did not complete')
            require(record['script_sha256']==code and record['plan_sha256']==sha256(folder/'plan.json'),'Stage source binding differs')
            require(record['incumbent_adapter_sha256']==INCUMBENT_SHA and record['v3_cpu_check_sha256']==sha256(v3/'cpu-001/cpu-check.json'),
                'Incumbent/input proof binding differs')
            require(record['reserved_test_accessed'] is False,'Reserved test accessed')
            for key in ['versions','cuda','gpu','packet_manifest_sha256','data_manifest_sha256']:
                require(record['runtime'][key]==runtime[key],'Runtime/input drift: '+key)
            require(model['weights_sha256']==incumbent_model['weights_sha256'] and model['model_revision']==incumbent_model['model_revision'],
                'Pretrained weights changed')
            require(record['peak_reserved_bytes']>=record['peak_allocated_bytes']>0,'Memory record invalid')
        require(models['smoke']==models['train']==models['replay'],'Stage model controls differ')
        require(datetime.fromisoformat(records['smoke']['completed_utc'])<datetime.fromisoformat(records['train']['started_utc'])
            and datetime.fromisoformat(records['train']['completed_utc'])<datetime.fromisoformat(records['replay']['started_utc']),
            'Stages did not run in fresh serial processes')
        if arm=='vision':require(models['train']['vision_gradient_checkpointing'],'Visual checkpointing absent')
        smoke=records['smoke']['result'];cpu=read(v3/'cpu-001/cpu-check.json')
        lengths={r['id']:r['tokens'] for r in cpu['checks']}
        require(smoke['passed'] and smoke['stress_clip'] in {r['id'] for r in training}
            and lengths[smoke['stress_clip']]==max(lengths[r['id']] for r in training),'Wrong smoke clip')
        require(set(smoke['gradient_groups'])==({'language_model','visual'} if arm=='vision' else {'language_model'}),'Smoke gradient scope changed')
        require(all(g['gradient_tensors']>=g['nonzero_tensors']>0 for g in smoke['gradient_groups'].values()),'Smoke gradients failed')
        require(len(smoke['saved_logits'])==len(smoke['reloaded_logits'])==9 and all(math.isclose(a,b,abs_tol=1e-4,rel_tol=1e-4)
            for a,b in zip(smoke['saved_logits'],smoke['reloaded_logits'])),'Smoke save/reload differs')
        model=models['train'];adapters={'smoke':adapter(root/(arm+'-smoke-001/smoke-adapter'),model,arm,incumbent_model,incumbent_file)}
        run=root/(arm+'-train-001');history=read(run/'history.json')
        require([r['epoch'] for r in history]==list(range(4)),'Epoch sequence changed')
        require(read(run/'epoch-00-predictions.json')==incumbent_predictions,'Initial logits do not exactly match incumbent')
        best=history[0]
        for entry in history:
            name=f"epoch-{entry['epoch']:02d}"
            score,loss,_=score_rows(validation,read(run/(name+'-predictions.json')))
            require(score==entry['validation'] and math.isclose(loss,entry['validation_loss'],rel_tol=1e-5,abs_tol=1e-5),'Epoch score/loss differs')
            adapters[name]=adapter(run/name,model,arm,incumbent_model,incumbent_file,initial=entry['epoch']==0)
            if rank_record(entry)>rank_record(best):best=entry
        selected_records=read(run/'selected-predictions.json')
        require(selected_records==read(run/f"epoch-{best['epoch']:02d}-predictions.json"),'Selected predictions differ from chosen epoch')
        score,loss,predictions=score_rows(validation,selected_records)
        train_score,train_loss,_=score_rows(training,read(run/'selected-training-predictions.json'))
        report=read(run/'metrics.json');reports[arm]=report
        expected={'baseline':incumbent,'selected':score,'selected_epoch':best['epoch'],'selected_training':train_score,
            'optimizer_updates':54,'reserved_test_accessed':False}
        for key,value in expected.items():require(report[key]==value,'Report field differs: '+key)
        require(math.isclose(loss,report['selected_validation_loss'],rel_tol=1e-5,abs_tol=1e-5)
            and math.isclose(train_loss,report['selected_training_loss'],rel_tol=1e-5,abs_tol=1e-5),'Selected losses differ')
        require(records['train']['result']==report,'Run summary differs')
        adapters['selected']=adapter(run/'selected-adapter',model,arm,incumbent_model,incumbent_file)
        require(adapters['selected']['sha256']==adapters[f"epoch-{best['epoch']:02d}"]['sha256'],'Wrong selected weights')
        require(len({adapters[f'epoch-{e:02d}']['sha256'] for e in range(4)})==4,'Continuation weights did not change')
        replay=records['replay']['result'];replay_rows=read(root/(arm+'-replay-001/replayed-predictions.json'))
        require(replay['passed'] and replay['examples']==57 and replay['all_saved_logits_matched']
            and replay_rows==selected_records and replay['metrics']==score and replay['adapter_sha256']==adapters['selected']['sha256'],
            'Fresh GPU replay differs')
        from qwen8b_v2_common import metrics
        original={r['id'] for r in read(data_root/'parent/dataset.json')['segments'] if r['split']=='validation_development'}
        cohorts={}
        for name,is_original in [('original_19',True),('added_38',False)]:
            indices=[i for i,row in enumerate(validation) if (row['id'] in original)==is_original]
            cohorts[name]=metrics([validation[i]['action'] for i in indices],[predictions[i] for i in indices])
        arms[arm]={'manifests':manifests,'adapters':adapters,'history':history,'metrics':report,
            'cohorts':cohorts,'by_source_episode':grouped(validation,predictions),'fresh_gpu_replay':replay,
            'elapsed_seconds':(datetime.fromisoformat(records['train']['completed_utc'])-datetime.fromisoformat(records['train']['started_utc'])).total_seconds(),
            'peak_reserved_gib':records['train']['peak_reserved_bytes']/1024**3}
    control=reports['language']['selected'];candidate=reports['vision']['selected']
    checks={'beats_incumbent_correct':candidate['correct']>incumbent['correct'],
        'beats_control_correct':candidate['correct']>control['correct'],
        'beats_incumbent_macro_f1':candidate['macro_f1']>incumbent['macro_f1'],
        'beats_control_macro_f1':candidate['macro_f1']>control['macro_f1'],
        'all_nine_classes_correct':all(v['correct']>0 for v in candidate['per_class'].values())}
    comparison=read(root/'comparison.json')
    for key,value in {'incumbent':incumbent,'language':control,'vision':candidate,'vision_gate':{'passed':all(checks.values()),'checks':checks},
        'reserved_test_accessed':False}.items():require(comparison[key]==value,'Paired comparison differs: '+key)
    return {'status':'paired_artifacts_logits_and_fresh_gpu_replays_verified','experiment':'qwen8b-vision-v4',
        'script_sha256':code,'snapshot_manifest_sha256':sha256(root/'snapshot-manifest.json'),
        'arms':arms,'comparison':comparison,'reserved_test_accessed':False,
        'scope':'All downloaded files and finite adapters checked; raw-logit metrics and paired selection recomputed; fresh GPU replay records/logits checked. Pretrained 8B shards not rehashed locally.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['root','data','v3','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path(__file__).with_name('refine_qwen8b_vision.py'))
    p.add_argument('--orchestrator',type=Path,default=Path(__file__).parent/'hopper/run_qwen8b_vision_pair.py')
    a=p.parse_args();result=verify(a.root,a.data,a.v3,a.source,a.orchestrator);write_json(a.output,result)
    print(result['status'],{k:result['comparison'][k]['correct'] for k in ['incumbent','language','vision']},result['comparison']['vision_gate'])
