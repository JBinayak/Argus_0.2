#!/usr/bin/env python3
"""Recompute choice classification from saved logits and verify all v3 artifacts."""
import argparse
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import re

from qwen8b_v2_common import PROMPT,metrics,acceptance,verify_packet,sha256,write_json,child
from refine_qwen8b_choices import plan,rank_record,CLASSES,EXPECTED_PACKET
from score_qwen8b_v2 import grouped,align
from verify_qwen8b_v2_result import verify_manifest,verify_adapter,require,read


def score_rows(rows,records):
    require(len(records)==len(rows) and len({r['id'] for r in records})==len(records)
            and {r['id'] for r in records}=={r['id'] for r in rows},'Prediction IDs differ')
    by_id={r['id']:r for r in records};predictions=[];losses=[]
    for row in rows:
        record=by_id[row['id']];values=record['class_logits']
        require(len(values)==9 and all(math.isfinite(v) for v in values),'Invalid choice logits')
        predicted=CLASSES[max(range(9),key=values.__getitem__)]
        require(predicted==record['raw_response'],'Stored prediction is not choice argmax')
        predictions.append(predicted);maximum=max(values)
        losses.append(maximum+math.log(sum(math.exp(v-maximum) for v in values))-values[CLASSES.index(row['action'])])
    return metrics([r['action'] for r in rows],predictions),sum(losses)/len(losses),predictions


def verify(root,data_root,local_cpu,source):
    data=verify_packet(data_root,pixels=True);frozen=plan(PROMPT)
    snapshot=read(root/'snapshot-manifest.json')
    actual={p.relative_to(root).as_posix() for p in root.rglob('*')
            if p.is_file() and p!=root/'snapshot-manifest.json'}
    require(actual==set(snapshot['files_sha256']),'Snapshot files differ')
    for name,digest in snapshot['files_sha256'].items():
        require(sha256(child(root,name))==digest,'Snapshot checksum differs: '+name)
    stages={name:root/name for name in ['cpu-001','smoke-001','run-001']}
    manifests={name:verify_manifest(folder) for name,folder in stages.items()}
    script_sha=sha256(source)
    require(sha256(root/'refine_choices_v3.py')==script_sha,'Remote refinement code changed')
    for folder in stages.values():require(read(folder/'plan.json')==frozen,'Stage plan changed')
    cpu=read(stages['cpu-001']/'cpu-check.json')
    require(cpu==read(local_cpu),'Hopper CPU/token/pixel checks differ from the reviewed local check')
    require(cpu['script_sha256']==script_sha and cpu['examples']==194 and cpu['passed'],'CPU check mismatch')
    records={name:read(stages[name]/'run.json') for name in ['smoke-001','run-001']}
    model=read(stages['run-001']/'model.json')
    require(model==read(stages['smoke-001']/'model.json'),'Smoke/train base models differ')
    for name,record in records.items():
        require(record['status']=='completed' and record['command']==('smoke' if name=='smoke-001' else 'train'),
                'GPU stage did not complete')
        require(record['script_sha256']==script_sha and record['plan_sha256']==sha256(stages[name]/'plan.json'),
                'Code/plan binding differs')
        require(record['option_token_ids']==list(range(32,41)),'Option mapping changed')
        require(record['runtime']['packet_manifest_sha256']==EXPECTED_PACKET
                and record['runtime']['data_manifest_sha256']==sha256(data_root/'manifest.json'),
                'Prepared inputs changed')
        require(record['reserved_test_accessed'] is False,'Reserved test accessed')
        require(record['peak_reserved_bytes']>=record['peak_allocated_bytes']>0,'Invalid memory record')
    for key in ['versions','gpu','cuda','packet_manifest_sha256','data_manifest_sha256']:
        require(records['smoke-001']['runtime'][key]==records['run-001']['runtime'][key],'Runtime drift')
    require(datetime.fromisoformat(records['smoke-001']['completed_utc'])<datetime.fromisoformat(records['run-001']['started_utc']),
            'Training preceded smoke completion')
    smoke=records['smoke-001']['result']
    require(smoke['passed'] and smoke['training_clip'] in {r['id'] for r in data['segments'] if r['split']=='train_development'},
            'Smoke did not use an approved training clip')
    require(all(math.isclose(a,b,abs_tol=1e-4,rel_tol=1e-4) for a,b in zip(smoke['saved_logits'],smoke['reloaded_logits']))
            and len(smoke['saved_logits'])==len(smoke['reloaded_logits'])==9,'Smoke reload parity failed')
    adapters={'smoke':verify_adapter(stages['smoke-001']/'smoke-adapter',model)}
    training=[r for r in data['segments'] if r['split']=='train_development']
    validation=[r for r in data['segments'] if r['split']=='validation_development']
    run=stages['run-001'];history=read(run/'history.json')
    require([r['epoch'] for r in history]==list(range(frozen['epochs']+1)),'Epoch sequence differs')
    for entry in history:
        epoch=entry['epoch'];name=f'epoch-{epoch:02d}' if epoch else 'base'
        score,loss,_=score_rows(validation,read(run/(name+'-predictions.json')))
        require(score==entry['validation'] and math.isclose(loss,entry['validation_loss'],abs_tol=1e-5,rel_tol=1e-5),
                'Epoch score/loss differs from saved logits')
        if epoch:adapters[name]=verify_adapter(run/name,model)
    best=history[0]
    for entry in history[1:]:
        if rank_record(entry)>rank_record(best):best=entry
    selected,selected_loss,predictions=score_rows(validation,read(run/'selected-predictions.json'))
    require(selected==best['validation'] and math.isclose(selected_loss,best['validation_loss'],abs_tol=1e-5,rel_tol=1e-5),
            'Selected logits differ from chosen epoch')
    if best['epoch']:
        adapters['selected']=verify_adapter(run/'selected-adapter',model)
        require(adapters['selected']['sha256']==adapters[f"epoch-{best['epoch']:02d}"]['sha256'],'Wrong selected adapter')
    else:require(not (run/'selected-adapter').exists(),'Base selection should not publish an adapter')
    require(len({adapters[f'epoch-{e:02d}']['sha256'] for e in range(1,frozen['epochs']+1)})==frozen['epochs'],
            'Epoch adapters did not change')
    train_score,train_loss,_=score_rows(training,read(run/'selected-training-predictions.json'))
    base,_,base_predictions=score_rows(validation,read(run/'base-predictions.json'))
    counts=Counter(r['action'] for r in training);majority_label=sorted(counts,key=lambda x:(-counts[x],x))[0]
    majority=metrics([r['action'] for r in validation],[majority_label]*len(validation))
    original={r['id'] for r in read(data_root/'parent/dataset.json')['segments'] if r['split']=='validation_development'}
    cohorts={}
    for name,condition in [('original_19',True),('added_38',False)]:
        indices=[i for i,r in enumerate(validation) if (r['id'] in original)==condition]
        targets=[validation[i]['action'] for i in indices]
        cohorts[name]={'base':metrics(targets,[base_predictions[i] for i in indices]),
                       'selected':metrics(targets,[predictions[i] for i in indices])}
    report=read(run/'metrics.json')
    expected={'base':base,'selected':selected,'majority':majority,'majority_label':majority_label,
              'selected_epoch':best['epoch'],'selected_training':train_score,'cohorts':cohorts,
              'by_source_episode':grouped(validation,predictions),
              'acceptance':acceptance(selected,base,majority,best['epoch']),
              'optimizer_updates':6*math.ceil(len(training)/8),'reserved_test_accessed':False,
              'protocol':'Nine-choice conditional logits, not free generation.'}
    for key,value in expected.items():require(report[key]==value,'Stored report field differs: '+key)
    require(math.isclose(train_loss,report['selected_training_loss'],abs_tol=1e-5,rel_tol=1e-5),'Training loss differs')
    require(math.isclose(selected_loss,report['selected_validation_loss'],abs_tol=1e-5,rel_tol=1e-5),'Selected loss differs')
    require(records['run-001']['result']==report,'Run summary differs from saved metrics')
    replay=read(root/'replay-001/replay.json');verify_manifest(root/'replay-001')
    replay_score,_,replay_predictions=score_rows(validation,read(root/'replay-001/predictions.json'))
    require(replay['passed'] and replay['examples']==57 and replay['all_saved_predictions_matched']
            and replay_score==selected and replay_predictions==predictions,'Fresh GPU replay differs')
    require(replay['driver_sha256']==script_sha and replay['adapter_sha256']==
            (adapters['selected']['sha256'] if best['epoch'] else None),'Replay code/weights differ')
    diagnostic=read(root/'diagnostic-001/metrics.json')
    for name,subset in [('train_development',training),('validation_development',validation)]:
        parsed=align(subset,read(root/f'diagnostic-001/{name}-predictions.json'))
        require(metrics([r['action'] for r in subset],parsed)==diagnostic[name],'V2 diagnostic scores differ')
    prior=source.resolve().parents[1]/'outputs/experiments/qwen8b-lora-v2-run-001/training'
    old=read(prior/'selected-predictions.json')
    observed=read(root/'diagnostic-001/validation_development-predictions.json')
    require([(r['id'],r['raw_response']) for r in old]==[(r['id'],r['raw_response']) for r in observed]
            and diagnostic['adapter_sha256']==sha256(prior/'selected-adapter/adapter_model.safetensors')
            and diagnostic['saved_validation_predictions_replayed'],'V2 replay differs from verified incumbent')
    elapsed=(datetime.fromisoformat(records['run-001']['completed_utc'])-datetime.fromisoformat(records['run-001']['started_utc'])).total_seconds()
    return {'status':'artifacts_and_choice_scores_verified','experiment':frozen['experiment'],
            'manifests':manifests,'script_sha256':script_sha,'data_manifest_sha256':sha256(data_root/'manifest.json'),
            'adapters':{k:{f:v for f,v in a.items() if f!='shapes'} for k,a in adapters.items()},
            'history':history,'metrics':report,'training_elapsed_seconds':elapsed,
            'snapshot_manifest_sha256':sha256(root/'snapshot-manifest.json'),
            'fresh_gpu_replay':replay,'v2_fit_diagnostic':diagnostic,
            'peak_reserved_gib':records['run-001']['peak_reserved_bytes']/1024**3,
            'reserved_test_accessed':False,'scope':'Hashes, finite weights, recorded controls and all choice predictions/losses recomputed. Saved GPU smoke parity checked; pretrained 8B weights not rehashed locally.'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--local-cpu',type=Path,required=True)
    p.add_argument('--source',type=Path,default=Path(__file__).with_name('refine_qwen8b_choices.py'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    report=verify(a.root,a.data,a.local_cpu,a.source);write_json(a.output,report)
    print(json.dumps({'status':report['status'],'correct':report['metrics']['selected']['correct'],
                     'epoch':report['metrics']['selected_epoch'],'gate':report['metrics']['acceptance']['passed']}))
