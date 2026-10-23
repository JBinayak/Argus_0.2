#!/usr/bin/env python3
"""V5 matched-update data comparison; approved training additions versus the old training set."""
import argparse
from datetime import datetime,timezone
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys

BASE_SHA='dd1b4628f1a35ef558d53d06680ad396b50b7591dcd204506cf97290b24479c2'
V3_SHA='30ff5c51c71c7e3cd46f95c8e28f13f092dea0bf108ad226e76271d4954b1f79'
V4_SHA='9afd86ce5edf3523c4843540b9ad8eb1f7d44a86e0d50f2c32bb9d0bea93ac81'


def batches(rows,updates=54,seed=17):
    if not rows or any(r['split']!='train_development' for r in rows):raise ValueError('Training-only rows required')
    pending=[];cycle=0;produced=0
    while produced<updates:
        order=list(rows);random.Random(seed+cycle).shuffle(order);cycle+=1;pending.extend(order)
        while len(pending)>=8 and produced<updates:
            yield pending[:8];pending=pending[8:];produced+=1


def load_driver(path,name,expected,sha):
    if sha(path)!=expected:raise ValueError('Frozen dependency changed: '+name)
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def experiment(arm,overlay,script_sha,helper_sha):
    return {'experiment':'qwen8b-data-v5','arm':arm,'optimizer_updates':54,'micro_batch':1,'gradient_accumulation':8,
        'learning_rate':5e-6,'weight_decay':.01,'max_grad_norm':1.,'seed':17,'validation_every_updates':18,
        'initial_adapter_sha256':BASE_SHA,'v3_driver_sha256':V3_SHA,'v4_driver_sha256':V4_SHA,
        'script_sha256':script_sha,'overlay_verifier_sha256':helper_sha,'overlay':overlay,
        'sampling':'Seeded uniform permutations over the arm training pool, carrying incomplete batches across cycles; exactly 432 clip presentations per arm.',
        'initialization':'Full verified v4 vision+language adapter, fresh AdamW in each arm; no inherited smoke update.',
        'inputs_loss':'Frozen v3 prompt, exact 16-frame pixels/timestamps and nine-choice CE/argmax; base/vision model settings unchanged from v4.',
        'selection':'Highest development-validation macro F1, then correct count, then lowest choice CE; step zero incumbent eligible; ties keep earlier checkpoint.',
        'gate':'Added-data arm must beat incumbent and matched-update old-data control in correct count and macro F1, and recognize every validation class at least once.',
        'scope':'One seed, repeated development validation; new labels have sampled assistant review, not new human confirmation.',
        'reserved_test_accessed':False,'validation_changes':False}


def main(args):
    packet=args.packet.resolve();sys.path.insert(0,str(packet/'scripts'))
    import torch
    import torch.nn.functional as F
    from transformers import AutoProcessor,set_seed
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    from qwen8b_v2_common import verify_packet,sha256,write_json
    from run_qwen8b_v2 import verify_source,preflight,device_inputs
    import qwen8b_training_overlay as overlay_helper
    from qwen8b_training_overlay import approved_rows
    v3=load_driver(args.v3_driver,'frozen_choices',V3_SHA,sha256)
    v4=load_driver(args.v4_driver,'frozen_vision',V4_SHA,sha256)
    verify_source(packet);data=verify_packet(packet/'data',pixels=True)
    added,overlay=approved_rows(args.overlay,packet/'data',args.selection,args.approval,pixels=True)
    source_sha=sha256(Path(__file__));helper_sha=sha256(Path(overlay_helper.__file__))
    if args.output.exists():raise ValueError('Preserve previous stage')
    args.output.mkdir(parents=True)
    frozen=experiment(args.arm,overlay,source_sha,helper_sha);write_json(args.output/'plan.json',frozen)
    original_training=[r for r in data['segments'] if r['split']=='train_development']
    validation=[r for r in data['segments'] if r['split']=='validation_development']
    training=original_training+(added if args.arm=='added' else [])
    all_rows=data['segments']+added;by_id={r['id']:r for r in all_rows};new_ids={r['id'] for r in added}
    # V4 plans reference unchanged V3 inputs; the prompt lives in the frozen V3 run.
    prompt=json.loads((args.v3_driver.parent/'run-001/plan.json').read_text())['prompt']
    processor=AutoProcessor.from_pretrained(packet/'processor',local_files_only=True,trust_remote_code=False)
    ids=v3.code_ids(processor,prompt)
    old_cpu=json.loads((args.v3_driver.parent/'cpu-001/cpu-check.json').read_text())
    old_checks={r['id']:r for r in old_cpu['checks']}
    reference={r['id']:r for r in json.loads((packet/'data/processor-check.json').read_text())['checks']}
    @lru_cache(maxsize=0 if args.command=='cpu-check' else len(all_rows))
    def inputs(key):
        value=v3.encode(processor,args.overlay if key in new_ids else packet/'data',by_id[key],prompt)
        if key not in new_ids:
            if (hashlib.sha256(value['input_ids'].numpy().tobytes()).hexdigest()!=old_checks[key]['input_ids_sha256']
                or hashlib.sha256(value['pixel_values_videos'].numpy().tobytes()).hexdigest()!=reference[key]['normalized_video_sha256']):
                raise ValueError('Parent input drift')
        return value
    proof={'script_sha256':source_sha,'overlay_verifier_sha256':helper_sha,'overlay':overlay,'option_token_ids':ids}
    if args.command=='cpu-check':
        checks=[]
        for row in all_rows:
            value=inputs(row['id']);checks.append({'id':row['id'],'tokens':value['input_ids'].shape[1],
                'input_ids_sha256':hashlib.sha256(value['input_ids'].numpy().tobytes()).hexdigest(),
                'normalized_video_sha256':hashlib.sha256(value['pixel_values_videos'].numpy().tobytes()).hexdigest()})
        write_json(args.output/'cpu-check.json',dict(proof,passed=True,checks=checks,examples=len(checks),parent_inputs_preserved=194))
        v3.save_manifest(args.output,sha256,write_json);print('V5_CPU_VERIFIED',len(checks),flush=True);return
    checked=json.loads(args.cpu_check.read_text()) if args.cpu_check else {}
    if not checked.get('passed') or any(checked[k]!=v for k,v in proof.items()):raise ValueError('Matching CPU proof required')
    checked_ids={r['id']:r for r in checked['checks']}
    if set(checked_ids)!=set(by_id):raise ValueError('CPU coverage changed')
    _,runtime=preflight(packet)
    if args.command=='train':
        smoke=json.loads(args.smoke.read_text()) if args.smoke else {}
        if (smoke.get('status')!='completed' or not smoke['result']['passed'] or smoke['script_sha256']!=source_sha
            or smoke['plan_sha256']!=sha256(args.output/'plan.json')):raise ValueError('Matching smoke required')
    record={'status':'started','command':args.command,'arm':args.arm,'script_sha256':source_sha,
        'plan_sha256':sha256(args.output/'plan.json'),'cpu_check_sha256':sha256(args.cpu_check),
        'runtime':runtime,'started_utc':datetime.now(timezone.utc).isoformat(),'reserved_test_accessed':False}
    write_json(args.output/'run.json',record);set_seed(17);torch.cuda.reset_peak_memory_stats()
    try:
        model,_,model_record=v4.load_model(args.cache,packet/'processor','vision',
            args.v3_driver.parent/'run-001/selected-adapter/adapter_model.safetensors')
        adapter=args.incumbent_run/'selected-adapter/adapter_model.safetensors'
        if sha256(adapter)!=BASE_SHA:raise ValueError('Wrong V4 incumbent')
        state=load_file(str(adapter));names={n.replace('.default.','.') for n,p in model.named_parameters() if p.requires_grad}
        if set(state)!=names or set_peft_model_state_dict(model,state).unexpected_keys:raise ValueError('Full incumbent tensor set differs')
        if model_record!=json.loads((args.incumbent_run/'model.json').read_text()):raise ValueError('Model controls changed')
        write_json(args.output/'model.json',model_record)
        params=[p for p in model.parameters() if p.requires_grad]
        optimizer=torch.optim.AdamW(params,lr=5e-6,weight_decay=.01)
        def forward(row):
            value=inputs(row['id']);expected=checked_ids[row['id']]
            if (hashlib.sha256(value['input_ids'].numpy().tobytes()).hexdigest()!=expected['input_ids_sha256']
                or hashlib.sha256(value['pixel_values_videos'].numpy().tobytes()).hexdigest()!=expected['normalized_video_sha256']):
                raise ValueError('CPU/GPU inputs differ')
            with torch.autocast('cuda',dtype=torch.bfloat16):return v3.choice_logits(model,device_inputs(value),ids)
        def loss(row):
            return F.cross_entropy(forward(row).unsqueeze(0),torch.tensor([v3.CLASSES.index(row['action'])],device='cuda'))
        def evaluate(subset,name):
            from qwen8b_v2_common import metrics
            model.eval();predictions=[];losses=[]
            with torch.no_grad():
                for row in subset:
                    logits=forward(row);target=v3.CLASSES.index(row['action'])
                    losses.append(float(F.cross_entropy(logits.unsqueeze(0),torch.tensor([target],device='cuda')).item()))
                    predictions.append({'id':row['id'],'raw_response':v3.CLASSES[int(logits.argmax())],'class_logits':logits.cpu().tolist()})
            score=metrics([r['action'] for r in subset],[r['raw_response'] for r in predictions])
            write_json(args.output/(name+'-predictions.json'),predictions);return score,sum(losses)/len(losses),predictions
        if args.command=='smoke':
            # Ensure the newly exported training path participates in the disposable smoke.
            row=max(added,key=lambda r:checked_ids[r['id']]['tokens']);model.train();value=loss(row);value.backward();groups={}
            for group in ['language_model','visual']:
                gradients=[p.grad for n,p in model.named_parameters() if p.requires_grad and '.'+group+'.' in n and p.grad is not None]
                if not gradients or not all(torch.isfinite(g).all() for g in gradients) or not any(torch.count_nonzero(g) for g in gradients):
                    raise ValueError('Invalid gradients for '+group)
                groups[group]=len(gradients)
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step();optimizer.zero_grad(set_to_none=True)
            model.save_pretrained(args.output/'smoke-adapter',safe_serialization=True);model.eval()
            with torch.no_grad():before=forward(row).cpu()
            saved=load_file(str(args.output/'smoke-adapter/adapter_model.safetensors'))
            with torch.no_grad():
                for param in params:param.zero_()
            if set_peft_model_state_dict(model,saved).unexpected_keys:raise ValueError('Smoke reload keys differ')
            with torch.no_grad():after=forward(row).cpu()
            if not torch.allclose(before,after,atol=1e-4,rtol=1e-4):raise ValueError('Smoke reload logits differ')
            record['result']={'passed':True,'training_clip':row['id'],'gradient_groups':groups,
                'saved_logits':before.tolist(),'reloaded_logits':after.tolist()}
        elif args.command=='replay':
            prior=json.loads((args.run/'run.json').read_text())
            if prior['status']!='completed' or prior['script_sha256']!=source_sha:raise ValueError('Replay binding differs')
            if set_peft_model_state_dict(model,load_file(str(args.run/'selected-adapter/adapter_model.safetensors'))).unexpected_keys:
                raise ValueError('Replay keys differ')
            score,val_loss,predictions=evaluate(validation,'replayed')
            if predictions!=json.loads((args.run/'selected-predictions.json').read_text()):raise ValueError('Fresh replay differs')
            record['result']={'passed':True,'examples':57,'all_saved_logits_matched':True,'metrics':score,
                'adapter_sha256':sha256(args.run/'selected-adapter/adapter_model.safetensors')}
        else:
            baseline,base_loss,predictions=evaluate(validation,'step-000')
            if predictions!=json.loads((args.incumbent_run/'selected-predictions.json').read_text()):raise ValueError('V4 baseline logits differ')
            model.save_pretrained(args.output/'step-000',safe_serialization=True)
            history=[{'epoch':0,'step':0,'validation':baseline,'validation_loss':base_loss}];best=history[0];schedule=[];set_seed(17)
            write_json(args.output/'history.json',history)
            for update,batch in enumerate(batches(training),1):
                model.train();optimizer.zero_grad(set_to_none=True);losses=[];schedule.append([r['id'] for r in batch])
                for row in batch:
                    value=loss(row);(value/8).backward();losses.append(float(value.item()))
                norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);optimizer.step()
                print('V5_UPDATE',args.arm,update,'loss',sum(losses)/8,'norm',float(norm),flush=True)
                if update%18==0:
                    score,val_loss,_=evaluate(validation,f'step-{update:03d}')
                    model.save_pretrained(args.output/f'step-{update:03d}',safe_serialization=True)
                    entry={'epoch':update//18,'step':update,'validation':score,'validation_loss':val_loss};history.append(entry)
                    if v3.rank_record(entry)>v3.rank_record(best):best=entry
                    write_json(args.output/'history.json',history)
                    print('V5_CHECKPOINT',args.arm,update,score['correct'],score['macro_f1'],'selected',best['step'],flush=True)
            write_json(args.output/'training-schedule.json',schedule)
            if set_peft_model_state_dict(model,load_file(str(args.output/f"step-{best['step']:03d}/adapter_model.safetensors"))).unexpected_keys:
                raise ValueError('Selected reload keys differ')
            selected,val_loss,predictions=evaluate(validation,'selected')
            if selected!=best['validation'] or abs(val_loss-best['validation_loss'])>1e-4:raise ValueError('Selected checkpoint differs')
            model.save_pretrained(args.output/'selected-adapter',safe_serialization=True)
            old_fit,old_loss,_=evaluate(original_training,'original-training')
            new_fit,new_loss,_=evaluate(added,'new-training-probe')
            result={'baseline':baseline,'selected':selected,'selected_step':best['step'],
                'original_training':old_fit,'original_training_loss':old_loss,'new_training_probe':new_fit,'new_training_probe_loss':new_loss,
                'selected_validation_loss':val_loss,'training_pool_ids':[r['id'] for r in training],
                'optimizer_updates':54,'clip_presentations':432,'reserved_test_accessed':False,'validation_changes':False}
            write_json(args.output/'metrics.json',result);record['result']=result
            print('V5_RESULT',args.arm,selected['correct'],selected['macro_f1'],'selected_step',best['step'],flush=True)
        record.update(status='completed',completed_utc=datetime.now(timezone.utc).isoformat(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception as exc:
        record.update(status='failed',error=type(exc).__name__+': '+str(exc));write_json(args.output/'run.json',record);raise
    write_json(args.output/'run.json',record);v3.save_manifest(args.output,sha256,write_json)
    print('V5_COMPLETED',args.arm,args.command,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=['cpu-check','smoke','train','replay'])
    parser.add_argument('--arm',choices=['old','added'],required=True)
    for name in ['packet','v3-driver','v4-driver','incumbent-run','overlay','selection','approval','output']:
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ['cache','cpu-check','smoke','run']:parser.add_argument('--'+name,type=Path)
    main(parser.parse_args())
