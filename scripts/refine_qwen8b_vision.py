#!/usr/bin/env python3
"""Frozen v4 paired continuation: language control versus language + visual attention LoRA."""
import argparse
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys

DRIVER_SHA='30ff5c51c71c7e3cd46f95c8e28f13f092dea0bf108ad226e76271d4954b1f79'
INCUMBENT_SHA='899db2fa5ce521118f6f6e481e8a14cf8f6a75d28b6a65a708e29ee942fc0ac4'
LANGUAGE=r'.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))'
VISION=r'.*visual\.blocks\.\d+\.attn\.(qkv|proj)'


def plan(arm):
    if arm not in ['language','vision']:raise ValueError('Unknown arm')
    return {'experiment':'qwen8b-vision-v4','arm':arm,'epochs':3,'learning_rate':1e-5,
        'seed':17,'gradient_accumulation':8,'weight_decay':.01,'max_grad_norm':1.0,
        'lora_rank':8,'lora_alpha':16,'lora_dropout':.05,
        'target_modules':LANGUAGE if arm=='language' else '('+LANGUAGE+'|'+VISION+')',
        'incumbent_adapter_sha256':INCUMBENT_SHA,'v3_driver_sha256':DRIVER_SHA,
        'initialization':'Same verified v3 epoch-6 language adapter; additional vision LoRA B matrices start at zero. Fresh optimizer in each arm.',
        'inputs_objective_inference':'Reuse all frozen v3 encoding, exact PTS, choice mapping and nine-choice loss/inference unchanged.',
        'selection':'Highest validation macro F1, then correct count, then lowest choice CE; incumbent epoch zero eligible; exact ties retain earlier epoch.',
        'comparison':'Language continuation control versus language plus visual-attention continuation; same three-epoch budget, learning rate and training order. One seed; extra adapters consume extra dropout randomness.',
        'candidate_gate':'Vision must beat both incumbent and language control in correct count and macro F1, and have at least one correct in all nine validation classes.',
        'reserved_test_accessed':False,'scope':'Development tuning on the existing 137/57 split; no untouched test or deployment claim.'}


def add_adapters(base,arm,incumbent_state):
    """Use one default adapter; copy every language tensor and leave new visual B zero."""
    import torch
    from peft import LoraConfig,get_peft_model,set_peft_model_state_dict
    frozen=plan(arm)
    model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,
        target_modules=frozen['target_modules'],bias='none',task_type='CAUSAL_LM'))
    names={n.replace('.default.','.') for n,p in model.named_parameters() if p.requires_grad and '.language_model.' in n}
    if set(incumbent_state)!=names:raise ValueError('Incumbent language tensors differ')
    status=set_peft_model_state_dict(model,incumbent_state)
    if status.unexpected_keys:raise ValueError('Unexpected incumbent keys')
    for name,param in model.named_parameters():
        if param.requires_grad:
            if '.lora_' not in name or not ('.language_model.' in name or (arm=='vision' and '.visual.' in name)):
                raise ValueError('Unexpected trainable parameter '+name)
            if '.visual.' in name and '.lora_B.' in name and torch.count_nonzero(param):
                raise ValueError('New visual B must initialize at zero')
    return model


def load_model(cache,processor_path,arm,incumbent):
    import torch
    from transformers import AutoProcessor,BitsAndBytesConfig,Qwen3VLForConditionalGeneration
    from peft import prepare_model_for_kbit_training
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from qwen8b_v2_common import PLAN,sha256
    snapshot=Path(snapshot_download(PLAN['model_id'],revision=PLAN['model_revision'],cache_dir=cache,
        allow_patterns=['*.json','*.txt','*.safetensors'],local_files_only=True))
    if snapshot.name!=PLAN['model_revision']:raise ValueError('Model revision changed')
    for asset in processor_path.iterdir():
        if asset.is_file() and sha256(snapshot/asset.name)!=sha256(asset):raise ValueError('Processor changed')
    if sha256(incumbent)!=INCUMBENT_SHA:raise ValueError('Wrong incumbent adapter')
    base=Qwen3VLForConditionalGeneration.from_pretrained(snapshot,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
            bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16,llm_int8_skip_modules=['visual','lm_head']),
        dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa',local_files_only=True,trust_remote_code=False)
    base.config.use_cache=False
    base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant':False})
    base.model.visual.to(dtype=torch.bfloat16)
    model=add_adapters(base,arm,load_file(str(incumbent)))
    names=[n for n,p in model.named_parameters() if p.requires_grad]
    record={'model_revision':snapshot.name,'weights_sha256':{p.name:sha256(p) for p in sorted(snapshot.glob('*.safetensors'))},
        'trainable_names':names,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),
        'vision_gradient_checkpointing':model.base_model.model.model.visual.gradient_checkpointing}
    if arm=='vision' and not record['vision_gradient_checkpointing']:raise ValueError('Vision checkpointing disabled')
    return model,AutoProcessor.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False),record


def frozen_driver(path,sha):
    if sha(path)!=DRIVER_SHA:raise ValueError('V3 driver changed')
    spec=importlib.util.spec_from_file_location('frozen_v3',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def main(args):
    packet=args.packet.resolve();sys.path.insert(0,str(packet/'scripts'))
    import torch
    import torch.nn.functional as F
    from transformers import set_seed
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    from qwen8b_v2_common import sha256,write_json,metrics,verify_packet
    from run_qwen8b_v2 import preflight,device_inputs
    driver=frozen_driver(args.driver,sha256);frozen=plan(args.arm)
    data,runtime=preflight(packet)
    incumbent_record=json.loads((args.incumbent_run/'run.json').read_text())
    if incumbent_record['status']!='completed' or incumbent_record['script_sha256']!=DRIVER_SHA:
        raise ValueError('Unverified incumbent run')
    incumbent=args.incumbent_run/'selected-adapter/adapter_model.safetensors'
    if sha256(incumbent)!=INCUMBENT_SHA:raise ValueError('Incumbent hash changed')
    cpu=json.loads((args.incumbent_run.parent/'cpu-001/cpu-check.json').read_text())
    if not cpu['passed'] or cpu['examples']!=194 or cpu['script_sha256']!=DRIVER_SHA:raise ValueError('V3 CPU proof changed')
    if args.output.exists():raise ValueError('Preserve existing stage outputs')
    args.output.mkdir(parents=True);write_json(args.output/'plan.json',frozen)
    if args.command=='train':
        smoke=json.loads(args.smoke.read_text()) if args.smoke else {}
        if (smoke.get('status')!='completed' or not smoke['result']['passed']
            or smoke['script_sha256']!=sha256(Path(__file__)) or smoke['plan_sha256']!=sha256(args.output/'plan.json')):
            raise ValueError('Matching GPU smoke required')
    record={'status':'started','command':args.command,'arm':args.arm,'started_utc':datetime.now(timezone.utc).isoformat(),
        'runtime':runtime,'script_sha256':sha256(Path(__file__)),'plan_sha256':sha256(args.output/'plan.json'),
        'incumbent_adapter_sha256':INCUMBENT_SHA,'v3_cpu_check_sha256':sha256(args.incumbent_run.parent/'cpu-001/cpu-check.json'),
        'reserved_test_accessed':False}
    write_json(args.output/'run.json',record);set_seed(17);torch.cuda.reset_peak_memory_stats()
    try:
        model,processor,model_record=load_model(args.cache,packet/'processor',args.arm,incumbent)
        if model_record['weights_sha256']!=json.loads((args.incumbent_run/'model.json').read_text())['weights_sha256']:
            raise ValueError('Pretrained shards changed')
        write_json(args.output/'model.json',model_record)
        prompt=json.loads((args.incumbent_run/'plan.json').read_text())['prompt'];ids=driver.code_ids(processor,prompt)
        if ids!=list(range(32,41)):raise ValueError('Options changed')
        rows={r['id']:r for r in data['segments']};reference={r['id']:r for r in json.loads((packet/'data/processor-check.json').read_text())['checks']}
        input_proof={r['id']:r for r in cpu['checks']}
        training=[r for r in data['segments'] if r['split']=='train_development']
        validation=[r for r in data['segments'] if r['split']=='validation_development']
        @lru_cache(maxsize=194)
        def inputs(key):
            value=driver.encode(processor,packet/'data',rows[key],prompt)
            if (hashlib.sha256(value['input_ids'].numpy().tobytes()).hexdigest()!=input_proof[key]['input_ids_sha256']
                or hashlib.sha256(value['pixel_values_videos'].numpy().tobytes()).hexdigest()!=reference[key]['normalized_video_sha256']):
                raise ValueError('Frozen input changed')
            return value
        params=[p for p in model.parameters() if p.requires_grad]
        optimizer=torch.optim.AdamW(params,lr=frozen['learning_rate'],weight_decay=.01)
        def forward(row):
            with torch.autocast('cuda',dtype=torch.bfloat16):return driver.choice_logits(model,device_inputs(inputs(row['id'])),ids)
        def loss(row):
            return F.cross_entropy(forward(row).unsqueeze(0),torch.tensor([driver.CLASSES.index(row['action'])],device='cuda'))
        def evaluate(subset,name):
            model.eval();predictions=[];losses=[]
            with torch.no_grad():
                for row in subset:
                    logits=forward(row);target=driver.CLASSES.index(row['action'])
                    losses.append(float(F.cross_entropy(logits.unsqueeze(0),torch.tensor([target],device='cuda'))))
                    predictions.append({'id':row['id'],'raw_response':driver.CLASSES[int(logits.argmax())],'class_logits':logits.cpu().tolist()})
            score=metrics([r['action'] for r in subset],[r['raw_response'] for r in predictions])
            write_json(args.output/(name+'-predictions.json'),predictions)
            return score,sum(losses)/len(losses),predictions
        if args.command=='replay':
            if args.run is None:raise ValueError('Completed run required for replay')
            prior=json.loads((args.run/'run.json').read_text())
            if (prior['status']!='completed' or prior['script_sha256']!=sha256(Path(__file__))
                or prior['plan_sha256']!=sha256(args.output/'plan.json')):raise ValueError('Replay source binding differs')
            status=set_peft_model_state_dict(model,load_file(str(args.run/'selected-adapter/adapter_model.safetensors')))
            if status.unexpected_keys:raise ValueError('Unexpected replay keys')
            score,val_loss,predictions=evaluate(validation,'replayed')
            if predictions!=json.loads((args.run/'selected-predictions.json').read_text()):raise ValueError('Fresh replay logits differ')
            record['result']={'passed':True,'examples':57,'metrics':score,'validation_loss':val_loss,
                'all_saved_logits_matched':True,'adapter_sha256':sha256(args.run/'selected-adapter/adapter_model.safetensors')}
        elif args.command=='smoke':
            # Longest approved training prefix, with the same full 16-frame grid.
            row=max(training,key=lambda r:input_proof[r['id']]['tokens']);model.train();value=loss(row);value.backward()
            groups={}
            for group in (['language_model','visual'] if args.arm=='vision' else ['language_model']):
                gradients=[p.grad for n,p in model.named_parameters() if p.requires_grad and '.'+group+'.' in n and p.grad is not None]
                if not gradients or not all(torch.isfinite(g).all() for g in gradients) or not any(torch.count_nonzero(g) for g in gradients):
                    raise ValueError('Absent/zero/nonfinite gradients for '+group)
                groups[group]={'gradient_tensors':len(gradients),'nonzero_tensors':sum(bool(torch.count_nonzero(g)) for g in gradients)}
            torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True);optimizer.step();optimizer.zero_grad(set_to_none=True)
            model.save_pretrained(args.output/'smoke-adapter',safe_serialization=True);model.eval()
            with torch.no_grad():before=forward(row).cpu()
            state=load_file(str(args.output/'smoke-adapter/adapter_model.safetensors'))
            with torch.no_grad():
                for p in params:p.zero_()
            status=set_peft_model_state_dict(model,state)
            if status.unexpected_keys:raise ValueError('Unexpected reload keys')
            with torch.no_grad():after=forward(row).cpu()
            if not torch.allclose(before,after,atol=1e-4,rtol=1e-4):raise ValueError('Smoke reload differs')
            record['result']={'passed':True,'stress_clip':row['id'],'gradient_groups':groups,
                'saved_logits':before.tolist(),'reloaded_logits':after.tolist(),'loss':float(value)}
        else:
            baseline,base_loss,base_preds=evaluate(validation,'epoch-00')
            old=json.loads((args.incumbent_run/'selected-predictions.json').read_text())
            if base_preds!=old:raise ValueError('Warm-start logits do not exactly replay v3')
            model.save_pretrained(args.output/'epoch-00',safe_serialization=True)
            history=[{'epoch':0,'validation':baseline,'validation_loss':base_loss}];best=history[0];update=0
            write_json(args.output/'history.json',history);set_seed(17)
            print('V4_BASELINE',args.arm,baseline['correct'],baseline['macro_f1'],flush=True)
            for epoch in range(1,4):
                order=list(training);random.Random(17+epoch).shuffle(order);model.train();losses=[]
                for start in range(0,len(order),8):
                    batch=order[start:start+8];optimizer.zero_grad(set_to_none=True)
                    for row in batch:
                        value=loss(row);(value/len(batch)).backward();losses.append(float(value))
                    norm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
                    optimizer.step();update+=1
                    print('V4_UPDATE',args.arm,epoch,update,'loss',sum(losses[-len(batch):])/len(batch),'norm',float(norm),flush=True)
                score,val_loss,_=evaluate(validation,f'epoch-{epoch:02d}')
                model.save_pretrained(args.output/f'epoch-{epoch:02d}',safe_serialization=True)
                entry={'epoch':epoch,'validation':score,'validation_loss':val_loss,'training_loss':sum(losses)/len(losses)}
                history.append(entry)
                if driver.rank_record(entry)>driver.rank_record(best):best=entry
                write_json(args.output/'history.json',history)
                print('V4_EPOCH',args.arm,epoch,score['correct'],score['macro_f1'],'selected',best['epoch'],flush=True)
            status=set_peft_model_state_dict(model,load_file(str(args.output/f"epoch-{best['epoch']:02d}/adapter_model.safetensors")))
            if status.unexpected_keys:raise ValueError('Selected reload keys differ')
            selected,selected_loss,_=evaluate(validation,'selected')
            if selected!=best['validation'] or abs(selected_loss-best['validation_loss'])>1e-4:raise ValueError('Selected replay differs')
            model.save_pretrained(args.output/'selected-adapter',safe_serialization=True)
            train_score,train_loss,_=evaluate(training,'selected-training')
            report={'baseline':baseline,'selected':selected,'selected_epoch':best['epoch'],
                'selected_training':train_score,'selected_validation_loss':selected_loss,'selected_training_loss':train_loss,
                'optimizer_updates':update,'reserved_test_accessed':False}
            write_json(args.output/'metrics.json',report);record['result']=report
            print('V4_RESULT',args.arm,selected['correct'],selected['macro_f1'],'train',train_score['correct'],flush=True)
        record.update(status='completed',completed_utc=datetime.now(timezone.utc).isoformat(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception as exc:
        record.update(status='failed',error=type(exc).__name__+': '+str(exc));write_json(args.output/'run.json',record);raise
    write_json(args.output/'run.json',record);driver.save_manifest(args.output,sha256,write_json)
    print('V4_COMPLETED',args.arm,args.command,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['smoke','train','replay']);p.add_argument('--arm',choices=['language','vision'],required=True)
    for name in ['packet','driver','incumbent-run','cache','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--smoke',type=Path);p.add_argument('--run',type=Path);main(p.parse_args())
