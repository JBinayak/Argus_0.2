#!/usr/bin/env python3
"""Frozen v3 nine-choice QLoRA experiment, using the existing verified v2 packet."""
import argparse
from collections import Counter
from contextlib import nullcontext
from datetime import datetime,timezone
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys


CLASSES=['dry_hands','insufficient_visibility','rub_dorsum','rub_finger_backs','rub_fingertips',
         'rub_interlaced_palms','rub_palms','rub_thumb','water_contact']
CODES=list('ABCDEFGHI')
EXPECTED_DATA='401e08246faa6078afd5694f3e1d591bf9a03f73a07981e0991865bc0cdb9eb6'
EXPECTED_PACKET='cc5c5b39b1bc44fabf32229a3af9cc73c4cf3a6f048771399a93621290056412'


def plan(original_prompt):
    prompt=original_prompt.replace('Return exactly one label from the definitions below, with no explanation.',
                                  'Choose the matching option using the definitions below.')
    prompt+='\nOptions:\n'+'\n'.join(f'{c} = {label}' for c,label in zip(CODES,CLASSES))
    prompt+='\nReturn exactly one option letter (A through I), with no explanation.'
    return {'experiment':'qwen8b-choices-v3','dataset_manifest_sha256':EXPECTED_DATA,
            'input_packet_manifest_sha256':EXPECTED_PACKET,'classes':CLASSES,'codes':CODES,'prompt':prompt,
            'epochs':6,'seed':17,'learning_rate':2e-5,'gradient_accumulation':8,'weight_decay':0.01,
            'max_grad_norm':1.0,'lora_rank':8,'lora_alpha':16,'lora_dropout':0.05,
            'model_revision':'0c351dd01ed87e9c1b53cbc748cba10e6187ff3b',
            'initialization':'Fresh pinned base and language-only adapters; separate disposable smoke process.',
            'objective':'Cross entropy over the nine option-token logits at the final prompt position; no answer-name or EOS loss, no class weighting.',
            'inference':'Argmax over these same nine logits; not free-form generation. Scores are conditional on this choice protocol.',
            'inputs':'Same 16 RGB576x320 PNGs and exact native seconds as v2; constant option prompt; no expected target/source/absolute time in inputs.',
            'selection':'Highest development-validation macro F1, then correct count, then lowest nine-choice loss; epoch zero eligible; exact ties keep earlier epoch.',
            'comparison':'Fresh base and training-majority under this prompt/scoring, with original19/added38 and per-class/source/group reports.',
            'scope':'One bounded six-epoch development refinement after v2 diagnostics; repeated validation use is development tuning, not an untouched generalization test.',
            'reserved_test_accessed':False}


def code_ids(processor,prompt):
    msgs=[{'role':'user','content':[{'type':'video'},{'type':'text','text':prompt}]}]
    prefix=processor.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
    prefix_ids=processor.tokenizer.encode(prefix,add_special_tokens=False)
    ids=[]
    for code in CODES:
        values=processor.tokenizer.encode(code,add_special_tokens=False)
        full=processor.apply_chat_template(msgs+[{'role':'assistant','content':code}],tokenize=False,add_generation_prompt=False)
        complete=processor.tokenizer.encode(full,add_special_tokens=False)
        if len(values)!=1 or complete[:len(prefix_ids)]!=prefix_ids or complete[len(prefix_ids)]!=values[0]:
            raise ValueError('Option does not form one stable answer token')
        ids.append(values[0])
    if len(set(ids))!=9:raise ValueError('Option IDs are not distinct')
    return ids


def encode(processor,data_root,row,prompt):
    import numpy as np
    from PIL import Image
    from transformers.video_utils import VideoMetadata
    video=[]
    for frame in row['frames']:
        with Image.open(data_root/frame['path']) as im:video.append(np.array(im.convert('RGB')))
    messages=[{'role':'user','content':[{'type':'video'},{'type':'text','text':prompt}]}]
    text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    meta=VideoMetadata(total_num_frames=row['native_frame_count'],fps=1.0,
                       frames_indices=[f['seconds'] for f in row['frames']])
    inputs=processor(text=[text],videos=[np.stack(video)],video_metadata=[meta],
                     do_sample_frames=False,do_resize=False,return_tensors='pt')
    if inputs['input_ids'].shape[1]>4096 or inputs['video_grid_thw'].tolist()!=[[8,20,36]]:
        raise ValueError('Input size/grid changed')
    return inputs


def choice_logits(model,inputs,ids):
    output=model(**inputs,use_cache=False,logits_to_keep=1)
    logits=output.logits[0,-1,ids].float()
    import torch
    if logits.shape!=(9,) or not torch.isfinite(logits).all():raise ValueError('Invalid nine-choice logits')
    return logits


def rank_record(record):
    return (record['validation']['macro_f1'],record['validation']['correct'],-record['validation_loss'])


def save_manifest(folder,sha,write):
    write(folder/'result-manifest.json',{'files_sha256':{p.relative_to(folder).as_posix():sha(p)
          for p in sorted(folder.rglob('*')) if p.is_file() and p!=folder/'result-manifest.json'}})


def main(args):
    packet=args.packet.resolve();sys.path.insert(0,str(packet/'scripts'))
    import torch
    import torch.nn.functional as F
    from transformers import AutoProcessor,set_seed
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from run_qwen8b_v2 import preflight,load_model,device_inputs,verify_source
    from qwen8b_v2_common import PROMPT,metrics,acceptance,verify_packet,sha256,write_json
    from score_qwen8b_v2 import grouped
    frozen=plan(PROMPT)
    if verify_source(packet)!=EXPECTED_PACKET:raise ValueError('Wrong input packet')
    data=verify_packet(packet/'data',pixels=True)
    output=args.output.resolve()
    if output.exists():raise ValueError('Preserve existing output and choose a fresh run')
    output.mkdir(parents=True)
    write_json(output/'plan.json',frozen)
    rows=data['segments'];by_id={r['id']:r for r in rows}
    training=[r for r in rows if r['split']=='train_development']
    validation=[r for r in rows if r['split']=='validation_development']
    processor=AutoProcessor.from_pretrained(packet/'processor',local_files_only=True,trust_remote_code=False)
    ids=code_ids(processor,frozen['prompt'])
    reference={r['id']:r for r in json.loads((packet/'data/processor-check.json').read_text())['checks']}

    @lru_cache(maxsize=0 if args.command=='cpu-check' else 194)
    def inputs(key):
        value=encode(processor,packet/'data',by_id[key],frozen['prompt'])
        digest=hashlib.sha256(value['pixel_values_videos'].numpy().tobytes()).hexdigest()
        if digest!=reference[key]['normalized_video_sha256']:raise ValueError('Reviewed pixels changed')
        return value

    if args.command=='cpu-check':
        checks=[]
        for row in rows:
            value=inputs(row['id'])
            checks.append({'id':row['id'],'tokens':value['input_ids'].shape[1],
                           'input_ids_sha256':hashlib.sha256(value['input_ids'].numpy().tobytes()).hexdigest()})
        write_json(output/'cpu-check.json',{'passed':True,'examples':len(checks),'option_token_ids':ids,
                   'normalized_pixels_match_v2':True,'plan_sha256':sha256(output/'plan.json'),
                   'script_sha256':sha256(Path(__file__)),'checks':checks})
        print('CHOICES_CPU_VERIFIED',len(checks),ids,flush=True);save_manifest(output,sha256,write_json);return

    if args.cpu_check is None:raise ValueError('A matching v3 CPU check is required')
    checked=json.loads(args.cpu_check.read_text())
    if (not checked['passed'] or checked['examples']!=194 or not checked['normalized_pixels_match_v2']
            or checked['script_sha256']!=sha256(Path(__file__))
            or checked['plan_sha256']!=sha256(output/'plan.json') or checked['option_token_ids']!=ids):
        raise ValueError('CPU check code/plan/options do not match')
    _,runtime=preflight(packet)
    if shutil.disk_usage(output).free<2_000_000_000:raise ValueError('Need 2 GB free for adapters and records')
    if args.command=='train':
        if args.smoke is None:raise ValueError('A matching v3 smoke record is required')
        smoke=json.loads(args.smoke.read_text())
        if (smoke['status']!='completed' or smoke['command']!='smoke'
                or smoke['script_sha256']!=sha256(Path(__file__)) or smoke['plan_sha256']!=sha256(output/'plan.json')
                or smoke['runtime']['versions']!=runtime['versions'] or smoke['runtime']['gpu']!=runtime['gpu']):
            raise ValueError('Smoke code/plan/runtime does not match')
    record={'status':'started','command':args.command,'started_utc':datetime.now(timezone.utc).isoformat(),
            'runtime':runtime,'script_sha256':sha256(Path(__file__)),'plan_sha256':sha256(output/'plan.json'),
            'option_token_ids':ids,'reserved_test_accessed':False}
    write_json(output/'run.json',record);set_seed(frozen['seed']);torch.cuda.reset_peak_memory_stats()
    try:
        model,_,model_record=load_model(args.cache,packet/'processor');write_json(output/'model.json',model_record)
        params=[p for p in model.parameters() if p.requires_grad]
        optimizer=torch.optim.AdamW(params,lr=frozen['learning_rate'],weight_decay=frozen['weight_decay'])

        def forward(row):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                return choice_logits(model,device_inputs(inputs(row['id'])),ids)

        def loss(row):
            return F.cross_entropy(forward(row).unsqueeze(0),torch.tensor([CLASSES.index(row['action'])],device='cuda'))

        def evaluate(subset,name):
            model.eval();predictions=[];losses=[]
            with torch.no_grad():
                for row in subset:
                    logits=forward(row)
                    target=CLASSES.index(row['action'])
                    losses.append(float(F.cross_entropy(logits.unsqueeze(0),torch.tensor([target],device='cuda')).item()))
                    predictions.append({'id':row['id'],'raw_response':CLASSES[int(logits.argmax())],
                                        'class_logits':logits.cpu().tolist()})
            score=metrics([r['action'] for r in subset],[r['raw_response'] for r in predictions])
            write_json(output/(name+'-predictions.json'),predictions)
            return score,sum(losses)/len(losses),predictions

        if args.command=='smoke':
            row=training[0];model.train();value=loss(row);value.backward()
            grads=[p.grad for p in params if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(torch.count_nonzero(g) for g in grads):
                raise ValueError('Smoke gradients absent/zero/nonfinite')
            torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True);optimizer.step();optimizer.zero_grad(set_to_none=True)
            model.save_pretrained(output/'smoke-adapter',safe_serialization=True);model.eval()
            with torch.no_grad():before=forward(row).cpu()
            state=load_file(str(output/'smoke-adapter/adapter_model.safetensors'))
            with torch.no_grad():
                for p in params:p.zero_()
            status=set_peft_model_state_dict(model,state)
            if status.unexpected_keys:raise ValueError('Unexpected reloaded smoke keys')
            with torch.no_grad():after=forward(row).cpu()
            if not torch.allclose(before,after,atol=1e-4,rtol=1e-4):raise ValueError('Smoke reload logits differ')
            record['result']={'passed':True,'training_clip':row['id'],'loss':float(value.item()),
                              'saved_logits':before.tolist(),'reloaded_logits':after.tolist()}
        else:
            base,base_loss,base_records=evaluate(validation,'base')
            history=[{'epoch':0,'validation':base,'validation_loss':base_loss}];best=history[0];update=0
            write_json(output/'history.json',history)
            print('CHOICES_BASE',base['correct'],57,base['macro_f1'],flush=True)
            for epoch in range(1,frozen['epochs']+1):
                order=list(training);random.Random(frozen['seed']+epoch).shuffle(order);model.train();losses=[]
                for start in range(0,len(order),frozen['gradient_accumulation']):
                    batch=order[start:start+frozen['gradient_accumulation']];optimizer.zero_grad(set_to_none=True)
                    for row in batch:
                        value=loss(row);(value/len(batch)).backward();losses.append(float(value.item()))
                    norm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
                    optimizer.step();update+=1
                    print('CHOICES_UPDATE',epoch,update,'loss',sum(losses[-len(batch):])/len(batch),'norm',float(norm),flush=True)
                score,val_loss,_=evaluate(validation,f'epoch-{epoch:02d}')
                model.save_pretrained(output/f'epoch-{epoch:02d}',safe_serialization=True)
                entry={'epoch':epoch,'validation':score,'validation_loss':val_loss,'training_loss':sum(losses)/len(losses)}
                history.append(entry)
                if rank_record(entry)>rank_record(best):best=entry
                write_json(output/'history.json',history)
                print('CHOICES_EPOCH',epoch,'correct',score['correct'],'f1',score['macro_f1'],'loss',val_loss,'selected',best['epoch'],flush=True)
            if best['epoch']:
                state=load_file(str(output/f"epoch-{best['epoch']:02d}/adapter_model.safetensors"))
                status=set_peft_model_state_dict(model,state)
                if status.unexpected_keys:raise ValueError('Selected adapter reload keys differ')
                selected,selected_loss,predictions=evaluate(validation,'selected')
                model.save_pretrained(output/'selected-adapter',safe_serialization=True)
            else:
                with model.disable_adapter():selected,selected_loss,predictions=evaluate(validation,'selected')
            if selected!=best['validation'] or not math.isclose(selected_loss,best['validation_loss'],rel_tol=1e-4,abs_tol=1e-4):
                raise ValueError('Selected checkpoint replay differs')
            with (model.disable_adapter() if not best['epoch'] else nullcontext()):
                train_score,train_loss,_=evaluate(training,'selected-training')
            counts=Counter(r['action'] for r in training);majority_label=sorted(counts,key=lambda x:(-counts[x],x))[0]
            majority=metrics([r['action'] for r in validation],[majority_label]*len(validation))
            parent=json.loads((packet/'data/parent/dataset.json').read_text())
            original={r['id'] for r in parent['segments'] if r['split']=='validation_development'}
            cohorts={}
            for name,condition in [('original_19',True),('added_38',False)]:
                indices=[i for i,r in enumerate(validation) if (r['id'] in original)==condition]
                targets=[validation[i]['action'] for i in indices]
                cohorts[name]={'base':metrics(targets,[base_records[i]['raw_response'] for i in indices]),
                               'selected':metrics(targets,[predictions[i]['raw_response'] for i in indices])}
            report={'base':base,'selected':selected,'majority':majority,'majority_label':majority_label,
                    'selected_epoch':best['epoch'],'selected_training':train_score,'selected_training_loss':train_loss,
                    'selected_validation_loss':selected_loss,'cohorts':cohorts,
                    'by_source_episode':grouped(validation,[r['raw_response'] for r in predictions]),
                    'acceptance':acceptance(selected,base,majority,best['epoch']),
                    'optimizer_updates':update,'reserved_test_accessed':False,'protocol':'Nine-choice conditional logits, not free generation.'}
            write_json(output/'metrics.json',report);record['result']=report
            print('CHOICES_RESULT',json.dumps({'base':base['correct'],'selected':selected['correct'],
                  'epoch':best['epoch'],'f1':selected['macro_f1'],'train':train_score['correct'],'gate':report['acceptance']['passed']}),flush=True)
        record.update(status='completed',completed_utc=datetime.now(timezone.utc).isoformat(),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception as exc:
        record.update(status='failed',error=type(exc).__name__+': '+str(exc));write_json(output/'run.json',record);raise
    write_json(output/'run.json',record);save_manifest(output,sha256,write_json)
    print('CHOICES_COMPLETED',args.command,output,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['cpu-check','smoke','train'])
    parser.add_argument('--packet',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cache',type=Path);parser.add_argument('--smoke',type=Path)
    parser.add_argument('--cpu-check',type=Path)
    main(parser.parse_args())
