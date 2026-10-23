#!/usr/bin/env python3
"""Run all frozen caption/visibility conditions using verified Hopper RGB inputs."""
import argparse
from datetime import datetime,timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from pilot_adjudication import ROOT,digest
from jhu_reviewed_excerpts import verify_packet
from jhu_caption_visibility import (EXPERIMENT,PRIOR_RUN_NAME,SOURCES,CONDITIONS,
    specification,condition_controls,load_inputs,transform,preprocess)
from qwen_who_technique_excerpts import (
    BASELINE_VERSIONS,MODEL_NAME,MODEL_CONFIG_SHA256,MAX_NEW_TOKENS,finish_response,save)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path.home()/'argus-qwen')
    p.add_argument('--preprocess-only',action='store_true');p.add_argument('--evaluate',action='store_true')
    p.add_argument('--run-path-file',type=Path);args=p.parse_args();root=args.root.expanduser().resolve()
    packet_sha=verify_packet();spec=specification()
    if json.loads((ROOT/'data/experiments/jhu-caption-visibility-v1.json').read_text())!=spec:
        raise ValueError('Frozen experiment specification changed')
    frames,windows=load_inputs(root/'outputs'/PRIOR_RUN_NAME)
    by_id={w['id']:w for w in windows};conditions={c['name']:c for c in CONDITIONS}
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor,BitsAndBytesConfig,Qwen3VLForConditionalGeneration
    versions={n:importlib.metadata.version(n) for n in BASELINE_VERSIONS}
    model_path=root/'models'/MODEL_NAME
    if versions!=BASELINE_VERSIONS or digest(model_path/'config.json')!=MODEL_CONFIG_SHA256:
        raise ValueError('Original Hopper environment/model required')
    processor=AutoProcessor.from_pretrained(str(model_path),local_files_only=True)
    if args.preprocess_only:
        for case in spec['schedule']:
            c=conditions[case['condition']];w=by_id[case['id']]
            inputs,info=preprocess(processor,process_vision_info,[transform(im,c) for im in frames[w['id']]],w,c)
            print(json.dumps({**case,**{k:v for k,v in info.items() if k!='prompt'}}),flush=True);del inputs
        return
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    out=Path(tempfile.mkdtemp(prefix='jhu_caption_visibility_',dir=root/'outputs'))
    if args.run_path_file:
        if args.run_path_file.exists():raise ValueError('Run record exists')
        args.run_path_file.write_text(str(out)+'\n')
    report={'schema_version':1,'experiment':EXPERIMENT,'training_approved':False,'status':'loading_model',
        'created_utc':datetime.now(timezone.utc).isoformat(),'specification':spec,
        'packet_manifest_sha256':packet_sha,'source_files_sha256':{n:digest(ROOT/'scripts'/n) for n in SOURCES},
        'versions':versions,'model_config_sha256':digest(model_path/'config.json'),
        'gpu_name':torch.cuda.get_device_name(0),'cases':[]}
    save(out,report);print('Results: '+str(out),flush=True)
    try:
        torch.cuda.synchronize();started=time.monotonic()
        model=Qwen3VLForConditionalGeneration.from_pretrained(str(model_path),local_files_only=True,
            device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa',
            quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)).eval()
        torch.cuda.synchronize();report['model_load_seconds']=time.monotonic()-started
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();report['status']='running'
        for case in spec['schedule']:
            c=conditions[case['condition']];w=by_id[case['id']];folder=out/c['name'];folder.mkdir(exist_ok=True)
            images=[transform(im,c) for im in frames[w['id']]]
            row={**w,'condition':c['name'],'controls':condition_controls(c),'status':'preprocessing',
                'input_pngs':[],'frame_rgb_sha256':[hashlib.sha256(im.tobytes()).hexdigest() for im in images]}
            report['cases'].append(row)
            for j,im in enumerate(images):
                path=folder/f'{w["id"]}_{j:02d}_input.png';im.save(path)
                row['input_pngs'].append({'name':str(path.relative_to(out)),'sha256':digest(path)})
            save(out,report);started=time.monotonic()
            inputs,info=preprocess(processor,process_vision_info,images,w,c)
            row.update(info);row['preprocessing_seconds']=time.monotonic()-started
            row['status']='generating';save(out,report);inputs=inputs.to('cuda')
            torch.cuda.synchronize();started=time.monotonic()
            with torch.inference_mode():output=model.generate(**inputs,max_new_tokens=MAX_NEW_TOKENS,do_sample=False)
            torch.cuda.synchronize();elapsed=time.monotonic()-started
            tokens=output.shape[1]-info['input_tokens'];raw=processor.decode(output[0,info['input_tokens']:],skip_special_tokens=True)
            path=folder/f'{w["id"]}_response.txt';path.write_text(raw+'\n')
            row.update(finish_response(raw,tokens));row.update(status='completed',raw_response=raw,
                raw_response_path=str(path.relative_to(out)),raw_response_sha256=digest(path),
                generated_tokens=tokens,generation_seconds=elapsed)
            save(out,report);print(f'{c["name"]} {w["id"]}: {row["prediction"]}; error={row["structure_error"]}',flush=True)
            del inputs,output
        report.update(status='completed_with_structure_errors' if any(r['structure_error'] for r in report['cases']) else 'completed_unreviewed',
            generation_seconds_total=sum(r['generation_seconds'] for r in report['cases']),
            preprocessing_seconds_total=sum(r['preprocessing_seconds'] for r in report['cases']),
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        save(out,report)
    except (Exception,KeyboardInterrupt) as exc:
        report.update(status='failed',failure={'type':type(exc).__name__,'message':str(exc)});save(out,report);raise
    if args.evaluate:
        subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_jhu_caption_visibility.py'),
            '--run',str(out),'--prior-run',str(root/'outputs'/PRIOR_RUN_NAME),'--packet-dir',str(ROOT)],check=True)
    print('Finished: '+str(out),flush=True)


if __name__=='__main__':main()
