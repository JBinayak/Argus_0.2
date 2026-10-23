#!/usr/bin/env python3
"""Run the unchanged WHO short-excerpt classifier on a frozen second-video plan."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from pilot_adjudication import ROOT, digest
from jhu_reviewed_excerpts import EXPERIMENT, PLAN_PATH, SOURCES, controls, load_plan, prepare_video, verify_packet
from qwen_who_technique_excerpts import (BASELINE_VERSIONS, MODEL_NAME, MODEL_CONFIG_SHA256,
    MAX_NEW_TOKENS, preprocess, finish_response, save)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.home()/'argus-qwen')
    parser.add_argument('--video',type=Path,help='Local decoding check only; requires --prepare-only')
    parser.add_argument('--run-path-file',type=Path)
    parser.add_argument('--evaluate',action='store_true')
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--prepare-only',action='store_true')
    modes.add_argument('--preprocess-only',action='store_true')
    args=parser.parse_args();root=args.root.expanduser().resolve()
    if args.video and not args.prepare_only:parser.error('--video requires --prepare-only')
    video=args.video or root/'pilot/02_johns_hopkins.mp4'
    plan=load_plan();frames,windows=prepare_video(video,plan)
    if args.prepare_only:
        print(json.dumps({'controls':controls(),'excerpts':windows},indent=2));return
    packet_sha=verify_packet()
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    import torch
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
    model_path=root/'models'/MODEL_NAME
    versions={name:importlib.metadata.version(name) for name in BASELINE_VERSIONS}
    if versions!=BASELINE_VERSIONS or digest(model_path/'config.json')!=MODEL_CONFIG_SHA256:
        raise ValueError('Baseline environment or model config changed; use original Hopper .venv/model')
    processor=AutoProcessor.from_pretrained(str(model_path),local_files_only=True)
    if args.preprocess_only:
        for w in windows:
            inputs,info=preprocess(processor,process_vision_info,frames,w)
            print(json.dumps({'id':w['id'],**{k:v for k,v in info.items() if k!='prompt'}}),flush=True)
            del inputs
        return
    if not torch.cuda.is_available():raise RuntimeError('CUDA Hopper environment required')
    parent=root/'outputs';parent.mkdir(exist_ok=True)
    destination=Path(tempfile.mkdtemp(prefix='jhu_reviewed_excerpts_',dir=parent))
    if args.run_path_file:
        if args.run_path_file.exists():raise ValueError('Refusing to overwrite run path record')
        args.run_path_file.write_text(str(destination)+'\n')
    gpu=torch.cuda.get_device_properties(0)
    report={'schema_version':1,'experiment':EXPERIMENT,'status':'loading_model','training_approved':False,
        'created_utc':datetime.now(timezone.utc).isoformat(),'video':str(video),'video_sha256':plan['video_sha256'],
        'model':str(model_path),'model_config_sha256':digest(model_path/'config.json'),
        'gpu_name':gpu.name,'gpu_total_gib':gpu.total_memory/2**30,'controls':controls(),
        'plan':plan,'plan_sha256':digest(PLAN_PATH),'packet_manifest_sha256':packet_sha,'versions':versions,
        'pillow_version':importlib.metadata.version('Pillow'),
        'source_files_sha256':{n:digest(ROOT/'scripts'/n) for n in SOURCES},'excerpts':[]}
    save(destination,report);print(f'Results: {destination}',flush=True)
    try:
        torch.cuda.synchronize();began=time.monotonic()
        model=Qwen3VLForConditionalGeneration.from_pretrained(str(model_path),local_files_only=True,
            device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa',
            quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)).eval()
        torch.cuda.synchronize();report['model_load_seconds']=time.monotonic()-began
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();report['status']='running'
        for w in windows:
            row={**w,'status':'preprocessing','input_pngs':[]};report['excerpts'].append(row)
            for j,i in enumerate(w['indices']):
                name=f'{w["id"]}_{j:02d}_input.png';frames[i].save(destination/name)
                row['input_pngs'].append({'name':name,'sha256':digest(destination/name)})
            save(destination,report);began=time.monotonic()
            inputs,info=preprocess(processor,process_vision_info,frames,w)
            row.update(info);row['preprocessing_seconds']=time.monotonic()-began
            row['status']='generating';save(destination,report)
            inputs=inputs.to('cuda');torch.cuda.synchronize();began=time.monotonic()
            with torch.inference_mode():output=model.generate(**inputs,max_new_tokens=MAX_NEW_TOKENS,do_sample=False)
            torch.cuda.synchronize();elapsed=time.monotonic()-began
            tokens=output.shape[1]-info['input_tokens']
            response=processor.decode(output[0,info['input_tokens']:],skip_special_tokens=True)
            raw=destination/f'{w["id"]}_response.txt';raw.write_text(response+'\n')
            row.update(finish_response(response,tokens));row.update(status='completed',raw_response=response,
                raw_response_path=raw.name,raw_response_sha256=digest(raw),generated_tokens=tokens,generation_seconds=elapsed)
            save(destination,report)
            print(f'{w["id"]}: {row["prediction"]}; error={row["structure_error"]}',flush=True)
            del inputs,output
        report.update(status='completed_with_structure_errors' if any(r['structure_error'] for r in report['excerpts']) else 'completed_unreviewed',
            generation_seconds_total=sum(r['generation_seconds'] for r in report['excerpts']),
            preprocessing_seconds_total=sum(r['preprocessing_seconds'] for r in report['excerpts']),
            peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
        save(destination,report)
    except (Exception,KeyboardInterrupt) as exc:
        report.update(status='failed',failure={'type':type(exc).__name__,'message':str(exc)});save(destination,report);raise
    print(f'Finished: {destination}',flush=True)
    if args.evaluate:
        subprocess.run([sys.executable,str(ROOT/'scripts/evaluate_jhu_reviewed_excerpts.py'),'--run',str(destination),'--reference-dir',str(ROOT/'reference')],check=True)


if __name__=='__main__':main()
