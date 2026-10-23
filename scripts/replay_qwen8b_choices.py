#!/usr/bin/env python3
"""Fresh-process GPU replay of the selected v3 choice classifier."""
import argparse
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import sys


def replay(args):
    import torch
    from transformers import set_seed
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    packet=args.packet.resolve();sys.path.insert(0,str(packet/'scripts'))
    from run_qwen8b_v2 import preflight,load_model,device_inputs
    from qwen8b_v2_common import sha256,write_json,metrics
    spec=importlib.util.spec_from_file_location('frozen_choices',args.driver)
    choices=importlib.util.module_from_spec(spec);spec.loader.exec_module(choices)
    record=json.loads((args.run/'run.json').read_text())
    if record['status']!='completed' or record['script_sha256']!=sha256(args.driver):raise ValueError('Unverified driver/run binding')
    data,runtime=preflight(packet)
    if args.output.exists():raise ValueError('Preserve prior replay')
    args.output.mkdir();set_seed(17)
    model,processor,model_record=load_model(args.cache,packet/'processor')
    report=json.loads((args.run/'metrics.json').read_text());selected=report['selected_epoch']
    adapter_sha=None
    if selected:
        adapter=args.run/'selected-adapter/adapter_model.safetensors';adapter_sha=sha256(adapter)
        state=set_peft_model_state_dict(model,load_file(str(adapter)))
        if state.unexpected_keys:raise ValueError('Unexpected adapter keys')
    ids=choices.code_ids(processor,json.loads((args.run/'plan.json').read_text())['prompt'])
    prior=json.loads((args.run/'selected-predictions.json').read_text())
    rows=[r for r in data['segments'] if r['split']=='validation_development']
    records=[];maximum=0.0;model.eval()
    with (model.disable_adapter() if not selected else nullcontext()),torch.no_grad():
        for row,old in zip(rows,prior):
            if old['id']!=row['id']:raise ValueError('Saved ID order changed')
            inputs=choices.encode(processor,packet/'data',row,json.loads((args.run/'plan.json').read_text())['prompt'])
            with torch.autocast('cuda',dtype=torch.bfloat16):logits=choices.choice_logits(model,device_inputs(inputs),ids)
            label=choices.CLASSES[int(logits.argmax())]
            if label!=old['raw_response']:raise ValueError('Replayed class differs: '+row['id'])
            maximum=max(maximum,float((logits.cpu()-torch.tensor(old['class_logits'])).abs().max()))
            records.append({'id':row['id'],'raw_response':label,'class_logits':logits.cpu().tolist()})
    if len(records)!=len(prior) or len(records)!=57:raise ValueError('Replay count differs')
    score=metrics([r['action'] for r in rows],[r['raw_response'] for r in records])
    if score!=report['selected']:raise ValueError('Replayed metrics differ')
    write_json(args.output/'predictions.json',records)
    write_json(args.output/'replay.json',{'passed':True,'examples':57,'metrics':score,
               'all_saved_predictions_matched':True,'max_absolute_logit_difference':maximum,
               'adapter_sha256':adapter_sha,'driver_sha256':sha256(args.driver),'runtime':runtime,
               'reserved_test_accessed':False})
    write_json(args.output/'result-manifest.json',{'files_sha256':{p.name:sha256(p) for p in args.output.iterdir() if p.is_file()}})
    print('CHOICES_FRESH_PROCESS_REPLAY_PASSED',score['correct'],57,'maximum_logit_difference',maximum,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['packet','driver','run','cache','output']:p.add_argument('--'+name,type=Path,required=True)
    replay(p.parse_args())
