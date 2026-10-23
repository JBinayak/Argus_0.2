#!/usr/bin/env python3
"""Check the actual Qwen processor on a v2 release without loading model weights."""
import argparse
import hashlib
import json
from pathlib import Path

from verify_reviewed_expansion import verify,child,sha


def check(root,processor_path,output,require_released=True):
    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from transformers.video_utils import VideoMetadata
    verify(root,pixels=True,require_released=require_released)
    data=json.loads((root/'dataset.json').read_text());parent=json.loads((root/'parent/dataset.json').read_text())
    prompt=json.loads((root/'parent/plan.json').read_text())['prompt']
    processor=AutoProcessor.from_pretrained(processor_path,local_files_only=True,trust_remote_code=False)
    prior={r['id']:r for r in parent['segments']};checks=[]
    user=[{'role':'user','content':[{'type':'video'},{'type':'text','text':prompt}]}]
    prefix=processor.apply_chat_template(user,tokenize=False,add_generation_prompt=True)
    for r in data['segments']:
        frames=[]
        for f in r['frames']:
            with Image.open(child(root,f['path'])) as im:frames.append(np.array(im.convert('RGB')))
        video=np.stack(frames)

        def encode(text,exact=True):
            # No sampling is requested. With fps=1, second-valued temporal coordinates
            # preserve native PTS in the pinned Qwen timestamp-expansion function.
            meta=VideoMetadata(total_num_frames=r['native_frame_count'],
                fps=1.0 if exact else r['native_fps'],
                frames_indices=[f['seconds'] for f in r['frames']] if exact else list(r['native_indices']))
            return processor(text=[text],videos=[video],video_metadata=[meta],do_sample_frames=False,
                             do_resize=False,return_tensors='pt')

        inputs=encode(prefix)
        full=encode(processor.apply_chat_template(user+[{'role':'assistant','content':r['action']}],tokenize=False,add_generation_prompt=False))
        n=inputs['input_ids'].shape[1]
        if not torch.equal(full['input_ids'][0,:n],inputs['input_ids'][0]) or full['input_ids'].shape[1]<=n:
            raise ValueError('Answer token boundary changed')
        answer=full['input_ids'][0,n:]
        if processor.tokenizer.decode(answer,skip_special_tokens=True).strip()!=r['action'] or processor.tokenizer.eos_token_id not in answer:
            raise ValueError('Target/EOS supervision changed')
        if full['input_ids'].shape[1]>4096 or full['video_grid_thw'].tolist()!=[[8,20,36]]:
            raise ValueError('Sequence/grid controls differ')
        parent_equal=None
        if r['id'] in prior:
            old=encode(prefix,exact=False)
            parent_equal=all(torch.equal(inputs[k],old[k]) for k in inputs)
            if not parent_equal:raise ValueError('Existing v1 model input changed')
        checks.append({'id':r['id'],'tokens':full['input_ids'].shape[1],'answer_tokens':len(answer),
                       'prefix_input_ids_sha256':hashlib.sha256(inputs['input_ids'].numpy().tobytes()).hexdigest(),
                       'normalized_video_sha256':hashlib.sha256(inputs['pixel_values_videos'].numpy().tobytes()).hexdigest(),
                       'parent_input_equivalent':parent_equal})
    import importlib.metadata
    report={'passed':True,'examples':len(checks),'parent_inputs_equivalent':sum(r['parent_input_equivalent'] is True for r in checks),
            'dataset_json_sha256':sha(root/'dataset.json'),
            'model_revision':json.loads((root/'parent/plan.json').read_text())['model_revision'],
            'versions':{name:importlib.metadata.version(name) for name in ['torch','torchvision','transformers','Pillow','numpy']},
            'processor_files_sha256':{p.name:sha(p) for p in sorted(processor_path.iterdir()) if p.is_file()},
            'timestamp_policy':'Exact clip-relative native PTS; Qwen metadata uses fps=1 and second-valued temporal indices with sampling disabled.',
            'weights_loaded':False,'training_started':False,'checks':checks}
    output.write_text(json.dumps(report,indent=2)+'\n')
    print('PROCESSOR_VERIFIED',report['examples'],'parent-equivalent',report['parent_inputs_equivalent'],flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--processor',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--allow-draft',action='store_true');a=p.parse_args()
    check(a.root.resolve(),a.processor.resolve(),a.output.resolve(),not a.allow_draft)
