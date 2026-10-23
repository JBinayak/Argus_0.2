"""Frozen 2x2 caption-mask and visibility-prompt diagnostic."""
import hashlib
import json
from pathlib import Path
from pilot_adjudication import ROOT, digest
from jhu_reviewed_excerpts import SOURCES as BASE_SOURCES, controls as baseline_controls, load_plan, sample_windows
from qwen_who_technique_excerpts import classification_prompt
from qwen_who_resolution_experiment import validate_processed

EXPERIMENT='jhu_caption_visibility_v1'
PRIOR_RUN_NAME='jhu_reviewed_excerpts_7fkt36ng'
PRIOR_RUN_SHA256='86038b099ccd870d24994dfbbf190238acc710d910050d9c9518a8b94a21e7ca'
MASK_BOX=(0,268,576,320)  # PIL exclusive end coordinates; no resize or crop.
SOURCES=BASE_SOURCES+('evaluate_jhu_reviewed_excerpts.py','jhu_caption_visibility.py',
    'qwen_jhu_caption_visibility.py','evaluate_jhu_caption_visibility.py')
CONDITIONS=[{'name':name,'caption_masked':masked,'explicit_visibility':explicit}
    for name,masked,explicit in [('full_original',False,False),('masked_original',True,False),
        ('full_visibility',False,True),('masked_visibility',True,True)]]


def prompt(condition):
    base=classification_prompt()
    if not condition['explicit_visibility']:return base
    return base+'''\nAdditional visibility decision check: First inspect whether the relevant hands
are visible. If no hands are visible in the sampled frames, return action
insufficient_visibility and visibility insufficient. A stationary empty sink
is not evidence of idle hands. Use idle only when relevant hands are visibly
present and at rest. Never claim a visible technique or clear hand visibility
from fixture state, captions or an expected sequence. Keep the same JSON fields.'''


def condition_controls(condition):
    return {**baseline_controls(),'prompt_sha256':hashlib.sha256(prompt(condition).encode()).hexdigest(),
        'caption_mask_box':list(MASK_BOX) if condition['caption_masked'] else None,
        'caption_mask_rgb':[0,0,0] if condition['caption_masked'] else None}


def specification():
    plan=load_plan()
    schedule=[]
    for i,w in enumerate(plan['excerpts']):
        for j in range(4):schedule.append({'id':w['id'],'condition':CONDITIONS[(i+j)%4]['name']})
    return {'schema_version':1,'experiment':EXPERIMENT,'training_approved':False,
        'prior_run_name':PRIOR_RUN_NAME,'prior_run_sha256':PRIOR_RUN_SHA256,
        'plan_sha256':digest(ROOT/'data/experiments/jhu-reviewed-excerpts-v1.json'),
        'conditions':[{**c,'controls':condition_controls(c)} for c in CONDITIONS],
        'schedule':schedule,'target_examples':13,'target_cases':52,
        'limitations':'Selected development test; bottom-footer masking also removes scene/hand pixels within that band. Pixels above row 268 are unchanged. Other scene text remains. One hidden control cannot establish general abstention reliability.'}


def transform(im,condition):
    if im.mode!='RGB' or im.size!=(576,320):raise ValueError('Wrong captured input')
    out=im.copy()
    if condition['caption_masked']:out.paste((0,0,0),MASK_BOX)
    return out


def load_inputs(prior):
    from PIL import Image
    if digest(prior/'run.json')!=PRIOR_RUN_SHA256:raise ValueError('Prior run changed')
    run=json.loads((prior/'run.json').read_text());plan=load_plan();windows=sample_windows(plan)
    if run['plan']!=plan or run['controls']!=baseline_controls():raise ValueError('Prior input controls changed')
    if len(run['excerpts'])!=len(windows):raise ValueError('Missing prior inputs')
    inputs={}
    for row,w in zip(run['excerpts'],windows):
        if any(row.get(k)!=v for k,v in w.items()):raise ValueError('Prior sampling changed')
        if len(row['input_pngs'])!=len(w['indices']):raise ValueError('Prior PNG count changed')
        images=[]
        for j,png in enumerate(row['input_pngs']):
            path=prior/f'{w["id"]}_{j:02d}_input.png'
            if png!={'name':path.name,'sha256':digest(path)}:raise ValueError('Prior PNG changed')
            with Image.open(path) as im:
                if im.mode!='RGB' or im.size!=(576,320) or hashlib.sha256(im.tobytes()).hexdigest()!=row['frame_rgb_sha256'][j]:
                    raise ValueError('Prior RGB pixels changed')
                images.append(im.copy())
        inputs[w['id']]=images
    return inputs,windows


def preprocess(processor,vision,images,window,condition):
    from qwen_who_resolution_experiment import MIN_PIXELS
    messages=[{'role':'user','content':[{'type':'video','video':images,'sample_fps':2,
        'min_pixels':MIN_PIXELS,'max_pixels':192*32*32},{'type':'text','text':prompt(condition)}]}]
    text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    imgs,items,kwargs=vision(messages,image_patch_size=16,return_video_kwargs=True,return_video_metadata=True)
    if not items or len(items)!=1:raise ValueError('Expected one video')
    videos,_=zip(*items);kwargs['do_sample_frames']=False
    inputs=processor(text=[text],images=imgs,videos=list(videos),video_metadata=[window['metadata']],
        do_resize=False,return_tensors='pt',**kwargs)
    shape=list(videos[0].shape);grid=inputs['video_grid_thw'].tolist()
    validate_processed(shape,grid,window,'baseline')
    tokens=inputs['input_ids'].shape[1]
    if not 0<tokens<=6000:raise ValueError('Input token count changed')
    return inputs,{'processed_video_shape':shape,'video_grid_thw':grid,'input_tokens':tokens,
        'prompt':prompt(condition),'prompt_sha256':condition_controls(condition)['prompt_sha256']}
