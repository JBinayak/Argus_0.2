#!/usr/bin/env python3
"""Fixed expanded-data probe, with frozen prior-head comparison and no test access."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time

TRAINVAL_SHA = '11c3554af434ed7057f03132acf7fff0e28854e121c8bc9fed7607ea8776c1d9'
TRAINVAL_MANIFEST_SHA = '17081e66a54131ee45b17a2663e48a4c4c589ef7cb5269c70cec672348f3540e'
RELEASE_SHA = 'ea7c106e97febc40d1a99b4972aa9d070dd111634933d0981826b9fd134b2bae'
EXPANSION_SHA = 'bccccb2d82e9ed1d5dc03a5ca8c649824bb2402e5fa3783981ca7d46333beb03'
EXPANSION_MANIFEST_SHA = 'e9ef4605108a9a41e634872a200929f76eeb66e2d17918e7d7cecc6823b265ea'
PREVIOUS_HEAD_SHA = 'e8c4f8aa323cc23af382a423bcb1be2ba9f7e9f676f273a0dfd00abaaca1043c'
CHECKPOINT_SHA = '848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d'
from train_pilot_supervised import check_dataset as check_base_dataset
from verify_expansion_bundle import CODE_MAP
CLASSES = ['dry_hands','insufficient_visibility','rub_dorsum','rub_finger_backs',
           'rub_fingertips','rub_interlaced_palms','rub_palms','rub_thumb','water_contact']
PLAN = {
    'experiment':'pilot-supervised-expanded-v1','seed':17,
    'backbone':'V-JEPA 2.1 ViT-B/16, frozen, final-layer tokens',
    'checkpoint_url':'https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt',
    'frames':16,'input_size':384,
    'sampling':'16 distinct indices uniformly covering the complete approved clip, endpoints included',
    'spatial_transform':'aspect-preserving bilinear fit into centered 384x384 black canvas; no crop/flip',
    'normalization':{'mean':[.485,.456,.406],'std':[.229,.224,.225]},
    'pooling':'concatenate tokenwise mean and population standard deviation',
    'standardization':'per-feature mean/std from training clips only; std floor 1e-3',
    'head':'linear 1536-to-9 classifier; trainable bias',
    'optimizer':'AdamW','learning_rate':.003,'weight_decay':.01,'epochs':250,
    'batch':'all 62 training clips','loss':'cross entropy, inverse training class-frequency weights',
    'selection':'lowest unweighted validation cross entropy; exact ties retain earliest epoch',
    'comparison':'frozen previous selected head and current-training-majority classifier on the same 19 validation clips; initial head reported separately',
    'acceptance':'development signal only: validation correct count and represented-class macro F1 strictly exceed both prior head and majority; at least one correct clip in each supported validation class',
    'trainval_archive_sha256':TRAINVAL_SHA,'trainval_manifest_sha256':TRAINVAL_MANIFEST_SHA,
    'source_release_sha256':RELEASE_SHA,'expansion_archive_sha256':EXPANSION_SHA,
    'expansion_manifest_sha256':EXPANSION_MANIFEST_SHA,'previous_head_sha256':PREVIOUS_HEAD_SHA,
    'checkpoint_sha256':CHECKPOINT_SHA,
    'dataset_metadata_sha256':{'base':'de7a0fadd33468207d02c5ec0878f74bfd2c99ba144e305206a8891ccaa19b72',
                               'expansion':'da7ff2f4d9058cd9380c8b0610dc7143a18620627c1ec96a2e92dcc53ce6cd3f'},
    'expected_counts':{'train_development':62,'validation_development':19},
    'expected_validation_support':{'rub_palms':5,'rub_dorsum':4,'rub_interlaced_palms':1,'rub_finger_backs':4,'rub_thumb':5},
    'input_confounds':'No external metadata features. Native expansion pixels retain clocks/branding and source/camera cues.',
    'reserved_test_access':False,'hyperparameter_search':False,
    'scope':'Internal supervised feasibility probe; not backbone fine-tuning or deployment validation.'}


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def sample_indices(count,frames=16):
    if count < frames or frames < 2:
        raise ValueError('Need enough distinct native frames')
    return [i*(count-1)//(frames-1) for i in range(frames)]


def combine_datasets(base,expansion):
    check_base_dataset(base)
    roles={'metc':'train_development','pskus':'validation_development'}
    if (expansion['kind']!='trainval_expansion' or expansion['dataset_id']!='pilot-expansion-v1'
            or expansion['base_release_sha256']!=RELEASE_SHA or expansion['collection_roles']!=roles
            or expansion['reserved_test_accessed'] is not False):
        raise ValueError('Unexpected expansion release or roles')
    rows=[dict(r,bundle_key='base',source_collection=r['performance_group']) for r in base['segments']]
    rows.extend(dict(r,bundle_key='expansion',source_collection=r['collection']) for r in expansion['segments'])
    ids=set();groups={};sources={};counts=Counter()
    for r in rows:
        split=r['split'];collection=r['source_collection']
        if r['id'] in ids or split not in PLAN['expected_counts']: raise ValueError('Duplicate or reserved input')
        ids.add(r['id']);counts[split]+=1
        if (r['training_approved']!=(split=='train_development') or r['action'] not in CLASSES
                or r['side_target'] is not None or r['side_loss_enabled']): raise ValueError('Unapproved target')
        if r['bundle_key']=='expansion':
            if split!=roles.get(collection) or r['annotator_count']<(2 if split=='validation_development' else 1):
                raise ValueError('Expansion role or consensus changed')
            if CODE_MAP.get(r['source_code'])!=r['action']: raise ValueError('Source code/target mismatch')
        if groups.setdefault(r['performance_group'],split)!=split: raise ValueError('Recording crosses roles')
        source_sha=r.get('source_media_sha256',r.get('video_sha256'))
        if sources.setdefault(source_sha,split)!=split: raise ValueError('Source media crosses roles')
    if dict(counts)!=PLAN['expected_counts']: raise ValueError('Combined counts changed')
    support=Counter(r['action'] for r in rows if r['split']=='validation_development')
    if dict(support)!=PLAN['expected_validation_support']: raise ValueError('Validation coverage changed')
    if {s:len({r['performance_group'] for r in rows if r['split']==s}) for s in PLAN['expected_counts']}!={'train_development':25,'validation_development':13}:
        raise ValueError('Recording episode counts changed')
    return rows


def acceptance(candidate,previous,majority):
    checks={'beats_previous_correct':candidate['correct']>previous['correct'],
            'beats_majority_correct':candidate['correct']>majority['correct'],
            'beats_previous_macro_f1':candidate['macro_f1_over_represented_classes']>previous['macro_f1_over_represented_classes'],
            'beats_majority_macro_f1':candidate['macro_f1_over_represented_classes']>majority['macro_f1_over_represented_classes'],
            'every_supported_class_has_a_correct_clip':all(r['correct']>0 for r in candidate['per_class'].values() if r['support'])}
    return {'checks':checks,'passed':all(checks.values()),'scope':'Development signal only; no deployment or teacher adoption claim.'}


def grouped_metrics(rows,targets,predictions,split):
    result={}
    for field in ['source_collection','performance_group']:
        result[field]={}
        for key in sorted({r[field] for r in rows if r['split']==split}):
            indices=[i for i,r in enumerate(rows) if r['split']==split and r[field]==key]
            result[field][key]=metrics([targets[i] for i in indices],[predictions[i] for i in indices])
    episodes=result['performance_group'].values()
    result['episode_macro_accuracy']=sum(m['accuracy'] for m in episodes)/len(result['performance_group'])
    return result


def improves(candidate,best):
    if not math.isfinite(candidate): raise ValueError('Non-finite validation loss')
    return candidate < best


def metrics(targets,predictions):
    n=len(CLASSES); matrix=[[0]*n for _ in range(n)]
    for a,b in zip(targets,predictions): matrix[a][b]+=1
    per={}; fs=[]
    for c,name in enumerate(CLASSES):
        support=sum(matrix[c]); tp=matrix[c][c]
        fp=sum(row[c] for row in matrix)-tp; fn=support-tp
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
        per[name]={'support':support,'correct':tp,'f1':f1 if support else None}
        if support: fs.append(f1)
    return {'correct':sum(matrix[i][i] for i in range(n)),'total':len(targets),
            'accuracy':sum(a==b for a,b in zip(targets,predictions))/len(targets),
            'macro_f1_over_represented_classes':sum(fs)/len(fs),'per_class':per,'confusion':matrix}


def main(args):
    import av
    import numpy as np
    from PIL import Image,ImageOps
    import torch
    import torch.nn.functional as F
    from verify_text_clean_bundle import verify
    from verify_expansion_bundle import verify as verify_expansion
    if not torch.cuda.is_available(): raise RuntimeError('Run on Hopper CUDA')
    if args.output.exists(): raise ValueError('Use a fresh run directory')
    args.output.mkdir(parents=True)
    started=time.monotonic()
    if json.loads(args.plan.read_text())!=dict(PLAN,classes=CLASSES): raise ValueError('Frozen plan differs')
    for key,folder in [('base',args.bundle),('expansion',args.expansion)]:
        if sha256(folder/'dataset.json')!=PLAN['dataset_metadata_sha256'][key]: raise ValueError('Dataset metadata changed')
    base=json.loads((args.bundle/'dataset.json').read_text())
    expansion=json.loads((args.expansion/'dataset.json').read_text())
    dataset={'segments':combine_datasets(base,expansion)}
    if sha256(args.bundle/'bundle-manifest.json')!=TRAINVAL_MANIFEST_SHA:
        raise ValueError('Training/validation bundle manifest differs from approved archive')
    print('Checking training/validation media only',flush=True)
    media_check=verify(args.bundle,decode=True)
    assert media_check['decoded_frames']==2138
    if sha256(args.expansion/'manifest.json')!=EXPANSION_MANIFEST_SHA: raise ValueError('Expansion manifest changed')
    expansion_check=verify_expansion(args.expansion,decode=True)
    assert expansion_check['decoded_frames']==1847
    if sha256(args.checkpoint)!=CHECKPOINT_SHA: raise ValueError('Checkpoint hash differs')
    if sha256(args.previous_head)!=PREVIOUS_HEAD_SHA: raise ValueError('Prior head hash differs')
    upstream=json.loads(args.upstream.read_text())
    if args.repo.name!='vjepa2-'+upstream['commit']: raise ValueError('Upstream revision path differs')
    frozen=dict(PLAN,classes=CLASSES,dataset_manifest_sha256=sha256(args.bundle/'bundle-manifest.json'),
                upstream=upstream,
                upstream_python_sha256={str(p.relative_to(args.repo)):sha256(p) for p in sorted(args.repo.rglob('*.py'))},
                trainer_sha256=sha256(__file__),plan_sha256=sha256(args.plan),
                dependency_sha256={name:sha256(Path(__file__).parent/name) for name in ['train_pilot_supervised.py','verify_text_clean_bundle.py','verify_expansion_bundle.py']},
                media_verification={'base':media_check,'expansion':expansion_check},
                frozen_utc=datetime.now(timezone.utc).isoformat(),
                runtime={'python':platform.python_version(),'torch':torch.__version__,'pyav':av.__version__,
                         'gpu':torch.cuda.get_device_name(0)})
    write_json(args.output/'frozen-experiment.json',frozen)
    write_json(args.output/'inputs.json',dataset)
    torch.manual_seed(PLAN['seed']); np.random.seed(PLAN['seed']); torch.cuda.manual_seed_all(PLAN['seed'])
    torch.set_num_threads(4)
    sys.path.insert(0,str(args.repo.resolve()))
    from app.vjepa_2_1.models.vision_transformer import vit_base
    encoder=vit_base(img_size=(384,384),num_frames=16,patch_size=16,tubelet_size=2,
                     use_sdpa=True,use_silu=False,wide_silu=True,uniform_power=False,
                     use_rope=True,img_temporal_dim_size=1,interpolate_rope=True)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    weights={k.replace('module.','').replace('backbone.',''):v for k,v in checkpoint['ema_encoder'].items()}
    encoder.load_state_dict(weights,strict=True)
    del checkpoint,weights
    encoder.requires_grad_(False).cuda().eval()
    features=[]; audits=[]
    mean=torch.tensor(PLAN['normalization']['mean'])[:,None,None,None]
    std=torch.tensor(PLAN['normalization']['std'])[:,None,None,None]
    for row in dataset['segments']:
        bundle=args.bundle if row['bundle_key']=='base' else args.expansion
        indices=sample_indices(row['frame_count']); wanted=set(indices); images=[]; rgb=[]
        native_audit=json.loads((bundle/row['frame_audit_path']).read_text())
        with av.open(str(bundle/row['media_path'])) as clip:
            for i,frame in enumerate(clip.decode(video=0)):
                if i not in wanted: continue
                image=frame.to_image()
                digest=hashlib.sha256(image.tobytes()).hexdigest()
                if digest!=native_audit[i]['rgb_sha256']: raise ValueError('Sample changed')
                rgb.append(digest)
                tile=ImageOps.contain(image,(384,384),Image.Resampling.BILINEAR)
                canvas=Image.new('RGB',(384,384))
                canvas.paste(tile,((384-tile.width)//2,(384-tile.height)//2))
                images.append(torch.from_numpy(np.array(canvas)).permute(2,0,1))
        if len(images)!=16: raise ValueError('Incomplete sampling')
        pixels=torch.stack(images,dim=1).float()/255
        normalized=(pixels-mean)/std
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            tokens=encoder(normalized.unsqueeze(0).cuda()).float()
            if tokens.shape!=(1,8*24*24,768): raise ValueError('Unexpected encoder feature shape')
            feature=torch.cat([tokens.mean(1),tokens.std(1,unbiased=False)],dim=1).cpu().squeeze(0)
        if not torch.isfinite(feature).all(): raise ValueError('Non-finite feature')
        features.append(feature)
        audits.append({'id':row['id'],'indices':indices,'native_rgb_sha256':rgb,
                       'normalized_input_sha256':hashlib.sha256(normalized.numpy().tobytes()).hexdigest()})
        print('FEATURE',row['id'],row['split'],flush=True)
    del encoder; torch.cuda.empty_cache()
    x=torch.stack(features).cuda()
    y=torch.tensor([CLASSES.index(r['action']) for r in dataset['segments']],device='cuda')
    train=torch.tensor([r['split']=='train_development' for r in dataset['segments']],device='cuda')
    mu=x[train].mean(0); sigma=x[train].std(0,unbiased=False).clamp_min(.001)
    z=(x-mu)/sigma
    torch.save({'features':x.cpu(),'labels':y.cpu(),'train_mask':train.cpu(),
                'ids':[r['id'] for r in dataset['segments']]},args.output/'features.pt')
    write_json(args.output/'sampling-audit.json',audits)
    head=torch.nn.Linear(1536,len(CLASSES)).cuda()
    counts=torch.bincount(y[train],minlength=len(CLASSES)).float()
    class_weights=len(y[train])/(len(CLASSES)*counts)
    opt=torch.optim.AdamW(head.parameters(),lr=PLAN['learning_rate'],weight_decay=PLAN['weight_decay'])
    history=[]; best=float('inf'); best_epoch=None; best_state=None
    def evaluate():
        head.eval()
        with torch.no_grad():
            logits=head(z)
            losses=[float(F.cross_entropy(logits[mask],y[mask])) for mask in [train,~train]]
            predictions=logits.argmax(1).tolist()
        return logits,losses,predictions
    _,initial_losses,initial_preds=evaluate()
    from torch.torch_version import TorchVersion
    with torch.serialization.safe_globals([TorchVersion]):
        previous=torch.load(args.previous_head,map_location='cpu',weights_only=True)
    assert previous['classes']==CLASSES and previous['selected_epoch']==1
    assert previous['frozen_experiment']['checkpoint_sha256']==CHECKPOINT_SHA
    assert previous['frozen_experiment']['upstream']==upstream
    assert previous['frozen_experiment']['upstream_python_sha256']==frozen['upstream_python_sha256']
    prior_z=(x-previous['mean'].cuda())/previous['std'].cuda()
    with torch.no_grad():
        prior_logits=F.linear(prior_z,previous['head']['weight'].cuda(),previous['head']['bias'].cuda())
    prior_preds=prior_logits.argmax(1).tolist()
    for epoch in range(1,PLAN['epochs']+1):
        head.train(); opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(head(z[train]),y[train],weight=class_weights)
        if not torch.isfinite(loss): raise ValueError('Non-finite training loss')
        loss.backward(); opt.step()
        logits,losses,pred=evaluate()
        history.append({'epoch':epoch,'weighted_training_loss':float(loss.detach()),
                        'training_cross_entropy':losses[0],'validation_cross_entropy':losses[1]})
        if improves(losses[1],best):
            best=losses[1]; best_epoch=epoch
            best_state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
        if epoch==1 or epoch%25==0: print('EPOCH',epoch,'TRAIN_CE',losses[0],'VAL_CE',losses[1],flush=True)
    head.load_state_dict(best_state); logits,losses,pred=evaluate()
    targets=y.tolist(); tr=train.tolist()
    majority=int(counts.argmax()); baseline=[majority]*len(y)
    train_idx=[i for i,t in enumerate(tr) if t]; val_idx=[i for i,t in enumerate(tr) if not t]
    def subset_metrics(indices,predictions):
        return metrics([targets[i] for i in indices],[predictions[i] for i in indices])
    predictions=[{'id':r['id'],'split':r['split'],'target':r['action'],'predicted':CLASSES[pred[i]],
                  'source_collection':r['source_collection'],'performance_group':r['performance_group'],
                  'previous_predicted':CLASSES[prior_preds[i]],
                  'previous_probabilities':dict(zip(CLASSES,torch.softmax(prior_logits[i],0).tolist())),
                  'initial_predicted':CLASSES[initial_preds[i]],
                  'probabilities':dict(zip(CLASSES,torch.softmax(logits[i],0).tolist()))}
                 for i,r in enumerate(dataset['segments'])]
    torch.save({'head':best_state,'mean':mu.cpu(),'std':sigma.cpu(),'classes':CLASSES,
                'frozen_experiment':frozen,'selected_epoch':best_epoch},args.output/'classifier.pt')
    write_json(args.output/'history.json',history)
    write_json(args.output/'predictions.json',predictions)
    report={'experiment':PLAN['experiment'],'status':'completed','selected_epoch':best_epoch,
            'training':subset_metrics(train_idx,pred),'validation':subset_metrics(val_idx,pred),
            'selected_cross_entropy':{'training':losses[0],'validation':losses[1]},
            'majority_baseline_validation':subset_metrics(val_idx,baseline),
            'majority_class':CLASSES[majority],
            'previous_head_validation':subset_metrics(val_idx,prior_preds),
            'grouped_validation':grouped_metrics(dataset['segments'],targets,pred,'validation_development'),
            'grouped_previous_validation':grouped_metrics(dataset['segments'],targets,prior_preds,'validation_development'),
            'initial_untrained_validation':subset_metrics(val_idx,initial_preds),
            'initial_cross_entropy':initial_losses,'epochs_completed':len(history),
            'reserved_test_accessed':False,'backbone_frozen':True,
            'trainable_parameters':sum(p.numel() for p in head.parameters()),
            'elapsed_seconds':time.monotonic()-started,'peak_allocated_gpu_bytes':torch.cuda.max_memory_allocated(),
            'limitations':['62 training clips from 25 recording episodes; class imbalance and participant identities unverified.',
                           'Validation has 19 clips, five classes and 13 recording episodes; selecting on it is development evaluation.',
                           'Validation has no fingertips, drying, water-contact or insufficient-visibility support.',
                           'Source/camera differences and native expansion overlays remain confounds.',
                           'No complete nine-class held-out benchmark or deployment-camera validation.',
                           'Pretrained encoder exposure to these public demonstrations is unknown.',
                           'Assistant-reviewed interiors; no side, precise-boundary, duration or compliance supervision.'],
            'completed_utc':datetime.now(timezone.utc).isoformat()}
    report['acceptance']=acceptance(report['validation'],report['previous_head_validation'],report['majority_baseline_validation'])
    write_json(args.output/'result.json',report)
    files={p.name:sha256(p) for p in args.output.iterdir() if p.is_file()}
    write_json(args.output/'result-manifest.json',{'files_sha256':files})
    print('ARGUS_SUPERVISED_COMPLETE',json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['bundle','expansion','repo','checkpoint','upstream','output','previous-head','plan']:
        p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args()
    main(args)
