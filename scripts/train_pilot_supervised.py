#!/usr/bin/env python3
"""One fixed supervised linear-probe experiment; reserved-test inputs forbidden."""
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
CLASSES = ['dry_hands','insufficient_visibility','rub_dorsum','rub_finger_backs',
           'rub_fingertips','rub_interlaced_palms','rub_palms','rub_thumb','water_contact']
PLAN = {
    'experiment':'pilot-supervised-v1','seed':17,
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
    'batch':'all 27 training clips','loss':'cross entropy, inverse training class-frequency weights',
    'selection':'lowest unweighted validation cross entropy; exact ties retain earliest epoch',
    'comparison':'training-majority classifier; initial untrained head reported separately',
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


def check_dataset(dataset):
    if (dataset['kind']!='trainval' or dataset['source_release_sha256']!=RELEASE_SHA
            or dataset['dataset_id']!='pilot-text-clean-v1'):
        raise ValueError('Only the approved training/validation release is allowed')
    groups={g['id']:g['split'] for g in dataset['groups']}
    expected={'who':'train_development','jhu':'train_development','safe_hands':'validation_development'}
    if groups!=expected: raise ValueError('Performance roles changed or test group present')
    rows=dataset['segments']; ids=set(); counts=Counter()
    for r in rows:
        if r['id'] in ids: raise ValueError('Duplicate clip')
        ids.add(r['id']); counts[r['split']]+=1
        if (groups.get(r['performance_group'])!=r['split']
                or r['training_approved']!=(r['split']=='train_development')
                or r['action'] not in CLASSES or r['side_loss_enabled'] or r['side_target'] is not None):
            raise ValueError('Unapproved target or split')
    if counts!={'train_development':27,'validation_development':3}:
        raise ValueError('Unexpected dataset counts')
    if set(r['action'] for r in rows if r['training_approved'])!=set(CLASSES):
        raise ValueError('Training class coverage differs')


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
    if not torch.cuda.is_available(): raise RuntimeError('Run on Hopper CUDA')
    if args.output.exists(): raise ValueError('Use a fresh run directory')
    args.output.mkdir(parents=True)
    started=time.monotonic()
    dataset=json.loads((args.bundle/'dataset.json').read_text()); check_dataset(dataset)
    if sha256(args.bundle/'bundle-manifest.json')!=TRAINVAL_MANIFEST_SHA:
        raise ValueError('Training/validation bundle manifest differs from approved archive')
    print('Checking training/validation media only',flush=True)
    media_check=verify(args.bundle,decode=True)
    assert media_check['decoded_frames']==2138
    if sha256(args.checkpoint)!=args.checkpoint_sha256: raise ValueError('Checkpoint hash differs')
    upstream=json.loads(args.upstream.read_text())
    if args.repo.name!='vjepa2-'+upstream['commit']: raise ValueError('Upstream revision path differs')
    frozen=dict(PLAN,classes=CLASSES,dataset_manifest_sha256=sha256(args.bundle/'bundle-manifest.json'),
                source_release_sha256=RELEASE_SHA,trainval_archive_sha256=TRAINVAL_SHA,
                upstream=upstream,checkpoint_sha256=args.checkpoint_sha256,
                upstream_python_sha256={str(p.relative_to(args.repo)):sha256(p) for p in sorted(args.repo.rglob('*.py'))},
                trainer_sha256=sha256(__file__),media_verification=media_check,
                frozen_utc=datetime.now(timezone.utc).isoformat(),
                runtime={'python':platform.python_version(),'torch':torch.__version__,'pyav':av.__version__,
                         'gpu':torch.cuda.get_device_name(0)})
    write_json(args.output/'frozen-experiment.json',frozen)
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
        indices=sample_indices(row['frame_count']); wanted=set(indices); images=[]; rgb=[]
        native_audit=json.loads((args.bundle/row['frame_audit_path']).read_text())
        with av.open(str(args.bundle/row['media_path'])) as clip:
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
            'initial_untrained_validation':subset_metrics(val_idx,initial_preds),
            'initial_cross_entropy':initial_losses,'epochs_completed':len(history),
            'reserved_test_accessed':False,'backbone_frozen':True,
            'trainable_parameters':sum(p.numel() for p in head.parameters()),
            'elapsed_seconds':time.monotonic()-started,'peak_allocated_gpu_bytes':torch.cuda.max_memory_allocated(),
            'limitations':['27 training clips from two performances; severe class imbalance.',
                           'Validation has three clips, three classes and one performance; selecting on it is development evaluation.',
                           'No complete nine-class held-out benchmark or deployment-camera validation.',
                           'Pretrained encoder exposure to these public demonstrations is unknown.',
                           'Assistant-reviewed interiors; no side, precise-boundary, duration or compliance supervision.'],
            'completed_utc':datetime.now(timezone.utc).isoformat()}
    write_json(args.output/'result.json',report)
    files={p.name:sha256(p) for p in args.output.iterdir() if p.is_file()}
    write_json(args.output/'result-manifest.json',{'files_sha256':files})
    print('ARGUS_SUPERVISED_COMPLETE',json.dumps(report),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['bundle','repo','checkpoint','upstream','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--checkpoint-sha256',required=True)
    args=p.parse_args()
    main(args)
