#!/usr/bin/env python3
"""Read-only NumPy diagnostics of frozen features and an exactly replayed first step."""
from collections import Counter
import json
import numpy as np

CLASSES=['dry_hands','insufficient_visibility','rub_dorsum','rub_finger_backs',
         'rub_fingertips','rub_interlaced_palms','rub_palms','rub_thumb','water_contact']


def rms(x):return float(np.sqrt(np.mean(np.square(x))))


def softmax(logits):
    e=np.exp(logits-logits.max(axis=1,keepdims=True));return e/e.sum(axis=1,keepdims=True)


def scores(logits,y,mask):
    p=softmax(logits[mask]);t=y[mask];prediction=p.argmax(1)
    return {'correct':int((prediction==t).sum()),'total':int(mask.sum()),
            'cross_entropy':float(-np.log(p[np.arange(len(t)),t]).mean()),
            'predicted_counts':dict(Counter(CLASSES[i] for i in prediction))}


def target_gradients(z,y,w,b,weights):
    error=softmax(z@w.T+b)-np.eye(len(weights))[y]
    mass=weights[y]/weights[y].sum()
    gw=np.stack([(error[y==c]*mass[y==c,None]).T@z[y==c] for c in range(len(weights))])
    gb=np.stack([(error[y==c]*mass[y==c,None]).sum(0) for c in range(len(weights))])
    return gw,gb,mass


def neighbors(z,y,train,sources,groups,ids,mode):
    selected=np.where(train)[0] if mode!='validation' else np.where(~train)[0]
    records=[]
    for i in selected:
        allowed=train & (groups!=groups[i])
        if mode=='within_source':allowed &= sources==sources[i]
        if mode=='across_sources':allowed &= sources!=sources[i]
        choices=np.where(allowed)[0]
        if not len(choices):continue
        distance=np.mean((z[choices]-z[i])**2,axis=1);j=choices[int(distance.argmin())]
        records.append({'id':str(ids[i]),'target':CLASSES[y[i]],'source':str(sources[i]),
                        'neighbor_id':str(ids[j]),'neighbor_target':CLASSES[y[j]],
                        'neighbor_source':str(sources[j]),'distance_rms':float(np.sqrt(distance.min())),
                        'correct':bool(y[i]==y[j]),'target_supported_in_candidates':bool((y[choices]==y[i]).any())})
    supported=[r for r in records if r['target_supported_in_candidates']]
    return {'eligible_queries':len(records),'correct':sum(r['correct'] for r in records),
            'target_supported_queries':len(supported),'correct_when_target_supported':sum(r['correct'] for r in supported),
            'neighbor_sources':dict(Counter(r['neighbor_source'] for r in records)),
            'by_source':{s:{'total':sum(r['source']==s for r in records),'correct':sum(r['source']==s and r['correct'] for r in records)} for s in sorted(set(sources[selected]))},
            'records':records}


def analyze(arrays,rows):
    a=arrays;x=a['features'].astype(np.float64);y=a['labels'].astype(int);train=a['train_mask'].astype(bool)
    ids=a['ids'];sources=np.array([r['source_collection'] for r in rows]);groups=np.array([r['performance_group'] for r in rows])
    assert x.shape==(81,1536) and train.sum()==62 and np.isfinite(x).all()
    assert ids.tolist()==[r['id'] for r in rows]
    assert y.tolist()==[CLASSES.index(r['action']) for r in rows]
    assert train.tolist()==[r['training_approved'] for r in rows]
    mu=a['mean'].astype(np.float64);sigma=a['std'].astype(np.float64)
    assert np.allclose(x[train].mean(0),mu,atol=1e-5,rtol=1e-5)
    assert np.allclose(np.maximum(x[train].std(0),.001),sigma,atol=1e-5,rtol=1e-5)
    z=(x-mu)/sigma
    w0=a['weight_initial'].astype(np.float64);b0=a['bias_initial'].astype(np.float64)
    w1=a['weight_selected'].astype(np.float64);b1=a['bias_selected'].astype(np.float64)
    before=z@w0.T+b0;after=z@w1.T+b1
    assert np.allclose(before,a['logits_initial'],atol=2e-5,rtol=2e-5)
    assert np.allclose(after,a['logits_selected'],atol=2e-5,rtol=2e-5)
    counts=np.bincount(y[train],minlength=9);weights=a['class_weights'].astype(np.float64)
    grad_w,grad_b,mass=target_gradients(z[train],y[train],w0,b0,weights)
    assert np.allclose(grad_w,a['gradient_by_target_weight'],atol=2e-6,rtol=2e-5)
    assert np.allclose(grad_b,a['gradient_by_target_bias'],atol=2e-6,rtol=2e-5)
    step_w=a['step_by_target_weight'].astype(np.float64);step_b=a['step_by_target_bias'].astype(np.float64)
    decay_w=a['decay_weight'].astype(np.float64);decay_b=a['decay_bias'].astype(np.float64)
    residual_w=a['roundoff_weight'].astype(np.float64);residual_b=a['roundoff_bias'].astype(np.float64)
    assert np.allclose(step_w.sum(0)+decay_w+residual_w,w1-w0,atol=2e-5,rtol=2e-5)
    assert np.allclose(step_b.sum(0)+decay_b+residual_b,b1-b0,atol=2e-5,rtol=2e-5)
    shift=after-before;target_shift=shift[np.arange(len(y)),y]
    contributions=[]
    for c,name in enumerate(CLASSES):
        effect=z@step_w[c].T+step_b[c];true=effect[np.arange(len(y)),y]
        contributions.append({'training_target':name,'count':int(counts[c]),
            'class_weight':float(weights[c]),'weighted_loss_mass':float(mass[y[train]==c].sum()),
            'unweighted_loss_mass':float(counts[c]/train.sum()),'gradient_weight_rms':rms(grad_w[c]),
            'validation_dry_minus_target_change':float((effect[:,0]-true)[~train].mean()),
            'validation_hidden_minus_target_change':float((effect[:,1]-true)[~train].mean()),
            'validation_mean_logit_change':dict(zip(CLASSES,effect[~train].mean(0).tolist()))})
    decay_effect=z@decay_w.T+decay_b;decay_true=decay_effect[np.arange(len(y)),y]
    dry_change=float((shift[:,0]-target_shift)[~train].mean())
    dry_parts=[r['validation_dry_minus_target_change'] for r in contributions]
    dry_decay=float((decay_effect[:,0]-decay_true)[~train].mean())
    residual_effect=z@residual_w.T+residual_b;residual_true=residual_effect[np.arange(len(y)),y]
    dry_residual=float((residual_effect[:,0]-residual_true)[~train].mean())
    attribution={'by_training_target':contributions,'validation_dry_minus_target_change':dry_change,
        'validation_hidden_minus_target_change':float((shift[:,1]-target_shift)[~train].mean()),
        'weight_decay_dry_minus_target_change':dry_decay,
        'floating_point_dry_minus_target_change':dry_residual,
        'dry_accounting_residual':dry_change-sum(dry_parts)-dry_decay-dry_residual,
        'dry_cancellation_ratio':(sum(abs(v) for v in dry_parts)+abs(dry_decay))/max(abs(dry_change),1e-12),
        'method':'Additive accounting using the observed full-gradient AdamW preconditioner. Removing a class changes that preconditioner; these are not leave-class-out causal effects.'}
    low=z[train].min(0);high=z[train].max(0)
    source_geometry={};source_step={}
    for s in sorted(set(sources)):
        mask=sources==s;center=z[mask].mean(0)
        source_geometry[s]={'clips':int(mask.sum()),'training':bool(train[mask][0]),'center_rms':rms(center),
            'median_feature_rms':float(np.median(np.sqrt(np.mean(z[mask]**2,axis=1)))),
            'fraction_features_outside_training_range':float(((z[mask]<low)|(z[mask]>high)).mean()),
            'fraction_features_abs_z_over_3':float((np.abs(z[mask])>3).mean())}
        source_step[s]={'initial':scores(before,y,mask),'selected':scores(after,y,mask),
            'mean_initial_logits':dict(zip(CLASSES,before[mask].mean(0).tolist())),
            'mean_step_logit_change':dict(zip(CLASSES,shift[mask].mean(0).tolist())),
            'centroid_part_of_step_logit_change':dict(zip(CLASSES,((w1-w0)@center).tolist())),
            'bias_part_of_step_logit_change':dict(zip(CLASSES,(b1-b0).tolist()))}
    pairs=[];training_sources=sorted(set(sources[train]));rubbing=set(range(2,8))
    for ia,sa in enumerate(training_sources):
        for sb in training_sources[ia+1:]:
            shared=sorted(set(y[train & (sources==sa)]) & set(y[train & (sources==sb)]) & rubbing)
            if len(shared)<2:continue
            ca=np.stack([z[train & (sources==sa) & (y==c)].mean(0) for c in shared])
            cb=np.stack([z[train & (sources==sb) & (y==c)].mean(0) for c in shared])
            between=float(np.mean([rms(v) for v in ca-cb]))
            within=float(np.mean([rms(centers[i]-centers[j]) for centers in [ca,cb] for i in range(len(shared)) for j in range(i+1,len(shared))]))
            pairs.append({'sources':[sa,sb],'shared_actions':[CLASSES[c] for c in shared],
                          'same_action_across_sources_rms':between,'different_actions_within_source_rms':within,
                          'ratio':between/within})
    centered=z-z[train].mean(0);_,singular,vt=np.linalg.svd(centered[train],full_matrices=False)
    basis=vt[:2].T.copy()
    for i in range(2):
        if basis[np.argmax(np.abs(basis[:,i])),i]<0:basis[:,i]*=-1
    coords=centered@basis
    pca={'fitted_on_training_only':True,'explained_variance_ratio':(singular[:2]**2/(singular**2).sum()).tolist(),
         'points':[dict(id=str(ids[i]),source=str(sources[i]),training=bool(train[i]),action=CLASSES[y[i]],pc1=float(coords[i,0]),pc2=float(coords[i,1])) for i in range(len(y))]}
    return {'kind':'diagnostic_audit','reserved_test_accessed':False,'candidate_model_selected':False,
        'train_counts':dict(zip(CLASSES,counts.tolist())),
        'first_step':{'initial_training':scores(before,y,train),'initial_validation':scores(before,y,~train),
            'selected_training':scores(after,y,train),'selected_validation':scores(after,y,~train),
            'initial_weight_rms':rms(w0),'step_weight_rms':rms(w1-w0),
            'step_to_initial_weight_rms_ratio':rms(w1-w0)/rms(w0),
            'source_breakdown':source_step,'class_gradient_accounting':attribution},
        'feature_geometry':{'standardization':'Saved training-only mean/std; RMS Euclidean distance across all 1536 features.',
            'std_floor_dimensions':int((x[train].std(0)<.001).sum()),'by_source':source_geometry,
            'training_class_conditional_source_pairs':pairs,
            'training_leave_recording_out_neighbors':{mode:neighbors(z,y,train,sources,groups,ids,mode) for mode in ['all','within_source','across_sources']},
            'already_inspected_validation_neighbors':neighbors(z,y,train,sources,groups,ids,'validation'),
            'pca':pca}}


if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('arrays',type=Path);p.add_argument('inputs',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args()
    with np.load(a.arrays,allow_pickle=False) as arrays:report=analyze(arrays,json.loads(a.inputs.read_text())['segments'])
    a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
