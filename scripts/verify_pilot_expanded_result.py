#!/usr/bin/env python3
"""Verify the fixed expanded probe, its paired baselines and optional head replay."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import zipfile
from train_pilot_expanded import (PLAN,CLASSES,PREVIOUS_HEAD_SHA,combine_datasets,
    sample_indices,sha256,metrics,grouped_metrics,acceptance)


def read_bundle(path,name):
    if path.suffix=='.zip':
        with zipfile.ZipFile(path) as z:
            return json.loads(z.read(path.stem+'/'+name))
    return json.loads((path/name).read_text())


def verify(folder,replay=False,previous_head=None,base=None,expansion=None):
    manifest=json.loads((folder/'result-manifest.json').read_text())
    expected={'frozen-experiment.json','inputs.json','features.pt','sampling-audit.json',
              'classifier.pt','history.json','predictions.json','result.json'}
    assert set(manifest['files_sha256'])==expected
    for name,sha in manifest['files_sha256'].items(): assert sha256(folder/name)==sha
    frozen=json.loads((folder/'frozen-experiment.json').read_text())
    assert all(frozen[k]==v for k,v in PLAN.items()) and frozen['classes']==CLASSES
    assert frozen['trainer_sha256']==sha256(Path(__file__).parent/'train_pilot_expanded.py')
    for name,sha in frozen['dependency_sha256'].items(): assert sha256(Path(__file__).parent/name)==sha
    assert frozen['media_verification']['base']['decoded_frames']==2138
    assert frozen['media_verification']['expansion']['decoded_frames']==1847
    rows=json.loads((folder/'inputs.json').read_text())['segments']
    assert Counter(r['split'] for r in rows)==PLAN['expected_counts']
    assert len({r['id'] for r in rows})==81
    history=json.loads((folder/'history.json').read_text())
    assert [r['epoch'] for r in history]==list(range(1,251))
    assert all(math.isfinite(r[k]) for r in history for k in ['weighted_training_loss','training_cross_entropy','validation_cross_entropy'])
    chosen=min(history,key=lambda r:r['validation_cross_entropy'])
    result=json.loads((folder/'result.json').read_text())
    assert result['status']=='completed' and result['selected_epoch']==chosen['epoch']
    assert not result['reserved_test_accessed'] and result['backbone_frozen']
    assert result['epochs_completed']==250 and result['trainable_parameters']==13833
    preds=json.loads((folder/'predictions.json').read_text())
    assert [r['id'] for r in rows]==[r['id'] for r in preds]
    targets=[CLASSES.index(r['action']) for r in rows]
    predicted=[CLASSES.index(r['predicted']) for r in preds]
    prior=[CLASSES.index(r['previous_predicted']) for r in preds]
    initial=[CLASSES.index(r['initial_predicted']) for r in preds]
    for row,pred in zip(rows,preds):
        for field in ['split','source_collection','performance_group']: assert pred[field]==row[field]
        assert pred['target']==row['action']
        for pkey,ckey in [('probabilities','predicted'),('previous_probabilities','previous_predicted')]:
            probabilities=pred[pkey]
            assert set(probabilities)==set(CLASSES) and abs(sum(probabilities.values())-1)<1e-6
            assert all(math.isfinite(p) and 0<=p<=1 for p in probabilities.values())
            assert max(CLASSES,key=lambda c:probabilities[c])==pred[ckey]
    for split,key in [('train_development','training'),('validation_development','validation')]:
        indices=[i for i,r in enumerate(rows) if r['split']==split]
        assert metrics([targets[i] for i in indices],[predicted[i] for i in indices])==result[key]
        ce=-sum(math.log(preds[i]['probabilities'][rows[i]['action']]) for i in indices)/len(indices)
        assert abs(ce-result['selected_cross_entropy'][key])<1e-5
        assert abs(ce-chosen[key+'_cross_entropy'])<1e-5
    val=[i for i,r in enumerate(rows) if r['split']=='validation_development']
    val_y=[targets[i] for i in val]
    train_counts=Counter(targets[i] for i,r in enumerate(rows) if r['training_approved'])
    majority=max(range(len(CLASSES)),key=lambda c:train_counts[c])
    assert result['majority_class']==CLASSES[majority]
    assert metrics(val_y,[majority]*len(val))==result['majority_baseline_validation']
    assert metrics(val_y,[prior[i] for i in val])==result['previous_head_validation']
    assert metrics(val_y,[initial[i] for i in val])==result['initial_untrained_validation']
    assert grouped_metrics(rows,targets,predicted,'validation_development')==result['grouped_validation']
    assert grouped_metrics(rows,targets,prior,'validation_development')==result['grouped_previous_validation']
    assert acceptance(result['validation'],result['previous_head_validation'],result['majority_baseline_validation'])==result['acceptance']
    samples=json.loads((folder/'sampling-audit.json').read_text())
    assert [r['id'] for r in samples]==[r['id'] for r in rows]
    for row,sample in zip(rows,samples):
        assert sample['indices']==sample_indices(row['frame_count'])
        assert len(sample['native_rgb_sha256'])==16
    reference_checked=False
    if base is not None or expansion is not None:
        assert base is not None and expansion is not None
        assert combine_datasets(read_bundle(base,'dataset.json'),read_bundle(expansion,'dataset.json'))==rows
        for row,sample in zip(rows,samples):
            bundle=base if row['bundle_key']=='base' else expansion
            audit=read_bundle(bundle,row['frame_audit_path'])
            assert sample['native_rgb_sha256']==[audit[i]['rgb_sha256'] for i in sample['indices']]
        reference_checked=True
    if replay:
        import torch
        from torch.torch_version import TorchVersion
        assert previous_head is not None and sha256(previous_head)==PREVIOUS_HEAD_SHA
        with torch.serialization.safe_globals([TorchVersion]):
            saved=torch.load(folder/'classifier.pt',map_location='cpu',weights_only=True)
            previous=torch.load(previous_head,map_location='cpu',weights_only=True)
        cache=torch.load(folder/'features.pt',map_location='cpu',weights_only=True)
        x=cache['features'];mask=cache['train_mask'];y=cache['labels']
        assert cache['ids']==[r['id'] for r in rows] and x.shape==(81,1536)
        assert torch.isfinite(x).all() and int(mask.sum())==62
        assert mask.tolist()==[r['training_approved'] for r in rows] and y.tolist()==targets
        assert saved['selected_epoch']==chosen['epoch'] and saved['frozen_experiment']==frozen
        assert saved['classes']==previous['classes']==CLASSES
        assert torch.allclose(x[mask].mean(0),saved['mean'],atol=1e-5,rtol=1e-5)
        assert torch.allclose(x[mask].std(0,unbiased=False).clamp_min(.001),saved['std'],atol=1e-5,rtol=1e-5)
        for model,field,label in [(saved,'probabilities',predicted),(previous,'previous_probabilities',prior)]:
            z=(x-model['mean'])/model['std']
            logits=torch.nn.functional.linear(z,model['head']['weight'],model['head']['bias'])
            assert logits.argmax(1).tolist()==label
            expected_prob=torch.tensor([[r[field][c] for c in CLASSES] for r in preds])
            assert torch.allclose(torch.softmax(logits,1),expected_prob,atol=1e-5,rtol=1e-4)
    return {'verified':True,'replayed_selected_and_previous_heads':replay,
            'approved_targets_and_native_samples_checked':reference_checked,'sampled_frames':81*16,
            'epochs':250,'selected_epoch':chosen['epoch'],'training_correct':result['training']['correct'],
            'training_clips':62,'validation_correct':result['validation']['correct'],'validation_clips':19,
            'previous_head_validation_correct':result['previous_head_validation']['correct'],
            'majority_validation_correct':result['majority_baseline_validation']['correct'],
            'acceptance':result['acceptance'],'reserved_test_accessed':False,
            'result_manifest_sha256':sha256(folder/'result-manifest.json')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path)
    p.add_argument('--replay',action='store_true')
    for name in ['previous-head','base','expansion']:p.add_argument('--'+name,type=Path)
    a=p.parse_args();print(json.dumps(verify(a.folder,a.replay,a.previous_head,a.base,a.expansion),indent=2))
