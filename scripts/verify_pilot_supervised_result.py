#!/usr/bin/env python3
"""Verify frozen controls, selection, scores and optional cached-feature replay."""
import argparse
import json
import math
from pathlib import Path
from train_pilot_supervised import PLAN,CLASSES,RELEASE_SHA,TRAINVAL_MANIFEST_SHA,sample_indices,sha256,metrics


def verify(folder,replay=False):
    manifest=json.loads((folder/'result-manifest.json').read_text())
    expected={'frozen-experiment.json','features.pt','sampling-audit.json','classifier.pt',
              'history.json','predictions.json','result.json'}
    assert set(manifest['files_sha256'])==expected
    for name,sha in manifest['files_sha256'].items(): assert sha256(folder/name)==sha
    frozen=json.loads((folder/'frozen-experiment.json').read_text())
    assert all(frozen[k]==v for k,v in PLAN.items()) and frozen['classes']==CLASSES
    assert frozen['source_release_sha256']==RELEASE_SHA
    assert frozen['dataset_manifest_sha256']==TRAINVAL_MANIFEST_SHA
    assert frozen['trainer_sha256']==sha256(Path(__file__).parent/'train_pilot_supervised.py')
    history=json.loads((folder/'history.json').read_text())
    assert [r['epoch'] for r in history]==list(range(1,251))
    assert all(math.isfinite(r[k]) for r in history for k in ['weighted_training_loss','training_cross_entropy','validation_cross_entropy'])
    chosen=min(history,key=lambda r:r['validation_cross_entropy'])
    result=json.loads((folder/'result.json').read_text())
    assert result['status']=='completed' and result['selected_epoch']==chosen['epoch']
    assert not result['reserved_test_accessed'] and result['backbone_frozen']
    assert result['epochs_completed']==250 and result['trainable_parameters']==13833
    preds=json.loads((folder/'predictions.json').read_text())
    assert len({r['id'] for r in preds})==30
    for r in preds:
        assert r['split'] in {'train_development','validation_development'}
        probs=r['probabilities']
        assert set(probs)==set(CLASSES) and abs(sum(probs.values())-1)<1e-6
        assert all(math.isfinite(p) and 0<=p<=1 for p in probs.values())
        assert max(CLASSES,key=lambda c:probs[c])==r['predicted']
    for split,key,expected_count in [('train_development','training',27),('validation_development','validation',3)]:
        rows=[r for r in preds if r['split']==split]; assert len(rows)==expected_count
        assert metrics([CLASSES.index(r['target']) for r in rows],[CLASSES.index(r['predicted']) for r in rows])==result[key]
        ce=-sum(math.log(r['probabilities'][r['target']]) for r in rows)/len(rows)
        assert abs(ce-result['selected_cross_entropy'][key])<1e-5
        assert abs(ce-chosen[key+'_cross_entropy'])<1e-5
    samples=json.loads((folder/'sampling-audit.json').read_text())
    assert [r['id'] for r in samples]==[r['id'] for r in preds]
    assert all(len(r['indices'])==16 and len(set(r['indices']))==16 and len(r['native_rgb_sha256'])==16 for r in samples)
    project=Path(__file__).resolve().parents[1]
    reference=project/'data/training/pilot-text-clean-v1/dataset.json'
    reference_checked=reference.exists()
    if reference_checked:
        rows=json.loads(reference.read_text())['segments']
        rows={r['id']:r for r in rows if r['split']!='test_reserved'}
        assert set(rows)=={r['id'] for r in preds}
        for pred,sample in zip(preds,samples):
            row=rows[pred['id']]
            assert (pred['target'],pred['split'])==(row['action'],row['split'])
            assert sample['indices']==sample_indices(row['frame_count'])
            audit=json.loads((project/row['frame_audit_path']).read_text())
            assert sample['native_rgb_sha256']==[audit[i]['rgb_sha256'] for i in sample['indices']]
    if replay:
        import torch
        from torch.torch_version import TorchVersion
        # The checkpoint contains this known, inert string subclass in runtime metadata.
        with torch.serialization.safe_globals([TorchVersion]):
            saved=torch.load(folder/'classifier.pt',map_location='cpu',weights_only=True)
        cache=torch.load(folder/'features.pt',map_location='cpu',weights_only=True)
        x=cache['features']; mask=cache['train_mask']; y=cache['labels']
        assert cache['ids']==[r['id'] for r in preds]
        assert x.shape==(30,1536) and int(mask.sum())==27
        assert mask.tolist()==[r['split']=='train_development' for r in preds]
        assert y.tolist()==[CLASSES.index(r['target']) for r in preds]
        assert torch.allclose(x[mask].mean(0),saved['mean'],atol=1e-5,rtol=1e-5)
        assert torch.allclose(x[mask].std(0,unbiased=False).clamp_min(.001),saved['std'],atol=1e-5,rtol=1e-5)
        z=(x-saved['mean'])/saved['std']
        head=saved['head']; logits=torch.nn.functional.linear(z,head['weight'],head['bias'])
        assert logits.argmax(1).tolist()==[CLASSES.index(r['predicted']) for r in preds]
        expected_prob=torch.tensor([[r['probabilities'][c] for c in CLASSES] for r in preds])
        assert torch.allclose(torch.softmax(logits,1),expected_prob,atol=1e-5,rtol=1e-4)
    return {'verified':True,'replayed_classifier':replay,'epochs':250,'selected_epoch':chosen['epoch'],
            'approved_targets_and_native_samples_checked':reference_checked,
            'training_correct':result['training']['correct'],'training_clips':27,
            'validation_correct':result['validation']['correct'],'validation_clips':3,
            'reserved_test_accessed':False,'result_manifest_sha256':sha256(folder/'result-manifest.json')}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--replay',action='store_true')
    args=p.parse_args()
    print(json.dumps(verify(args.folder,args.replay),indent=2))
