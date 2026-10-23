#!/usr/bin/env python3
"""Replay the recorded first step and export cached-feature diagnostics; no candidate search."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
import zipfile
from analyze_probe_arrays import analyze,CLASSES


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def main(workspace,output):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.torch_version import TorchVersion
    scripts=Path(__file__).resolve().parent
    launch=json.loads((scripts/'launch-manifest.json').read_text())
    for name,expected in launch['files_sha256'].items():
        assert Path(name).name==name and sha(scripts/name)==expected
    plan=json.loads((scripts/'audit-plan.json').read_text())
    run=workspace/'experiments/argus-supervised-expanded-v1/run-001'
    old=workspace/'experiments/argus-supervised-v1'
    assert sha(run/'result-manifest.json')==plan['result_manifest_sha256']
    manifest=json.loads((run/'result-manifest.json').read_text())
    for name,expected in manifest['files_sha256'].items():assert sha(run/name)==expected
    assert sha(old/'run-002/features.pt')==plan['previous_features_sha256']
    if output.exists():raise ValueError('Use a fresh audit directory')
    output.mkdir(parents=True)
    frozen=json.loads((run/'frozen-experiment.json').read_text())
    rows=json.loads((run/'inputs.json').read_text())['segments']
    assert len(rows)==81 and all(r['split'] in ['train_development','validation_development'] for r in rows)
    with torch.serialization.safe_globals([TorchVersion]):saved=torch.load(run/'classifier.pt',map_location='cpu',weights_only=True)
    assert saved['selected_epoch']==1 and saved['classes']==CLASSES
    cache=torch.load(run/'features.pt',map_location='cpu',weights_only=True)
    previous=torch.load(old/'run-002/features.pt',map_location='cpu',weights_only=True)
    repo=old/'source/vjepa2-204698b45b3712590f06245fbfba32d3be539812'
    for name,expected in frozen['upstream_python_sha256'].items():assert sha(repo/name)==expected
    sys.path.insert(0,str(old/'runtime'));sys.path.insert(0,str(repo))
    torch.manual_seed(frozen['seed']);np.random.seed(frozen['seed']);torch.cuda.manual_seed_all(frozen['seed'])
    torch.set_num_threads(4)
    from app.vjepa_2_1.models.vision_transformer import vit_base
    # Constructor initialization consumes the same CPU RNG stream as the recorded trainer.
    # No encoder checkpoint is loaded and no encoder forward pass is run in this audit.
    encoder=vit_base(img_size=(384,384),num_frames=16,patch_size=16,tubelet_size=2,
                     use_sdpa=True,use_silu=False,wide_silu=True,uniform_power=False,
                     use_rope=True,img_temporal_dim_size=1,interpolate_rope=True)
    del encoder
    head=torch.nn.Linear(1536,9).cuda()
    x=cache['features'].cuda();y=cache['labels'].cuda();train=cache['train_mask'].cuda()
    mu=saved['mean'].cuda();sigma=saved['std'].cuda();z=(x-mu)/sigma
    assert torch.allclose(x[train].mean(0),mu,atol=1e-5,rtol=1e-5)
    assert torch.allclose(x[train].std(0,unbiased=False).clamp_min(.001),sigma,atol=1e-5,rtol=1e-5)
    w0=head.weight.detach().clone();b0=head.bias.detach().clone()
    logits0=head(z);predictions=json.loads((run/'predictions.json').read_text())
    initial_pred=[CLASSES.index(r['initial_predicted']) for r in predictions]
    assert logits0.argmax(1).tolist()==initial_pred,'Initial RNG replay differs; stop diagnosis'
    result=json.loads((run/'result.json').read_text());history=json.loads((run/'history.json').read_text())
    initial_ce=[float(F.cross_entropy(logits0[mask],y[mask])) for mask in [train,~train]]
    assert max(abs(a-b) for a,b in zip(initial_ce,result['initial_cross_entropy']))<1e-6
    counts=torch.bincount(y[train],minlength=9).float();weights=len(y[train])/(9*counts)
    loss=F.cross_entropy(logits0[train],y[train],weight=weights)
    assert abs(float(loss.detach())-history[0]['weighted_training_loss'])<1e-6
    opt=torch.optim.AdamW(head.parameters(),lr=frozen['learning_rate'],weight_decay=frozen['weight_decay'])
    opt.zero_grad(set_to_none=True);loss.backward()
    gradient_w=head.weight.grad.detach().clone();gradient_b=head.bias.grad.detach().clone()
    with torch.no_grad():
        error=torch.softmax(logits0[train],1)-F.one_hot(y[train],9).float()
        mass=weights[y[train]]/weights[y[train]].sum()
        gw=torch.stack([(error[y[train]==c]*mass[y[train]==c,None]).T@z[train][y[train]==c] for c in range(9)])
        gb=torch.stack([(error[y[train]==c]*mass[y[train]==c,None]).sum(0) for c in range(9)])
    assert torch.allclose(gw.sum(0),gradient_w,atol=2e-6,rtol=2e-5)
    assert torch.allclose(gb.sum(0),gradient_b,atol=2e-6,rtol=2e-5)
    opt.step()
    w1=saved['head']['weight'].cuda();b1=saved['head']['bias'].cuda()
    difference=max(float((head.weight-w1).abs().max()),float((head.bias-b1).abs().max()))
    assert difference<1e-7,'Recorded first-step weights were not reproduced'
    logits1=F.linear(z,w1,b1)
    assert logits1.argmax(1).tolist()==[CLASSES.index(r['predicted']) for r in predictions]
    beta2=opt.param_groups[0]['betas'][1];eps=opt.param_groups[0]['eps'];lr=frozen['learning_rate'];wd=frozen['weight_decay']
    gains=[lr/((opt.state[p]['exp_avg_sq']/(1-beta2)).sqrt()+eps) for p in [head.weight,head.bias]]
    step_w=-gw*gains[0];step_b=-gb*gains[1]
    decay_w=-lr*wd*w0;decay_b=-lr*wd*b0
    residual_w=(w1-w0)-step_w.sum(0)-decay_w;residual_b=(b1-b0)-step_b.sum(0)-decay_b
    def cpu(t):return t.detach().cpu().numpy()
    arrays={'features':cpu(x),'labels':cpu(y),'train_mask':cpu(train),'ids':np.array(cache['ids']),
            'mean':cpu(mu),'std':cpu(sigma),'weight_initial':cpu(w0),'bias_initial':cpu(b0),
            'weight_selected':cpu(w1),'bias_selected':cpu(b1),'logits_initial':cpu(logits0),
            'logits_selected':cpu(logits1),'class_weights':cpu(weights),
            'gradient_by_target_weight':cpu(gw),'gradient_by_target_bias':cpu(gb),
            'step_by_target_weight':cpu(step_w),'step_by_target_bias':cpu(step_b),
            'decay_weight':cpu(decay_w),'decay_bias':cpu(decay_b),
            'roundoff_weight':cpu(residual_w),'roundoff_bias':cpu(residual_b),
            'previous_features':previous['features'].numpy(),'previous_ids':np.array(previous['ids'])}
    np.savez_compressed(output/'arrays.npz',**arrays)
    report=analyze(arrays,rows)
    current={k:i for i,k in enumerate(cache['ids'])}
    old_difference=cache['features'][[current[k] for k in previous['ids']]]-previous['features']
    replay={'initial_predictions_exact':True,'initial_losses_match':True,
            'selected_predictions_exact':True,'selected_parameter_max_abs_replay_error':difference,
            'previous_30_features_max_abs_difference':float(old_difference.abs().max()),
            'gradient_sum_max_abs_error':float((gw.sum(0)-gradient_w).abs().max()),
            'step_attribution_roundoff_weight_rms':float(residual_w.square().mean().sqrt()),
            'reserved_test_accessed':False,'encoder_forward_passes':0,'recorded_optimizer_steps_replayed':1,
            'candidate_models_fitted':0,'hyperparameter_search':False,
            'runtime':{'python':sys.version,'torch':str(torch.__version__),'numpy':np.__version__},
            'audit_completed_utc':datetime.now(timezone.utc).isoformat()}
    write(output/'analysis.json',report);write(output/'replay.json',replay)
    (output/'inputs.json').write_bytes((run/'inputs.json').read_bytes())
    (output/'audit-plan.json').write_bytes((scripts/'audit-plan.json').read_bytes())
    write(output/'manifest.json',{'files_sha256':{p.name:sha(p) for p in output.iterdir() if p.is_file()}})
    archive=workspace/'outputs/pilot-probe-audit-v1-result.zip'
    if archive.exists():raise ValueError('Audit archive already exists')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as archive_handle:
        for p in sorted(output.iterdir()):
            if p.is_file():archive_handle.write(p,'pilot-probe-audit-v1-result/'+p.name)
        for p in sorted(scripts.glob('*.py')):archive_handle.write(p,'pilot-probe-audit-v1-result/source/'+p.name)
        assert archive_handle.testzip() is None
    archive.with_suffix('.zip.sha256').write_text(sha(archive)+'  '+archive.name+'\n')
    print('AUDIT_COMPLETE',archive,sha(archive),archive.stat().st_size,json.dumps(replay),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,default=Path.cwd());p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();main(a.workspace.resolve(),a.output.resolve())
