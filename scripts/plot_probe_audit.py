#!/usr/bin/env python3
"""Render scientific figures from the verified cached-feature audit JSON."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

NAMES={'dry_hands':'Drying','insufficient_visibility':'Insufficient visibility','rub_dorsum':'Dorsum',
       'rub_finger_backs':'Finger backs','rub_fingertips':'Fingertips','rub_interlaced_palms':'Interlaced palms',
       'rub_palms':'Palms','rub_thumb':'Thumb','water_contact':'Water contact'}


def plot(report,output):
    output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.titlesize':13,'axes.spines.top':False,'axes.spines.right':False})
    pca=report['feature_geometry']['pca'];points=pca['points']
    colors={'who':'#2563eb','jhu':'#7c3aed','metc':'#0f766e','pskus':'#c2410c','safe_hands':'#be123c'}
    labels={'who':'WHO · training','jhu':'Johns Hopkins · training','metc':'METC · training',
            'pskus':'PSKUS · validation','safe_hands':'Safe Hands · validation'}
    fig,ax=plt.subplots(figsize=(8.5,5),layout='constrained')
    for source in ['who','jhu','metc','pskus','safe_hands']:
        rows=[r for r in points if r['source']==source]
        ax.scatter([r['pc1'] for r in rows],[r['pc2'] for r in rows],color=colors[source],
                   marker='o' if rows[0]['training'] else '^',s=43,alpha=.85,label=labels[source]+f" (n={len(rows)})")
    for r in points:
        if r['training'] and r['action']=='dry_hands':
            ax.annotate('Only training drying clip',xy=(r['pc1'],r['pc2']),xytext=(6,7),textcoords='offset points',fontsize=8)
    ratio=pca['explained_variance_ratio']
    ax.set(xlabel=f'PC1 ({ratio[0]:.1%} of training variance)',ylabel=f'PC2 ({ratio[1]:.1%})',
           title='Frozen features by source; PCA fitted on training only')
    ax.grid(alpha=.15);ax.legend(fontsize=8,loc='best',frameon=True)
    fig.savefig(output/'source-pca.png',dpi=160);plt.close(fig)
    sources=['who','jhu','metc','safe_hands','pskus'];classes=list(report['train_counts'])
    values=np.array([[report['first_step']['source_breakdown'][s]['mean_step_logit_change'][c] for c in classes] for s in sources])
    fig,ax=plt.subplots(figsize=(10,4.7),layout='constrained');bound=float(np.abs(values).max())
    im=ax.imshow(values,cmap='RdBu_r',vmin=-bound,vmax=bound,aspect='auto')
    ax.set_xticks(range(len(classes)),[NAMES[c] for c in classes],rotation=35,ha='right')
    ax.set_yticks(range(len(sources)),[labels[s] for s in sources])
    ax.set_title('Recorded first update: average logit change by source')
    for i in range(len(sources)):
        for j in range(len(classes)):
            ax.text(j,i,f'{values[i,j]:+.2f}',ha='center',va='center',fontsize=8,color='white' if abs(values[i,j])>.6*bound else '#111827')
    fig.colorbar(im,ax=ax,label='Logit change (after − before)',shrink=.8)
    fig.savefig(output/'first-step-source-logits.png',dpi=160);plt.close(fig)
    contrib=report['first_step']['class_gradient_accounting']['by_training_target'];positions=np.arange(len(contrib))
    fig,ax=plt.subplots(figsize=(8.5,5),layout='constrained')
    ax.barh(positions-.18,[100*r['unweighted_loss_mass'] for r in contrib],height=.35,label='Training clip share',color='#64748b')
    ax.barh(positions+.18,[100*r['weighted_loss_mass'] for r in contrib],height=.35,label='Share of weighted loss',color='#2563eb')
    ax.set_yticks(positions,[NAMES[r['training_target']]+f" (n={r['count']})" for r in contrib]);ax.invert_yaxis()
    ax.set(xlabel='Percent',title='Inverse-frequency weighting gives each class equal loss mass')
    ax.grid(axis='x',alpha=.15);ax.legend(loc='lower right',fontsize=8)
    fig.savefig(output/'training-class-loss-mass.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('report',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();plot(json.loads(a.report.read_text()),a.output)
