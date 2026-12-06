"""Conditional paired jet bootstrap of saved selected predictions, never new inference."""
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
from hlt_classification.data.cache_contracts import load_npz_arrays
from hlt_classification.luka_sixclass_balanced_oscar.reporting import rejection
from . import contracts as c,artifacts,parents,setup

SEED=2026120619
REPETITIONS=200


def paired(labels,left,right):
    if (left.shape!=right.shape or left.shape!=(len(labels),6) or set(np.unique(labels))!=set(range(6))
            or not np.isfinite(left).all() or not np.isfinite(right).all()
            or (left<0).any() or (right<0).any()
            or not np.allclose(left.sum(1),1.,atol=2e-6,rtol=0)
            or not np.allclose(right.sum(1),1.,atol=2e-6,rtol=0)):
        raise ValueError('Require aligned finite six-class saved probabilities')
    rng=np.random.default_rng(SEED);groups=[np.flatnonzero(labels==i) for i in range(6)]
    values=dict(AUC=[],R50={name:[] for name in c.CLASS_NAMES[1:]})
    for _ in range(REPETITIONS):
        ix=np.concatenate([rng.choice(group,len(group),replace=True) for group in groups]);y=labels[ix]
        p,q=left[ix].astype(np.float64),right[ix].astype(np.float64)
        values['AUC'].append(float(roc_auc_score(y,p/p.sum(1,keepdims=True),multi_class='ovr',average='macro')
            -roc_auc_score(y,q/q.sum(1,keepdims=True),multi_class='ovr',average='macro')))
        a,b=rejection(y,p,.5),rejection(y,q,.5)
        for name in values['R50']:
            x,z=a[name]['rejection'],b[name]['rejection']
            values['R50'][name].append(None if x is None or z is None else x-z)
    def interval(samples):
        finite=[v for v in samples if v is not None]
        return dict(lower=None if not finite else float(np.quantile(finite,.025)),
            upper=None if not finite else float(np.quantile(finite,.975)),
            finite_replicates=len(finite),censored_replicates=len(samples)-len(finite))
    return dict(AUC=interval(values['AUC']),R50={n:interval(v) for n,v in values['R50'].items()})


def run(spec,task,readout):
    from .reporting import control
    c.cell(task)
    if readout not in c.READOUTS:raise ValueError('Unknown readout')
    partner=control(task)
    if partner is None:raise ValueError('No declared OFF control')
    own=artifacts.completed(spec,task)
    other=artifacts.completed(spec,partner) if partner in c.FITS else parents.completed(spec,partner)
    refs=[]
    for result in (own,other):
        key=readout+'_predictions'
        if key not in result['receipt']['files']:raise ValueError('Matching control stream is unavailable')
        refs.append(result['receipt']['files'][key])
    arrays=[load_npz_arrays(setup.checked_ref(ref,result['root'])) for ref,result in zip(refs,(own,other))]
    if any(not np.array_equal(arrays[0][key],arrays[1][key]) for key in ('identities','labels')):
        raise ValueError('Paired prediction identities/labels differ')
    return c.artifact('PAIRED_UNCERTAINTY',parents=dict(spec=spec['content_hash'],
        model=own['receipt']['content_hash'],control=other['receipt']['content_hash']),
        task=task,control=partner,readout=readout,seed=SEED,repetitions=REPETITIONS,
        method='class_stratified_paired_jet_percentile_bootstrap',
        measurements=paired(arrays[0]['labels'],arrays[0]['probabilities'],arrays[1]['probabilities']),
        conditioning='selected_checkpoints_fixed_no_reselection',
        event_independence_verified=False,across_training_seed_uncertainty=False,predictions=refs)
