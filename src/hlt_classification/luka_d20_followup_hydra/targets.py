"""Explicit TRAIN-only correspondence negative control; no target-derived input."""
import numpy as np
from hlt_classification.operations.fullstat_pt_metadata import array_sha256


def derangement(labels,pt):
    labels=np.asarray(labels);pt=np.asarray(pt)
    if labels.ndim!=1 or labels.dtype.kind not in 'iu' or pt.shape!=labels.shape or np.any((labels<0)|(labels>=6)) or np.any((pt<600)|(pt>=2600)) or not np.isfinite(pt).all():
        raise ValueError('Expected selected TRAIN class/pT rows')
    codes=labels*20+np.searchsorted(np.arange(600,2700,100),pt,side='right')-1
    order=np.empty(len(labels),np.int64);rng=np.random.default_rng(2026120401)
    for code in range(120):
        ix=np.flatnonzero(codes==code)
        if len(ix)<2:raise ValueError('Negative control requires two rows in every TRAIN cell')
        ix=ix[rng.permutation(len(ix))];order[ix]=np.roll(ix,1)
    if not np.array_equal(np.sort(order),np.arange(len(labels))) or np.any(order==np.arange(len(labels))) or not np.array_equal(codes,codes[order]):
        raise ValueError('Invalid conditional target derangement')
    order.flags.writeable=False;return order


class Shuffled:
    def __init__(self,source,train,pt):
        if train.role!='train':raise PermissionError('Only TRAIN targets may be deranged')
        self.source=source;self.normalization=source.normalization;self.mapping=derangement(train.labels,pt)
        self.mapping_sha256=array_sha256('within_cell_TRAIN_target_derangement',self.mapping)
    def batch(self,indices):
        ix=np.asarray(indices)
        if ix.ndim!=1 or ix.dtype.kind not in 'iu' or np.any((ix<0)|(ix>=len(self.mapping))):raise ValueError('Invalid TRAIN target indices')
        return self.source.batch(self.mapping[ix])
