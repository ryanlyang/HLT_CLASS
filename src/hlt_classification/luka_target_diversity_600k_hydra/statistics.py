"""Conditional paired sample intervals, separate from seed or selection uncertainty."""
import math
import time
import numpy as np

from hlt_classification.data.cache_contracts import array_sha256
from . import contracts as c,metrics

SEED,REPLICATES = 2026121101,2000


def influence(labels,probabilities,quantity):
    y,p = np.asarray(labels),np.asarray(probabilities,np.float64)
    if p.shape != (len(y),6) or set(np.unique(y)) != set(range(6)) or not np.isfinite(p).all():
        raise ValueError("Paired influence needs complete finite six-class predictions")
    p = p/p.sum(1,keepdims=True)
    n = len(y)
    if quantity == "accuracy":
        x = (p.argmax(1) == y).astype(np.float64)
        return float(x.mean()),x-x.mean()
    if quantity != "macro_ovr_auc": raise ValueError("Unregistered influence metric")
    total = np.zeros(n); auc = 0.
    for cls in range(6):
        mask = y == cls; positive,negative = p[mask,cls],p[~mask,cls]
        a,b = np.sort(positive),np.sort(negative)
        vp = (np.searchsorted(b,positive,side="left")+np.searchsorted(b,positive,side="right"))/(2*len(b))
        vn = 1-(np.searchsorted(a,negative,side="left")+np.searchsorted(a,negative,side="right"))/(2*len(a))
        value = float(vp.mean()); auc += value/6
        total[mask] += n/len(a)*(vp-value)/6
        total[~mask] += n/len(b)*(vn-value)/6
    return auc,total


def covariance(labels,values):
    y,x = np.asarray(labels),np.asarray(values,np.float64)
    if x.ndim == 1: x = x[:,None]
    out = np.zeros((x.shape[1],x.shape[1]))
    for cls in range(6):
        z = x[y == cls]
        if len(z)<2: raise ValueError("Stratified influence needs at least two rows/class")
        centered = z-z.mean(0)
        out += len(z)/(len(y)**2)*(centered.T@centered/(len(z)-1))
    return out


def delta_interval(labels,student,baseline,offline,quantity):
    values,columns = zip(*(influence(labels,p,quantity) for p in (student,baseline,offline)))
    s,b,o = values; cov = covariance(labels,np.column_stack(columns))
    def interval(value,derivative):
        se = math.sqrt(max(float(np.asarray(derivative)@cov@np.asarray(derivative)),0.))
        return dict(estimate=value,standard_error=se,interval95=[value-1.959963984540054*se,value+1.959963984540054*se])
    result = dict(method="paired_class_stratified_influence_delta_normal/v1",quantity=quantity,
        covariance=cov.tolist(),delta=interval(s-b,[1,-1,0]),recovery=metrics.recovery(s,b,o))
    if o>b:
        gap = o-b; numerator = s-b
        result["recovery"].update(interval(100*numerator/gap,[100/gap,100*(s-o)/gap**2,-100*numerator/gap**2]))
    return result


def rejection_bootstrap(labels,student,baseline,offline,*,parents,technical=False,replicates=REPLICATES):
    if not technical and replicates != REPLICATES: raise ValueError("Scientific rejection intervals require 2000 replicates")
    if type(replicates) is not int or replicates <= 0: raise ValueError("Invalid bootstrap count")
    y = np.asarray(labels); predictions = [np.asarray(p) for p in (student,baseline,offline)]
    for p in predictions: metrics.evaluate(y,p)
    groups = [np.flatnonzero(y == cls) for cls in range(6)]
    rng = np.random.Generator(np.random.PCG64(SEED)); started = time.perf_counter()
    import hashlib
    digest = hashlib.sha256(); samples = {(tail,name):[] for tail in ("R50","R30") for name in (*c.CLASS_NAMES[1:],"geometric_mean")}
    invalid = {key:0 for key in samples}
    for _ in range(replicates):
        indices = np.concatenate([rng.choice(ix,size=len(ix),replace=True) for ix in groups]).astype("<i8")
        digest.update(indices.tobytes())
        for tail,eff in (("R50",.5),("R30",.3)):
            triplet = []
            for p in predictions:
                rejection = metrics.rejection(y[indices],p[indices],eff)
                values = {name:rejection[name].get("rejection") for name in c.CLASS_NAMES[1:]}
                values["geometric_mean"] = math.exp(float(np.log(list(values.values())).mean())) if all(v is not None for v in values.values()) else None
                triplet.append(values)
            for name in (*c.CLASS_NAMES[1:],"geometric_mean"):
                recovery = metrics.recovery(*(v[name] for v in triplet))
                key = (tail,name)
                if recovery["percent"] is None: invalid[key] += 1
                else: samples[key].append(recovery["percent"])
    intervals = {}
    for key,values in samples.items():
        intervals["/".join(key)] = dict(invalid_replicates=invalid[key],valid_replicates=len(values),
            interval95=np.quantile(values,[.025,.975],method="linear").tolist() if invalid[key] == 0 else None,
            status="unresolved_invalid_required_replicates" if invalid[key] else "measured")
    return c.artifact("BOOTSTRAP",parents=parents,technical=technical,seed=SEED,replicates=replicates,
        generator="numpy.random.Generator(PCG64)",resampling="six class groups in class order; within-group replacement; shared all methods",
        indices_sha256=digest.hexdigest(),indices_dtype="little_endian_int64",indices_shape=[replicates,len(y)],
        labels_hash=array_sha256("validation_labels",y),prediction_hashes=[array_sha256("paired_predictions",p) for p in predictions],
        quantile_method="linear",intervals=intervals,seconds=time.perf_counter()-started,
        conditional_jet_sample_only=True,selection_uncertainty_included=False)
