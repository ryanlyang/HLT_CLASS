"""Paired finite-sample uncertainty for fixed classifiers; no training imports."""
import math
from statistics import NormalDist

import numpy as np

from .contracts import ALL_MODELS, CLASS_NAMES


def probabilities_valid(y, probabilities, *, allow_empty=False):
    y = np.asarray(y)
    p = np.asarray(probabilities)
    if (y.ndim != 1 or y.dtype.kind not in 'iu' or (not len(y) and not allow_empty)
            or np.any((y < 0) | (y >= len(CLASS_NAMES)))
            or p.shape != (len(ALL_MODELS), len(y), len(CLASS_NAMES))
            or not np.isfinite(p).all() or np.any(p < 0)
            or not np.allclose(p.sum(2), 1, atol=2e-6, rtol=0)):
        raise ValueError('Invalid paired eleven-class predictions')
    return y, p


def ensemble(logits):
    """Use native FP32 logits, average in FP64, then softmax."""
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 3 or x.shape[0] != 2 or not np.isfinite(x).all():
        raise ValueError('Expected two finite logit matrices')
    z = x.mean(0)
    z -= z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def recovery(value, low, high):
    return None if None in (value, low, high) or high <= low else 100*(value-low)/(high-low)


def interval(samples):
    samples = np.asarray(samples, dtype=np.float64)
    valid = np.isfinite(samples)
    # Do not hide infinite/undefined replicates by using nanquantile.
    return dict(valid_fraction=float(valid.mean()), valid_replicates=int(valid.sum()),
                replicates=len(samples), ci68=np.quantile(samples, [.16, .84]).tolist() if valid.all() else None,
                ci95=np.quantile(samples, [.025, .975]).tolist() if valid.all() else None)


def normal_interval(value, variance):
    sigma = math.sqrt(max(0., float(variance)))
    return dict(standard_error=sigma,
                ci68=[float(value-NormalDist().inv_cdf(.84)*sigma), float(value+NormalDist().inv_cdf(.84)*sigma)],
                ci95=[float(value-NormalDist().inv_cdf(.975)*sigma), float(value+NormalDist().inv_cdf(.975)*sigma)])


def score_orders(y, p, cls):
    den = p[:, cls].astype(np.float64)+p[:, 0].astype(np.float64)
    score = np.divide(p[:, cls], den, out=np.zeros(len(y)), where=den > 0)
    sig, bg = score[y == cls], score[y == 0]
    si, bi = np.argsort(-sig, kind='stable'), np.argsort(bg, kind='stable')
    return si, bi, sig[si], bg[bi]


def weighted_rejection(prepared, sw, bw, efficiency):
    si, bi, sig, bg = prepared
    ns, nb = int(sw.sum()), int(bw.sum())
    if not ns or not nb:
        return dict(rejection=None, threshold=None, signal_passing=0, qcd_passing=0,
                    signal_count=ns, qcd_count=nb, achieved_efficiency=None, censored=False)
    index = np.searchsorted(np.cumsum(sw[si]), math.ceil(efficiency*ns), side='left')
    threshold = float(sig[index])
    n_pass = int(bw[bi[np.searchsorted(bg, threshold, side='left'):]].sum())
    s_pass = int(sw[si[sig >= threshold]].sum())
    # Zero-success binomial95% upper efficiency -> lower rejection, conditional
    # on a fixed threshold. It is deliberately not a threshold-resampling CI.
    bound = 1/(-math.expm1(math.log(.05)/nb)) if n_pass == 0 else None
    return dict(rejection=float(nb/n_pass) if n_pass else None, threshold=threshold,
                signal_count=ns, qcd_count=nb, signal_passing=s_pass, qcd_passing=n_pass,
                achieved_efficiency=s_pass/ns, censored=n_pass == 0,
                fixed_threshold_rejection_lower95=bound)


def recovery_samples(draws):
    """draws: replicate x model x ...; propagate the shared anchor gap."""
    gap = draws[:, 1]-draws[:, 0]
    valid = np.isfinite(gap) & (gap > 0)
    out = np.full_like(draws, np.nan)
    for m in range(draws.shape[1]):
        np.divide(100*(draws[:, m]-draws[:, 0]), gap, out=out[:, m],
                  where=valid & np.isfinite(draws[:, m]))
    return out


def rejection_bootstrap(y, probabilities, *, resamples=2000, seed=20261209, progress=None):
    y, probabilities = probabilities_valid(y, probabilities, allow_empty=True)
    if type(resamples) is not int or resamples < 20 or type(seed) is not int or seed < 0:
        raise ValueError('Invalid bootstrap settings')
    counts = np.bincount(y, minlength=len(CLASS_NAMES))
    orders = [[score_orders(y, p, cls) for cls in range(1, len(CLASS_NAMES))] for p in probabilities]
    points = []
    for model in orders:
        points.append([[weighted_rejection(o, np.ones(counts[ci+1], np.int64),
                            np.ones(counts[0], np.int64), eff) for eff in (.5, .3)]
                       for ci, o in enumerate(model)])
    draws = np.full((resamples, len(ALL_MODELS), len(CLASS_NAMES)-1, 2), np.nan)
    rng = np.random.default_rng(seed)
    for r in range(resamples):
        weights = [np.bincount(rng.integers(int(n), size=int(n)), minlength=int(n))
                   if n else np.empty(0, np.int64) for n in counts]
        for m, model in enumerate(orders):
            for ci, o in enumerate(model):
                for ei, eff in enumerate((.5, .3)):
                    v = weighted_rejection(o, weights[ci+1], weights[0], eff)['rejection']
                    if v is not None:
                        draws[r, m, ci, ei] = v
        if progress and ((r+1) % 100 == 0 or r+1 == resamples):
            progress(r+1, resamples)
    rec = recovery_samples(draws)
    classes = {}
    for ci, cls in enumerate(CLASS_NAMES[1:]):
        classes[cls] = {}
        for ei, name in enumerate(('R50', 'R30')):
            classes[cls][name] = dict(anchor_gap=interval(draws[:, 1, ci, ei]-draws[:, 0, ci, ei]), models={})
            low, high = (points[m][ci][ei]['rejection'] for m in (0, 1))
            for mi, model in enumerate(ALL_MODELS):
                point = points[mi][ci][ei]
                classes[cls][name]['models'][model] = dict(**point,
                    recovery_percent=recovery(point['rejection'], low, high),
                    uncertainty=interval(draws[:, mi, ci, ei]),
                    recovery_uncertainty=interval(rec[:, mi, ci, ei]),
                    delta_from_hlt_uncertainty=interval(draws[:, mi, ci, ei]-draws[:, 0, ci, ei]))
    return dict(method='paired_class_stratified_jet_percentile_bootstrap', seed=seed,
                resamples=resamples, counts=counts.tolist(), classes=classes), draws


def auc_influence(y, p):
    """Macro OVR AUC and derivative wrt one jet's resampling multiplicity."""
    nclass = p.shape[1]
    influence = np.zeros(len(y), np.float64)
    aucs = []
    for cls in range(nclass):
        pos = y == cls
        a, b = p[pos, cls], p[~pos, cls]
        if not len(a) or not len(b):
            raise ValueError('Macro AUC requires every registered class')
        sa, sb = np.sort(a), np.sort(b)
        va = (np.searchsorted(sb, a, side='left')+np.searchsorted(sb, a, side='right'))/(2*len(b))
        vb = 1-(np.searchsorted(sa, b, side='left')+np.searchsorted(sa, b, side='right'))/(2*len(a))
        auc = float(va.mean())
        aucs.append(auc)
        influence[pos] += (va-auc)/(nclass*len(a))
        influence[~pos] += (vb-auc)/(nclass*len(b))
    return float(np.mean(aucs)), influence


def influence_summary(y, probabilities):
    """Conditional class-count covariance, shared jets and fixed checkpoints."""
    y, probabilities = probabilities_valid(y, probabilities)
    values, influences, result = [], [], {}
    for p in probabilities:
        auc, g = auc_influence(y, p/p.sum(1, keepdims=True))
        correct = (p.argmax(1) == y).astype(np.float64)
        values.append((auc, float(correct.mean())))
        influences.extend((g, correct/len(y)))
    g = np.stack(influences, axis=1)
    covariance = np.zeros((g.shape[1], g.shape[1]))
    for cls in range(len(CLASS_NAMES)):
        rows = g[y == cls]
        centered = rows-rows.mean(0)
        covariance += centered.T @ centered
    values = np.asarray(values)
    for ki, metric in enumerate(('auc', 'accuracy')):
        v, cov = values[:, ki], covariance[ki::2, ki::2]
        gap = v[1]-v[0]
        gap_var = cov[0, 0]+cov[1, 1]-2*cov[0, 1]
        gap_ci = normal_interval(gap, gap_var)
        models = {}
        for i, name in enumerate(ALL_MODELS):
            rec = recovery(float(v[i]), float(v[0]), float(v[1]))
            rec_ci = None
            if rec is not None and gap_ci['ci95'][0] > 0:
                gradient = np.zeros(len(v))
                gradient[i] += 100/gap
                gradient[0] += 100*(v[i]-v[1])/gap**2
                gradient[1] -= 100*(v[i]-v[0])/gap**2
                rec_ci = normal_interval(rec, gradient @ cov @ gradient)
            models[name] = dict(value=float(v[i]), uncertainty=normal_interval(v[i], cov[i, i]),
                                recovery_percent=rec, recovery_uncertainty=rec_ci)
        result[metric] = dict(models=models, covariance=cov.tolist(), anchor_gap=float(gap),
                              anchor_gap_uncertainty=gap_ci)
    result['cross_entropy'] = {name: float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-30)).mean())
                               for name, p in zip(ALL_MODELS, probabilities)}
    return dict(method='paired_class_stratified_influence_normal_delta', metrics=result)


def xcc_contrasts(draws_by_bin):
    """Predeclared differences, not a search for the largest observed jump."""
    out = {}
    ci = list(CLASS_NAMES[1:]).index('X_cc')
    current = recovery_samples(draws_by_bin['1800_2200'])[:, -1, ci]
    for neighbor in ('1400_1800', '2200_2600'):
        previous = recovery_samples(draws_by_bin[neighbor])[:, -1, ci]
        out[neighbor] = {key: interval(current[:, i]-previous[:, i]) for i, key in enumerate(('R50', 'R30'))}
    return out
