"""Six-class FP32-prediction/FP64-metric protocol, censoring and fixed anchors."""
import math
import numpy as np

from hlt_classification.data.cache_contracts import canonical_sha256
from hlt_classification.luka_sixclass_balanced_oscar.reporting import evaluate_probabilities,rejection
from . import contracts as c

PROTOCOL = dict(prediction_dtype="float32",arithmetic_dtype="float64",macro_auc="six_softmax_OVR",
    score="p_signal_over_p_signal_plus_p_QCD_zero_denominator_returns_zero",
    threshold="descending_signal_ceil_efficiency_N_minus_one",ties="inclusive",
    zero_passing_QCD="null_rejection_with_one_event_resolution",pt_edges=list(range(600,2601,200)))
PROTOCOL_HASH = canonical_sha256(PROTOCOL)


def evaluate(labels, probabilities, *, pt=None):
    y,p = np.asarray(labels),np.asarray(probabilities)
    if p.dtype != np.float32: raise ValueError("Scientific predictions must be stored FP32 before metric arithmetic")
    primary = evaluate_probabilities(y,p)
    def tails(mask):
        z,q = y[mask],p[mask]
        complete = set(np.unique(z)) == set(range(6))
        return dict(summary=evaluate_probabilities(z,q) if complete else dict(status="missing_class",rows=len(z)),
                    R50=rejection(z,q,.5),R30=rejection(z,q,.3))
    result = dict(primary=primary,R50=rejection(y,p,.5),R30=rejection(y,p,.3),
        protocol_hash=PROTOCOL_HASH,zero_denominators={c.CLASS_NAMES[k]:int(np.count_nonzero(p[:,k]+p[:,0] == 0)) for k in range(1,6)})
    if pt is not None:
        pt = np.asarray(pt)
        if pt.shape != y.shape or not np.isfinite(pt).all() or np.any((pt < 600)|(pt >= 2600)):
            raise ValueError("Primary validation must have the authenticated in-range pT metadata")
        result["pt_bins"] = {f"{low}_{low+200}":tails((pt >= low)&(pt < low+200)) for low in range(600,2600,200)}
    return result


def selection_key(measured, update):
    primary = measured["primary"]
    auc,ce,logr = (primary[k] for k in ("macro_ovr_auc","cross_entropy","macro_mean_log_qcd_rejection_at_50pct_signal"))
    if type(update) is not int or update < 1 or not math.isfinite(auc) or not math.isfinite(ce) or (logr is not None and not math.isfinite(logr)):
        raise ValueError("Invalid checkpoint selection quantities")
    # This sentinel is internal comparison state, never a serialized measurement.
    return -auc,ce,-logr if logr is not None else float("inf"),update


def recovery(value, baseline, offline):
    if any(x is None for x in (value,baseline,offline)):
        return dict(status="unresolved_missing_or_censored_metric",percent=None)
    if not all(math.isfinite(x) for x in (value,baseline,offline)):
        raise ValueError("Nonfinite recovery quantity")
    gap = offline-baseline
    if gap <= 0: return dict(status="unresolved_nonpositive_reference_gap",percent=None,gap=gap)
    return dict(status="measured",percent=100*(value-baseline)/gap,gap=gap)
