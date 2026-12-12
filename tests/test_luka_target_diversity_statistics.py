import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from hlt_classification.luka_target_diversity_600k_hydra import statistics as s,reporting


def fixture():
    y=np.repeat(np.arange(6),24)
    rng=np.random.default_rng(93)
    raw=rng.uniform(.1,1,(len(y),6))
    raw[np.arange(len(y)),y]+=.3
    p=(raw/raw.sum(1,keepdims=True)).astype(np.float32)
    return y,p


def test_tied_auc_influence_matches_explicit_weight_perturbations():
    y,p=fixture(); p=np.round(p*12)/12; p=(p/p.sum(1,keepdims=True)).astype(np.float32)
    value,ifv=s.influence(y,p,"macro_ovr_auc")
    q=p.astype(np.float64); q/=q.sum(1,keepdims=True)
    assert value==pytest.approx(roc_auc_score(y,q,multi_class="ovr",average="macro"))
    for row in (0,35,66,110):
        peer=np.flatnonzero(y==y[row])[-1]
        eps=1e-5; weights=np.ones(len(y)); weights[row]+=eps; weights[peer]-=eps
        changed=roc_auc_score(y,q,sample_weight=weights,multi_class="ovr",average="macro")
        assert (changed-value)/eps==pytest.approx((ifv[row]-ifv[peer])/len(y),abs=1e-9)


def test_paired_covariance_identical_models_and_unresolved_bootstrap(tmp_path):
    y,p=fixture()
    measured=s.delta_interval(y,p,p,p,"accuracy")
    assert measured["delta"]["estimate"]==0 and measured["delta"]["standard_error"]==pytest.approx(0,abs=1e-12)
    assert measured["recovery"]["percent"] is None
    receipt=s.rejection_bootstrap(y,p,p,p,parents={},technical=True,replicates=8)
    assert all(x["interval95"] is None and x["invalid_replicates"]==8 for x in receipt["intervals"].values())
    again=s.rejection_bootstrap(y,p,p,p,parents={},technical=True,replicates=8)
    assert receipt["indices_sha256"]==again["indices_sha256"]
    assert len(reporting.results(tmp_path)["rows"])==122
    assert not list(tmp_path.iterdir())
