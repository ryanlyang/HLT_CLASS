"""Native EMA arithmetic, restart safety and genuinely measured resource costs."""
from copy import deepcopy

import pytest

from hlt_classification.run2_campaign import contracts as c, ema, oscar


@pytest.mark.parametrize("device",["cpu","cuda"])
def test_native_average_preserves_rng_raw_buffers_and_modes_and_copies_counters(device):
    torch=pytest.importorskip("torch")
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    native=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.BatchNorm1d(2)).to(device).train()
    native.register_buffer("_counter",torch.tensor([0],device=device),persistent=False)
    torch.manual_seed(51);before=torch.get_rng_state().clone()
    average=ema.Average(native)
    assert torch.equal(torch.get_rng_state(),before) and native.training and not average.model.training
    assert [p.requires_grad for p in average.model.parameters()]==[p.requires_grad for p in native.parameters()]
    assert all(p.grad is None for p in average.model.parameters())
    with torch.no_grad():
        native[0].weight.fill_(2);native[1].running_mean.fill_(3);native._counter.fill_(5)
    average.update(native)
    torch.testing.assert_close(average.model[0].weight,torch.full_like(native[0].weight,2))
    with torch.no_grad():
        native[0].weight.fill_(4);native[1].running_mean.fill_(7);native._counter.fill_(8)
    original={k:v.clone() for k,v in native.state_dict().items()}
    average.update(native)
    torch.testing.assert_close(average.model[0].weight,torch.full_like(native[0].weight,2.002))
    torch.testing.assert_close(average.model[1].running_mean,torch.full_like(native[1].running_mean,3.004))
    assert average.model._counter.item()==8 and average.updates==2
    assert torch.equal(torch.get_rng_state(),before) and native.training
    assert all(torch.equal(v,original[k]) for k,v in native.state_dict().items())
    snapshot=average.state()
    again=ema.Average(native);again.restore(snapshot,2)
    assert all(torch.equal(v,again.state()["tensors"][k]) for k,v in snapshot["tensors"].items())
    bad=deepcopy(snapshot);bad["updates"]=1
    with pytest.raises(ValueError,match="continuation"):
        again.restore(bad,2)
    bad=deepcopy(snapshot);bad["tensors"]["0.weight"][0,0]=float("nan")
    with pytest.raises(ValueError,match="Invalid native EMA"):
        again.restore(bad,2)


def test_versioned_observation_policy_does_not_change_recipe_or_old_raw_specs():
    assert not ema.enabled(dict(recipe=c.recipe("full")))
    assert ema.enabled(dict(ema=ema.policy()))
    assert ema.policy()["contract"]==c.PREFIX+"EMA_POLICY/v1"
    assert ema.policy()["teacher_readout"]=="raw"
    bad=ema.policy();bad["decay"]=.9
    with pytest.raises(ValueError,match="policy"):
        ema.enabled(dict(ema=bad))


def test_resource_qualification_accounts_for_ema_checkpoints_and_rejects_missing_evidence():
    from test_run2_campaign_oscar import measurement_fixture
    spec,cache,fits=measurement_fixture()
    spec["ema"]=ema.policy()
    for fit in fits.values():
        fit.update(epoch_checkpoint_bytes=2**30,native_checkpoint_bytes=1024,validation_prediction_bytes=1024)
        fit["ema"]=dict(policy=ema.policy(),native_replay_exact=True,checkpoint=dict(bytes=1024),predictions=dict(bytes=1024))
    measured=oscar.measurements(spec,cache,fits,48*2**30)
    assert measured["required_home_gib"]>=127
    fits["OFFLINE"]["ema"]["native_replay_exact"]=False
    with pytest.raises(ValueError,match="EMA miniature"):
        oscar.measurements(spec,cache,fits,48*2**30)
