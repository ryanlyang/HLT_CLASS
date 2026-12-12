from copy import deepcopy
import numpy as np
import pytest
import torch

from hlt_classification.cms2jc2_response.bridge import Particles
from hlt_classification.luka_target_diversity_600k_hydra import (
    inputs,trees,teacher_models as tm,native,losses,registry,
)
from hlt_classification.luka_target_diversity_600k_hydra.students import Student
from hlt_classification.luka_target_diversity_600k_hydra.initialization import state_hash,optimizer_groups


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads(); torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def particles(n=5,seed=1):
    rng=np.random.default_rng(seed)
    xyz=rng.normal(size=(n,3))*20
    p4=np.column_stack((xyz,np.sqrt((xyz*xyz).sum(-1)+.1)))
    return Particles(p4,np.zeros(n,np.float64),np.ones(n,np.int8),np.zeros((n,4)),np.zeros((n,4),bool),tuple(map(str,range(n))))


def physical_batch(name,ps):
    return inputs.teacher_batch(ps,name,tree_values=[trees.cluster(p.p4) for p in ps],tree_moments=(np.zeros(5),np.ones(5)))


@pytest.mark.parametrize("name",[f"T{i:02d}" for i in range(1,12)])
def test_all_physical_teachers_connected_exports_padding_reload(name):
    batch=physical_batch(name,[particles(1),particles(4,2),particles(7,3)])
    net=tm.physical(name).eval()
    logits,emb=net(batch)
    assert logits.shape==(3,6)
    assert list(emb)==[s for s,_ in registry.slots(name)]
    gradients=torch.autograd.grad(logits.square().mean(),tuple(emb.values()),retain_graph=True)
    assert all(g is not None and torch.isfinite(g).all() and g.abs().sum()>0 for g in gradients)
    logits.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
    clone=tm.physical(name).eval(); clone.load_state_dict(net.state_dict(),strict=True)
    torch.testing.assert_close(logits,clone(batch)[0],rtol=0,atol=0)


@pytest.mark.parametrize("name",[f"Q{i:02d}" for i in range(1,9)])
def test_query_shapes_shared_encoder_connected_class_path(name):
    net=tm.new(f"teacher_{name}_s10").eval()
    batch=inputs.frontend([particles(2),particles(5,2)])
    logits,exports=tm.forward(net,f"teacher_{name}_s10",batch)
    assert logits.shape==(2,6)
    assert [(k,v.shape[-1]) for k,v in exports.items()]==registry.slots(name)
    grads=torch.autograd.grad(logits.square().mean(),tuple(exports.values()),retain_graph=True)
    assert all(torch.isfinite(g).all() and g.abs().sum()>0 for g in grads)
    value=losses.teacher(name,logits,torch.tensor([0,2])); value.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
    assert len(net.pool.blocks)==2
    assert all(k not in batch for k in ("labels","identities","source_indices"))


def test_native_installed_parity_and_removable_student_graph():
    net=Student("Q10_W10",10).eval()
    batch=inputs.frontend([particles(4),particles(7,2)])
    logits=net(**batch)
    deployed=net.deployed()
    torch.testing.assert_close(logits,deployed(**batch),rtol=0,atol=0)
    direct=native.load_weaver_particle_transformer_class()(**native.config()).eval()
    direct.load_state_dict(deployed.mod.state_dict(),strict=True)
    x1=batch["features"].clone().requires_grad_(); x2=x1.detach().clone().requires_grad_()
    a=deployed(x1,batch["vectors"],batch["mask"])
    b=direct(x2,v=batch["vectors"],mask=batch["mask"])
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    a.square().mean().backward(); b.square().mean().backward()
    torch.testing.assert_close(x1.grad,x2.grad,rtol=0,atol=0)
    for p,q in zip(deployed.mod.parameters(),direct.parameters()):
        assert (p.grad is None)==(q.grad is None)
        if p.grad is not None: torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
    net.zero_grad(set_to_none=True)
    sum(v.square().mean() for v in net.predictions["Q10"].values()).backward()
    assert net.mod.fc[0].weight.grad is None
    assert all(p.grad is None for p in net.mod.cls_blocks.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in net.mod.blocks.parameters())
    assert all(k.startswith("mod.") for k in net.native_state())


@pytest.mark.parametrize("a,b",[("Q01_W10","B06"),("Q10_W10","B07")])
def test_controls_initialization_and_rng(a,b):
    torch.manual_seed(18); before=torch.get_rng_state().clone()
    left,right=Student(a,11),Student(b,11)
    assert torch.equal(before,torch.get_rng_state())
    assert state_hash(left.mod)==state_hash(right.mod)
    left_target=left.definition["groups"][0]["target"]
    right_target=right.definition["groups"][0]["target"]
    assert state_hash(left.predictors[left_target])==state_hash(right.predictors[right_target])
    groups,evidence=optimizer_groups(left)
    assert "mod.cls_token" in evidence[0]["names"]
    if left.auxiliary_pool is not None:
        assert state_hash(left.auxiliary_pool)==state_hash(right.auxiliary_pool)
        torch.testing.assert_close(left.queries,right.queries,rtol=0,atol=0)


def test_paired_teacher_states():
    for a,b in (("T06","T07"),("T02","T03")):
        left,right=tm.physical(a),tm.physical(b)
        assert state_hash(left)==state_hash(right)


def test_single_leaf_empty_graphs_and_efn_collinear_splitting():
    for name in ("T01","T02","T03","T04","T05"):
        net=tm.physical(name).train()
        logits,_=net(physical_batch(name,[particles(1)]))
        logits.sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    p=particles(2)
    q=Particles(np.concatenate((p.p4[:1]*.4,p.p4[:1]*.6,p.p4[1:])),np.zeros(3),np.ones(3,np.int8),np.zeros((3,4)),np.zeros((3,4),bool),("a","b","c"))
    net=tm.physical("T10").eval()
    a=net(physical_batch("T10",[p]))[0]
    b=net(physical_batch("T10",[q]))[0]
    torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)


def test_fusion_six_outputs_nonzero_injections_and_raw_reload():
    net=tm.new("teacher_FUSION_s10").eval()
    with torch.no_grad():
        for injection in net.injections:
            injection.residual_projection.weight.normal_(std=.01)
    batch=inputs.frontend([particles(3),particles(6,2)])
    batch.update({"context_"+k:v for k,v in inputs.frontend([particles(5,3),particles(7,4)]).items()})
    logits,emb=tm.forward(net,"teacher_FUSION_s10",batch)
    assert logits.shape==(2,6) and emb["global"].shape==(2,128)
    logits.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
    assert any(p.grad.abs().sum()>0 for p in net.context_mod.parameters() if p.requires_grad)
    clone=tm.new("teacher_FUSION_s10").eval(); clone.load_state_dict(net.state_dict(),strict=True)
    torch.testing.assert_close(logits,tm.forward(clone,"teacher_FUSION_s10",batch)[0],rtol=0,atol=0)
    optimizer_groups(net)


def test_lorentz_block_covariance_invariance_and_chunk_parity():
    from hlt_classification.luka_target_diversity_600k_hydra.lorentz import Block
    torch.manual_seed(7)
    block=Block().double().eval()
    h=torch.randn(7,128,dtype=torch.float64)
    x=torch.randn(7,4,dtype=torch.float64)*.1
    beta=.3; gamma=1/(1-beta**2)**.5
    transform=torch.tensor([[gamma,-gamma*beta,0,0],[-gamma*beta,gamma,0,0],[0,0,1,0],[0,0,0,1]],dtype=torch.float64)
    h1,x1=block(h,x,chunk=2)
    h2,x2=block(h,x,chunk=7)
    torch.testing.assert_close(h1,h2,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(x1,x2,rtol=1e-12,atol=1e-12)
    hb,xb=block(h,x@transform.T,chunk=2)
    torch.testing.assert_close(h1,hb,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(x1@transform.T,xb,rtol=1e-12,atol=1e-12)


def test_lorentz_checkpoint_chunks_preserve_full_gradients_and_single_leaf():
    from hlt_classification.luka_target_diversity_600k_hydra.lorentz import Block
    left=Block().double().train(); right=deepcopy(left)
    right.checkpoint_chunks=False
    h=torch.randn(9,128,dtype=torch.float64); x=torch.randn(9,4,dtype=torch.float64)*.1
    outputs=[]
    for block in (left,right):
        hi=h.clone().requires_grad_(); xi=x.clone().requires_grad_()
        u,v=block(hi,xi,chunk=3)
        (u.square().mean()+v.square().mean()).backward()
        outputs.append((u.detach(),v.detach(),hi.grad,xi.grad))
    for a,b in zip(*outputs): torch.testing.assert_close(a,b,rtol=0,atol=0)
    for a,b in zip(left.parameters(),right.parameters()): torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=0)
    model=tm.physical("T11").train()
    logits,_=model(physical_batch("T11",[particles(1)])); logits.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)


@pytest.mark.parametrize("name",["T02","T04","T06","T07","T09","T10","T11"])
def test_physical_teacher_permutation_invariance(name):
    p=particles(7,3)
    q=p.take([2,6,1,3,5,0,4])
    net=tm.physical(name).eval()
    left=net(physical_batch(name,[p]))
    right=net(physical_batch(name,[q]))
    torch.testing.assert_close(left[0],right[0],rtol=2e-5,atol=2e-6)
    for slot in left[1]: torch.testing.assert_close(left[1][slot],right[1][slot],rtol=2e-5,atol=2e-6)
