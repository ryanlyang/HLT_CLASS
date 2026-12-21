"""Paired views, optimizer invariants, provenance, qualification and submission guards."""
from __future__ import annotations
from copy import deepcopy
import json
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from hlt_classification.jetclass2_six import (
    contracts as c, controller, design as cfg, inputs, membership, report, training as t, views,
)
from hlt_classification.jetclass2_trigger import data as d


def mock_spec(layout):
    return c.record("SPEC",dict(source="local"),layout=layout,design=cfg.design(layout),
                    membership=dict(quotas=dict(train=[379042,19934,20005,19978,40546,20495])))


@pytest.mark.parametrize("layout",cfg.LAYOUTS)
def test_graph(layout,tmp_path):
    spec=mock_spec(layout)
    graph=controller.graph(tmp_path,tmp_path,spec)
    assert len(graph)==(9 if layout=="mini" else 51)
    assert graph["prepare"]["parents"]==[]
    assert graph["OFFLINE"]["parents"]==["prepare"]
    assert all("test" not in key for key in graph)
    for task,item in graph.items():
        assert all(list(graph).index(p)<list(graph).index(task) for p in item["parents"])
        gpu=cfg.plan(layout)[task][0]
        gres=[k for k in item["args"] if k.startswith("--gres")]
        assert gres==([f"--gres=gpu:{cfg.CARDS[gpu][0]}:{cfg.CARDS[gpu][1]}"] if gpu else [])
    if layout=="mini":
        assert {x[0] for x in cfg.plan(layout).values()}=={None,*cfg.CARDS}
        return
    assert sum(bool(v[0]) for v in cfg.plan(layout).values())==31
    for v in cfg.VIEWS:
        assert graph[v+"_DirectKD"]["parents"]==[v+"_views","OFFLINE"]
        assert graph[v+"_DE050"]["parents"]==[v+"_half","OFFLINE",v+"_CONCAT",v+"_M0HLT"]
        assert graph[v+"_DE000"]["parents"]==[v+"_views","OFFLINE",v+"_CONCAT",v+"_DE050"]
    assert len(graph["summary"]["parents"])==6


def test_disjoint_roles_and_common_draws():
    spec=mock_spec("preferred")
    labels=np.repeat(np.arange(6),spec["membership"]["quotas"]["train"])
    sample=SimpleNamespace(labels=labels,ids=np.arange(len(labels)),role="train")
    orders=[]
    for stage in cfg.TEACHERS:
        r=t.recipe(spec,stage)
        assert r["batch"]==512 and r["peak_lr"]==.0003 and r["seed"]==12345
        assert r["epochs"]==(7 if stage in ("CONCAT","DE050") else 15)
        assert r["contrastive"]["pool"]==4096 and r["pt_sampling"] is None
        assert r["loss_class_weights"] is None and r["sampling_replacement"]
        orders.append(t.sampling.order(sample,r,1))
    assert all(np.array_equal(o,orders[0]) for o in orders)
    assert len(orders[0])==512*975
    assert np.bincount(labels[orders[0]]).tolist()==[83200]*6
    assert not np.array_equal(orders[0],t.sampling.order(sample,r,2))
    sample.role="validation"
    with pytest.raises(PermissionError):
        t.sampling.order(sample,r,1)
    assert all(inputs.INPUTS[k]==("hlt",) for k in ("DE000","DirectKD","M0HLT"))
    with pytest.raises(PermissionError):
        views.pv.offline_path(None,dict(role="final_test"))


@pytest.mark.parametrize("stage",("M0HLT","CONCAT","DE000"))
@pytest.mark.parametrize("width",(1,2,4))
def test_groups_and_bn(stage,width,monkeypatch):
    torch.manual_seed(42)
    data=torch.randn(512,4)
    initial=torch.nn.Sequential(torch.nn.BatchNorm1d(4),torch.nn.Linear(4,1))
    ref=deepcopy(initial)
    ref.train()
    for x in data.split(cfg.micro(stage)):
        (ref(x).square().mean()*len(x)/512).backward()
    partial,order,nets=[],[],[]
    monkeypatch.setattr(t.dist,"all_reduce",lambda x:partial.append(x.clone()))
    for rank in range(width):
        net=deepcopy(initial)
        nets.append(net)
        layers,states=t.speed.buffers(net)
        before=torch.cat(states)
        groups=t.groups(stage,rank,width)
        for sl in groups:
            order.extend(range(512)[sl])
            (net(data[sl]).square().mean()/len(groups)).backward()
        t.bench.merge(layers,states,before,rank,width,len(groups))
        assert net[0].num_batches_tracked==ref[0].num_batches_tracked
    assert order==list(range(512))
    torch.testing.assert_close(sum(partial),torch.cat(t.speed.buffers(ref)[1]))
    for i,param in enumerate(ref.parameters()):
        torch.testing.assert_close(sum(list(m.parameters())[i].grad for m in nets)/width,param.grad)


def test_frozen_interventions_and_charged_rounding():
    assert cfg.rules("Direct")==dict(preset="cms-jetclass-direct",overrides={},ip_steps_mm=None)
    assert len({c.canonical(cfg.rules(v)) for v in cfg.VIEWS})==6
    assert cfg.CHANGES["Soft"]==cfg.CHANGES["IP"]==dict(P_KEEP=.55,P_KEEP_HI=.35)
    assert cfg.CHANGES["Combined"]=={**cfg.CHANGES["Crowd"],**cfg.CHANGES["Cells"]}
    values=np.zeros((2,14),np.float32)
    values[:,0]=values[:,3]=1
    values[0,4]=values[0,5]=values[1,6]=1
    values[:,10:]=[.063,.02,-.153,0.]
    out=views.ip_grid(values,cfg.IP)
    np.testing.assert_array_equal(values[1],out[1])
    np.testing.assert_allclose(out[0,10:],[.08,np.hypot(.02,.04/np.sqrt(12)),-.2,0.])
    assert not np.shares_memory(out,values)
    with pytest.raises(KeyError):
        cfg.rules("Matched")


def test_independent_ema_and_patience():
    def epoch(i,x,y):
        return dict(epoch=i,raw=dict(macro_ovr_auc=x,cross_entropy=1.),
                    ema=dict(macro_ovr_auc=y,cross_entropy=2.))
    rows=[epoch(i+1,x,i/10) for i,x in enumerate((.5,.6,.59,.58,.57))]
    assert not inputs.stopped(rows[:4]) and inputs.stopped(rows)
    assert inputs.best(rows,"raw")["epoch"]==2 and inputs.best(rows,"ema")["epoch"]==5
    model=torch.nn.BatchNorm1d(5)
    ema=deepcopy(model)
    with torch.no_grad():
        model.weight.fill_(2)
        model.running_mean.fill_(3)
        model.num_batches_tracked.add_(1)
    t.average(ema,model)
    torch.testing.assert_close(ema.weight,torch.full_like(ema.weight,1.001))
    assert torch.equal(ema.running_mean,model.running_mean)
    assert ema.num_batches_tracked==1 and model.weight[0]==2


def test_reports_handle_sparse_regions():
    labels=np.repeat(np.arange(6),10)
    z=np.zeros((60,6))
    scores={name:z.copy() for name in cfg.TEACHERS}
    result=report.regions(labels,np.full(60,300.),scores)
    assert result["500-1000"]["unresolved"]
    row=result["inclusive"]["comparison"]["R50/X_bb"]
    assert row["recovery_pct"]["DE000"] is None and row["passing"]==[10]*4
    assert report.reporting.recovery(1,2,3)==-100
    assert report.reporting.recovery(4,2,3)==200


def test_membership_mask_and_split_fail_closed(monkeypatch):
    monkeypatch.setattr(cfg,"SIZE",dict(train=12,validation=12))
    a=[dict(counts=[5]*6,source={"role":role}) for role in d.ROLES]
    orig={"files":a}
    monkeypatch.setattr(membership.src,"unpack",lambda row:np.arange(30))
    indices=membership.choose(orig)
    rows=[membership.encode(indices[i],np.arange(12)%6,role,i) for i,role in enumerate(d.ROLES)]
    m=dict(seed=cfg.SEED,full=membership.summary(rows),parents=dict(bundle=cfg.BUNDLE),final_test_accessed=False)
    assert membership.validate(m,orig,False)==m["full"]
    rows[0]["role"]="final_test"
    with pytest.raises(ValueError):
        membership.validate(m,orig,False)


def test_immutable_and_bound(tmp_path):
    path=tmp_path/"a.json"
    obj=c.publish(path,"VIEW",{"spec":"x"},job="2")
    assert d.read(path,cfg.PREFIX+"VIEW/v1")==obj
    with pytest.raises(FileExistsError):
        c.publish(path,"VIEW",{},job="3")
    path.write_text(json.dumps(dict(obj,job="1")))
    with pytest.raises(ValueError):
        c.read_record(path,"VIEW")
    spec=mock_spec("preferred")
    c.publish(tmp_path/"jobs/OFFLINE.json","JOB",dict(spec="other"),job="3",task="OFFLINE")
    with pytest.raises(ValueError):
        c.job_for(tmp_path,spec,"OFFLINE")


def test_dry_run_no_submit_and_no_retry(tmp_path,monkeypatch):
    calls=[]
    def fake(args,**kw):
        calls.append(args)
        return SimpleNamespace(stdout=str(len(calls)),returncode=0)
    monkeypatch.setattr(controller.subprocess,"run",fake)
    full=mock_spec("preferred")
    controller.dry(tmp_path,tmp_path,full)
    assert len(calls)==51 and all(tuple(a[:2])==("sbatch","--test-only") for a in calls)
    with pytest.raises(FileNotFoundError):
        controller.submit(tmp_path,tmp_path,full)
    assert len(calls)==51
    mini=mock_spec("mini")
    c.atomic(tmp_path/"spec.json",c.canonical(mini))
    jobs=controller.submit(tmp_path,tmp_path,mini)
    assert len(jobs)==9 and len(calls)==60
    assert "--dependency=afterok:"+jobs["OFFLINE"] in calls[-2]
    with pytest.raises(FileExistsError):
        controller.submit(tmp_path,tmp_path,mini)
    assert len(calls)==60


def test_in_memory_full_submission_dag(tmp_path,monkeypatch):
    """Dummy Slurm only. Verify dependency expansion and the qualification lock."""
    calls=[]
    def fake(args,**kw):
        calls.append(list(args))
        return SimpleNamespace(stdout=str(100+len(calls)),returncode=0)
    monkeypatch.setattr(controller.subprocess,"run",fake)
    layout="preferred"
    root=tmp_path/layout
    full=mock_spec(layout)
    c.atomic(root/"spec.json",c.canonical(full))
    dry=controller.dry(tmp_path,root,full)
    accepted=c.publish(tmp_path/"qualified.json","QUALIFIED",dict(source="local",summary="ok"),dry={layout:dry})
    path=root/"authorization.json"
    c.publish(path,"AUTH",dict(spec=full["content_hash"],qualified=accepted["content_hash"]),
              token=controller.AUTH,pushed_commit="a"*40)
    with pytest.raises((KeyError,ValueError)):
        controller.submit(tmp_path,root,full)
    assert len(calls)==51
    root=tmp_path/"valid"/layout
    full=c.record("SPEC",dict(source="local",qualification="ok"),layout=layout,design=cfg.design(layout))
    c.atomic(root/"spec.json",c.canonical(full))
    accepted=c.publish(root.parent/"qualified.json","QUALIFIED",dict(source="local",summary="ok"),
                       dry={layout:controller.dry(tmp_path,root,full)})
    c.publish(root/"authorization.json","AUTH",dict(spec=full["content_hash"],qualified=accepted["content_hash"]),
              token=controller.AUTH,pushed_commit="a"*40)
    jobs=controller.submit(tmp_path,root,full)
    assert len(calls)==153 and len(jobs)==51
    for cmd,(task,(card,parents)) in zip(calls[102:],cfg.plan(layout).items(),strict=True):
        assert cmd[:2]==["sbatch","--parsable"] and cmd[-3]==task
        if parents:
            assert cmd[2]=="--dependency=afterok:"+":".join(jobs[p] for p in parents)
            assert cmd[3]=="--kill-on-invalid-dep=yes"
        assert c.job_for(root,full,task)==jobs[task]


def test_resource_evidence():
    stages={"OFFLINE":("a6000","OFFLINE")}
    for view,card in zip(cfg.VIEWS,cfg.LAYOUTS["mini"],strict=True):
        stages.update({cfg.task(view,s):(card,s) for s in cfg.STAGES})
    stats={k:dict(stage=stage,card=card,peak=9,total=10,epochs=2,train=1,validation=1,
                  export=1,tokens=33) for k,(card,stage) in stages.items()}
    assert len(controller.resources(dict(resources=stats),30*2**30))==31
    with pytest.raises(ValueError):
        controller.resources(dict(resources=stats),10*2**30)
    stats["IP_DE000"]["epochs"]=1
    with pytest.raises(ValueError):
        controller.resources(dict(resources=stats),30*2**30)


def test_ema_checkpoint_selected_independently_with_ties():
    def example(epoch,raw_ce,ema_ce):
        return dict(epoch=epoch,raw=dict(macro_ovr_auc=.8,cross_entropy=raw_ce),
                    ema=dict(macro_ovr_auc=.7,cross_entropy=ema_ce))
    rows=[example(1,.9,.8),example(2,.7,.9),example(3,.7,.8)]
    assert inputs.best(rows,"raw")["epoch"]==2
    assert inputs.best(rows,"ema")["epoch"]==1
