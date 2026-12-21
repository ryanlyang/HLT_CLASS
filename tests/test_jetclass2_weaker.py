"""Four weaker replacements use the original validation sample and OFFLINE control."""
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from hlt_classification.jetclass2_six import (
    contracts as c, controller as ctl, design as cfg, inputs, report, revision as w,
    training, views,
)

ART=Path(__file__).resolve().parents[1]/"artifacts"
SNAP=ART/"jc2_six_v1"
BUNDLE=ART/"jetclass2_public_v1/bundle"


def spec(layout):
    return c.record("SPEC",dict(source="mock",qualification="ok"),
                    layout=layout,design=cfg.design(layout),membership={"quotas":{}})


@pytest.mark.parametrize("layout,n,gpu",[("weakmini",7,5),("weaker",34,20)])
def test_replacement_graph(layout,n,gpu,tmp_path):
    s=spec(layout)
    assert s["schema_version"]==2 and s["contract"].endswith("SPEC/v2")
    assert spec("preferred")["schema_version"]==1
    plan=cfg.plan(layout)
    assert len(plan)==n and sum(bool(card) for card,_ in plan.values())==gpu
    assert not any(x.startswith(("Crowd","Combined")) for x in plan)
    graph=ctl.graph(tmp_path,tmp_path,s)
    assert all("--job-name=jcW_"+name in task["args"] for name,task in graph.items())
    if layout=="weakmini":
        assert graph["summary"]["parents"]==list(cfg.WEAK)
        return
    assert "OFFLINE" not in graph
    assert list(s["design"]["recipes"])==sorted(cfg.WEAK)
    for v,card in zip(cfg.WEAK,("pro6000","a6000","2080","2080"),strict=True):
        assert all(plan[v+"_"+k][0]==card for k in cfg.STAGES)
        assert graph[v+"_DirectKD"]["parents"]==[v+"_views"]
        assert graph[v+"_DE050"]["parents"]==[v+"_half",v+"_CONCAT",v+"_M0HLT"]
        assert graph[v+"_DE000"]["parents"]==[v+"_views",v+"_CONCAT",v+"_DE050"]
    assert inputs.folder(tmp_path,"IPW","OFFLINE",s)==w.ROOT/"fits/OFFLINE"
    assert views.folder_for(tmp_path,None,"offline",s)==w.ROOT/"offline"
    assert inputs.folder(tmp_path,"IPW","DE050",s)==tmp_path/"fits/IPW_DE050"
    assert views.folder_for(tmp_path,"CellsW","hlt",s)==tmp_path/"CellsW/hlt"
    for stage in cfg.STAGES:
        assert training.recipe(s,stage)==training.recipe(spec("preferred"),stage)


def test_original_design_and_population():
    path=SNAP/("source_"+w.SOURCE[:16]+".zip")
    if not path.is_file():
        pytest.skip("Requires the local v1 campaign archive")
    with ZipFile(path) as z:
        assert c.digest(z.read("SHA256SUMS"))==w.SOURCE
        old={}
        exec(z.read("src/hlt_classification/jetclass2_six/design.py"),old)
        for layout in cfg.LAYOUTS:
            assert cfg.design(layout)==old["design"](layout)
    orig=c.specification(SNAP,"preferred",w.SOURCE,"x")
    revised=c.specification(SNAP,"weaker","new","y")
    assert orig["membership"]==revised["membership"]
    assert revised["parents"]["offline"]==w.OFFLINE
    assert revised["parents"]["original"]==w.SPEC
    assert revised["parents"]["retained"]==cfg.RETAINED
    assert cfg.rules("DirectW")["overrides"]==dict(P_KEEP=.50,P_KEEP_HI=.30)
    assert cfg.rules("IPW")["ip_steps_mm"]==[.02,.05]
    assert cfg.rules("CellsW")["overrides"]==dict(P_KEEP=.45,P_KEEP_HI=.25,CELL_HAD=.1305,CELL_EM=.02625)


def test_receipts_keep_only_retained_controls(tmp_path,monkeypatch):
    calls=[]
    def fake(args,**kwargs):
        if args[0]=="sacct":
            return SimpleNamespace(returncode=0,stdout="370797|jc6_Crowd_report|PENDING|0:0|rlyang\n370821|jc6_Combined_report|PENDING|0:0|rlyang")
        calls.append(args)
        return SimpleNamespace(stdout=str(100+len(calls)),returncode=0)
    monkeypatch.setattr(ctl.subprocess,"run",fake)
    monkeypatch.setattr(w,"original",lambda s:spec("preferred"))
    s=spec("weaker")
    root=tmp_path/"weaker"
    c.atomic(root/"spec.json",c.canonical(s))
    dry=ctl.dry(tmp_path,root,s)
    assert len(calls)==34 and all(a[1]=="--test-only" for a in calls)
    accepted=c.publish(tmp_path/"qualified.json","QUALIFIED",dict(source="mock",summary="ok"),dry={"weaker":dry})
    c.publish(root/"authorization.json","AUTH",dict(qualified=accepted["content_hash"],spec=s["content_hash"]),
              pushed_commit="a"*40,token=w.AUTH)
    jobs=ctl.submit(tmp_path,root,s)
    assert len(jobs)==34 and len(calls)==68
    assert calls[-1][2]=="--dependency=afterok:"+":".join([jobs[v+"_report"] for v in cfg.WEAK]+["370797","370821"])
    assert [v for _,_,v in report.summary_views(root,s)]==[*cfg.WEAK,"Crowd","Combined"]
    with pytest.raises(FileExistsError):
        ctl.submit(tmp_path,root,s)
    assert len(calls)==68


def test_fail_closed_foreign_report(monkeypatch):
    monkeypatch.setattr(w,"original",lambda s:None)
    monkeypatch.setattr(ctl,"command",lambda *a:"370797|jc6_Soft_report|PENDING|0:0|rlyang")
    with pytest.raises(ValueError,match="retained report"):
        w.external_jobs(spec("weaker"),"summary")


def test_measure_each_profile():
    stats={}
    for view in cfg.WEAK:
        for stage in cfg.STAGES:
            stats[cfg.task(view,stage)]=dict(card=cfg.plan("weakmini")[view][0],stage=stage,peak=5,total=11,
                                            tokens=45,train=4,validation=1,epochs=2,export=1)
    stats["OFFLINE"]=dict(stats["SoftW_M0HLT"],stage="OFFLINE")
    assert len(ctl.resources(dict(resources=stats),32*2**30,"weakmini"))==21
    stats["CellsW_M0HLT"]["card"]="a6000"
    with pytest.raises(ValueError):
        ctl.resources(dict(resources=stats),32*2**30,"weakmini")


@pytest.mark.skipif(not (BUNDLE/"manifest.json").exists(),reason="Requires local public development bundle")
def test_weaker_real_miniature():
    m=c.specification(SNAP,"weakmini","local")
    manifest=views.src.registered(BUNDLE,cfg.BUNDLE)
    recipe=views.recipe(SNAP/"recipe")
    total={v:0 for v in (*cfg.WEAK,"Direct","Soft","Cells")}
    for r in m["membership"]["rows"]:
        source=manifest["shards"][r["index"]]
        with np.load(views.pv.offline_path(BUNDLE,source),allow_pickle=False) as f:
            a=dict(f)
        ids=views.d.split_registry.unpack_entries(r["mask"],100000)
        data=views.pv.slice_rows(a,np.searchsorted(a["entries"],ids))
        hidden={k:v for k,v in data.items() if k not in ("labels","entries")}
        results={}
        for view in total:
            y=views.trigger(hidden,recipe,source["flip"],view)
            if view in cfg.WEAK:
                again=views.trigger(data,recipe,source["flip"],view)
                assert all(np.array_equal(y[k],again[k]) for k in y)
                views.verify(dict(y,**{k:data[k] for k in ("entries","labels","pt")}),r)
            results[view]=y
            total[view]+=int(np.count_nonzero(y["values"][4]))
        assert np.array_equal(results["SoftW"]["values"][:10],results["IPW"]["values"][:10])
    assert total["SoftW"]==total["IPW"]==total["CellsW"]>total["DirectW"]>total["Soft"]>total["Direct"]
    print("Miniature charged counts",total)
