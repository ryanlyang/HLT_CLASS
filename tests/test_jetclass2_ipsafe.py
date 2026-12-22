"""Public 500k IPSafe launch, transient data and early reporting invariants."""
from pathlib import Path
from zipfile import ZipFile

import pytest

from hlt_classification.jetclass2_six import (
    contracts as c, controller, design as cfg, inputs, ipsafe, release, report,
    revision, training, views,
)


def mock(layout):
    return c.record("SPEC",dict(source="local"),layout=layout,design=cfg.design(layout),
                    membership={"quotas":{"train":[379042,19934,20005,19978,40546,20495]}})


@pytest.mark.parametrize("layout,n", [("ipsafemini",6),("ipsafe",5)])
def test_design(tmp_path,layout,n):
    spec=mock(layout)
    assert spec["schema_version"]==4
    assert controller.token_for(layout)==cfg.IP_AUTH!=revision.AUTH
    assert controller.token_for("soft3")!=cfg.IP_AUTH
    graph=controller.graph(tmp_path,tmp_path,spec)
    assert len(graph)==n
    assert list(graph)[-1]=="summary"
    assert graph["summary"]["parents"]==list(cfg.IP_CUTS)
    assert ("OFFLINE" in graph)==cfg.is_mini(layout)
    assert [k for k in graph if "test" in k]==[]
    for v in cfg.IP_CUTS:
        assert graph[v]["parents"]==(["OFFLINE"] if n==6 else ["prepare"])
        assert "--gres=gpu:geforce_gtx_1080_ti:4" in graph[v]["args"]
        assert "--job-name=jcIP_"+v in graph[v]["args"]
        assert views.owner(spec,v,"hlt")==views.owner(spec,v,"half")==v
        assert cfg.rules(v)==dict(preset="cms-jetclass-ipsafe",
            overrides={"P_EXTRA":int(v[-3:])/1000},ip_steps_mm=None)
        seen={"OFFLINE"}
        for stage in spec["design"]["fit_order"]:
            assert set(cfg.TEACHERS[stage])<=seen
            seen.add(stage)
            assert training.recipe(spec,stage)["batch"]==512
        assert seen==set(cfg.TEACHERS)
    assert spec["design"]["fit_order"][0]=="M0HLT"
    assert spec["design"]["pt_sampling"] is None and spec["design"]["equal_class_train"]


def test_offline_and_local_paths(tmp_path):
    root=tmp_path/"run"
    local=tmp_path/"private"
    spec=mock("ipsafe")
    for v in cfg.IP_CUTS:
        assert views.payload_folder(root,None,"offline",spec,local)==revision.ROOT/"offline"
        assert views.payload_folder(root,v,"half",spec,local)==local/v/"half"
        assert inputs.bank_folder(root,spec,v,"OFFLINE",local)==revision.ROOT/"fits/OFFLINE"
        assert inputs.bank_folder(root,spec,v,"CONCAT",local)==local/"fits"/(v+"_CONCAT")
        assert inputs.folder(root,v,"CONCAT",spec)==root/"fits"/(v+"_CONCAT")
        for stage in ("M0HLT","DirectKD","DE000"):
            assert inputs.INPUTS[stage]==("hlt",)
    assert [name for _,_,name in report.summary_views(root,spec)]==list(cfg.IP_CUTS)
    with pytest.raises(ValueError):
        views.payload_folder(root,"SoftW","hlt",mock("soft3"),local)


def test_layout_measurements():
    rows={}
    for view in cfg.IP_CUTS:
        for name in cfg.TEACHERS:
            rows[cfg.task(view,name)]=dict(stage=name,train=1.,validation=.1,export=.1,
                                           epochs=2,peak=9,total=11,card="1080",tokens=200)
    assert len(controller.resources(dict(resources=rows),5*2**30,"ipsafemini"))==16
    with pytest.raises(ValueError,match="Insufficient|Need"):
        controller.resources(dict(resources=rows),2**30,"ipsafemini")
    rows["IPSafe969_DE000"]["train"]=200
    with pytest.raises(ValueError,match="wall time"):
        controller.resources(dict(resources=rows),5*2**30,"ipsafemini")


def test_per_view_lifecycle(tmp_path,monkeypatch):
    events=[]
    spec=mock("ipsafe")
    def prepare(root,run,bundle,project,view,kind,workers,local):
        assert local.is_dir()
        events.append(kind)
        return {"summary":{}}
    monkeypatch.setattr(views,"prepare",prepare)
    monkeypatch.setattr(ipsafe,"local_parent",lambda mini:tmp_path)
    monkeypatch.setattr(ipsafe,"baseline",lambda *args:events.append("report baseline"))
    monkeypatch.setattr(training,"fit",lambda *args:events.append(args[3]))
    monkeypatch.setattr(report,"compare",lambda *args:events.append("report"))
    ipsafe.ladder(tmp_path,tmp_path,tmp_path,spec,"IPSafe955","1080")
    assert events==["hlt","M0HLT","report baseline","DirectKD","CONCAT","half","DE050","DE000","report"]
    assert not list(tmp_path.iterdir())
    assert ipsafe.ratio(None,33)=="n/a" and ipsafe.ratio(150,200)=="0.7500"


def test_controller_binds_the_ipsafe_miniature(tmp_path,monkeypatch):
    import sys
    sha=c.digest(b"")
    project=tmp_path/("source_"+sha[:16])
    project.mkdir()
    (project/"SHA256SUMS").write_bytes(b"")
    (tmp_path/"runs").mkdir()
    monkeypatch.setattr(controller,"BASE",tmp_path)
    monkeypatch.setattr(sys,"argv",["queue","qualify",sha,"--layout","ipsafe"])
    monkeypatch.setattr(controller,"command",lambda *args:"")
    monkeypatch.setattr(c,"specification",lambda project,layout,source:mock(layout))
    monkeypatch.setattr(controller,"submit",lambda *args:None)
    seen=[]
    monkeypatch.setattr(controller,"qualify",lambda project,out,source,mini:seen.append(mini["layout"]))
    controller.main(project)
    assert seen==["ipsafemini"]


def test_bad_recipe(tmp_path):
    (tmp_path/"make_trigger_view.py").write_bytes(b"raise AssertionError")
    (tmp_path/"trigger_track_model.npz").write_bytes(b"")
    with pytest.raises(ValueError,match="IPSafe"):
        ipsafe.load(tmp_path)


@pytest.mark.skipif(not (release.ROOT/"new_loukas_files/make_trigger_view(1).py").exists() or
                    not (release.ART/"membership.json").exists(),reason="Supplied Hydra assets unavailable")
def test_exact_release(tmp_path):
    archive,key=release.build(ipsafe=True)
    with ZipFile(archive) as z:
        assert c.digest(z.read("SHA256SUMS"))==key
        for name in ["recipe/make_trigger_view.py","recipe/trigger_track_model.npz","membership.json"]:
            z.extract(name,tmp_path)
    script,_=ipsafe.load(tmp_path/"recipe")
    original=script["PRESETS"]["cms-jetclass-ipsafe"]
    assert (original["P_KEEP"],original["P_KEEP_HI"],original["P_EXTRA_HI"],original["IP_REF"])==(.70,.50,.40,.01)
    s=c.specification(tmp_path,"ipsafe",key,"test-qualified")
    prev=c.specification(tmp_path,"preferred",revision.SOURCE,"old")
    assert s["membership"]==prev["membership"] and s["parents"]["offline"]==revision.OFFLINE
    assert s["parents"]["membership"]==cfg.MEMBERSHIP and s["parents"]["original"]==revision.SPEC
    assert s["design"]["counts"]==dict(train=500000,validation=200000)
    assert tuple(s["design"]["recipes"])==tuple(cfg.IP_CUTS)
    assert s["design"]["draws"]==499200 and s["design"]["patience"]==3
    with pytest.raises(ValueError):
        release.build(ipsafe=True,scaled=True)
