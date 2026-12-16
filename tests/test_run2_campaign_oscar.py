"""Offline scheduler journal, source/qualification guards and resource projections."""
from types import SimpleNamespace
import numpy as np
import pytest

from hlt_classification.run2_campaign import contracts as c, oscar


def test_twenty_chunks_serialized_and_native_teacher_graph_unchanged():
    graph=oscar.dependencies("full")
    assert len(graph)==21 and graph["M0HLT_e05"]==["prepare"]
    assert graph["OFFLINE_e05"]==["M0HLT_e20"] and graph["DE050_e05"]==["CONCAT_e20"]
    assert graph["DE000_e05"]==["DE050_e20"]
    previous="prepare"
    for stage in c.STAGES:
        for epoch in (5,10,15,20):
            task=f"{stage}_e{epoch:02d}"
            assert graph[task]==[previous] and oscar.decode_task(task)==(stage,epoch)
            previous=task
    with pytest.raises(ValueError):
        oscar.decode_task("DE000_e99")


def measurement_fixture():
    mini=c.recipe("mini")
    rows=[]
    for role in ("train","validation"):
        counts=mini["quotas"][role]
        rows.append(dict(role=role,counts=counts,
                         view_class_bytes={view:[n*1000 for n in counts] for view in c.LAYOUTS}))
    cache=dict(shards=[dict(roles=rows,builder_seconds=2.)],bytes=1_000_000,seconds=5.)
    fits={k:dict(native_replay_exact=True,gpu="NVIDIA L40S",gpu_reserved_bytes=2**30,
                 train_seconds=1.,validation_seconds=.1,selected_replay_seconds=.1,export_seconds=.1,
                 validation=dict(accuracy=0.)) for k in c.STAGES}
    spec=c.record("SPEC",{},recipe=mini)
    return spec,cache,fits


def test_resources_include_full_teacher_banks_and_never_gate_on_quality():
    spec,cache,fits=measurement_fixture()
    result=oscar.measurements(spec,cache,fits,48*2**30)
    assert result["gpu_reserved_bytes"]["DE000"]>result["gpu_reserved_bytes"]["M0HLT"]+8*2**30
    assert result["required_scratch_gib"]>20 and result["required_home_gib"]==8
    assert all(v>0 for v in result["chunk_seconds"].values())
    fits["CONCAT"]["train_seconds"]=100000
    with pytest.raises(ValueError,match="Review miniature resources"):
        oscar.measurements(spec,cache,fits,48*2**30)
    fits["CONCAT"]["train_seconds"]=1
    with pytest.raises(ValueError,match="Review miniature resources"):
        oscar.measurements(spec,cache,fits,8*2**30)
    fits["M0HLT"]["native_replay_exact"]=False
    with pytest.raises(ValueError,match="native replay"):
        oscar.measurements(spec,cache,fits,48*2**30)


@pytest.mark.parametrize("mode",["mini","full"])
def test_review_execute_exactly_once_bound_resources_and_dependencies(tmp_path,monkeypatch,mode):
    monkeypatch.setenv("USER","rlyang")
    monkeypatch.setattr(oscar,"BASE",tmp_path)
    monkeypatch.setattr(oscar,"SCRATCH",tmp_path)
    monkeypatch.setattr(oscar.shutil,"disk_usage",lambda _:SimpleNamespace(free=1000*2**30))
    monkeypatch.setattr(oscar.data,"foundation",lambda p:dict(content_hash=c.MEMBERSHIP))
    calls=[]
    def command(args):
        if args[0]=="scontrol":
            return "ClusterName = slurmctld"
        calls.append(args)
        return "estimate" if "--test-only" in args else str(100+len(calls))
    monkeypatch.setattr(oscar,"_run",command)
    root=tmp_path/"checkpoints"/mode
    parents=dict(membership=c.MEMBERSHIP)
    proof=None
    if mode=="full":
        proof=dict(content_hash="qualification",resources=dict(required_home_gib=8,required_scratch_gib=100))
        parents["qualification"]="qualification"
    spec=c.record("SPEC",parents,root=str(root),cache=str(tmp_path/"cache"/mode),
                  foundation=str(tmp_path/"foundation"),source=dict(project="/project"),recipe=c.recipe(mode),
                  dependencies=oscar.dependencies(mode),resource_proof=proof)
    with pytest.raises(ValueError,match="GiB"):
        oscar.submit(spec,0,0,1)
    oscar.submit(spec,10,200,1)
    assert len(calls)==len(spec["dependencies"]) and all("--test-only" in cmd for cmd in calls)
    for cmd in calls:
        task=cmd[-2]
        assert ("--gres=gpu:l40s:1" in cmd)==(task!="prepare")
        assert "--time=24:00:00" in cmd or task=="miniature"
        assert "--mem=32000M" in cmd if task=="prepare" else "--mem="+("64000M" if mode=="mini" else "192000M") in cmd
    with pytest.raises(PermissionError):
        oscar.submit(spec,10,200,1,"0"*64)
    plan=c.read(root/"submit_1/plan.json","PLAN")
    calls.clear()
    oscar.submit(spec,10,200,1,plan["content_hash"])
    assert all("--test-only" not in cmd for cmd in calls)
    jobs=c.read(root/"submit_1/ledger.json","LEDGER")["jobs"]
    for cmd in calls:
        task=cmd[-2]
        oscar._accepted(spec,task,1,jobs[task])
        dep=spec["dependencies"][task]
        if dep:
            assert "--dependency=afterok:"+":".join(jobs[k] for k in dep) in cmd
    with pytest.raises(ValueError,match="submitted"):
        oscar.submit(spec,10,200,1,plan["content_hash"])


def test_source_requires_clean_exact_pushed_implementation(tmp_path,monkeypatch):
    project=tmp_path/"source";project.mkdir()
    for name in oscar.REQUIRED:
        p=project/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text("fixture")
    monkeypatch.setattr(oscar,"PROJECT",project)
    dirty=[False]
    def git(args):
        if args[-1]=="HEAD":return "a"*40
        if args[-1]=="HEAD^{tree}":return "b"*40
        if "status" in args:return " M changed" if dirty[0] else ""
        if "ls-files" in args:return "\n".join(oscar.REQUIRED)
        if "merge-base" in args:return ""
        raise AssertionError(args)
    monkeypatch.setattr(oscar,"_run",git)
    assert oscar.source("a"*40)["commit"]=="a"*40
    dirty[0]=True
    with pytest.raises(ValueError,match="clean checkout"):
        oscar.source("a"*40)
    dirty[0]=False
    with pytest.raises(ValueError,match="clean checkout"):
        oscar.source("c"*40)


def test_full_phase_cannot_register_without_real_miniature(tmp_path,monkeypatch):
    monkeypatch.setattr(oscar,"BASE",tmp_path)
    monkeypatch.setattr(oscar,"SCRATCH",tmp_path)
    monkeypatch.setattr(oscar,"FOUNDATION",tmp_path/"foundation")
    monkeypatch.setattr(oscar,"source",lambda commit:dict(commit=commit))
    monkeypatch.setattr(oscar,"environment",lambda:dict(runtime="fixture"))
    monkeypatch.setattr(oscar.frozen,"verify",lambda p:dict(content_hash=c.MEMBERSHIP,execution=dict(path="spec")))
    monkeypatch.setattr(oscar.frozen,"read",lambda *args:dict(raw="/raw"))
    with pytest.raises(FileNotFoundError):
        oscar.specification("a"*40,"full","r1")


def test_wrong_site_and_missing_qualification_never_submit(tmp_path,monkeypatch):
    monkeypatch.setenv("USER","someone_else")
    spec=c.record("SPEC",{},recipe=c.recipe("mini"),dependencies=oscar.dependencies("mini"))
    with pytest.raises(PermissionError,match="registered Oscar"):
        oscar.submit(spec,100,100,1)
    with pytest.raises(PermissionError,match="miniature"):
        oscar.storage_requirements(dict(recipe=c.recipe("full"),resource_proof=None))
