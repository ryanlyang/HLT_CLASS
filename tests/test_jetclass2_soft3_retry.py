"""Isolation, scheduler and lineage checks for the retry of 371613."""
from pathlib import Path

import pytest

from hlt_classification.jetclass2_six import (
    contracts as c, controller as ctl, design as cfg, inputs, soft3_retry as retry,
    training, views, worker,
)


def spec(layout="soft3retry"):
    return c.record("SPEC",dict(source="new",membership=cfg.SCALE_MEMBERSHIP,reused=retry.ANCHORS),
                    layout=layout,design=cfg.design(layout),membership={"quotas":{}})


@pytest.mark.parametrize("layout,old",[("soft3retry","soft3"),("soft3retrymini","soft3mini")])
def test_design_matches_original(tmp_path,layout,old):
    current=spec(layout)
    assert current["schema_version"]==5 and spec(old)["schema_version"]==3
    assert ctl.token_for(layout)==cfg.RETRY_AUTH!=ctl.token_for(old)
    assert {k:v for k,v in current["design"].items() if k not in ("graph","layout")}=={
        k:v for k,v in cfg.design(old).items() if k not in ("graph","layout")}
    for stage in cfg.TEACHERS:
        assert training.recipe(current,stage)==training.recipe(spec(old),stage)
    graph=ctl.graph(tmp_path,tmp_path,current)
    if cfg.is_mini(layout):
        assert cfg.plan(layout)==cfg.plan(old)
    else:
        assert list(graph)==["prepare","SoftW_DE050","SoftW_DE000","SoftW_report","summary"]
        for prior,key in zip(graph,list(graph)[1:]):
            assert graph[key]["parents"]==[prior]
    for task,node in graph.items():
        args=node["args"]
        assert "--job-name=jcS3r_"+task in args
        gpu="--partition=gpus" in args
        assert ("--exclude=gpu1701" in args)==gpu
        assert ("--gres=gpu:geforce_gtx_1080_ti:4" in args)==gpu


def test_original_inputs_and_fresh_destinations(tmp_path,monkeypatch):
    current=spec()
    old=spec("soft3")
    old["parents"]["source"]=retry.SOURCE
    monkeypatch.setattr(c,"read_record",lambda p,k,expected:old)
    assert retry.original(current)==old
    for stage in cfg.TEACHERS:
        root=tmp_path if stage in ("DE050","DE000") else retry.ROOT
        assert inputs.folder(tmp_path,"SoftW",stage,current)==root/"fits"/cfg.task("SoftW",stage)
    for kind in ("half","hlt"):
        assert views.payload_folder(tmp_path,"SoftW",kind,current)==retry.ROOT/"SoftW"/kind
    assert views.payload_folder(tmp_path,None,"offline",current)==Path(cfg.BASE)/"datasets"/("public_"+cfg.BUNDLE[:16])
    current["membership"]["quotas"]["train"]=[1,1,1,1,1,1]
    with pytest.raises(ValueError,match="parent"):
        retry.original(current)


def test_scheduler_rejects_active_or_foreign_parent(monkeypatch):
    monkeypatch.setattr(retry,"check_registration",lambda _:None)
    rows=[]
    for t,j in retry.JOBS.items():
        status="COMPLETED|0:0" if int(j)<371613 else "FAILED|1:0" if j=="371613" else "CANCELLED|0:0"
        rows.append(f"{j}|jcS3_{t}|{status}|rlyang|gpu1701")
    monkeypatch.setattr(ctl,"command",lambda *args:"\n".join(rows))
    retry.check_history(spec())
    rows[-1]=rows[-1].replace("CANCELLED","PENDING")
    with pytest.raises(ValueError,match="371616"):
        retry.check_history(spec())
    rows[0]=rows[0].replace("rlyang","foreign")
    with pytest.raises(ValueError,match="371606"):
        retry.check_history(spec())


def test_receipt_bound_to_original_and_new_spec(tmp_path,monkeypatch):
    current=spec()
    monkeypatch.setattr(c,"job_for",lambda *args:"123")
    c.publish(tmp_path/"reused.json","REUSE",dict(spec=current["content_hash"],reused=retry.ANCHORS),
              job="123")
    retry.check_receipt(tmp_path,current)
    current["content_hash"]="corrupt"
    with pytest.raises(ValueError,match="reuse"):
        retry.check_receipt(tmp_path,current)


def test_probe_precedes_fit_and_refuses_original_node(tmp_path,monkeypatch):
    current=spec()
    current["parents"]["qualification"]="checked"
    root=Path(cfg.BASE)/"runs/six_new_r1/soft3retry"
    monkeypatch.setenv("SLURM_JOB_ID","123")
    monkeypatch.setenv("SLURM_JOB_NODELIST","gpu1701")
    monkeypatch.setattr(c,"read_record",lambda *args:current)
    monkeypatch.setattr(c,"specification",lambda *args:current)
    monkeypatch.setattr(c,"job_for",lambda *args:"123")
    monkeypatch.setattr(ctl,"check_authorization",lambda *args:None)
    monkeypatch.setattr(retry,"check_receipt",lambda *args:None)
    monkeypatch.setattr(training,"fit",lambda *args:pytest.fail("Staged before checking GPU"))
    with pytest.raises(ValueError,match="allocation"):
        worker.run(tmp_path,root,"SoftW_DE050","new","1080")


def test_full_resources_only_for_remaining_jobs():
    rows={cfg.task("SoftW",s):dict(card="1080",peak=5,total=11,train=1.,validation=.2,
                                    export=1.,epochs=2,tokens=279,stage=s) for s in cfg.TEACHERS}
    rows["SoftW_CONCAT"]["train"]=50.
    estimates=ctl.resources(dict(resources=rows),7*2**30,"soft3retrymini")
    assert estimates["SoftW_CONCAT"]["hours"]>48
    rows["SoftW_DE000"]["train"]=50.
    with pytest.raises(ValueError,match="resources"):
        ctl.resources(dict(resources=rows),7*2**30,"soft3retrymini")
