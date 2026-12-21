"""The new allocation must leave the original six-view control jobs alone."""
from types import SimpleNamespace

import pytest

from hlt_classification.jetclass2_six import contracts as c, controller as ctl, design as cfg, gpu_switch as sw


def test_replacement_resources_and_unchanged_controls(tmp_path):
    for layout in ("weakmini","weaker"):
        spec=dict(layout=layout,parents=dict(source="key"),design=cfg.design(layout))
        graph=ctl.graph(tmp_path,tmp_path,spec)
        assert all("a6000" not in str(job["args"]) for job in graph.values())
        names=("OFFLINE","SoftW") if layout=="weakmini" else ["SoftW_"+s for s in cfg.STAGES]
        for name in names:
            args=graph[name]["args"]
            assert "--gres=gpu:geforce_gtx_1080_ti:4" in args
            limit="24:00:00" if layout=="weaker" else "00:15:00" if name=="OFFLINE" else "00:30:00"
            assert "--time="+limit in args
    assert cfg.plan("preferred")["Crowd_CONCAT"][0]=="a6000"
    assert cfg.plan("preferred")["Combined_CONCAT"][0]=="2080"
    assert cfg.plan("weaker")["DirectW_M0HLT"][0]=="pro6000"


def test_retire_only_registered_pending_jobs(monkeypatch):
    seen=[]
    monkeypatch.setattr(sw,"check_pending",lambda:None)
    def command(tool,*args):
        if tool=="squeue":
            return "\n".join(job+"|PENDING" for job in [*sw.WAITING.values(),"370797","370821"])
        if tool=="sacct" and args[-1]=="--format=JobID,State":
            return "371084|CANCELLED by 123"
        if tool=="sacct":
            return "\n".join(j+"|jcW_"+task+"|CANCELLED by 123" for task,j in sw.WAITING.items())
        assert tool=="scancel"
        assert "--state=PENDING" in args and "--user=rlyang" in args
        assert "--name=jcW_"+next(t for t,j in sw.WAITING.items() if j==args[-1]) in args
        seen.append(args[-1])
    monkeypatch.setattr(ctl,"command",command)
    sw.retire()
    assert seen[0]=="371084" and set(seen)==set(map(str,range(371079,371085)))|{"371144"}


def test_already_claimed_is_not_replaced(tmp_path,monkeypatch):
    monkeypatch.setattr(sw,"OLD",tmp_path.resolve())
    (tmp_path/"full_claim").touch()
    with pytest.raises(ValueError,match="advanced"):
        sw.retire()


def test_continuation_uses_verified_summary(tmp_path,monkeypatch):
    calls=[]
    def submit(cmd,**options):
        calls.append(cmd)
        assert "--dependency=afterok:512345" in cmd and "--partition=compute" in cmd
        body=options["input"]
        assert body.index("full_claim") < body.index(" watch ") < body.index(" submit ")
        assert "qualify " not in body
        return SimpleNamespace(stdout="512346")
    monkeypatch.setattr(sw.subprocess,"run",submit)
    sw.fallback(tmp_path,tmp_path,"a"*64,"b"*40,"512345")
    assert [cmd[1] for cmd in calls]==["--test-only","--parsable"]
    assert c.read_record(tmp_path/"continue.receipt","CONTINUATION_JOB")["job"]=="512346"
    with pytest.raises(FileExistsError):
        sw.fallback(tmp_path,tmp_path,"a"*64,"b"*40,"512345")
    assert sum(cmd[1]=="--parsable" for cmd in calls)==1
