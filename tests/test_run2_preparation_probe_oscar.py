"""No-GPU probe journal, duplicate protection and frozen parent-model binding."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hlt_classification.run2_campaign import contracts as c, oscar, preparation_probe_oscar as site


@pytest.mark.parametrize("workers",[4,8])
def test_cpu_review_execute_and_terminal_retry_keep_exact_commands(tmp_path,monkeypatch,workers):
    monkeypatch.setenv("USER","rlyang")
    monkeypatch.setattr(oscar,"BASE",tmp_path);monkeypatch.setattr(oscar,"SCRATCH",tmp_path)
    monkeypatch.setattr(site.shutil,"disk_usage",lambda p:SimpleNamespace(free=1000*oscar.GIB))
    calls=[]
    def run(args):
        if args[0]=="scontrol":return "ClusterName = slurmctld"
        calls.append(args)
        return "estimate" if "--test-only" in args else str(100+len(calls))
    monkeypatch.setattr(oscar,"_run",run)
    spec=c.record("PREP_PROBE_SPEC",dict(membership=c.MEMBERSHIP),root=str(tmp_path/"probe"),
                  cache=str(tmp_path/"scratch"),source=dict(project="/project"),required_scratch_gib=8,
                  policy=dict(workers=workers))
    with pytest.raises(ValueError,match="8 GiB"):
        site.submit(spec,5,4)
    plan=site.submit(spec,5,20)
    assert len(calls)==1 and "--test-only" in calls[0]
    assert "--partition=batch" in calls[0] and "--time=04:00:00" in calls[0]
    assert f"--cpus-per-task={workers*3//2}" in calls[0] and f"--mem={workers*8000}M" in calls[0]
    assert not any("gres" in x or "--gpus" in x for x in calls[0])
    with pytest.raises(PermissionError,match="PLAN"):
        site.submit(spec,5,20,execute="0"*64)
    site.submit(spec,5,20,execute=plan["content_hash"])
    job=c.read(Path(spec["root"])/"submit_1/job.json","PREP_PROBE_JOB")["job"]
    site.accepted(spec,1,job)
    with pytest.raises(FileExistsError):
        site.submit(spec,5,20,execute=plan["content_hash"])
    monkeypatch.setattr(oscar,"_terminal",lambda *args:(_ for _ in ()).throw(ValueError("job is running")))
    with pytest.raises(ValueError,match="running"):
        site.submit(spec,5,20,attempt=2)
    terminal=[]
    monkeypatch.setattr(oscar,"_terminal",lambda *args:terminal.append(args))
    retry=site.submit(spec,5,20,attempt=2)
    assert terminal==[(job,site.TASK)] and retry["attempt"]==2
    # Ambiguous/missing previous receipts are never blindly resubmitted.
    (Path(spec["root"])/"submit_2/claimed").mkdir()
    with pytest.raises(FileNotFoundError):
        site.submit(spec,5,20,attempt=3)


def test_wrong_user_cannot_submit_probe(monkeypatch):
    monkeypatch.setenv("USER","someone_else")
    with pytest.raises(PermissionError,match="Oscar"):
        site.submit({},100,100)


@pytest.fixture
def bound_parent(tmp_path,monkeypatch):
    old=tmp_path/"old_source";new=tmp_path/"new_source"
    for name in ("training.py","ema.py","reporting.py","oscar.py"):
        for root in (old,new):
            p=root/"src/hlt_classification/run2_campaign"/name
            p.parent.mkdir(parents=True,exist_ok=True);p.write_text("original\n")
    root=tmp_path/"old_mini";root.mkdir()
    environment=dict(runtime="fixture")
    spec=c.publish(root/"campaign_spec.json","SPEC",dict(membership=c.MEMBERSHIP),root=str(root),
                   source=dict(commit=site.probe.PARENT_COMMIT,project=str(old),tree="tree"),
                   environment=environment,recipe=c.recipe("mini"),raw="/raw",foundation="/foundation")
    population=c.record("POPULATION",dict(spec=spec["content_hash"]),seconds=800.,shards=[dict(builder_seconds=200.)])
    fits={stage:c.record("FIT",{},stage=stage) for stage in c.STAGES}
    parents=site.training._parents(spec,population,fits)
    c.publish(root/"results.json","RESULTS",parents)
    c.publish(root/"results_ema.json","EMA_RESULTS",parents)
    epoch=c.publish(root/"M0HLT/epoch_01.json","EPOCH",{})
    c.publish(root/"restart_probe.json","RESTART",dict(spec=spec["content_hash"],population=population["content_hash"]),
              epoch=epoch["content_hash"],independent_process=True)
    c.publish(root/"submit_1/ledger.json","LEDGER",dict(spec=spec["content_hash"]),jobs=dict(prepare="111",miniature="222"))
    monkeypatch.setattr(oscar,"locations",lambda *args:(root,tmp_path/"old_cache"))
    monkeypatch.setattr(oscar,"PROJECT",new)
    def git(args):
        if args[-1]=="HEAD":return site.probe.PARENT_COMMIT
        if args[-1]=="HEAD^{tree}":return "tree"
        return ""
    monkeypatch.setattr(oscar,"_run",git)
    monkeypatch.setattr(site.prepared_reuse,"producers",lambda p:{"same":"hash"})
    monkeypatch.setattr(oscar,"_population",lambda s:population)
    def completed(s,p,stage,seen):
        assert s==spec and p==population
        seen[stage]=fits[stage]
    monkeypatch.setattr(site.training,"completed",completed)
    monkeypatch.setattr(oscar,"_accepted",lambda *args:None)
    monkeypatch.setattr(oscar,"_terminal",lambda *args,**kwargs:None)
    return root,new,environment


def test_parent_training_and_results_remain_bound_and_unchanged(bound_parent):
    root,new,environment=bound_parent
    result=site.parent_binding(environment)
    assert result["root"]==str(root) and result["jobs"]["miniature"]=="222"
    assert result["fixed_seconds"]==750.
    assert "results" in result["parents"] and "ema_results" in result["parents"]
    with pytest.raises(ValueError,match="runtime"):
        site.parent_binding(dict(runtime="other"))
    (new/"src/hlt_classification/run2_campaign/training.py").write_text("changed\n")
    with pytest.raises(ValueError,match="model/execution source"):
        site.parent_binding(environment)


@pytest.mark.parametrize("workers",[4,8])
def test_registration_freezes_window_plan_and_bounded_storage_without_particle_reads(tmp_path,monkeypatch,workers):
    environment=dict(runtime="fixture")
    monkeypatch.setattr(oscar,"source",lambda commit:dict(project=str(tmp_path),commit=commit))
    monkeypatch.setattr(oscar,"environment",lambda:environment)
    monkeypatch.setattr(oscar,"_run",lambda args:"\n".join(site.REQUIRED))
    parent=c.record("PREP_PROBE_PARENT",{},foundation=str(tmp_path/"foundation"),raw="/raw",fixed_seconds=600.)
    monkeypatch.setattr(site,"parent_binding",lambda env:parent)
    monkeypatch.setattr(oscar,"BASE",tmp_path);monkeypatch.setattr(oscar,"SCRATCH",tmp_path)
    ref=dict(sha256="a"*64)
    members=dict(labels=np.repeat(np.arange(6),16),roles=np.tile(np.array([0,0,1,2],np.uint8),24))
    monkeypatch.setattr(site.probe.data,"foundation",lambda root:dict(files=[ref]))
    monkeypatch.setattr(site.probe.data,"membership_arrays",lambda *a:members)
    monkeypatch.setattr(c,"QUOTAS",dict(train=[8]*6,validation=[4]*6))
    monkeypatch.setattr(site.probe.data,"_source_task",lambda *a:pytest.fail("Registration must not read particles"))
    spec=site.specification("c"*40,"r1",workers=workers)
    assert spec["planned_sample_rows"]==72 and spec["required_scratch_gib"]>=3
    assert spec["selections"]["a"*64]["full_counts"]==[12]*6
    assert spec["policy"]["workers"]==workers
    assert not spec["training_performed"] and not spec["inference_performed"] and not spec["final_test_accessed"]


def test_worker_rechecks_and_executes_the_registered_eight_worker_policy(tmp_path,monkeypatch):
    spec=c.publish(tmp_path/"probe_spec.json","PREP_PROBE_SPEC",{},root=str(tmp_path),
                   source=dict(commit="c"*40),run="r1",policy=dict(workers=8))
    c.publish(tmp_path/"submit_1/job.json","PREP_PROBE_JOB",{},job="123",attempt=1)
    monkeypatch.setenv("USER","rlyang")
    monkeypatch.setenv("SLURM_JOB_NAME","r2nat_"+site.TASK)
    monkeypatch.setenv("SLURM_JOB_ID","123")
    def canonical(commit,run,workers):
        assert commit=="c"*40 and run=="r1" and workers==8
        return spec
    monkeypatch.setattr(site,"specification",canonical)
    monkeypatch.setattr(site,"accepted",lambda s,a,j:None)
    monkeypatch.setattr(site.probe,"run",lambda s,j:(site.probe.workers_for(s),j))
    assert site.worker(tmp_path,1)==(8,"123")
