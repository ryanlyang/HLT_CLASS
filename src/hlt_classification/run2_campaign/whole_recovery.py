"""Whole-model execution continuation; original scientific parents stay immutable."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from . import contracts as c, data, dense_execution as dense, ema, oscar, training

STAGES=("CONCAT","DE050","DE000")
WORKER="sbatch/run_run2_whole_recovery.sh"
PREFIX="r2whole_"
EXCLUDE="gpu3105"
HOURS=48
REQUIRED=(WORKER,"scripts/recover_run2_full.py","scripts/queue_run2_whole_recovery.sh",
          "tests/test_run2_whole_recovery.py",
          "docs/RUN2_WHOLE_FIT_RECOVERY_OSCAR_RUNBOOK.md")


def _validate_source(commit):
    src=oscar.source(commit)
    tracked=set(oscar._run(["git","-C",src["project"],"ls-files"]).splitlines())
    if not set(REQUIRED).issubset(tracked):
        raise ValueError("Whole-fit recovery files are absent from the pushed source")
    return dict(src,recovery_worker_sha256=c.sha256_file(Path(src["project"])/WORKER))


def _policy(spec):
    expected=oscar.BASE/"checkpoints"/("run2_whole_recovery_"+spec["source"]["commit"][:8]+"_"+spec["run"])
    if (not re.fullmatch(r"r[1-9][0-9]*",spec["run"]) or Path(spec["root"])!=expected
            or Path(spec["root"]).resolve()!=expected or spec["stages"]!=list(STAGES)
            or spec["exclude"]!=EXCLUDE or spec["resources"]["hours"]!=HOURS
            or spec["final_test_accessed"] is not False or spec["scientific_recipe"]!="unchanged"
            or spec["evaluation_scope"]!="development_validation"):
        raise ValueError("Unexpected whole-model recovery policy/root")


def _old_proof(parent):
    """Run the original qualification validator in its own immutable checkout."""
    code=("import json,sys;from pathlib import Path;"
          "sys.path.insert(0,sys.argv[1]+'/src');"
          "from hlt_classification.run2_campaign import contracts as c,dense_execution as d;"
          "s=c.read(Path(sys.argv[2])/'campaign_spec.json','SPEC');d.validate_spec(s);"
          "print(json.dumps({'spec':s['content_hash'],'qualification':s['resource_proof']['content_hash']}))")
    result=subprocess.run([str(oscar.RUNTIME/"bin/python"),"-I","-u","-B","-c",code,
                           parent["source"]["project"],parent["root"]],
                          text=True,capture_output=True,check=True)
    value=json.loads(result.stdout.splitlines()[-1])
    if value!={"spec":parent["content_hash"],"qualification":parent["resource_proof"]["content_hash"]}:
        raise ValueError("Original qualification replay differs")
    return value


def _old_jobs(parent):
    root=Path(parent["root"])
    folders=sorted(root.glob("submit_*/ledger.json"))
    if (len(folders)!=1 or folders[0].parent.name!="submit_1"
            or {p.name for p in root.glob("submit_*") if p.is_dir()}!={"submit_1"}):
        raise ValueError("Expected the original single complete submission ledger")
    ledger=c.read(folders[0],"LEDGER",dict(spec=parent["content_hash"]))
    if set(ledger["jobs"])!=set(oscar.dependencies("full")):
        raise ValueError("Incomplete original scheduler ledger")
    for task,job in ledger["jobs"].items():
        oscar._accepted(parent,task,1,job)
        oscar._terminal(job,task,success=task in ("prepare","M0HLT_e20","OFFLINE_e20","CONCAT_e15"))
    failed=ledger["jobs"]["CONCAT_e20"]
    if failed!="10651108":
        raise ValueError("This recovery is bound to the reported CONCAT ECC failure")
    log=root/f"CONCAT_e20-{failed}.out"
    text=log.read_text(encoding="utf-8",errors="replace")
    if "uncorrectable ECC error" not in text or EXCLUDE not in text:
        raise ValueError("The registered failure log does not match the reported GPU ECC incident")
    return ledger,dict(path=str(log),payload=c.ref(log),job=failed,node=EXCLUDE)


def parent_basis(root,environment,*,qualification=True):
    root=Path(root)
    parent=c.read(root/"campaign_spec.json","SPEC")
    expected,cache=oscar.locations(parent["source"]["commit"],"full",parent["run"])
    if (root!=expected or root.resolve()!=root or parent["root"]!=str(root)
            or parent["cache"]!=str(cache) or parent["recipe"]!=c.recipe("full")
            or parent.get("ema")!=ema.policy() or parent["environment"]!=environment
            or parent.get("execution_phase")!="full" or parent.get("dense_policy")!=dense.policy()
            or parent["parents"].get("membership")!=c.MEMBERSHIP
            or parent.get("final_test_accessed") is not False):
        raise ValueError("Unexpected original full campaign recipe/runtime/paths")
    old=dense._checkout(parent["source"])
    science=dense.scientific_source(old)
    if science!=dense.scientific_source(oscar.PROJECT):
        raise ValueError("Scientific implementation changed; cannot resume this campaign")
    if qualification:
        _old_proof(parent)
    ledger,failure=_old_jobs(parent)
    population=oscar._population(parent)
    prepare=population["job"]
    if prepare!={"id":ledger["jobs"]["prepare"],"attempt":1}:
        raise ValueError("Prepared population job binding differs")
    if data.foundation(parent["foundation"])["content_hash"]!=c.MEMBERSHIP:
        raise ValueError("Frozen foundation changed")
    seen={}
    for stage in ("M0HLT","OFFLINE"):
        training.completed(parent,population,stage,seen)
    return parent,population,dict(scientific_source=science,ledger=ledger["content_hash"],
                                 failure=failure,completed={k:r["content_hash"] for k,r in seen.items()})


def progress(parent,population):
    """Authenticate contiguous committed state without loading particle arrays."""
    root=Path(parent["root"]);seen={};result={}
    for stage in c.STAGES:
        folder=root/stage
        if (folder/"training_report.json").exists():
            fit=training.completed(parent,population,stage,seen)
            result[stage]=dict(epochs=20,fit=fit["content_hash"],last=fit["last_epoch"])
            continue
        teachers={name:training.completed(parent,population,name,seen) for name in c.TEACHERS[stage]
                  if (root/name/"training_report.json").exists()}
        if len(teachers)!=len(c.TEACHERS[stage]):
            if any(folder.glob("epoch_*.json")):
                raise ValueError("Student epochs exist without completed teachers")
            result[stage]=dict(epochs=0,last=None)
            continue
        rows,_=training._restore(folder,training._parents(parent,population,teachers),parent["recipe"],stage)
        expected={f"epoch_{i:02d}.json" for i in range(1,len(rows)+1)}
        if {p.name for p in folder.glob("epoch_*.json")}!=expected:
            raise ValueError("Epoch history has holes")
        for row in rows:
            training._ema_epoch(row,parent["recipe"])
        if rows:
            state=training._checkpoint(folder,rows[-1])
            if state["ema"]["updates"]!=ema.updates(parent["recipe"],len(rows)):
                raise ValueError("Checkpoint EMA continuation count differs")
        result[stage]=dict(epochs=len(rows),last=rows[-1]["content_hash"] if rows else None)
    return result


def resources(parent,population,state):
    """Scale the accepted five-epoch bound; includes final export conservatively."""
    chunks=parent["resource_proof"]["resources"]["chunk_seconds"]
    times={k:1.3*max(1.,(20-state[k]["epochs"])/5)*chunks[k]+1200 for k in STAGES}
    if any(not math.isfinite(v) or v<=0 or v>HOURS*3600 for v in times.values()):
        raise ValueError("Whole-model timing exceeds 48 hours; review the measured resources: "+str(times))
    for stage in STAGES:
        if 2.2*population["view_bytes"][c.VIEWS[stage]]+12*oscar.GIB>.9*oscar.FULL_MEMORY:
            raise ValueError("Actual packed host footprint exceeds the qualified margin")
    checkpoints=[]
    for stage in ("M0HLT","OFFLINE","CONCAT"):
        for path in (Path(parent["root"])/stage).glob("epoch_*.json"):
            if stage=="CONCAT" and int(path.stem.split('_')[-1])>state["CONCAT"]["epochs"]:
                continue
            checkpoints.append(c.read(path,"EPOCH")["checkpoint"]["bytes"])
    remaining=sum(20-state[k]["epochs"] for k in STAGES)
    # Existing CONCAT full-state checkpoints bound the native student sizes.
    home=max(2,math.ceil((1.25*remaining*max(checkpoints)+2*oscar.GIB)/oscar.GIB))
    # Two outgoing unique-TRAIN banks, with temporary publication headroom.
    bank=sum(c.QUOTAS["train"])*(134*4+72)
    scratch=math.ceil((1.5*2*bank+2*oscar.GIB)/oscar.GIB)
    return dict(hours=HOURS,seconds=times,required_home_gib=home,required_scratch_gib=scratch)


def specification(commit,parent_root,run):
    if not re.fullmatch(r"r[1-9][0-9]*",run):
        raise ValueError("Expected a recovery name such as r1")
    source=_validate_source(commit);environment=oscar.environment()
    parent,population,basis=parent_basis(parent_root,environment)
    state=progress(parent,population)
    if (state["M0HLT"]["epochs"]!=20 or state["OFFLINE"]["epochs"]!=20
            or state["CONCAT"]["epochs"]!=15 or state["DE050"]["epochs"] or state["DE000"]["epochs"]):
        raise ValueError("Initial recovery expects completed baselines, CONCAT epoch15 and unstarted students")
    root=oscar.BASE/"checkpoints"/("run2_whole_recovery_"+commit[:8]+"_"+run)
    return c.record("WHOLE_RECOVERY_SPEC",dict(spec=parent["content_hash"],population=population["content_hash"]),
                    root=str(root),run=run,parent_root=str(parent_root),source=source,environment=environment,
                    basis=basis,initial_progress=state,resources=resources(parent,population,state),
                    stages=list(STAGES),exclude=EXCLUDE,final_test_accessed=False,
                    evaluation_scope="development_validation",scientific_recipe="unchanged")


def commands(spec):
    return {stage:["sbatch","--parsable","--no-requeue","--nodes=1","--ntasks=1","--export=NONE",
                   "--account=default","--partition=gpu","--qos=norm-gpu","--gres=gpu:l40s:1",
                   "--cpus-per-task=6","--mem=192000M","--time=48:00:00","--exclude="+EXCLUDE,
                   "--job-name="+PREFIX+stage,"--chdir="+spec["source"]["project"],
                   "--output="+str(Path(spec["root"])/(stage+"-%j.out")),
                   str(Path(spec["source"]["project"])/WORKER),spec["source"]["project"],spec["root"],
                   str(oscar.RUNTIME),stage] for stage in STAGES}


def _accepted(spec,stage,attempt,job):
    if stage not in STAGES or not re.fullmatch(r"[1-9][0-9]*",job):
        raise ValueError("Unexpected stage or job ID")
    folder=Path(spec["root"])/f"submit_{attempt}"
    plan=c.read(folder/"plan.json","WHOLE_RECOVERY_PLAN",dict(spec=spec["content_hash"]))
    row=c.read(folder/(stage+".json"),"WHOLE_RECOVERY_JOB",dict(plan=plan["content_hash"]))
    request=c.read(folder/(stage+".request.json"),"WHOLE_RECOVERY_REQUEST",dict(plan=plan["content_hash"]))
    previous=STAGES[STAGES.index(stage)-1] if stage!="CONCAT" else None
    deps=[] if previous is None else [c.read(folder/(previous+".json"),"WHOLE_RECOVERY_JOB")["job"]]
    if (row!={**row,"job":job,"stage":stage,"attempt":attempt,"dependencies":deps}
            or plan["commands"]!=commands(spec) or plan["attempt"]!=attempt
            or plan["stages"]!=list(STAGES) or plan["resources"]!=spec["resources"]
            or request["command"]!=oscar._command(commands(spec)[stage],deps,attempt)):
        raise ValueError("Unbound whole-model Slurm job")
    return row


def _terminal(job,stage):
    output=oscar._run(["sacct","-S","now-60days","-n","-X","-P","-j",job,
                       "-o","JobIDRaw,JobName%80,User,State%40,ExitCode"])
    fields=output.split("|")
    if (len(output.splitlines())!=1 or len(fields)<5 or fields[:3]!=[job,PREFIX+stage,"rlyang"]
            or fields[3].split(" ")[0] not in {"COMPLETED","FAILED","TIMEOUT","OUT_OF_MEMORY","CANCELLED","PREEMPTED","NODE_FAIL"}):
        raise ValueError("Previous whole-model job is not terminal: "+output)


def submit(spec,home_gib,scratch_gib,attempt=1,execute=None):
    _policy(spec)
    if (type(attempt) is not int or not 1<=attempt<=20 or os.environ.get("USER")!="rlyang"
            or not re.search(r"(?m)^\s*ClusterName\s*=\s*slurmctld\s*$",oscar._run(["scontrol","show","config"]))):
        raise PermissionError("Expected the registered Oscar user/site and a valid attempt")
    root=Path(spec["root"]);folder=root/f"submit_{attempt}"
    parent,population,basis=parent_basis(spec["parent_root"],spec["environment"])
    if (basis!=spec["basis"] or spec["source"]!=_validate_source(spec["source"]["commit"])
            or spec["environment"]!=oscar.environment() or spec["parents"]!=dict(spec=parent["content_hash"],population=population["content_hash"])):
        raise ValueError("Recovery source or original campaign changed")
    if (Path(parent["root"])/"results.json").exists():
        raise FileExistsError("Original campaign already published its results")
    for path,key,available in ((oscar.BASE,"required_home_gib",home_gib),(oscar.SCRATCH,"required_scratch_gib",scratch_gib)):
        needed=spec["resources"][key]
        if available<needed or shutil.disk_usage(path).free<needed*oscar.GIB:
            raise ValueError(f"Need {needed} unreserved GiB at {path}")
    claim=Path(parent["root"])/"whole_fit_recovery_claim.json"
    owner=c.record("WHOLE_RECOVERY_CLAIM",dict(spec=spec["content_hash"]),root=str(root))
    if claim.exists() and c.read(claim,"WHOLE_RECOVERY_CLAIM")!=owner:
        raise ValueError("Another continuation owns the original campaign")
    if attempt>1:
        for n in range(1,attempt):
            old=c.read(root/f"submit_{n}/ledger.json","WHOLE_RECOVERY_LEDGER",dict(spec=spec["content_hash"]))
            if set(old["jobs"])!=set(STAGES):
                raise ValueError("Ambiguous previous submission; inspect its request journal")
            for stage,job in old["jobs"].items():
                _accepted(spec,stage,n,job);_terminal(job,stage)
    elif progress(parent,population)!=spec["initial_progress"]:
        raise ValueError("Original epoch progress changed before first submission")
    if execute is None and attempt==1:
        c.write_immutable_json(root/"recovery_spec.json",spec)
    if (c.read(root/"recovery_spec.json","WHOLE_RECOVERY_SPEC")!=spec or (folder/"claimed").exists()
            or (root/f"submit_{attempt+1}").exists()):
        raise ValueError("Changed or already submitted recovery")
    plan=c.record("WHOLE_RECOVERY_PLAN",dict(spec=spec["content_hash"]),attempt=attempt,
                  commands=commands(spec),stages=list(STAGES),resources=spec["resources"])
    if execute is None:
        for stage,command in commands(spec).items():
            print(" ".join(command+[str(attempt)]),flush=True)
            print(stage,oscar._run(["sbatch","--test-only",*command[1:],str(attempt)]),flush=True)
        c.write_immutable_json(folder/"plan.json",plan)
        print("Dry run only; no jobs submitted. PLAN "+plan["content_hash"],flush=True)
        print("Recovery: "+str(root),flush=True)
        return plan
    if execute!=plan["content_hash"] or c.read(folder/"plan.json","WHOLE_RECOVERY_PLAN")!=plan:
        raise PermissionError("Supply the exact reviewed recovery PLAN hash")
    c.write_immutable_json(claim,owner)
    (folder/"claimed").mkdir()
    jobs={}
    for stage,template in commands(spec).items():
        deps=list(jobs.values())[-1:]
        command=oscar._command(template,deps,attempt)
        c.publish(folder/(stage+".request.json"),"WHOLE_RECOVERY_REQUEST",dict(plan=execute),command=command)
        job=oscar._run(command).split(";")[0]
        if not re.fullmatch(r"[1-9][0-9]*",job):
            raise RuntimeError("Ambiguous sbatch reply; inspect the request journal before retrying")
        c.publish(folder/(stage+".json"),"WHOLE_RECOVERY_JOB",dict(plan=execute),stage=stage,
                  attempt=attempt,job=job,dependencies=deps)
        jobs[stage]=job
        print(f"QUEUED {stage} {job}",flush=True)
    c.publish(folder/"ledger.json","WHOLE_RECOVERY_LEDGER",dict(spec=spec["content_hash"]),jobs=jobs,plan=execute)


def device_check():
    import torch
    device=oscar.gpu_device()
    torch.ones(1,device=device).add_(1)
    torch.cuda.synchronize(device)
    return device


def worker(root,stage,attempt):
    if stage not in STAGES:
        raise ValueError("Unknown remaining stage")
    root=Path(root);spec=c.read(root/"recovery_spec.json","WHOLE_RECOVERY_SPEC")
    _policy(spec)
    if (str(root)!=spec["root"] or spec["source"]!=_validate_source(spec["source"]["commit"])
            or spec["environment"]!=oscar.environment() or os.environ.get("USER")!="rlyang"
            or os.environ.get("SLURM_JOB_NAME")!=PREFIX+stage
            or EXCLUDE in os.environ.get("SLURMD_NODENAME","")
            or os.environ.get("SLURM_JOB_NODELIST")==EXCLUDE):
        raise ValueError("Unexpected whole-model source, runtime, node or job")
    job=os.environ["SLURM_JOB_ID"]
    for _ in range(60):
        if (root/f"submit_{attempt}"/(stage+".json")).exists():
            break
        time.sleep(1)
    _accepted(spec,stage,attempt,job)
    claim=Path(spec["parent_root"])/"whole_fit_recovery_claim.json"
    c.read(claim,"WHOLE_RECOVERY_CLAIM",dict(spec=spec["content_hash"]))
    (root/f"submit_{attempt}"/(stage+".started")).mkdir()
    device=device_check()  # Before the original expensive qualification/cache reads.
    parent,population,basis=parent_basis(spec["parent_root"],spec["environment"])
    if basis!=spec["basis"] or spec["parents"]!=dict(spec=parent["content_hash"],population=population["content_hash"]):
        raise ValueError("Original scientific parents changed")
    initial=progress(parent,population)
    if 2.2*population["view_bytes"][c.VIEWS[stage]]+12*oscar.GIB>.9*oscar.FULL_MEMORY:
        raise RuntimeError("Actual packed cache exceeds qualified host memory")
    # No stop_after_epoch: all remaining epochs use the unchanged 20-epoch recipe.
    fit=training.fit(parent,population,stage,device,job)
    if stage=="DE000":
        training.summarize(parent,population)
    c.publish(root/f"submit_{attempt}"/(stage+".complete.json"),"WHOLE_RECOVERY_CONTINUATION",
              dict(spec=spec["content_hash"],fit=fit["content_hash"]),stage=stage,job=job,
              starting_epoch=initial[stage]["epochs"],ending_epoch=20,original_spec=parent["content_hash"],
              scientific_source=spec["basis"]["scientific_source"],final_test_accessed=False)
