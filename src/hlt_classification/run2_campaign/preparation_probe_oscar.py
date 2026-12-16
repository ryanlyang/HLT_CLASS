"""Exact-source CPU-only probe submission; completed miniature fits stay immutable."""
import math
import os
from pathlib import Path
import re
import shutil
import time

from . import contracts as c, oscar, training, prepared_reuse, preparation_probe as probe

TASK="prepare_probe"
WORKER="sbatch/run_run2_preparation_probe.sh"
REQUIRED=(WORKER,"scripts/probe_run2_preparation.py","scripts/queue_run2_preparation_probe.sh",
          "tests/test_run2_preparation_probe.py","tests/test_run2_preparation_probe_oscar.py")


def parent_binding(env):
    root,_=oscar.locations(probe.PARENT_COMMIT,"mini","r1")
    spec=c.read(root/"campaign_spec.json","SPEC")
    if (spec["root"]!=str(root) or spec["source"]["commit"]!=probe.PARENT_COMMIT
            or spec["environment"]!=env or spec["recipe"]!=c.recipe("mini")
            or spec["parents"]["membership"]!=c.MEMBERSHIP):
        raise ValueError("Unexpected parent miniature/source/runtime")
    old=Path(spec["source"]["project"])
    git=["git","-C",str(old)]
    if (oscar._run(git+["rev-parse","HEAD"])!=probe.PARENT_COMMIT
            or oscar._run(git+["status","--porcelain","--untracked-files=all"])
            or oscar._run(git+["rev-parse","HEAD^{tree}"])!=spec["source"]["tree"]):
        raise ValueError("Original miniature checkout changed")
    if prepared_reuse.producers(old)!=prepared_reuse.producers(oscar.PROJECT):
        raise ValueError("Production preparation implementation changed")
    # This benchmark measures preparation only; it may not silently change the
    # models whose successful technical execution is being preserved.
    for name in ("training.py","ema.py","reporting.py","oscar.py"):
        relative=Path("src/hlt_classification/run2_campaign")/name
        if c.sha256_file(old/relative)!=c.sha256_file(oscar.PROJECT/relative):
            raise ValueError("Parent model/execution source changed: "+name)
    population=oscar._population(spec)
    fits={}
    for stage in c.STAGES:
        training.completed(spec,population,stage,fits)
    parents=training._parents(spec,population,fits)
    results=c.read(root/"results.json","RESULTS",parents)
    ema_results=c.read(root/"results_ema.json","EMA_RESULTS",parents)
    restart=c.read(root/"restart_probe.json","RESTART",dict(spec=spec["content_hash"],population=population["content_hash"]))
    epoch=c.read(root/"M0HLT/epoch_01.json","EPOCH")
    if restart["epoch"]!=epoch["content_hash"] or restart["independent_process"] is not True:
        raise ValueError("Parent independent restart evidence differs")
    ledger=c.read(root/"submit_1/ledger.json","LEDGER",dict(spec=spec["content_hash"]))
    for task,job in ledger["jobs"].items():
        oscar._accepted(spec,task,1,job)
        oscar._terminal(job,task,success=task=="prepare")
    return c.record("PREP_PROBE_PARENT",dict(spec=spec["content_hash"],population=population["content_hash"],
                    results=results["content_hash"],ema_results=ema_results["content_hash"],restart=restart["content_hash"]),
                    root=str(root),raw=spec["raw"],foundation=spec["foundation"],source=spec["source"],jobs=ledger["jobs"],
                    fixed_seconds=max(600.,population["seconds"]-sum(sh["builder_seconds"] for sh in population["shards"])/4))


def locations(commit,run):
    if not re.fullmatch("r[1-9][0-9]*",run):
        raise ValueError("Expected run identifier such as r1")
    name="run2_preparation_probe_"+commit[:8]+"_"+run
    return oscar.BASE/"reports"/name,oscar.SCRATCH/"caches"/name


def specification(commit,run,workers=probe.WORKERS):
    probe.parallelism(workers)
    src,env=oscar.source(commit),oscar.environment()
    tracked=set(oscar._run(["git","-C",str(oscar.PROJECT),"ls-files"]).splitlines())
    if not set(REQUIRED).issubset(tracked):
        raise ValueError("Missing pushed preparation-probe implementation")
    parent=parent_binding(env)
    root,cache=locations(commit,run)
    manifest=probe.data.foundation(parent["foundation"])
    selections={ref["sha256"]:probe.describe(probe.window_plan(
        probe.data.membership_arrays(parent["foundation"],ref),ref["sha256"])) for ref in manifest["files"]}
    total=sum(sum(plan["full_counts"]) for plan in selections.values())
    sampled=sum(sum(plan["sample_counts"]) for plan in selections.values())
    if total!=sum(sum(q) for q in c.QUOTAS.values()):
        raise ValueError("Unexpected ordinary population for preparation probe")
    cap_bytes=sum((width+4)*cap*4+8 for layout in c.LAYOUTS.values() for width,cap in layout)+96
    scratch_gib=math.ceil(2*sampled*cap_bytes/oscar.GIB)+2
    return c.record("PREP_PROBE_SPEC",dict(membership=c.MEMBERSHIP,parent=parent["content_hash"]),
                    run=run,source=src,environment=env,root=str(root),cache=str(cache),
                    foundation=parent["foundation"],raw=parent["raw"],parent_miniature=parent,
                    selections=selections,planned_sample_rows=sampled,required_scratch_gib=scratch_gib,fixed_seconds=parent["fixed_seconds"],
                    policy=dict(workers=workers,windows_per_class=probe.WINDOWS_PER_CLASS,
                                seed=12345,read_rows=probe.data.READ_ROWS,build_rows=probe.data.BUILD_ROWS,
                                selection="source_and_class_stratified_dense_raw_windows"),
                    training_performed=False,inference_performed=False,final_test_accessed=False)


def command(spec,attempt):
    resources=probe.parallelism(probe.workers_for(spec))
    return ["sbatch","--parsable","--no-requeue","--nodes=1","--ntasks=1","--export=NONE",
            "--account=default","--partition=batch",f"--cpus-per-task={resources['cpus']}",
            f"--mem={resources['memory_mib']}M","--time=04:00:00",
            "--job-name=r2nat_"+TASK,"--chdir="+spec["source"]["project"],
            "--output="+str(Path(spec["root"])/f"probe_a{attempt}-%j.out"),
            str(Path(spec["source"]["project"])/WORKER),spec["source"]["project"],spec["root"],
            str(oscar.RUNTIME),str(attempt)]


def accepted(spec,attempt,job):
    folder=Path(spec["root"])/f"submit_{attempt}"
    plan=c.read(folder/"plan.json","PREP_PROBE_PLAN",dict(spec=spec["content_hash"]))
    request=c.read(folder/"request.json","PREP_PROBE_REQUEST",dict(plan=plan["content_hash"]))
    receipt=c.read(folder/"job.json","PREP_PROBE_JOB",dict(plan=plan["content_hash"]))
    if (plan["attempt"]!=attempt or plan["command"]!=command(spec,attempt)
            or request["command"]!=plan["command"] or receipt["job"]!=job or receipt["attempt"]!=attempt):
        raise ValueError("Unbound preparation probe job")


def submit(spec,home_gib,scratch_gib,attempt=1,execute=None):
    if os.environ.get("USER")!="rlyang" or not re.search(
            r"(?m)^\s*ClusterName\s*=\s*slurmctld\s*$",oscar._run(["scontrol","show","config"])):
        raise PermissionError("Preparation probe is restricted to Oscar")
    if type(attempt) is not int or not 1<=attempt<=20:
        raise ValueError("Invalid preparation probe attempt")
    for path,needed,free in ((oscar.BASE,1,home_gib),(oscar.SCRATCH,spec["required_scratch_gib"],scratch_gib)):
        if free<needed or shutil.disk_usage(path).free<needed*oscar.GIB:
            raise ValueError(f"Need {needed} GiB unreserved at {path}")
    root=Path(spec["root"])
    if attempt==1 and execute is None and not (root/"probe_spec.json").exists():
        root.mkdir(parents=True,exist_ok=False)
        Path(spec["cache"]).mkdir(parents=True,exist_ok=False)
        c.write_immutable_json(root/"probe_spec.json",spec)
    if c.read(root/"probe_spec.json","PREP_PROBE_SPEC")!=spec:
        raise ValueError("Preparation probe spec changed")
    if (root/"report.json").exists():
        raise FileExistsError("Preparation probe already completed")
    for old in range(1,attempt):
        row=c.read(root/f"submit_{old}/job.json","PREP_PROBE_JOB")
        accepted(spec,old,row["job"])
        oscar._terminal(row["job"],TASK)
    folder=root/f"submit_{attempt}"
    if (folder/"claimed").exists() or (root/f"submit_{attempt+1}").exists():
        raise FileExistsError("Inspect the existing preparation probe journal")
    plan=c.record("PREP_PROBE_PLAN",dict(spec=spec["content_hash"]),attempt=attempt,command=command(spec,attempt))
    if execute is None:
        print(" ".join(plan["command"]),flush=True)
        print(oscar._run(["sbatch","--test-only",*plan["command"][1:]]),flush=True)
        c.write_immutable_json(folder/"plan.json",plan)
        print("Dry run only. No jobs submitted.\nPlan "+plan["content_hash"],flush=True)
        return plan
    if execute!=plan["content_hash"] or c.read(folder/"plan.json","PREP_PROBE_PLAN")!=plan:
        raise PermissionError("Review and supply the exact preparation probe PLAN hash")
    (folder/"claimed").mkdir()
    c.publish(folder/"request.json","PREP_PROBE_REQUEST",dict(plan=execute),command=plan["command"])
    job=oscar._run(plan["command"]).split(";")[0]
    if not re.fullmatch("[1-9][0-9]*",job):
        raise RuntimeError("Ambiguous preparation probe submission; inspect its request journal")
    c.publish(folder/"job.json","PREP_PROBE_JOB",dict(plan=execute),attempt=attempt,job=job)
    print(f"QUEUED {job}: CPU preparation benchmark; no GPU or model training\nResults: {root/'results.txt'}",flush=True)


def worker(root,attempt):
    spec=c.read(Path(root)/"probe_spec.json","PREP_PROBE_SPEC")
    if (os.environ.get("USER")!="rlyang" or os.environ.get("SLURM_JOB_NAME")!="r2nat_"+TASK
            or spec!=specification(spec["source"]["commit"],spec["run"],workers=probe.workers_for(spec)) or str(root)!=spec["root"]):
        raise ValueError("Foreign preparation probe worker/source/runtime")
    job=os.environ["SLURM_JOB_ID"]
    folder=Path(root)/f"submit_{attempt}"
    for _ in range(60):
        if (folder/"job.json").exists():
            break
        time.sleep(1)
    accepted(spec,attempt,job)
    (folder/"started").mkdir()
    return probe.run(spec,job)
