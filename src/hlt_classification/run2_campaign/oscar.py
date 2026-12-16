"""Exact-source Oscar planning, genuine miniature acceptance and chunked execution."""
from __future__ import annotations

from importlib import metadata
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from ..data.cache_contracts import write_immutable_json

from ..run2_inputs import membership as frozen
from . import contracts as c, data, ema

BASE=Path("/oscar/home/rlyang/hlt_classification")
SCRATCH=Path("/oscar/scratch/rlyang/hlt_classification")
RUNTIME=BASE/"environments/new_balanced_oscar_v1"
FOUNDATION=Path(frozen.OUTPUT)
PROJECT=Path(__file__).resolve().parents[3]
WORKER="sbatch/run_run2_campaign.sh"
GIB=2**30
FULL_MEMORY=192000*1024**2
REQUIRED=(WORKER,"sbatch/run2_campaign_environment.sh","scripts/run2_campaign.py",
          "scripts/queue_run2_campaign.sh","scripts/launch_run2_campaign.sh",
          "docs/plans/RUN2_EXTRA_FEATURES_FIVE_MODEL_OSCAR_PLAN.md",
          "docs/contracts/RUN2_EXTRA_FEATURES_CAMPAIGN.md",
          "tests/test_run2_campaign_views.py","tests/test_run2_campaign_data.py",
          "tests/test_run2_campaign_training.py","tests/test_run2_campaign_oscar.py",
          "tests/test_run2_campaign_prepared_reuse.py",
          "tests/test_run2_campaign_ema.py",
          "tests/test_run2_dense_execution.py",
          "tests/test_run2_inputs.py")


def _run(args):
    env={k:v for k,v in os.environ.items() if not k.startswith(("SLURM_","SBATCH_"))}
    result=subprocess.run(args,env=env,text=True,capture_output=True)
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed: {result.stderr.strip()} {result.stdout.strip()}")
    return result.stdout.strip()


def source(commit):
    git=["git","-C",str(PROJECT)]
    if (not re.fullmatch("[0-9a-f]{40}",commit) or _run(git+["rev-parse","HEAD"])!=commit
            or _run(git+["status","--porcelain","--untracked-files=all"])):
        raise ValueError("Use a clean checkout at the exact supplied commit")
    _run(git+["merge-base","--is-ancestor",commit,"origin/main"])
    tracked=set(_run(git+["ls-files"]).splitlines())
    native={p.relative_to(PROJECT).as_posix() for folder in ("run2_campaign","run2_inputs")
            for p in (PROJECT/"src/hlt_classification"/folder).glob("*.py")}
    if not set(REQUIRED).union(native).issubset(tracked):
        raise ValueError("Run2 implementation is missing from the pushed source")
    return dict(project=str(PROJECT),commit=commit,tree=_run(git+["rev-parse","HEAD^{tree}"]),
                worker_sha256=c.sha256_file(PROJECT/WORKER))


def environment():
    if (Path(sys.prefix).resolve()!=RUNTIME.resolve() or os.environ.get("PYTHONNOUSERSITE")!="1"
            or os.environ.get("LD_LIBRARY_PATH","").split(":")[0]!=str(RUNTIME/"lib")):
        raise ValueError("Use the registered Oscar runtime and library path")
    import weaver.nn.model.ParticleTransformer as part
    p=Path(part.__file__).resolve(strict=True)
    if not p.is_relative_to(RUNTIME.resolve()):
        raise ValueError("Weaver is outside the registered environment")
    return dict(runtime=str(RUNTIME),python=sys.version,
                packages={k:metadata.version(k) for k in
                          ("numpy","awkward","uproot","scipy","scikit-learn","torch","weaver-core")},
                particle_transformer=c.sha256_file(p))


def _balanced(spec):
    # Kept as a compatibility seam for the migrated scheduler-journal helpers.
    return True


def _recipe(mode, _=None):
    return c.recipe(mode)


def _job_prefix(_=None):
    return "r2nat_"


def read_spec(path):
    return c.read(path,"SPEC")


def execution_mode(spec):
    if "dense_policy" in spec:
        from . import dense_execution
        if spec["dense_policy"]!=dense_execution.policy() or spec["execution_phase"] not in ("recover","full"):
            raise ValueError("Unexpected dense execution policy/phase")
        return spec["execution_phase"]
    return spec["recipe"]["mode"]


def locations(commit,mode,run):
    if mode not in ("mini","full","recover") or not re.fullmatch("r[1-9][0-9]*",run):
        raise ValueError("Expected mini/full/recover and a run such as r1")
    name="run2_extrafeatures_"+commit[:8]+"_"+run
    return BASE/"checkpoints"/name/mode,SCRATCH/"caches"/name/mode


def decode_task(task):
    match=re.fullmatch(r"(M0HLT|OFFLINE|CONCAT|DE050|DE000)_e(05|10|15|20)",task)
    if not match:
        raise ValueError("Unknown five-epoch task")
    return match[1],int(match[2])


def dependencies(mode):
    if mode=="recover":
        return dict(requalify=[])
    if mode=="mini":
        return dict(prepare=[],miniature=["prepare"])
    if mode!="full":
        raise ValueError("Unknown campaign phase")
    graph=dict(prepare=[]);previous="prepare"
    for stage in c.STAGES:
        for epoch in (5,10,15,20):
            task=f"{stage}_e{epoch:02d}"
            graph[task]=[previous];previous=task
    return graph


def commands(spec):
    out={}
    for task in dependencies(execution_mode(spec)):
        gpu=task!="prepare"
        hours=1 if task=="requalify" else (8 if task=="miniature" else 24)
        memory="32000M" if not gpu else ("64000M" if task=="miniature" else "192000M")
        cpus=6
        if task=="requalify":
            memory="64000M"
        elif task=="prepare" and "dense_policy" in spec:
            cpus=spec["dense_policy"]["prepare_cpus"]
            memory=str(spec["dense_policy"]["prepare_memory_mib"])+"M"
        args=["sbatch","--parsable","--no-requeue","--nodes=1","--ntasks=1","--export=NONE",
              "--account=default","--cpus-per-task="+str(cpus),"--mem="+memory,"--time="+str(hours)+":00:00",
              "--partition="+("gpu" if gpu else "batch"),"--job-name="+_job_prefix()+task,
              "--chdir="+spec["source"]["project"],"--output="+str(Path(spec["root"])/(task+"-%j.out"))]
        if gpu:
            args += ["--qos=norm-gpu","--gres=gpu:l40s:1"]
        out[task]=args+[str(Path(spec["source"]["project"])/WORKER),spec["source"]["project"],
                       spec["root"],str(RUNTIME),task]
    return out


def measurements(spec,cache,fits,capacity,*,preparation=None):
    """Scale exposures, natural validation and unique exports separately; no quality gate."""
    mini,full=c.recipe("mini"),c.recipe("full")
    if set(fits)!=set(c.STAGES) or capacity<=0:
        raise ValueError("Incomplete genuine miniature")
    train=full["draws_per_epoch"]/mini["draws_per_epoch"]
    val=sum(full["quotas"]["validation"])/sum(mini["quotas"]["validation"])
    unique=sum(full["quotas"]["train"])/sum(mini["quotas"]["train"])
    chunks={};gpu={};host={};predicted_cache=0
    predicted_view={view:0. for view in c.LAYOUTS}
    for role in ("train","validation"):
        for view in c.LAYOUTS:
            totals=[0]*6;counts=[0]*6
            for sh in cache["shards"]:
                for row in sh["roles"]:
                    if row["role"]==role:
                        totals=[x+y for x,y in zip(totals,row["view_class_bytes"][view],strict=True)]
                        counts=[x+y for x,y in zip(counts,row["counts"],strict=True)]
            if counts!=mini["quotas"][role]:
                raise ValueError("Miniature packed class coverage differs")
            predicted_view[view]+=sum(size/n*q for size,n,q in zip(totals,counts,full["quotas"][role],strict=True))
    predicted_cache=sum(predicted_view.values())
    home_bytes=0
    unique_ratio=(sum(full["quotas"]["train"])+sum(full["quotas"]["validation"]))/(
        sum(mini["quotas"]["train"])+sum(mini["quotas"]["validation"]))
    builder=sum(sh["builder_seconds"] for sh in cache["shards"])
    fixed=max(600.,cache["seconds"]-builder/4)
    prepare_seconds=fixed+1.5*builder*unique_ratio/4+predicted_cache/(50*1024**2)
    if preparation is not None:
        from . import dense_execution
        dense_execution.check_estimate(preparation["estimate"])
        prepare_seconds=preparation["estimate"]["projected_prepare_seconds"]
        # Use the larger measured storage estimate for each native view.
        predicted_view={view:max(size,preparation["estimate"]["predicted_view_bytes"][view])
                        for view,size in predicted_view.items()}
        predicted_cache=sum(predicted_view.values())
    if not math.isfinite(prepare_seconds) or 1.3*prepare_seconds+1200>24*3600:
        raise ValueError("Review measured full CPU preparation time before release")
    teacher_bytes=(sum(full["quotas"]["train"])-sum(mini["quotas"]["train"]))*134*4
    for stage,r in fits.items():
        if not r["native_replay_exact"] or "L40S" not in r["gpu"].upper():
            raise ValueError("Missing native replay or wrong qualification GPU")
        per_epoch=(r["train_seconds"]/mini["epochs"]*train+r["validation_seconds"]/mini["epochs"]*val
                   +r.get("checkpoint_seconds",0.)/mini["epochs"])
        final_extra=r["selected_replay_seconds"]*val+r["export_seconds"]*unique
        seconds=5*per_epoch+final_extra
        chunks[stage]=seconds
        # Three resident target/logit banks plus normalized OFFLINE keys for DE000.
        extra=len(c.TEACHERS[stage])*teacher_bytes
        if stage=="DE000":
            extra+=(sum(full["quotas"]["train"])-sum(mini["quotas"]["train"]))*128*4
        gpu[stage]=r["gpu_reserved_bytes"]+extra
        host[stage]=2.2*predicted_view[c.VIEWS[stage]]+12*GIB
        if ema.enabled(spec):
            if (r.get("ema",{}).get("policy")!=ema.policy()
                    or r["ema"].get("native_replay_exact") is not True):
                raise ValueError("Missing genuine EMA miniature evidence")
            # Every epoch stores optimizer/RAW state plus the EMA native shadow.
            # Both selected native payloads and paired prediction files are durable.
            home_bytes+=(full["epochs"]*r["epoch_checkpoint_bytes"]+r["native_checkpoint_bytes"]
                         +r["ema"]["checkpoint"]["bytes"]
                         +(r["validation_prediction_bytes"]+r["ema"]["predictions"]["bytes"])*val)
        if (not all(math.isfinite(x) and x>0 for x in (seconds,gpu[stage],host[stage]))
                or 1.3*seconds+1200>24*3600 or 1.15*gpu[stage]+GIB>.94*capacity
                or host[stage]>.9*FULL_MEMORY):
            raise ValueError(f"Review miniature resources before full {stage}: seconds={seconds:.1f}, "
                             f"GPU={gpu[stage]/GIB:.2f} GiB, host={host[stage]/GIB:.2f} GiB")
    # Packed input estimate + four unique target banks + metadata + atomic-write headroom.
    bank=4*sum(full["quotas"]["train"])*(134*4+72)
    scratch=math.ceil((1.25*predicted_cache+bank+10*GIB)/GIB)
    home=max(8,math.ceil((1.25*home_bytes+2*GIB)/GIB))
    return dict(prepare_seconds=prepare_seconds,chunk_seconds=chunks,gpu_reserved_bytes=gpu,host_bytes=host,capacity=capacity,
                predicted_view_bytes=predicted_view,required_scratch_gib=scratch,required_home_gib=home,
                mini_spec=spec["content_hash"],cache_bytes=cache["bytes"])


def _population(spec):
    return c.read(Path(spec["root"])/"population.json","POPULATION",dict(spec=spec["content_hash"]))


def _qualification(spec):
    from . import training
    root=Path(spec["root"]);cache=_population(spec);fits={}
    for stage in c.STAGES:
        training.completed(spec,cache,stage,fits)
    final=c.read(root/"results.json","RESULTS",training._parents(spec,cache,fits))
    q=c.read(root/"qualification.json","QUALIFICATION",dict(spec=spec["content_hash"],results=final["content_hash"]))
    probe=c.read(root/"restart_probe.json","RESTART",dict(spec=spec["content_hash"],population=cache["content_hash"]))
    row=c.read(root/"M0HLT/epoch_01.json","EPOCH")
    if ema.enabled(spec):
        ema_results=c.read(root/"results_ema.json","EMA_RESULTS",training._parents(spec,cache,fits))
        if ema_results["policy"]!=ema.policy():
            raise ValueError("Genuine EMA results differ")
    if (probe["epoch"]!=row["content_hash"] or not q["independent_restart"]
            or q["resources"]!=measurements(spec,cache,fits,q["resources"]["capacity"])):
        raise ValueError("Genuine miniature or independent restart differs")
    _accepted(spec,"miniature",q["attempt"],q["job"])
    _terminal(q["job"],"miniature",success=True)
    return q


def specification(commit,mode,run,reuse_prepared=None,preparation_report=None,recovery_root=None):
    if mode=="recover" or recovery_root is not None:
        from . import dense_execution
        if reuse_prepared is not None:
            raise ValueError("Prepared-cache reuse is unrelated to dense execution recovery")
        return dense_execution.specification(commit,mode,run,preparation_report=preparation_report,recovery_root=recovery_root)
    if preparation_report is not None:
        raise ValueError("Use preparation-report only for recover")
    root,cache=locations(commit,mode,run)
    src,env=source(commit),environment()
    m=frozen.verify(FOUNDATION)
    if m["content_hash"]!=c.MEMBERSHIP:
        raise ValueError("Unexpected frozen membership")
    execution=frozen.read(FOUNDATION/m["execution"]["path"],"SPEC")
    parents=dict(membership=c.MEMBERSHIP)
    quota=None
    if mode=="full":
        if reuse_prepared is not None:
            raise ValueError("Prepared reuse is miniature-only")
        mini=read_spec(root.parent/"mini/campaign_spec.json")
        mini_parents={"membership":c.MEMBERSHIP}
        if "prepared_reuse" in mini:
            from . import prepared_reuse
            prepared_reuse.validate(mini)
            mini_parents["prepared_reuse"]=mini["prepared_reuse"]["content_hash"]
        if (mini["source"]!=src or mini["environment"]!=env or mini["recipe"]!=c.recipe("mini")
                or mini.get("ema")!=ema.policy()
                or mini["foundation"]!=str(FOUNDATION) or mini["parents"]!=mini_parents):
            raise ValueError("A matching genuine Oscar miniature is required")
        quota=_qualification(mini)
        parents["qualification"]=quota["content_hash"]
    spec=c.record("SPEC",parents,run=run,root=str(root),cache=str(cache),foundation=str(FOUNDATION),
                    raw=execution["raw"],source=src,environment=env,recipe=c.recipe(mode),ema=ema.policy(),
                    dependencies=dependencies(mode),resource_proof=quota,
                    evaluation_scope="development_validation",final_test_accessed=False,
                    event_independence_verified=False)
    if reuse_prepared is not None:
        from . import prepared_reuse
        proof=prepared_reuse.binding(reuse_prepared,spec)
        fields={k:v for k,v in spec.items() if k not in ("content_hash","contract","schema_version","parents")}
        spec=c.record("SPEC",dict(parents,prepared_reuse=proof["content_hash"]),**fields,prepared_reuse=proof)
    return spec


def storage_requirements(spec):
    if execution_mode(spec)=="recover":
        return 2,1
    if spec["recipe"]["mode"]=="mini":
        return 2,4
    q=spec["resource_proof"]
    if q is None or q["content_hash"]!=spec["parents"].get("qualification"):
        raise PermissionError("A genuine resource-qualified miniature is required")
    return q["resources"]["required_home_gib"],q["resources"]["required_scratch_gib"]


def _remaining(spec,attempt):
    root=Path(spec["root"])
    phase=execution_mode(spec)
    tasks=list(dependencies(phase))
    if attempt==1:
        return tasks
    for previous in range(1,attempt):
        ledger=c.read(root/f"submit_{previous}/ledger.json","LEDGER",dict(spec=spec["content_hash"]))
        plan=c.read(root/f"submit_{previous}/plan.json","PLAN",dict(spec=spec["content_hash"]))
        if ledger["plan"]!=plan["content_hash"] or set(ledger["jobs"])!=set(plan["tasks"]):
            raise ValueError("Incomplete submission journal; inspect exact scheduler IDs")
        for task,job in ledger["jobs"].items():
            _accepted(spec,task,previous,job)
            _terminal(job,task)
    if phase!="recover" and (root/"population.json").exists():
        cache=_population(spec)
        tasks.remove("prepare")
        if spec["recipe"]["mode"]=="full":
            from . import training
            for stage in c.STAGES:
                folder=root/stage
                if (folder/"training_report.json").exists():
                    training.completed(spec,cache,stage)
                    for end in (5,10,15,20):
                        if stage!="DE000" or end!=20:
                            tasks.remove(f"{stage}_e{end:02d}")
                elif (folder/"epoch_01.json").exists():
                    teachers={k:training.completed(spec,cache,k) for k in c.TEACHERS[stage]}
                    parents=training._parents(spec,cache,teachers)
                    rows,_=training._restore(folder,parents,spec["recipe"],stage)
                    if rows:
                        training._checkpoint(folder,rows[-1])
                    for end in (5,10,15):
                        if len(rows)>=end:
                            tasks.remove(f"{stage}_e{end:02d}")
    finish="qualification.json" if phase in ("mini","recover") else "results.json"
    if (root/finish).exists():
        raise FileExistsError("Campaign is already published")
    return tasks


def validate_worker(root,task,attempt):
    spec=read_spec(Path(root)/"campaign_spec.json")
    phase=execution_mode(spec)
    expected_root,expected_cache=locations(spec["source"]["commit"],phase,spec["run"])
    if (Path(root)!=expected_root or str(root)!=spec["root"] or Path(spec["cache"])!=expected_cache
            or os.environ.get("USER")!="rlyang" or task not in spec["dependencies"]
            or spec["source"]!=source(spec["source"]["commit"]) or spec["environment"]!=environment()
            or spec["recipe"]!=c.recipe("mini" if phase=="recover" else phase)
            or spec.get("ema")!=ema.policy()
            or spec["dependencies"]!=dependencies(phase)
            or spec["parents"]["membership"]!=c.MEMBERSHIP
            or spec["evaluation_scope"]!="development_validation" or spec["final_test_accessed"] is not False
            or os.environ.get("SLURM_JOB_NAME")!=_job_prefix()+task):
        raise ValueError("Foreign Run2 worker, source, environment or recipe")
    job=os.environ["SLURM_JOB_ID"]
    for _ in range(60):
        if (Path(root)/f"submit_{attempt}"/(task+".json")).exists():
            break
        time.sleep(1)
    _accepted(spec,task,attempt,job)
    data.foundation(spec["foundation"])
    if "dense_policy" in spec:
        from . import dense_execution
        dense_execution.validate_spec(spec)
        return spec,job
    if spec["recipe"]["mode"]=="full":
        mini=read_spec(Path(root).parent/"mini/campaign_spec.json")
        q=_qualification(mini)
        if q!=spec["resource_proof"] or q["content_hash"]!=spec["parents"]["qualification"]:
            raise ValueError("Genuine miniature acceptance changed")
    return spec,job


def gpu_device():
    import torch
    if (torch.cuda.device_count()!=1 or "L40S" not in torch.cuda.get_device_name().upper()
            or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("Expected one qualified BF16 L40S")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    return torch.device("cuda")


def restart_probe(root,attempt):
    from . import training
    spec,job=validate_worker(root,"miniature",attempt)
    if spec["recipe"]["mode"]!="mini":
        raise PermissionError("Restart probe is miniature-only")
    cache=_population(spec)
    training.fit(spec,cache,"M0HLT",gpu_device(),job,stop_after_epoch=1)
    row=c.read(Path(root)/"M0HLT/epoch_01.json","EPOCH")
    training._checkpoint(Path(root)/"M0HLT",row)
    return c.publish(Path(root)/"restart_probe.json","RESTART",
                     dict(spec=spec["content_hash"],population=cache["content_hash"]),
                     epoch=row["content_hash"],job=job,attempt=attempt,independent_process=True)


def worker(root,task,attempt):
    root=Path(root)
    spec,job=validate_worker(root,task,attempt)
    (root/f"submit_{attempt}"/(task+".started")).mkdir()
    if task=="prepare":
        if "prepared_reuse" in spec:
            from . import prepared_reuse
            prepared_reuse.prepare(spec,job=dict(id=job,attempt=attempt))
        else:
            workers=spec["dense_policy"]["workers"] if "dense_policy" in spec else 4
            data.prepare(spec,workers=workers,job=dict(id=job,attempt=attempt))
        return
    import torch
    from . import training
    device=gpu_device()
    if task=="requalify":
        from . import dense_execution
        return dense_execution.requalify(spec,device,job,attempt)
    cache=_population(spec)
    if task=="miniature":
        if not (root/"restart_probe.json").exists():
            # New Python/CUDA process commits epoch1, then exits; this process resumes it.
            args=[str(RUNTIME/"bin/python"),"-I","-u","-B",str(PROJECT/"scripts/run2_campaign.py"),
                  "restart-probe",str(root),str(attempt)]
            subprocess.run(args,check=True)
        for stage in c.STAGES:
            training.fit(spec,cache,stage,device,job)
        final=training.summarize(spec,cache)
        fits={}
        for stage in c.STAGES:
            training.completed(spec,cache,stage,fits)
        stats=measurements(spec,cache,fits,torch.cuda.get_device_properties(0).total_memory)
        c.publish(root/"qualification.json","QUALIFICATION",
                  dict(spec=spec["content_hash"],results=final["content_hash"]),
                  job=job,attempt=attempt,gpu=torch.cuda.get_device_name(),resources=stats,independent_restart=True)
        print("OSCAR MINIATURE QUALIFIED",stats,flush=True)
        return
    stage,end=decode_task(task)
    # Verify actual packed footprint as soon as full preparation exists.
    host=2.2*cache["view_bytes"][c.VIEWS[stage]]+12*GIB
    if host>.9*FULL_MEMORY:
        raise RuntimeError("Actual full packed cache exceeds the qualified host-memory margin")
    training.fit(spec,cache,stage,device,job,stop_after_epoch=end if end<20 else None)
    if stage=="DE000" and end==20:
        training.summarize(spec,cache)


# Scheduler journal migrated from run3_pilot/oscar.py; see LEGACY_SOURCE_MAP.md.

def _terminal(job, task, *, success=False, class_balanced=False):
    output = _run(["sacct", "-S", "now-60days", "-n", "-X", "-P", "-j", job,
                   "-o", "JobIDRaw,JobName%80,User,State%40,ExitCode"])
    fields = output.split("|")
    allowed = {"COMPLETED"} if success else {
        "COMPLETED", "FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED", "PREEMPTED", "NODE_FAIL"}
    if (len(output.splitlines()) != 1 or len(fields) < 5
            or fields[:3] != [job, _job_prefix(class_balanced)+task, "rlyang"] or fields[3].split(" ")[0] not in allowed
            or success and fields[4] != "0:0"):
        raise ValueError(f"Check terminal Oscar accounting for {task}, job {job}: {output}")

def _accepted(spec, task, attempt, job):
    if not re.fullmatch("[1-9][0-9]*", job) or type(attempt) is not int or attempt < 1:
        raise ValueError("Invalid job or attempt")
    folder = Path(spec["root"])/f"submit_{attempt}"
    plan = c.read(folder/"plan.json", "PLAN", dict(spec=spec["content_hash"]))
    row = c.read(folder/(task+".json"), "JOB", dict(plan=plan["content_hash"]))
    request = c.read(folder/(task+".request.json"), "REQUEST", dict(plan=plan["content_hash"]))
    deps = [c.read(folder/(k+".json"), "JOB", dict(plan=plan["content_hash"]))["job"]
            for k in spec["dependencies"][task] if k in plan["tasks"]]
    if (plan["attempt"] != attempt or row["dependencies"] != deps
            or request["command"] != _command(commands(spec)[task], deps, attempt)
            or row["job"] != job or row["task"] != task or plan["commands"][task] != commands(spec)[task]
            or row["attempt"] != attempt):
        raise ValueError("Unbound Slurm job")
    return row

def _command(template, deps, attempt):
    options = ["--dependency=afterok:"+":".join(deps), "--kill-on-invalid-dep=yes"] if deps else []
    return ["sbatch", *options, *template[1:], str(attempt)]

def submit(spec, home_gib, scratch_gib, attempt, execute=None):
    mode = execution_mode(spec)
    if spec["dependencies"] != dependencies(mode) or spec["recipe"] != _recipe("mini" if mode=="recover" else mode, _balanced(spec)):
        raise ValueError("Unregistered schedule or job dependencies")
    if mode == "full" and not spec["parents"].get("qualification"):
        raise PermissionError("Run the matching miniature first")
    if os.environ.get("USER") != "rlyang" or not re.search(
            r"(?m)^\s*ClusterName\s*=\s*slurmctld\s*$", _run(["scontrol", "show", "config"])):
        raise PermissionError("Submission is limited to the registered Oscar site")
    if type(attempt) is not int or not 1 <= attempt <= 20:
        raise ValueError("Invalid submission attempt")
    home_needed,scratch_needed=storage_requirements(spec)
    for path, needed, free in ((BASE,home_needed,home_gib),(SCRATCH,scratch_needed,scratch_gib)):
        if free < needed or shutil.disk_usage(path).free < needed*GIB:
            raise ValueError(f"Need {needed} GiB available at {path}")
    if data.foundation(spec["foundation"])["content_hash"] != spec["parents"]["membership"]:
        raise ValueError("Unexpected Oscar bundle")
    root = Path(spec["root"])
    folder = root/f"submit_{attempt}"
    path = root/"campaign_spec.json"
    if execute is None and attempt == 1 and not path.exists():
        root.mkdir(parents=True, exist_ok=False)
        Path(spec["cache"]).mkdir(parents=True, exist_ok=False)
        write_immutable_json(path, spec)
    if (read_spec(path) != spec or not Path(spec["cache"]).is_dir()
            or (folder/"claimed").exists() or (root/f"submit_{attempt+1}").exists()):
        raise ValueError("Changed, missing or already submitted campaign. Inspect its exact ledger.")
    tasks = _remaining(spec, attempt)
    cmds = commands(spec)
    plan = c.record("PLAN", dict(spec=spec["content_hash"]), attempt=attempt,
                    tasks=tasks, commands={task: cmds[task] for task in tasks})
    if execute is None:
        for task in tasks:
            command = cmds[task]
            print(" ".join(command + [str(attempt)]), "afterok", spec["dependencies"][task], flush=True)
            print(task, _run(["sbatch", "--test-only", *command[1:], str(attempt)]), flush=True)
        write_immutable_json(folder/"plan.json", plan)
        print(f"Dry run only. No jobs submitted.\nRoot {root}\nPlan {plan['content_hash']}")
        return
    if execute != plan["content_hash"] or c.read(folder/"plan.json", "PLAN") != plan:
        raise PermissionError("Review and supply the exact dry-run plan digest")
    (folder/"claimed").mkdir()
    jobs = {}
    for task in tasks:
        deps = [jobs[k] for k in spec["dependencies"][task] if k in jobs]
        command = _command(cmds[task], deps, attempt)
        c.publish(folder/(task+".request.json"), "REQUEST", dict(plan=execute), command=command)
        job = _run(command).split(";")[0]
        if not re.fullmatch("[1-9][0-9]*", job):
            raise RuntimeError("Ambiguous sbatch result. Inspect request journal before any retry.")
        c.publish(folder/(task+".json"), "JOB", dict(plan=execute),
                  attempt=attempt, task=task, job=job, dependencies=deps)
        jobs[task] = job
        print(f"QUEUED {task} {job}", flush=True)
    c.publish(folder/"ledger.json", "LEDGER", dict(spec=spec["content_hash"]), jobs=jobs, plan=execute)
    print("Registered all jobs in", folder/"ledger.json")

