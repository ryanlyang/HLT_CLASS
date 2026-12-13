"""Durable exact-ID Slurm intents; ambiguous acceptance never retries implicitly."""
import os
from pathlib import Path
import re
import subprocess

from . import artifacts as a,contracts as c,registry as r

HELPERS = ("release","report")
ID = re.compile(r"[1-9][0-9]*")


def _task(task):
    if task not in HELPERS: r.cell(task)
    return task


def comment(spec_hash,task,attempt):
    _task(task)
    if type(attempt) is not int or attempt < 0: raise ValueError("Invalid attempt identity")
    return f"td600k:{spec_hash[:20]}:{task}:a{attempt:04d}"


def _attempts(root,task):
    _task(task)
    folder = Path(root)/"attempts"/task
    paths = sorted(folder.iterdir()) if folder.exists() else []
    if any(not p.is_dir() or not re.fullmatch(r"[0-9]{4}",p.name) for p in paths):
        raise ValueError("Unexpected attempt-directory inventory")
    if [int(p.name) for p in paths] != list(range(len(paths))): raise ValueError("Noncontiguous accepted attempts")
    return paths


def journal(root,task,attempt):
    folder = Path(root)/"attempts"/_task(task)/f"{attempt:04d}"
    intent = c.validate(a.read(folder,"intent.json"),"SUBMISSION_CLAIM")
    if intent["task"] != task or intent["attempt"] != attempt:
        raise ValueError("Submission claim identity differs")
    accepted = None
    if (folder/"accepted.json").exists():
        accepted = c.validate(a.read(folder,"accepted.json"),"SUBMISSION_LEDGER",dict(intent=intent["content_hash"]))
        if (accepted["task"] != task or accepted["attempt"] != attempt or type(accepted["job_id"]) is not int
                or accepted["job_id"] <= 0 or accepted["comment"] != intent["comment"]
                or accepted["spec_hash"] != intent["spec_hash"] or accepted["profile"] != intent["profile"]):
            raise ValueError("Accepted scheduler identity differs from intent")
    return intent,accepted


def latest(root,task):
    paths = _attempts(root,task)
    return None if not paths else journal(root,task,len(paths)-1)


def accepted_attempt(root,task,job_id):
    matches = []
    for path in _attempts(root,task):
        _,value = journal(root,task,int(path.name))
        if value is not None and value["job_id"] == job_id: matches.append(value)
    if len(matches) != 1: raise PermissionError("Exact job ID has no unique accepted campaign journal")
    if latest(root,task)[1] != matches[0]: raise PermissionError("Superseded attempt cannot write campaign artifacts")
    return matches[0]


def command_plan(spec,resources,*,technical=False):
    project = Path(spec["project_dir"])
    nodes = []
    deps = r.dependencies()
    for task in r.fits():
        profile = resources["task_profiles"][task]
        nodes.append(dict(task=task,role=r.cell(task)["role"],profile=profile,
            dependencies=list(deps[task]),dependency_type="afterok",worker=str(project/"sbatch/luka_target_diversity_600k_hydra_fit.sh")))
    for name in HELPERS:
        if name not in resources.get("helper_profiles",{}): raise ValueError("Measured release/report resource profile missing")
        nodes.append(dict(task=name,role="helper",profile=name,dependencies=list(r.fits()) if name == "report" else [],
            dependency_type="afterany" if name == "report" else None,
            worker=str(project/f"sbatch/luka_target_diversity_600k_hydra_{name}.sh")))
    return c.artifact("COMMAND_PLAN",technical=technical,parents=dict(spec=spec["content_hash"],resources=resources["content_hash"]),
        execution_admitted=True,source_bound=True,scientific_fits=122,helper_jobs=2,
        no_scientific_submission=True,nodes=nodes,authorization_required=c.AUTH)


def validate_plan(plan,spec,resources):
    c.validate(plan,"COMMAND_PLAN")
    if plan != command_plan(spec,resources): raise ValueError("Command plan differs from admitted execution")
    return plan


def _run(argv):
    return subprocess.run(argv,capture_output=True,text=True,check=False)


def _accept(folder,intent,job_id,*,method,evidence):
    value = c.artifact("SUBMISSION_LEDGER",parents=dict(intent=intent["content_hash"]),task=intent["task"],
        attempt=intent["attempt"],job_id=job_id,comment=intent["comment"],spec_hash=intent["spec_hash"],
        profile=intent["profile"],acceptance_method=method,evidence=evidence)
    return a.publish(folder,"accepted.json",value)


def submit(root,task,*,spec,resources,plan,authorization,dependency_ids=(),resume=None,runner=_run):
    if authorization != c.AUTH: raise PermissionError("Full campaign submission requires explicit reviewed authorization")
    validate_plan(plan,spec,resources)
    if runner is _run:
        from . import execution
        admitted,values = execution.load(root,verify_runtime=True)
        if admitted != spec or values["resources"] != resources: raise ValueError("Live submission differs from on-disk admitted execution")
        grant = c.validate(a.read(root,"control/authorization.json"),"SUBMISSION_CLAIM",
            dict(spec=spec["content_hash"],command_plan=plan["content_hash"]))
        if grant.get("authorization") != authorization or grant.get("scientific_fits") != 122:
            raise PermissionError("Reviewed complete release authorization is absent")
    node = next(n for n in plan["nodes"] if n["task"] == _task(task))
    prior = latest(root,task)
    if prior is not None and resume is None:
        if prior[1] is None: raise RuntimeError("Ambiguous prior intent requires exact scheduler reconciliation")
        return prior[1]  # idempotent release; never resubmit a failed job implicitly
    attempt = len(_attempts(root,task))
    if resume is not None:
        c.validate(resume,"RESUME_PLAN")
        if (prior is None or prior[1] is None or resume.get("admissible") is not True or resume["task"] != task
                or resume["parents"].get("spec") != spec["content_hash"]
                or resume["prior_job_id"] != prior[1]["job_id"] or resume["next_attempt"] != attempt):
            raise PermissionError("Explicit resume plan does not match exact prior attempt")
    elif attempt: raise PermissionError("A new attempt needs an explicit resume plan")
    if any(type(x) is not int or x <= 0 for x in dependency_ids) or len(set(dependency_ids)) != len(dependency_ids):
        raise ValueError("Invalid exact producer job IDs")
    if len(dependency_ids) != len(node["dependencies"]):
        raise ValueError("Every producer must have an exact accepted dependency ID")
    for producer,job in zip(node["dependencies"],dependency_ids):
        parent=latest(root,producer)
        if parent is None or parent[1] is None or parent[1]["job_id"]!=job or parent[1]["spec_hash"]!=spec["content_hash"]:
            raise ValueError("Dependency ID does not belong to the declared producer's current accepted attempt")
    profile = resources["helper_profiles"][task] if task in HELPERS else resources["profiles"][node["profile"]]
    folder = Path(root)/"attempts"/task/f"{attempt:04d}"
    folder.parent.mkdir(parents=True,exist_ok=True)
    folder.mkdir(exist_ok=False)  # exclusive claim survives every ambiguous exit
    tag = comment(spec["content_hash"],task,attempt)
    seconds = profile["time_seconds"]
    argv = ["sbatch","--parsable",f"--comment={tag}",f"--job-name=td6-{task}",
        f"--partition={profile['partition']}",f"--account={profile['account']}",f"--qos={profile['qos']}",
        f"--cpus-per-task={profile['cpus']}",f"--mem={profile['memory_mib']}M",f"--time={seconds//60+bool(seconds%60)}",
        f"--chdir={spec['project_dir']}",f"--output={folder.resolve()}/slurm-%j.out","--export=NONE","--kill-on-invalid-dep=yes"]
    if task not in HELPERS:
        argv += ["--nodes=1","--ntasks=1",f"--gres=gpu:{profile['gpu_type']}:{profile['gpu_count']}"]
    if dependency_ids: argv.append("--dependency="+node["dependency_type"]+":"+":".join(map(str,dependency_ids)))
    argv += [node["worker"],str(Path(root).resolve()),str(Path(spec["project_dir"]).resolve()),
             spec["python_executable"],task,str(attempt),spec["library_directory"]]
    intent = c.artifact("SUBMISSION_CLAIM",parents=dict(spec=spec["content_hash"],command_plan=plan["content_hash"]),
        task=task,attempt=attempt,spec_hash=spec["content_hash"],profile=node["profile"],comment=tag,
        dependency_job_ids=list(dependency_ids),argv=argv,resume_plan=None if resume is None else resume["content_hash"])
    a.publish(folder,"intent.json",intent)
    if resume is not None: a.publish(folder,"resume_plan.json",resume)
    # A crash after sbatch and before accepted.json is deliberately not retried.
    response = runner(argv)
    a.publish(folder,"scheduler_response.json",dict(returncode=response.returncode,stdout=response.stdout,stderr=response.stderr))
    result = response.stdout.strip().split(";")
    if response.returncode != 0 or len(result)>2 or not ID.fullmatch(result[0]):
        raise RuntimeError("Scheduler response is not unambiguous acceptance; retained claim requires reconciliation")
    return _accept(folder,intent,int(result[0]),method="sbatch_parsable",evidence=dict(response=a.reference(folder,"scheduler_response.json")))


def reconcile(root,task,attempt,records):
    """Caller supplies fresh exact accounting rows; absence never authorizes resubmission."""
    intent,accepted = journal(root,task,attempt)
    if accepted is not None: return accepted
    matches = [x for x in records if x.get("comment") == intent["comment"]]
    if len(matches) != 1 or not ID.fullmatch(str(matches[0].get("job_id",""))):
        raise RuntimeError("Exact accounting has no unique accepted job; preserve claim")
    row = matches[0]
    if row.get("workdir") != next(x.removeprefix("--chdir=") for x in intent["argv"] if x.startswith("--chdir=")):
        raise ValueError("Accounting working directory differs from intent")
    return _accept(Path(root)/"attempts"/task/f"{attempt:04d}",intent,int(row["job_id"]),
                   method="exact_accounting_reconciliation",evidence=dict(accounting=row))


def release(root,*,spec,resources,plan,authorization,runner=_run):
    """Runs in the durable CPU helper; queue parents before children with the true DAG."""
    accepted = {}
    pending = list(r.fits())
    dependencies = r.dependencies()
    while pending:
        ready = [task for task in pending if set(dependencies[task]) <= accepted.keys()]
        if not ready: raise ValueError("Release DAG cannot make progress")
        for task in ready:
            ids = [accepted[p]["job_id"] for p in dependencies[task]]
            accepted[task] = submit(root,task,spec=spec,resources=resources,plan=plan,
                authorization=authorization,dependency_ids=ids,runner=runner)
            pending.remove(task)
    accepted["report"] = submit(root,"report",spec=spec,resources=resources,plan=plan,
        authorization=authorization,dependency_ids=[accepted[t]["job_id"] for t in r.fits()],runner=runner)
    return accepted
