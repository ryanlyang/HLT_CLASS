"""Explicit same-source recovery plans from fresh exact-ID accounting and epochs."""
from pathlib import Path
import subprocess

from . import artifacts as a,contracts as c,registry as r,execution,submission
from .checkpoints import Store

TERMINAL = frozenset(("COMPLETED","FAILED","CANCELLED","TIMEOUT","OUT_OF_MEMORY","NODE_FAIL","PREEMPTED","BOOT_FAIL","DEADLINE","REVOKED"))


def accounting(job_ids):
    if not job_ids or any(type(x) is not int or x<=0 for x in job_ids): raise ValueError("Exact accepted scheduler IDs required")
    result=subprocess.run(["sacct","--noheader","--parsable2","--jobs="+",".join(map(str,job_ids)),
        "--format=JobIDRaw,State,Comment,WorkDir"],capture_output=True,text=True,check=True)
    rows=[]
    for line in result.stdout.splitlines():
        parts=line.split("|")
        if len(parts) not in (4,5): raise ValueError("Unexpected exact accounting response")
        job,state,comment,workdir=parts[:4]
        if not job.isdigit(): continue  # steps are not allocation identities
        if int(job) in job_ids: rows.append(dict(job_id=int(job),state=state.split()[0].removesuffix("+"),comment=comment,workdir=workdir))
    return rows


def plan(root,task,*,records=None):
    root=Path(root).resolve(); submission._task(task)
    spec,values=execution.load(root)
    prior=submission.latest(root,task)
    if prior is None or prior[1] is None: raise PermissionError("Recovery needs an unambiguous accepted prior attempt")
    attempts=submission._attempts(root,task)
    ledgers=[submission.journal(root,task,int(p.name))[1] for p in attempts]
    if any(v is None for v in ledgers): raise PermissionError("Reconcile every ambiguous prior attempt first")
    ids=[v["job_id"] for v in ledgers]
    observations=accounting(ids) if records is None else records
    for accepted in ledgers:
        matching=[x for x in observations if x.get("job_id")==accepted["job_id"]]
        if len(matching)!=1 or matching[0].get("state") not in TERMINAL or matching[0].get("comment")!=accepted["comment"] or matching[0].get("workdir")!=spec["project_dir"]:
            raise PermissionError("Every exact prior allocation must be freshly observed terminal with matching campaign identity")
    folder=root/"fits"/task; history=[]
    if (folder/"fit.json").exists(): raise PermissionError("Published fits are verified or explicitly versioned; they are not retrained by recovery")
    if (folder/"initialization.json").exists():
        init=c.validate(a.read(folder,"initialization.json"),"INITIALIZATION")
        arch=c.validate(a.read(folder,"architecture.json"),"ARCHITECTURE")
        if arch["parents"] != dict(source=values["source"]["content_hash"]): raise ValueError("Recovery architecture/source differs")
        # Recover immutable parent bindings from the first committed epoch.
        first=folder/"epochs/01/epoch.json"
        if first.exists():
            frame=c.validate(a.read(first.parent,first.name),"EPOCH")
            bound=frame["parents"].copy(); bound.pop("previous_epoch",None)
            if bound.get("spec")!=spec["content_hash"] or bound.get("initialization")!=init["content_hash"] or bound.get("architecture")!=arch["content_hash"]:
                raise ValueError("Recovery epoch source/initializer lineage differs")
            store=Store(folder,task,parents=bound)
            history=store.history(); store.restore()  # authenticate full retained payload before admission
    return c.artifact("RESUME_PLAN",parents=dict(spec=spec["content_hash"],prior_acceptance=prior[1]["content_hash"],
        **{"last_epoch":history[-1]["content_hash"]} if history else {}),
        task=task,admissible=True,prior_job_id=prior[1]["job_id"],next_attempt=len(attempts),
        observed_accounting=observations,committed_epochs=len(history),
        mode="resume_helper_journal" if task in submission.HELPERS else "export_only" if len(history)==20 else "same_source_exact_epoch_resume" if history else "same_source_fresh_restart",
        automatic_submission=False,source_unchanged=True)
