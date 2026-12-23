"""Bind the four replacement ladders to the already published Hydra OFFLINE fit."""
from __future__ import annotations

from pathlib import Path
from . import contracts as c, design as cfg

SOURCE = "6751f1bfbdfea13768e8f3fdf82eafbbc06bbdf9fcbeabd38450c15aa4170b2f"
SPEC = "a62845d2a65467aae02b9a8c32d16cc5565fdd0d99d84e654da60c67e672e28e"
OFFLINE = "06c42c61c59eb4795488b2ef61316fbd84c02d32241f90e48be82cc6938e4db3"
ROOT = Path(cfg.BASE)/"runs"/("six_"+SOURCE[:16]+"_r1")/"preferred"
AUTH = "AUTHORIZE_PUBLIC_JC2_WEAKER_FOUR_V2"


def original(spec=None):
    from .controller import check_authorization
    old=c.read_record(ROOT/"spec.json","SPEC",SPEC)
    check_authorization(ROOT,old)
    if spec is not None:
        layout=spec["layout"]
        cfg.require(cfg.reuse_offline(layout) and spec["parents"]["original"]==SPEC
                and spec["parents"]["offline"]==OFFLINE and spec["membership"]==old["membership"]
                and (layout!="weaker" or spec["parents"]["retained"]==cfg.RETAINED)
                and spec["design"]==cfg.design(layout),"Wrong replacement design")
    cfg.require(old["parents"]["source"]==SOURCE and old["design"]==cfg.design("preferred")
                and old["parents"]["membership"]==cfg.MEMBERSHIP
                and c.job_for(ROOT,old,"OFFLINE")=="370773","Changed original campaign")
    fit=c.read_record(ROOT/"fits/OFFLINE/fit.json","FIT",OFFLINE)
    cfg.require(fit["job"]=="370773" and fit["stage"]=="OFFLINE","Unexpected OFFLINE")
    if spec is None or spec["layout"]=="weaker":
        for v,j in cfg.RETAINED.items():
            cfg.require(c.job_for(ROOT,old,v+"_report")==j,"Changed retained job")
    return old


def validate_offline(spec=None):
    """Check payloads and the original TRAIN/validation lineage before any new fit."""
    from ..run3_pilot import contracts as files
    from . import inputs, views
    old=original(spec)
    fit=inputs.result(ROOT,old,"Direct","OFFLINE")
    cfg.require(fit["content_hash"]==OFFLINE,"Wrong teacher")
    path=inputs.folder(ROOT,"Direct","OFFLINE")
    files.verified(path,fit["bank"],"train.npz")
    for mode in cfg.READOUTS:
        item=fit["selected"][mode]
        files.verified(path,item["checkpoint"],mode+".pt")
        files.verified(path,item["predictions"],mode+".npz")
    manifest=views.read(ROOT,old,None,"offline")
    for row in manifest["rows"]:
        files.verified(ROOT/"offline",views.pv.payload(row["payload"]),f"offline_{row['index']:03d}.npz")
    print("VERIFIED ORIGINAL OFFLINE",OFFLINE,flush=True)


def external_jobs(spec,task):
    if spec["layout"]!="weaker" or task!="summary":
        return []
    from .controller import command
    original(spec)
    ids=list(cfg.RETAINED.values())
    lines=command("sacct","-X","-n","-P","-j",",".join(ids),"--format=JobID,JobName%60,State,ExitCode,User")
    rows={r[0]:r[1:] for r in (line.split("|") for line in lines.splitlines()) if r[0] in ids}
    pending=[]
    for view,job in cfg.RETAINED.items():
        name,state,exit_code,user=rows[job]
        cfg.require(name=="jc6_"+view+"_report" and user=="rlyang","Unrecognized retained report")
        if state=="COMPLETED" and exit_code=="0:0":
            cfg.require(c.read_record(ROOT/view/"results.json","REPORT")["job"]==job,"Missing retained report")
        else:
            cfg.require(state in ("PENDING","RUNNING","COMPLETING","CONFIGURING"),"Inspect retained report "+job)
            pending.append(job)
    return pending


def confirm(root,spec,jobs):
    """Cross-check receipts and accounting after submission. Never issue another job."""
    import time
    from .controller import command
    graph=cfg.plan(spec["layout"])
    cfg.require(list(graph)==list(jobs) and len(set(jobs.values()))==len(graph),"Unexpected job list")
    for task,(_,deps) in graph.items():
        job=c.job_for(root,spec,task)
        intent=c.read_record(root/"intents"/(task+".json"),"INTENT")
        parents=[jobs[d] for d in deps]
        extra=intent["dependencies"][len(parents):]
        cfg.require(job==jobs[task] and intent["parents"]=={"spec":spec["content_hash"]}
                    and intent["task"]==task and intent["dependencies"][:len(parents)]==parents
                    and (not extra or spec["layout"]=="weaker" and task=="summary"
                         and set(extra)<=set(cfg.RETAINED.values())),
                    "Unexpected receipt "+task)
    for _ in range(12):
        result=command("sacct","-X","-n","-P","-j",",".join(jobs.values()),
                       "--format=JobID,JobName%60,State,User")
        rows={v[0]:v[1:] for v in (line.split("|") for line in result.splitlines())}
        if all(j in rows for j in jobs.values()):
            break
        time.sleep(3)
    print(result,flush=True)
    for task,job in jobs.items():
        name,state,user=rows[job]
        prefix={"soft3":"jcS3_", "soft3retry":"jcS3r_", "ipsafe":"jcIP_", "directw":"jcDWr_"}.get(spec["layout"],"jcW_")
        cfg.require(name==prefix+task and user=="rlyang" and
                    state in ("PENDING","RUNNING","CONFIGURING","COMPLETING","COMPLETED"),
                    "Check job "+job)
    print("VERIFIED",spec["layout"].upper(),"SUBMISSION",len(jobs),spec["content_hash"],flush=True)
