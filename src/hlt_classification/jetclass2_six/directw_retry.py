"""Resume the 500k DirectW study without modifying the failed attempt."""
from __future__ import annotations

from pathlib import Path
import os
import shutil
import tempfile
import time

from . import contracts as c, design as cfg, revision

SOURCE="dce3959697200fab861929b6731d02b77424e6d355d06357695faa171ad14bff"
ROOT=Path(cfg.BASE)/"runs"/("six_"+SOURCE[:16]+"_r1")/"weaker"
JOBS=dict(prepare="371371",DirectW_views="371372",DirectW_half="371373",
          DirectW_M0HLT="371374",DirectW_CONCAT="371375",DirectW_DirectKD="371376",
          DirectW_DE050="371377",DirectW_DE000="371378",DirectW_report="371379",summary="371404")
FITS={"DirectW_DirectKD":"894e91a54c3202d0ece1e917ee9cad56adef95c94e9b760a20692693616705b4"}
VIEWS={"hlt":"47ba3636689e3490dad7f7cda5e8bf0a7f9c1d0bbbd125465360172354ea36ec",
       "half":"a47bae864321d9b42801a443d4c249c90d63cc6d0f22f3a93c852ac8985ba4d0"}
REPORTS={
    "SoftW":"58773a451b120810d06810f634b3dda6105d9d50e1f769b76b2870acd2d61e39",
    "IPW":"37fe99e05518874f2882319fb7537a0ffdc2a7ed216881628486a9c7060c179c",
    "CellsW":"77f913f694dea0403963c893b2b0615c4f7746ea1c32eb6834bc4801e201062e",
    "Crowd":"8790365d18f8716b055079964bdfdb3e0114822f6b78f4d0bdf6645649d6a87c",
    "Combined":"6e24ec33e372c0740da4d8d6680fd418478995d536fa06d227d0f3ab486e3bc7",
}
ANCHORS=dict(source=SOURCE,jobs=JOBS,views=VIEWS,fits=FITS,reports=REPORTS,
             spec="1b818efb363ca647d453c48538460c7b180f0388966c3aeb91b5ece0714cb9ee",
             authorization="e6f78c829aaf8f5d20cb985c6c2ed317eb4bbe00e42bed9705eec34d3fe8755b")


def original(spec):
    old=c.read_record(ROOT/"spec.json","SPEC",ANCHORS["spec"])
    cfg.require(spec["layout"]=="directw" and spec["parents"]["reused"]==ANCHORS
                and spec["membership"]==old["membership"] and spec["design"]==cfg.design("directw")
                and old["parents"]["source"]==SOURCE and old["design"]==cfg.design("weaker")
                and old["design"]["recipes"]["DirectW"]==spec["design"]["recipes"]["DirectW"],
                "DirectW registration differs")
    return old


def retained(spec):
    old=original(spec)
    first=revision.original(old)
    for view,key in REPORTS.items():
        folder,run=(revision.ROOT,first) if view in cfg.RETAINED else (ROOT,old)
        obj=c.read_record(folder/view/"results.json","REPORT",key)
        cfg.require(obj["parents"]["OFFLINE"]==revision.OFFLINE and obj["view"]==view
                    and obj["parents"]["spec"]==run["content_hash"]
                    and obj["job"]==c.job_for(folder,run,view+"_report"),"Foreign retained report")
        yield folder,run,view


def check_registration(spec):
    from .controller import check_authorization
    old=original(spec)
    c.read_record(ROOT/"authorization.json","AUTH",ANCHORS["authorization"])
    check_authorization(ROOT,old)
    cfg.require(all(c.job_for(ROOT,old,k)==j for k,j in JOBS.items()),"Original job binding differs")
    for kind,key in VIEWS.items():
        c.read_record(ROOT/"DirectW"/kind/"manifest.json","VIEW",key)
    c.read_record(ROOT/"fits/DirectW_DirectKD/fit.json","FIT",FITS["DirectW_DirectKD"])
    cfg.require(not any((ROOT/"fits/DirectW_CONCAT").glob("*"))
                and not any((ROOT/"fits"/("DirectW_"+s)).exists() for s in ("DE050","DE000"))
                and not (ROOT/"DirectW/results.json").exists(),"Inspect existing DirectW outputs")
    list(retained(spec))
    return old


def check_history(spec):
    from .controller import command
    check_registration(spec)
    lines=command("sacct","-X","-n","-P","-j",",".join(JOBS.values()),
                  "--format=JobID,JobName%60,State%40,ExitCode,User,NodeList%40")
    rows={f[0]:f[1:] for f in (line.split("|") for line in lines.splitlines())}
    for task,job in JOBS.items():
        cfg.require(job in rows,"Missing accounting "+job)
        name,state,code,user,node=rows[job]
        if task=="DirectW_CONCAT":
            valid=(state,code,node)==("FAILED","1:0","gpu2601")
        elif task in ("DirectW_DE050","DirectW_DE000","DirectW_report","summary"):
            valid=state.startswith("CANCELLED")
        else:
            valid=(state,code)==("COMPLETED","0:0")
        cfg.require(valid and user=="rlyang" and name=="jcW_"+task,"Unexpected original job "+job)
    print("DirectW failure and retained reports verified",flush=True)


def validate_payloads(root,spec):
    from ..run3_pilot import contracts as files
    from . import inputs, views
    old=check_registration(spec)
    revision.validate_offline(spec)
    for kind,key in VIEWS.items():
        cfg.require(views.read(ROOT,old,"DirectW",kind)["content_hash"]==key,"Wrong old view")
    fit=inputs.result(root,spec,"DirectW","DirectKD")
    path=inputs.folder(root,"DirectW","DirectKD",spec)
    for mode in cfg.READOUTS:
        sel=fit["selected"][mode]
        files.verified(path,sel["checkpoint"],mode+".pt")
        files.verified(path,sel["predictions"],mode+".npz")
    c.publish(root/"reused.json","REUSE",dict(spec=spec["content_hash"],reused=ANCHORS),
              job=c.job_for(root,spec,"prepare"))
    print("Verified original DirectKD checkpoints and predictions",flush=True)


def check_receipt(root,spec):
    obj=c.read_record(root/"reused.json","REUSE")
    cfg.require(obj["parents"]==dict(spec=spec["content_hash"],reused=ANCHORS)
                and obj["job"]==c.job_for(root,spec,"prepare"),"DirectW reuse receipt differs")


def check_rebuild(spec,kind,rows):
    """Only the original ordered, byte-identical particle arrays can feed this comparison."""
    from . import views
    obj=views.read(ROOT,original(spec),"DirectW",kind)
    cfg.require(obj["content_hash"]==VIEWS[kind] and len(rows)==len(obj["rows"])==56
                and all(x["index"]==y["index"] and x["payload"]==y["payload"]
                        for x,y in zip(rows,obj["rows"])),
                "Rebuilt DirectW shards differ from original "+kind)
    print("Verified 56 rebuilt DirectW",kind,"shards against original hashes",flush=True)


def scratch_directory(required):
    """Check actual stage requirements on both local filesystems before staging."""
    need=required+2*2**30
    available={}
    for path in (Path(tempfile.gettempdir()),Path("/dev/shm")):
        if not path.is_dir() or not os.access(path,os.W_OK|os.X_OK):
            continue
        free=shutil.disk_usage(path).free
        available[str(path)]=free
        # Keep at least 24 GiB of the 36 GiB full allocation for workers.
        if free>=need and (path!=Path("/dev/shm") or need<=12*2**30):
            print("DirectW scratch",path,"free bytes",free,"required with margin",need,flush=True)
            return path
    raise OSError(f"DirectW needs {need} local bytes, available {available}")


def observe_start(root,jobs):
    """Follow preparation and the original failure point. Never issue another job."""
    from .controller import command
    offsets={k:0 for k in ("prepare","DirectW_views","DirectW_half","DirectW_M0HLT","DirectW_CONCAT")}
    for _ in range(90):
        for task in offsets:
            log=root/f"{task}-{jobs[task]}.out"
            if log.is_file():
                with log.open(errors="replace") as stream:
                    stream.seek(offsets[task])
                    text=stream.read()
                    offsets[task]=stream.tell()
                if text:
                    print(text,end="",flush=True)
                    if "Traceback (most recent call last)" in text:
                        print("Inspect",log,flush=True)
                        return
                    if task=="DirectW_CONCAT" and "CONCAT epoch 1 batch" in text:
                        return
        time.sleep(10)
    print(command("sacct","-X","-n","-P","-j",",".join(jobs.values()),
                  "--format=JobID,State,ExitCode,NodeList"),flush=True)
