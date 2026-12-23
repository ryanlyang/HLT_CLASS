"""Resume the failed SoftW 3M ladder in a separate, immutable run directory."""
from __future__ import annotations

from datetime import timedelta
import os
from pathlib import Path
import tempfile

from . import contracts as c, design as cfg

SOURCE = "e1e485cc60130664dd3141d90450b9827205a1b23f6958d2a08ff19b5d7cdc56"
ROOT = Path(cfg.BASE)/"runs"/("six_"+SOURCE[:16]+"_r1")/"soft3"
FITS = {
    "OFFLINE": "050aa641c90e72233996fef275565f16e509316233d8bca341a7ee7736d25e93",
    "SoftW_M0HLT": "4f4a233ecc55e650a5b01c80c314aebba4d22a410ed116fd645e5c34cf6cef81",
    "SoftW_DirectKD": "921eafd0de065a46efe2045bcef7b533b0d15710eb97f1b3aa0c245083c925ab",
    "SoftW_CONCAT": "2b634503f15cb26e354978c087cf944345cb218ff6114f968aa1024ddd6eb4bd",
}
VIEWS = {
    "offline": "cc5a19fe6794abe81f632391a2aa7e910a10b97b09b769e289d5a0df626f2866",
    "hlt": "63ae9f157de06e0123eae5e867855b4f2d5295c0c03e02c5e479f0b99ffcca07",
    "half": "1699625baa907afb587a3aeabb85ecd9c87e1cdfc51f76764797399dcca0308f",
}
JOBS = dict(prepare="371606", OFFLINE="371607", SoftW_views="371608", SoftW_half="371609",
            SoftW_M0HLT="371610", SoftW_CONCAT="371611", SoftW_DirectKD="371612",
            SoftW_DE050="371613", SoftW_DE000="371614", SoftW_report="371615", summary="371616")
ANCHORS = dict(source=SOURCE, fits=FITS, views=VIEWS, jobs=JOBS,
               spec="6ac83784309fdc57d4559582b3176cae40feca5c3a50ed18ff49eb554c467c8c",
               qualified="b123a5e4af5b078014d3bb67b9e494dd5f78b0f1017df6a9bf6a877edf285d2f",
               commit="695225b13ac0b9f0bfcd02529054c95d5d207656")


def original(spec):
    old=c.read_record(ROOT/"spec.json","SPEC",ANCHORS["spec"])
    cfg.require(spec["layout"]=="soft3retry" and spec["parents"]["reused"]==ANCHORS
                and spec["design"]==cfg.design("soft3retry") and old["design"]==cfg.design("soft3")
                and old["parents"]["source"]==SOURCE and old["layout"]=="soft3"
                and old["parents"]["membership"]==spec["parents"]["membership"]==cfg.SCALE_MEMBERSHIP
                and old["membership"]==spec["membership"],"SoftW recovery parent differs")
    return old


def check_registration(spec):
    from .controller import check_authorization
    old=original(spec)
    check_authorization(ROOT,old)
    auth=c.read_record(ROOT/"authorization.json","AUTH")
    cfg.require(auth["parents"]["qualified"]==ANCHORS["qualified"]
                and auth["pushed_commit"]==ANCHORS["commit"]
                and {t:c.job_for(ROOT,old,t) for t in cfg.plan("soft3")}==JOBS,
                "Changed original SoftW job bindings")
    interrupted=ROOT/"fits/SoftW_DE050"
    stage=c.read_record(interrupted/"stage.json","STAGE")
    cfg.require(stage["parents"]["spec"]==old["content_hash"] and stage["job"]==JOBS["SoftW_DE050"]
                and stage["stage"]=="DE050" and stage["view"]=="SoftW"
                and {f.name for f in interrupted.iterdir()}=={"stage.json"}
                and not (ROOT/"fits/SoftW_DE000").exists() and not (ROOT/"summary.json").exists(),
                "Inspect existing SoftW outputs before starting recovery")
    return old


def check_history(spec):
    from .controller import command
    check_registration(spec)
    lines=command("sacct","-X","-n","-P","-j",",".join(JOBS.values()),
                  "--format=JobID,JobName%60,State%40,ExitCode,User,NodeList%40")
    rows={f[0]:f[1:] for f in (line.split("|") for line in lines.splitlines())}
    for task,job in JOBS.items():
        cfg.require(job in rows,"Missing SoftW accounting for "+job)
        name,state,code,user,node=rows[job]
        if task=="SoftW_DE050":
            valid=state=="FAILED" and code=="1:0" and node=="gpu1701"
        elif task in ("SoftW_DE000","SoftW_report","summary"):
            valid=state.startswith("CANCELLED")
        else:
            valid=state=="COMPLETED" and code=="0:0"
        cfg.require(valid and user=="rlyang" and name=="jcS3_"+task,
                    "Unexpected original job status "+job)
    print("Original SoftW jobs and interruption verified",flush=True)


def validate_payloads(root,spec):
    from ..run3_pilot import contracts as files
    from . import inputs, views
    old=check_registration(spec)
    for kind,key in VIEWS.items():
        view=None if kind=="offline" else "SoftW"
        manifest=views.read(ROOT,old,view,kind)
        cfg.require(manifest["content_hash"]==key and len(manifest["rows"])==56,"Changed "+kind)
        src=views.payload_folder(ROOT,view,kind,old)
        for row in manifest["rows"]:
            files.verified(src,views.pv.payload(row["payload"]),f"{kind}_{row['index']:03d}.npz")
        print("VERIFIED",kind,len(manifest["rows"]),"shards",flush=True)
    for stage in ("OFFLINE","M0HLT","CONCAT","DirectKD"):
        fit=inputs.result(root,spec,"SoftW",stage)
        path=inputs.folder(root,"SoftW",stage,spec)
        if fit["bank"] is not None:
            files.verified(path,fit["bank"],"train.npz")
        for mode in cfg.READOUTS:
            sel=fit["selected"][mode]
            files.verified(path,sel["checkpoint"],mode+".pt")
            files.verified(path,sel["predictions"],mode+".npz")
        print("VERIFIED",stage,fit["content_hash"],flush=True)
    c.publish(root/"reused.json","REUSE",dict(spec=spec["content_hash"],reused=ANCHORS),
              job=c.job_for(root,spec,"prepare"))
    print("SoftW parents verified. Ready for DE050.",flush=True)


def check_receipt(root,spec):
    receipt=c.read_record(root/"reused.json","REUSE")
    cfg.require(receipt["job"]==c.job_for(root,spec,"prepare")
                and receipt["parents"]==dict(spec=spec["content_hash"],reused=ANCHORS),
                "Invalid reuse verification")


def _rank_probe(rank,width,model,rendezvous):
    import torch
    import torch.distributed as dist
    torch.set_num_threads(1)
    cfg.require(torch.cuda.device_count()==width and model in torch.cuda.get_device_name(rank),
                "Wrong GPU allocation")
    torch.cuda.set_device(rank)
    device=torch.device("cuda",rank)
    x=torch.ones(32,32).to(device)
    y=x@x
    torch.cuda.synchronize(device)
    dist.init_process_group("nccl",init_method=rendezvous,rank=rank,
                            world_size=width,timeout=timedelta(seconds=90))
    try:
        dist.all_reduce(y)
        cfg.require((y==32*width).all().item(),"GPU collective mismatch")
        print("GPU OK",rank,torch.cuda.get_device_name(rank),flush=True)
    finally:
        dist.destroy_process_group()


def probe(card):
    node=os.environ["SLURM_JOB_NODELIST"]
    cfg.require(card=="1080" and node!="gpu1701","Unexpected SoftW allocation")
    import torch.multiprocessing as mp
    _,width,model=cfg.CARDS[card]
    # Exit all four contexts before building the CPU cache and starting training.
    with tempfile.TemporaryDirectory(prefix="soft3_probe_") as directory:
        url=(Path(directory)/"comm").as_uri()
        mp.spawn(_rank_probe,(width,model,url),nprocs=width,join=True)
    print("Verified four GPUs and NCCL before staging on",node,flush=True)


def observe_start(root,jobs):
    """Stream early diagnostics only. No job control or repeat submissions."""
    import time
    from .controller import command
    tasks=("prepare","SoftW_DE050")
    offsets={task:0 for task in tasks}
    for _ in range(60):
        for task in tasks:
            log=root/f"{task}-{jobs[task]}.out"
            if log.exists():
                with log.open(errors="replace") as stream:
                    stream.seek(offsets[task])
                    text=stream.read()
                    offsets[task]=stream.tell()
                if text:
                    print(text,end="",flush=True)
                    if "Staging SoftW DE050" in text:
                        return
                    if "Traceback (most recent call last)" in text:
                        print("Inspect",log,flush=True)
                        return
        time.sleep(10)
    print(command("sacct","-X","-n","-P","-j",",".join(jobs.values()),
                  "--format=JobID,State,ExitCode,NodeList"),flush=True)
