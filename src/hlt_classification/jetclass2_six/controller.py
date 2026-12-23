"""Standard-library Hydra planner, qualification, submission and read-only status."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from . import contracts as c, design as cfg, revision

AUTH="AUTHORIZE_PUBLIC_JC2_SIX_FULL_V1"
BASE=Path(cfg.BASE)
CARDS=cfg.CARDS


def token_for(layout):
    if layout in cfg.DIRECTW:
        return cfg.DIRECTW_AUTH
    if layout in cfg.RETRY:
        return cfg.RETRY_AUTH
    if layout in cfg.IP_LAYOUTS:
        return cfg.IP_AUTH
    if layout in cfg.SCALE:
        return cfg.SCALE_AUTH
    return revision.AUTH if layout in cfg.WEAK_LAYOUTS else AUTH


def options(project,root,spec,task):
    node=spec["design"]["graph"][task]
    card=node["card"]
    mini=cfg.is_mini(spec["layout"])
    prepare=task=="prepare" or task.endswith(("_views","_half"))
    prefix="jcW_" if spec["layout"] in cfg.WEAK_LAYOUTS else "jc6_"
    if spec["layout"] in cfg.SCALE:
        prefix="jcS3r_" if spec["layout"] in cfg.RETRY else "jcS3_"
    if spec["layout"] in cfg.IP_LAYOUTS:
        prefix="jcIP_"
    if spec["layout"] in cfg.DIRECTW:
        prefix="jcDWr_"
    args=["--account=default","--qos=normal","--nodes=1","--ntasks=1",
          "--export=NONE","--no-requeue","--chdir="+str(project),"--job-name="+prefix+task,
          "--output="+str(root/(task+"-%j.out"))]
    if card:
        if spec["layout"] in cfg.RETRY+cfg.DIRECTW:
            args.append("--exclude=gpu1701")
        gres,width,_=CARDS[card]
        limit="02:00:00" if mini else "24:00:00"
        if spec["layout"]=="weakmini":
            limit="00:15:00" if task=="OFFLINE" else "00:30:00"
        memory="16G" if mini else "24G"
        if spec["layout"] in cfg.DIRECTW:
            memory="16G" if mini else "36G"
            limit="00:40:00" if mini else "24:00:00"
        if spec["layout"] in cfg.SCALE:
            memory="16G" if mini else "60G"
            limit="00:40:00" if mini else "2-00:00:00"
        if spec["layout"] in cfg.IP_LAYOUTS:
            memory="24G" if mini else "44G"
            limit="00:45:00" if mini else "2-00:00:00"
        args+=["--partition=gpus","--cpus-per-task=4","--mem="+memory,
               "--gres=gpu:"+gres+":"+str(width),"--time="+limit]
    else:
        memory="32G" if prepare else "12G"
        if spec["layout"] in ("soft3","soft3retry"):
            memory="48G" if prepare else "24G"
        args+=["--partition=compute","--cpus-per-task=8" if prepare else "--cpus-per-task=2",
               "--mem="+memory,
               "--time=12:00:00" if prepare and not mini else "--time=02:00:00"]
    return args+[str(project/"sbatch/jetclass2_six.sh"),str(project),str(root),task,
                 spec["parents"]["source"],card or "cpu"]


def graph(project,root,spec):
    out={}
    for task,(card,deps) in cfg.plan(spec["layout"]).items():
        cfg.require(all(k in out for k in deps),"Graph is not topological")
        out[task]=dict(parents=list(deps),args=options(project,root,spec,task))
    return out


def command(*args):
    proc=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    cfg.require(proc.returncode==0,"Command failed "+str(args[:2])+" "+proc.stdout[-1200:])
    return proc.stdout.strip()


def dry(project,root,spec):
    rows=graph(project,root,spec)
    checks={}
    for task,item in rows.items():
        checks[task]=command("sbatch","--test-only",*item["args"])
        print("TEST-ONLY",spec["layout"],task,"after",",".join(item["parents"]) or "none",flush=True)
    return c.record("DRY_RUN",dict(spec=spec["content_hash"]),graph=rows,responses=checks)


def check_authorization(root,spec):
    auth=c.read_record(root/"authorization.json","AUTH")
    token=token_for(spec["layout"])
    cfg.require(spec["layout"] in ("preferred","alternate","weaker","soft3","soft3retry","ipsafe","directw") and auth["token"]==token
                and re.fullmatch("[0-9a-f]{40}",auth["pushed_commit"])
                and auth["parents"]["spec"]==spec["content_hash"],"Full campaign is locked")
    accepted=c.read_record(root.parent/"qualified.json","QUALIFIED",auth["parents"]["qualified"])
    cfg.require(accepted["parents"]["source"]==spec["parents"]["source"]
                and accepted["parents"]["summary"]==spec["parents"]["qualification"]
                and accepted["dry"][spec["layout"]]["parents"]["spec"]==spec["content_hash"],
                "Wrong qualification for this release")


def submit(project,root,spec):
    mini=cfg.is_mini(spec["layout"])
    if not mini:
        check_authorization(root,spec)
    tasks=graph(project,root,spec)
    cfg.require(c.read_record(root/"spec.json","SPEC")==spec,"Changed registration")
    external=revision.external_jobs(spec,"summary")
    jobs={}
    for task,item in tasks.items():
        ids=[jobs[k] for k in item["parents"]]
        if task=="summary":
            ids.extend(external)
        args=(["--dependency=afterok:"+":".join(ids),"--kill-on-invalid-dep=yes"] if ids else [])
        # An intent without a receipt is ambiguous. Never blindly repeat sbatch.
        c.publish(root/"intents"/(task+".json"),"INTENT",dict(spec=spec["content_hash"]),
                  task=task,dependencies=ids,options=item["args"])
        proc=subprocess.run(["sbatch","--parsable",*args,*item["args"]],text=True,stdout=subprocess.PIPE,check=True)
        job=proc.stdout.strip().split(";")[0]
        cfg.require(job.isdigit() and job not in jobs.values(),"Unclear Slurm submission")
        c.publish(root/"jobs"/(task+".json"),"JOB",dict(spec=spec["content_hash"]),task=task,job=job)
        jobs[task]=job
        print("SUBMITTED",task,job,root/f"{task}-{job}.out",flush=True)
    return jobs


def poll(root,spec):
    jobs={c.job_for(root,spec,t):t for t in cfg.plan(spec["layout"])}
    prev=None
    for _ in range(1440):
        state=command("sacct","-X","-n","-P","-j",",".join(jobs),"--format=JobID,State,ExitCode,Elapsed,NodeList")
        records={r[0]:r for r in (line.split("|") for line in state.splitlines()) if r[0] in jobs}
        current={jobs[k]:v[1] for k,v in records.items()}
        if current!=prev:
            print("MINIATURE",current,flush=True)
            prev=current
        failed=[k for k,v in records.items() if v[1].startswith((
            "FAILED","CANCELLED","TIMEOUT","OUT_OF_MEMORY","NODE_FAIL","PREEMPTED","BOOT_FAIL","DEADLINE"))]
        if failed:
            for k in failed:
                log=root/f"{jobs[k]}-{k}.out"
                if log.exists():
                    print(log.read_text(errors="replace")[-4000:],flush=True)
            raise RuntimeError("Inspect miniature jobs "+str(failed))
        if len(records)==len(jobs) and all(v[1:3]==["COMPLETED","0:0"] for v in records.values()):
            if (root/"summary.json").is_file():
                return records
        time.sleep(15)
    raise TimeoutError("Qualification pending. Use watch on this release.")


def resources(summary,free,layout="mini"):
    stats=summary["resources"]
    expected={"OFFLINE":cfg.plan(layout)["OFFLINE"][0]}
    for view,(card,_) in cfg.plan(layout).items():
        if view in cfg.strategies(layout):
            expected.update({cfg.task(view,s):card for s in cfg.STAGES})
    cfg.require({k:r["card"] for k,r in stats.items()}==expected,
                "Incomplete GPU evidence")
    # Estimates include both validation passes, a selected-state replay and teacher export.
    estimates={}
    for name,row in stats.items():
        cfg.require(0<row["peak"]<row["total"] and row["train"]>0 and row["validation"]>0
                    and row["tokens"]>0 and row["epochs"]==2,"Invalid resource check")
        stage=row["stage"]
        epochs=cfg.cap(stage,False)
        scaled=layout in ("soft3mini","soft3retrymini")
        sizes=cfg.SCALE_SIZE if scaled else cfg.SIZE
        steps=(cfg.SCALE_DRAWS if scaled else cfg.DRAWS)//cfg.BATCH
        seconds=(row["train"]*steps/3*epochs+row["validation"]*sizes["validation"]/576*(epochs+1)
                 +row["export"]*sizes["train"]/5760)
        estimates[name]=dict(hours=round(seconds/3600,3),peak_fraction=round(row["peak"]/row["total"],4),
                             tokens=row["tokens"],card=row["card"])
    # At most 13 compressed collections, 19 TRAIN banks, 62 validation
    # files, checkpoints, logs, metadata and room for other users' workloads.
    minimum=20 if layout=="weakmini" else 28
    if layout=="directwmini":
        minimum=6  # Two views, three TRAIN banks, four pairs of readouts and margin.
        for stage in ("M0HLT","CONCAT","DE050","DE000"):
            cfg.require(estimates["DirectW_"+stage]["hours"]*1.3+1<24,"Check DirectW wall time")
    if layout=="ipsafemini":
        # Only checkpoints, metrics and validation predictions persist for 15 fits.
        minimum=4
        for view in cfg.IP_CUTS:
            hours=sum(estimates[cfg.task(view,s)]["hours"] for s in cfg.IP_ORDER)
            cfg.require(hours*1.3+4<48,"Review IPSafe ladder wall time")
    if layout in ("soft3mini","soft3retrymini"):
        # The source dataset is already staged. Two new compressed views,
        # four FP32 banks, predictions, checkpoints and a storage margin.
        minimum=17
        pending=estimates
        if layout=="soft3retrymini":
            minimum=6  # Only DE050 exports a new TRAIN bank.
            pending={k:estimates[k] for k in ("SoftW_DE050","SoftW_DE000")}
        cfg.require(all(r["hours"]<48 and r["peak_fraction"]<1 for r in pending.values()),
                    "Review SoftW projected resources")
    cfg.require(free>=minimum*2**30,f"Need {minimum} GiB free in the Hydra home filesystem")
    return estimates


def qualify(project,out,source,spec):
    root=out/spec["layout"]
    records=poll(root,spec)
    result=c.read_record(root/"summary.json","SUMMARY")
    cfg.require(result["job"]==c.job_for(root,spec,"summary") and
                result["parents"]["spec"]==spec["content_hash"],"Foreign miniature")
    estimates=resources(result,shutil.disk_usage(out).free,spec["layout"])
    for task,item in estimates.items():
        print("MEASURED",task,item,flush=True)
    parent=dict(source=source,summary=result["content_hash"])
    checks={}
    layouts={"weakmini":("weaker",),"soft3mini":("soft3",),"mini":("preferred","alternate")}
    layouts["ipsafemini"]=("ipsafe",)
    layouts["soft3retrymini"]=("soft3retry",)
    layouts["directwmini"]=("directw",)
    for layout in layouts[spec["layout"]]:
        full=c.specification(project,layout,source,parent["summary"])
        if layout=="soft3retry":
            from . import soft3_retry
            soft3_retry.check_history(full)
        if layout=="directw":
            from . import directw_retry
            directw_retry.check_history(full)
        if cfg.reuse_offline(layout):
            revision.original(full)
        if layout=="weaker":
            print("Retained report dependencies",revision.external_jobs(full,"summary"),flush=True)
        checks[layout]=dry(project,out/layout,full)
    obj=c.publish(out/"qualified.json","QUALIFIED",parent,estimates=estimates,dry=checks,accounting=records)
    print("QUALIFIED",obj["content_hash"],len(estimates),"miniature fits, dry layouts",list(checks),flush=True)


def progress(root,spec):
    print("Development validation | provisional best per readout | recovery uses current anchors")
    print("Stage                   Mode  Done  Best   Accuracy   Macro AUC  AUCrec    R50 bb/cc/ss/qq/gg     R50 recovery (%)")
    best={}
    for name in ("OFFLINE",*(cfg.task(v,s) for v in cfg.strategies(spec["layout"]) for s in cfg.STAGES)):
        folder,run=root,spec
        if spec["layout"]=="soft3retry":
            from . import soft3_retry
            if name in soft3_retry.FITS:
                folder,run=soft3_retry.ROOT,soft3_retry.original(spec)
        if spec["layout"]=="directw":
            from . import directw_retry
            if name in directw_retry.FITS:
                folder,run=directw_retry.ROOT,directw_retry.original(spec)
        if cfg.reuse_offline(spec["layout"]) and name=="OFFLINE":
            folder,run=revision.ROOT,revision.original(spec)
        path=folder/"fits"/name
        if not (path/"stage.json").is_file():
            continue
        stage=c.read_record(path/"stage.json","STAGE")
        view=stage["view"] or "Direct"
        n=stage["stage"]
        cfg.require(stage["parents"]["spec"]==run["content_hash"] and cfg.task(view,n)==name and
                    stage["job"]==c.stage_job(folder,run,view,n),"Unbound stage")
        rows=[]
        for epoch in range(1,spec["design"]["caps"][n]+1):
            file=path/f"epoch_{epoch:02d}.json"
            if not file.exists():
                break
            obj=c.read_record(file,"EPOCH")
            cfg.require(obj["epoch"]==epoch and obj["parents"]==dict(stage=stage["content_hash"]),
                        "Foreign epoch")
            rows.append(obj)
        if not rows:
            continue
        for mode in cfg.READOUTS:
            row=max(rows,key=lambda r:(r[mode]["macro_ovr_auc"],-r[mode]["cross_entropy"],-r["epoch"]))
            m=row[mode]
            best[name,mode]=m
            keys=["X_bb","X_cc","X_ss","X_qq","X_gg"]
            def value(obj,k):
                return obj["R50"][k]["rejection"] if k else obj["macro_ovr_auc"]
            def recovery(k):
                if n not in ("DE000","DirectKD") or ("OFFLINE",mode) not in best or (view+"_M0HLT",mode) not in best:
                    return "-"
                h,o,d=(value(item,k) for item in (best[view+"_M0HLT",mode],best["OFFLINE",mode],m))
                return "n/a" if None in (h,o,d) or o<=h else f"{100*(d-h)/(o-h):.1f}"
            r50="/".join(f"{value(m,k):.1f}" if value(m,k) is not None else "n/a" for k in keys)
            print(f"{name:24} {mode} {len(rows):4} {row['epoch']:5} {m['accuracy']:10.6f} "
                  f"{m['macro_ovr_auc']:11.8f} {recovery(None):>7}   {r50}   "+"/".join(map(recovery,keys)))
            if spec["layout"]=="ipsafe" and n=="M0HLT":
                from .ipsafe import ratio
                print("  HLT/Offline R50",*(k+"="+ratio(value(m,k),value(best["OFFLINE",mode],k))
                                           for k in keys[:2]))


def main(project):
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=("qualify","watch","status","submit","switch"))
    p.add_argument("source")
    p.add_argument("--layout",choices=(*cfg.LAYOUTS,*cfg.WEAK_LAYOUTS,*cfg.SCALE,*cfg.IP_LAYOUTS,*cfg.DIRECTW),default="preferred")
    p.add_argument("--authorize")
    p.add_argument("--pushed-commit")
    a=p.parse_args()
    os.umask(0o077)
    for k in list(os.environ):
        if k.startswith("SBATCH_"):
            del os.environ[k]
    cfg.require(c.digest((project/"SHA256SUMS").read_bytes())==a.source and
                project==BASE/("source_"+a.source[:16]),"Unrecognized release")
    command("sha256sum","--quiet","-c","SHA256SUMS")
    out=BASE/"runs"/("six_"+a.source[:16]+"_r1")
    print("SIX RUN",out,flush=True)
    if a.action=="status":
        root=out/a.layout
        return progress(root,c.read_record(root/"spec.json","SPEC"))
    weak=a.layout in cfg.WEAK_LAYOUTS
    miniature="soft3mini" if a.layout in cfg.SCALE else ("weakmini" if weak else "mini")
    if a.layout in cfg.IP_LAYOUTS:
        miniature="ipsafemini"
    if a.layout in cfg.RETRY:
        miniature="soft3retrymini"
    if a.layout in cfg.DIRECTW:
        miniature="directwmini"
    mini=c.specification(project,miniature,a.source)
    if a.action=="switch":
        from . import gpu_switch
        cfg.require(a.layout=="weaker" and a.authorize==revision.AUTH
                    and re.fullmatch("[0-9a-f]{40}",a.pushed_commit or ""),"Switch requires exact release")
        gpu_switch.replace(project,out,mini,a.pushed_commit)
        a.action="watch"
    if a.action in ("watch","qualify"):
        root=out/miniature
        if a.action=="qualify":
            cfg.require(shutil.disk_usage(BASE).free>=3*2**30,"Insufficient miniature space")
            out.mkdir(exist_ok=False)
            root.mkdir()
            c.atomic(root/"spec.json",c.canonical(mini))
            review=dry(project,root,mini)
            c.atomic(root/"dry.json",c.canonical(review))
            submit(project,root,mini)
        cfg.require(c.read_record(root/"spec.json","SPEC")==mini,"Wrong miniature")
        if not (out/"qualified.json").exists():
            qualify(project,out,a.source,mini)
        else:
            print("Already qualified",c.read_record(out/"qualified.json","QUALIFIED")["content_hash"])
        return
    cfg.require(a.authorize==token_for(a.layout) and re.fullmatch("[0-9a-f]{40}",a.pushed_commit or "")
                and not cfg.is_mini(a.layout),"Full queue requires explicit authorization and exact pushed source")
    accepted=c.read_record(out/"qualified.json","QUALIFIED")
    result=c.read_record(out/miniature/"summary.json","SUMMARY",accepted["parents"]["summary"])
    resources(result,shutil.disk_usage(out).free,miniature)
    spec=c.specification(project,a.layout,a.source,result["content_hash"])
    root=out/a.layout
    if a.layout=="soft3retry":
        from . import soft3_retry
        soft3_retry.check_history(spec)
    if a.layout=="directw":
        from . import directw_retry
        directw_retry.check_history(spec)
    if cfg.reuse_offline(a.layout):
        revision.original(spec)
        revision.external_jobs(spec,"summary")
    cfg.require(accepted["dry"][a.layout]["graph"]==graph(project,root,spec),"Changed full graph")
    check=dry(project,root,spec)
    c.atomic(out/"full_claim",a.layout.encode())
    root.mkdir()
    c.atomic(root/"spec.json",c.canonical(spec))
    c.atomic(root/"dry.json",c.canonical(check))
    c.publish(root/"authorization.json","AUTH",dict(spec=spec["content_hash"],qualified=accepted["content_hash"]),
              token=a.authorize,pushed_commit=a.pushed_commit)
    jobs=submit(project,root,spec)
    if weak or a.layout in ("soft3","soft3retry","ipsafe","directw"):
        revision.confirm(root,spec,jobs)
        if a.layout=="soft3retry":
            soft3_retry.observe_start(root,jobs)
        if a.layout=="directw":
            directw_retry.observe_start(root,jobs)
