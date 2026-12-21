"""Move one pending Hydra qualification to the non-A6000 layout."""
from __future__ import annotations
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import time

from . import contracts as c, controller as ctl, design as cfg, revision

PREVIOUS="4bfb633b2856be47de1da94e736f0032f6132c90b443cb2055de9914fb570b08"
MINI="be956b01d50a0947c081789fe5e4ad8c7b7151ef39b50fdd1be4f268f97b93b8"
OLD=Path(cfg.BASE)/"runs"/("six_"+PREVIOUS[:16]+"_r1")
WAITING={"OFFLINE":"371079","DirectW":"371080","SoftW":"371081","IPW":"371082",
         "CellsW":"371083","summary":"371084","continue":"371144"}


def check_pending():
    cfg.require(OLD.resolve()==OLD and not any(os.path.lexists(OLD/p) for p in
                ("qualified.json","full_claim","weaker","weakmini/summary.json")),
                "Previous launch advanced. Inspect before switching.")
    root=OLD/"weakmini"
    spec=c.read_record(root/"spec.json","SPEC",MINI)
    cfg.require(spec["parents"]["source"]==PREVIOUS and c.job_for(root,spec,"prepare")=="371078",
                "Wrong previous registration")
    intent=c.read_record(OLD/"continue.intent","CONTINUATION_INTENT")
    receipt=c.read_record(OLD/"continue.receipt","CONTINUATION_JOB")
    cfg.require(intent["parents"]["source"]==PREVIOUS and receipt["parents"]==dict(intent=intent["content_hash"])
                and receipt["job"]==WAITING["continue"],"Wrong previous continuation")
    for task,job in WAITING.items():
        folder=OLD if task=="continue" else root
        if task!="continue":
            cfg.require(c.job_for(root,spec,task)==job,"Foreign receipt")
        fields=ctl.command("scontrol","show","job","-o",job).split()
        cfg.require({"JobId="+job,"JobName=jcW_"+task,"JobState=PENDING",
                     "StdOut="+str(folder/(task+"-"+job+".out"))}<=set(fields)
                    and any(x.startswith("UserId=rlyang(") for x in fields),
                    "Only pending jobs of the exact original miniature may be replaced: "+job)


def retire():
    # The summary must be cancelled first. Neither old launcher can pass without it.
    check_pending()
    for task in ("summary","continue","CellsW","IPW","SoftW","DirectW","OFFLINE"):
        job=WAITING[task]
        if task!="summary" and job+"|PENDING" not in ctl.command("squeue","--me","-h","-o","%i|%T").splitlines():
            continue
        ctl.command("scancel","--user=rlyang","--state=PENDING","--name=jcW_"+task,job)
        if task=="summary":
            for _ in range(30):
                state=ctl.command("sacct","-X","-n","-P","-j",job,"--format=JobID,State")
                if state.startswith(job+"|CANCELLED"):
                    break
                time.sleep(1)
            else:
                raise RuntimeError("Prior submission gate could not be closed")
    for _ in range(30):
        listing=ctl.command("sacct","-X","-n","-P","-j",",".join(WAITING.values()),
                            "--format=JobID,JobName%60,State")
        rows={r[0]:r[1:] for r in (v.split("|") for v in listing.splitlines())}
        if all(j in rows and rows[j][0]=="jcW_"+t and rows[j][1].startswith("CANCELLED")
               for t,j in WAITING.items()):
            print("VERIFIED OLD PENDING JOBS RETIRED",listing,flush=True)
            return rows
        time.sleep(1)
    raise RuntimeError("Verify prior allocation states "+listing)


def fallback(project,out,key,commit,summary):
    """One Slurm backstop if the detached launcher times out during a queue wait."""
    cfg.require(summary.isdigit(),"Expected Slurm job number")
    cli=["/usr/bin/python3","-I","-B","-u",str(project/"scripts/queue_jetclass2_six.py")]
    check=shlex.join(cli+["watch",key,"--layout","weaker"])
    start=shlex.join(cli+["submit",key,"--layout","weaker","--pushed-commit",commit,"--authorize",revision.AUTH])
    body=f"""#!/usr/bin/env bash
set -euo pipefail
export PROJECT_DIR={shlex.quote(str(project))}
cd "$PROJECT_DIR"
echo "{key}  SHA256SUMS" | sha256sum -c -
sha256sum --quiet -c SHA256SUMS
source "$PROJECT_DIR/sbatch/run3_hydra_environment.sh"
export CONDA_PREFIX="${{BASE_PY%/bin}}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"
out={shlex.quote(str(out))}
for i in {{1..24}}; do
    if [[ -e "$out/full_claim" || -e "$out/weaker" ]]; then echo 'Already claimed'; exit 0; fi
    sleep 5
done
{check}
if [[ ! -e "$out/full_claim" && ! -e "$out/weaker" ]]; then
    {start}
fi
"""
    opts=["--account=default","--qos=normal","--partition=compute","--nodes=1","--ntasks=1",
          "--cpus-per-task=2","--mem=2G","--time=00:20:00","--export=NONE","--no-requeue",
          "--chdir="+str(project),"--job-name=jcW_continue","--output="+str(out/"continue-%j.out"),
          "--dependency=afterok:"+summary,"--kill-on-invalid-dep=yes"]
    def submit(flag):
        return subprocess.run(["sbatch",flag,*opts],input=body,text=True,stdout=subprocess.PIPE,
                              check=True).stdout.strip()
    submit("--test-only")
    intent=c.publish(out/"continue.intent","CONTINUATION_INTENT",dict(source=key,commit=commit),
                     summary=summary,options=opts,worker_sha256=c.digest(body.encode()))
    job=submit("--parsable").split(";")[0]
    cfg.require(job.isdigit(),"Inspect fallback intent")
    c.publish(out/"continue.receipt","CONTINUATION_JOB",dict(intent=intent["content_hash"]),job=job)
    print("CPU CONTINUATION",job,"afterok",summary,flush=True)


def replace(project,out,mini,commit):
    key=mini["parents"]["source"]
    cfg.require(mini["layout"]=="weakmini" and out!=OLD and key!=PREVIOUS
                and shutil.disk_usage(out.parent).free>=20*2**30,"Check release and home space")
    check_pending()
    revision.original()
    root=out/"weakmini"
    out.mkdir()
    root.mkdir()
    c.atomic(root/"spec.json",c.canonical(mini))
    review=ctl.dry(project,root,mini)
    c.atomic(root/"dry.json",c.canonical(review))
    jobs=ctl.submit(project,root,mini)
    pending=ctl.command("squeue","--me","-h","-o","%i|%b").splitlines()
    for task,job in jobs.items():
        cfg.require(job==c.job_for(root,mini,task) and job not in WAITING.values(),"Invalid new receipt")
        info=ctl.command("scontrol","show","job","-o",job).split()
        cfg.require({"JobId="+job,"JobName=jcW_"+task,"StdOut="+str(root/(task+"-"+job+".out"))}<=set(info)
                    and any(x in info for x in ("JobState=PENDING","JobState=RUNNING","JobState=COMPLETED","JobState=CONFIGURING")),
                    "Invalid new Slurm binding")
        if task in ("OFFLINE","SoftW"):
            cfg.require(job+"|gres/gpu:geforce_gtx_1080_ti:4" in pending
                        or any("geforce_gtx_1080_ti:4" in x for x in info),"Incorrect replacement GPUs")
    retired=retire()
    c.publish(out/"switch.json","GPU_SWITCH",dict(previous=MINI,spec=mini["content_hash"]),
              jobs=jobs,retired=retired)
    print("VERIFIED GPU SWITCH",jobs,flush=True)
    try:
        fallback(project,out,key,commit,jobs["summary"])
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print("Inspect backup receipts. Primary qualification continues.",exc,flush=True)
