"""Durable synthetic-probe observations; no memory-limit or acceptance changes."""
import os
from pathlib import Path
import threading
import time

from . import artifacts as a,contracts as c

OBSERVATION="TD600K_MECHANICS_MEMORY/v1"


def _text(path):
    try:return path.read_text(encoding="utf-8").strip()
    except OSError:return None


def _kilobytes(text,keys):
    values={}
    for line in (text or "").splitlines():
        key,_,value=line.partition(":")
        if key in keys:
            parts=value.split()
            if len(parts)!=2 or parts[1]!="kB" or not parts[0].isdigit():
                raise ValueError("Malformed kernel memory observation")
            values[key+"_bytes"]=int(parts[0])*1024
    return values


def snapshot(*,proc=Path("/proc"),cgroups=Path("/sys/fs/cgroup"),pid=None):
    pid=os.getpid() if pid is None else pid
    status=_text(proc/str(pid)/"status");process=_kilobytes(status,("VmRSS","VmHWM","VmLck","VmPin"))
    meminfo=_text(proc/"meminfo")
    description=_text(proc/str(pid)/"cgroup");groups=[]
    for line in (description or "").splitlines():
        hierarchy,controllers,relative=line.split(":",2)
        version=2 if hierarchy=="0" and not controllers else 1 if "memory" in controllers.split(",") else None
        if version is None:continue
        mount=(cgroups if version==2 else cgroups/"memory").resolve()
        start=(mount/relative.lstrip("/")).resolve()
        if start!=mount and mount not in start.parents:
            raise ValueError("Memory cgroup path escaped mount")
        names=("memory.current","memory.peak","memory.max","memory.events") if version==2 else (
            "memory.usage_in_bytes","memory.max_usage_in_bytes","memory.limit_in_bytes","memory.failcnt")
        # A step can inherit its limit from a job ancestor. Record both rather
        # than treating the step's 'max' as an unlimited allocation.
        folder=start
        for _ in range(4):
            values={name:_text(folder/name) for name in names}
            if any(value is not None for value in values.values()):
                record=dict(version=version,path=str(folder),values=values,
                    direct_process_group=folder==start,
                    pid_listed=str(pid) in (_text(folder/"cgroup.procs") or "").splitlines())
                groups.append(record)
            if folder==mount:break
            folder=folder.parent
    return dict(pid=pid,process_status_available=status is not None,process=process,
        node_memory_available=meminfo is not None,node_memory=_kilobytes(meminfo,("MemTotal","MemAvailable","SwapTotal","SwapFree")),
        cgroup_description_available=description is not None,cgroups=groups,
        interpretation="observations_only_missing_fields_are_unknown_not_zero")


class Watch:
    def __init__(self,root,task,*,parents,extra=None,period=2.,observe=snapshot):
        if task not in c.MECHANICS_TASKS[1:] or not 0<period<=60:
            raise ValueError("Invalid mechanics observation task/period")
        self.root=Path(root);self.task=task;self.parents=dict(parents)
        self.prefix=f"technical/qualification/memory/{task}"
        if a.confined(root,self.prefix).exists():raise FileExistsError("Preserve existing mechanics memory observations")
        self.extra,self.period,self.observe=extra,period,observe
        self.stop=threading.Event();self.lock=threading.Lock();self.failure=None
        self.sequence=0;self.previous=None;self.stage="created";self.begun=time.monotonic()

    def emit(self,kind):
        with self.lock:
            parents=dict(self.parents)
            if self.previous is not None:parents["previous_observation"]=self.previous
            value=c.artifact("PROGRESS",technical=True,parents=parents,observation_contract=OBSERVATION,
                task=self.task,sequence=self.sequence,event=kind,stage=self.stage,
                elapsed_seconds=time.monotonic()-self.begun,slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                memory=self.observe(),gpu_allocator=self.extra() if self.extra else None,
                synthetic_only=True,particle_reads=False,acceptance_eligible=False)
            a.publish(self.root,f"{self.prefix}/{self.sequence:06d}.json",value)
            self.previous=value["content_hash"];self.sequence+=1

    def checkpoint(self,stage):
        if self.failure is not None:raise RuntimeError("Mechanics memory observation failed") from self.failure
        self.stage=stage;self.emit("stage")
        print(f"TD600K synthetic probe phase: {self.task} {stage}",flush=True)

    def _loop(self):
        while not self.stop.wait(self.period):
            try:self.emit("periodic")
            except Exception as error:self.failure=error;return

    def __enter__(self):
        self.emit("begin");self.thread=threading.Thread(target=self._loop,daemon=True);self.thread.start()
        return self

    def __exit__(self,kind,value,traceback):
        self.stop.set();self.thread.join(timeout=10)
        if self.thread.is_alive():raise RuntimeError("Mechanics memory observation did not stop")
        if self.failure is not None:raise RuntimeError("Mechanics memory observation failed") from self.failure
        self.emit("failed" if kind is not None else "end")
        return False
