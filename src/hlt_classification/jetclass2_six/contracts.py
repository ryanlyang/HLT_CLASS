"""Immutable records shared by the login-node planner and scientific workers."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile

from . import design as cfg


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",",":"), allow_nan=False).encode()


def record(kind, parents, **kw):
    obj = dict(contract=cfg.PREFIX+kind+"/v1",schema_version=1,parents=parents,
               final_test_accessed=False,**kw)
    obj["content_hash"] = digest(canonical(obj))
    return json.loads(canonical(obj))


def atomic(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp,path)
    finally:
        os.unlink(tmp)


def publish(path,kind,parents,**kw):
    obj = record(kind,parents,**kw)
    atomic(path,canonical(obj)+b"\n")
    return obj


def read_record(path,kind,expected=None):
    cfg.require(not path.is_symlink(),"Unexpected link")
    obj=json.loads(path.read_bytes())
    key=obj.pop("content_hash")
    cfg.require(obj["contract"]==cfg.PREFIX+kind+"/v1" and obj["schema_version"]==1
                and obj["final_test_accessed"] is False and digest(canonical(obj))==key
                and (expected is None or expected==key), "Invalid record "+str(path))
    return dict(obj,content_hash=key)


def specification(project,layout,source,qualification=None):
    mini=layout=="mini"
    cfg.require((qualification is None)==mini,"Missing or unexpected qualification")
    m=read_record(project/"membership.json","MEMBERSHIP",cfg.MEMBERSHIP)
    parents=dict(source=source,membership=cfg.MEMBERSHIP,bundle=cfg.BUNDLE,
                 dependencies=cfg.BASELINE,qualification=qualification)
    return record("SPEC",parents,layout=layout,design=cfg.design(layout),
                  membership=m["mini" if mini else "full"],scope="development_validation")


def job_for(root,spec,task):
    cfg.require(task in spec["design"]["graph"],"Unregistered job")
    if spec["parents"]["source"]=="local" and spec["layout"]=="mini" and "SLURM_JOB_ID" not in os.environ:
        return "local"
    obj=read_record(root/"jobs"/(task+".json"),"JOB")
    cfg.require(obj["parents"]==dict(spec=spec["content_hash"]) and obj["task"]==task
                and obj["job"].isdigit(), "Wrong Slurm job binding")
    return obj["job"]


def stage_job(root,spec,view,stage):
    task=cfg.task(view,stage)
    if spec["layout"]=="mini" and stage!="OFFLINE":
        task=view
    return job_for(root,spec,task)
