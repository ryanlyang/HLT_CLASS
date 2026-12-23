"""Stage only the permitted particle collection(s) and TRAIN supervision for a fit."""
from __future__ import annotations

import shutil
import numpy as np

from ..jetclass2_trigger import public_training as public, population, recovery
from ..run3_pilot import contracts as files, objectives, sampling
from . import contracts as c, design as cfg, views, soft3_retry, directw_retry

INPUTS = {"OFFLINE": ("offline",), "M0HLT": ("hlt",), "DirectKD": ("hlt",),
          "CONCAT": ("offline","hlt"), "DE050": ("half",), "DE000": ("hlt",)}


def sources(root,spec,view,stage,local=None):
    result={}
    for kind in INPUTS[stage]:
        v=None if kind=="offline" else view
        result[kind]=(views.payload_folder(root,v,kind,spec,local),views.read(root,spec,v,kind))
    return result


def reuse_owner(spec,view,stage):
    if spec is not None:
        owner={"directw":directw_retry,"soft3retry":soft3_retry}.get(spec["layout"])
        if owner and cfg.task(view,stage) in owner.FITS:
            return owner
    return None


def folder(root,view,stage,spec=None):
    owner=reuse_owner(spec,view,stage)
    if owner:
        return folder(owner.ROOT,view,stage)
    if stage=="OFFLINE" and spec and cfg.reuse_offline(spec["layout"]):
        from .revision import ROOT
        return ROOT/"fits"/"OFFLINE"
    return root/"fits"/cfg.task(view,stage)


def parents(root,spec,view,stage):
    return dict(spec=spec["content_hash"],
                **{k:m["content_hash"] for k,(_,m) in sources(root,spec,view,stage).items()},
                **{k:result(root,spec,view,k)["content_hash"] for k in cfg.TEACHERS[stage]})


def best(rows,mode):
    return max(rows,key=lambda row:(row[mode]["macro_ovr_auc"],
                                     -row[mode]["cross_entropy"],-row["epoch"]))


def stopped(rows):
    return bool(rows) and len(rows)-best(rows,"raw")["epoch"]>=cfg.STOP


def history(root,spec,view,stage):
    owner=reuse_owner(spec,view,stage)
    if owner:
        return history(owner.ROOT,owner.original(spec),view,stage)
    if stage=="OFFLINE" and cfg.reuse_offline(spec["layout"]):
        from . import revision
        return history(revision.ROOT,revision.original(spec),"Direct",stage)
    path=folder(root,view,stage)
    task=c.read_record(path/"stage.json","STAGE")
    cfg.require(task["parents"]==parents(root,spec,view,stage) and task["stage"]==stage
                and task["view"]==(None if stage=="OFFLINE" else view)
                and task["job"]==c.stage_job(root,spec,view,stage),"Invalid stage lineage")
    rows=[]
    for i in range(1,spec["design"]["caps"][stage]+1):
        file=path/f"epoch_{i:02d}.json"
        if not file.exists():
            break
        row=c.read_record(file,"EPOCH")
        cfg.require(not stopped(rows) and row["epoch"]==i and
                    row["parents"]==dict(stage=task["content_hash"]),"Wrong epoch record")
        sampling.validate_evidence(row["exposure"],task["recipe"],i)
        rows.append(row)
    return task,rows


def result(root,spec,view,stage):
    owner=reuse_owner(spec,view,stage)
    if owner:
        fit=result(owner.ROOT,owner.original(spec),view,stage)
        cfg.require(fit["content_hash"]==owner.FITS[cfg.task(view,stage)],"Changed saved fit")
        return fit
    if stage=="OFFLINE" and cfg.reuse_offline(spec["layout"]):
        from . import revision
        fit=result(revision.ROOT,revision.original(spec),"Direct",stage)
        cfg.require(fit["content_hash"]==revision.OFFLINE,"Wrong OFFLINE result")
        return fit
    task,rows=history(root,spec,view,stage)
    fit=c.read_record(folder(root,view,stage)/"fit.json","FIT")
    cfg.require((len(rows)==spec["design"]["caps"][stage] or stopped(rows)) and
                fit["parents"]==dict(stage=task["content_hash"],epochs=[r["content_hash"] for r in rows])
                and fit["job"]==task["job"] and fit["stage"]==stage and
                all(fit["selected"][mode]["epoch"]==best(rows,mode)["epoch"] for mode in cfg.READOUTS)
                and (fit["bank"] is not None)==(stage in cfg.EXPORT),"Invalid fit completion")
    return fit


def read_npz(directory,ref,name):
    with np.load(files.verified(directory,ref,name),allow_pickle=False) as f:
        return dict(f)


def bank_folder(root,spec,view,stage,local):
    if local is not None and stage!="OFFLINE":
        cfg.require(spec["layout"] in cfg.IP_LAYOUTS,"Unexpected transient bank")
        return folder(local,view,stage)
    return folder(root,view,stage,spec)


def cache_bytes(spec,stage,data):
    particles=sum(r["payload"]["particles"] for _,m in data.values() for r in m["rows"])
    return particles*84+spec["design"]["counts"]["train"]*536*len(cfg.TEACHERS[stage])


def cache(root,spec,view,stage,scratch,local=None):
    """Expand one shard at a time to a private shared mmap on the GPU node."""
    data=sources(root,spec,view,stage,local)
    teachers=cfg.TEACHERS[stage]
    required=cache_bytes(spec,stage,data)
    cfg.require(shutil.disk_usage(scratch).free>required+2**30,"Insufficient local scratch")
    refs={}

    def save(key,x):
        p=scratch/(key+".npy")
        np.save(p,x,allow_pickle=False)
        refs[key]=files.ref(p)

    for role in ("train","validation"):
        shared=None
        for j,(kind,(src,manifest)) in enumerate(data.items()):
            rows=[r for r in manifest["rows"] if r["role"]==role]
            key=f"{role}_{j}_"
            size=sum(r["payload"]["particles"] for r in rows)
            p=scratch/(key+"particles.npy")
            dest=np.lib.format.open_memmap(p,mode="w+",dtype="f4",shape=(size,21))
            meta,counts,at=[],[],0
            for row in rows:
                ref=row["payload"]
                cfg.require(ref["name"]==f"{kind}_{row['index']:03d}.npz","Wrong input")
                info,n,block=public.particle_block(src,ref,row)
                meta.append(info)
                counts.append(n)
                dest[at:at+len(block)]=block
                at+=len(block)
                del block
            cfg.require(at==size,"Truncated cache")
            dest.flush()
            del dest
            refs[key+"particles"]=files.ref(p)
            save(key+"offsets",np.cumsum(np.r_[0,np.concatenate(counts)],dtype=np.int64))
            arrays={k:np.concatenate([m[k] for m in meta]) for k in ("labels","ids","pt")}
            if shared is None:
                shared=arrays
                for k,x in shared.items():
                    save(role+"_"+k,x)
            else:
                cfg.require(all(np.array_equal(shared[k],arrays[k]) for k in shared),"Unpaired views")
        sample=population.Sample(role,**shared,offsets=None,particles=None)
        cfg.require(np.bincount(sample.labels).tolist()==spec["membership"]["quotas"][role]
                    and len(np.unique(sample.ids,axis=0))==len(sample.ids),"Wrong split")
        for teacher in teachers:
            fit=result(root,spec,view,teacher)
            path=folder(root,view,teacher,spec)
            raw=fit["selected"]["raw"]
            files.verified(path,raw["checkpoint"],"raw.pt")
            if role=="train":
                bank=read_npz(bank_folder(root,spec,view,teacher,local),fit["bank"],"train.npz")
                h,z=objectives.teacher_bank(sample,bank,"cpu")
                save(teacher+"_h",h.numpy())
                save(teacher+"_z",z.numpy())
                del bank,h,z
            else:
                recovery._check_rows(read_npz(path,raw["predictions"],"raw.npz"),sample)
    for key,ref in refs.items():
        files.verified(scratch,ref,key+".npy")
    return refs
