"""Same FP32 optimizer batches and BatchNorm group order on one, two or four GPUs."""
from __future__ import annotations
from contextlib import nullcontext
from copy import deepcopy
from datetime import timedelta
import random
import shutil
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel

from ..jetclass2_trigger import four_students as four, training as base, recovery as one
from ..jetclass2_trigger import public_benchmark as bench, speed_probe as speed
from ..run3_pilot import contracts as files, objectives, reporting, sampling
from . import contracts as c, design as cfg, inputs


def recipe(spec,stage):
    r=base.recipe(cfg.is_mini(spec["layout"]))
    aux=files.recipe("pilot")
    r.update({k:aux[k] for k in ("embedding","embedding_weight","logit_weight",
                                 "kd_temperature","contrastive")})
    design=spec["design"]
    r.update(public_jetclass2=True,objective="six_trigger_recovery_v1",direct_kd_weight=.75,
             epochs=design["caps"][stage], decay_end_epoch=cfg.cap(stage,False),
             draws_per_epoch=design["draws"],batch=cfg.BATCH,microbatch=cfg.micro(stage),
             seed=cfg.SEED,quotas=spec["membership"]["quotas"])
    cfg.require(r["pt_sampling"] is None and r["loss_class_weights"] is None
                and sampling.draws(r)%cfg.BATCH==0 and
                tuple(one.TEACHERS.get(stage,()))==cfg.TEACHERS[stage],"Incompatible recipe")
    return r


def groups(stage,rank,width):
    size=cfg.micro(stage)
    cfg.require(width in (1,2,4) and 0<=rank<width and cfg.BATCH%(width*size)==0,
                "Invalid local group division")
    n=cfg.BATCH//width
    return tuple(slice(i,i+size) for i in range(rank*n,rank*n+n,size))


@torch.no_grad()
def average(ema,net):
    for dest,x in zip(ema.parameters(),net.parameters(),strict=True):
        dest.lerp_(x,1.-cfg.EMA)
    for dest,x in zip(ema.buffers(),net.buffers(),strict=True):
        dest.copy_(x)


def loss(net,train,ix,device,stage,banks,matching,r,step,steps,group):
    y=torch.from_numpy(train.labels[ix]).to(device)
    out=net(train,ix,device)
    if stage=="DirectKD":
        target=banks["OFFLINE"][1][torch.as_tensor(ix,device=device)]
        return one.direct_loss(out,y,target,r)
    if stage in ("DE050","DE000"):
        rng=np.random.default_rng([cfg.SEED,step,group])
        return objectives.objective(stage,out,y,banks,ix,r,step/steps,matching=matching,rng=rng)[0]
    return nn.functional.cross_entropy(out,y)


def gather_blocks(local,rank,width,device,rows=8192):
    """Interleave rank batches in bounded blocks, keeping the full bank on CPU."""
    count,batch,features=local.shape
    group=max(1,rows//batch)
    out=np.empty((count,width,batch,features),local.dtype) if rank==0 else None
    for first in range(0,count,group):
        block=torch.from_numpy(local[first:first+group]).to(device)
        pieces=[torch.empty_like(block) for _ in range(width)]
        dist.all_gather(pieces,block)
        if rank==0:
            for j,piece in enumerate(pieces):
                out[first:first+len(block),j]=piece.cpu().numpy()
    return out


@torch.no_grad()
def infer(net,data,rank,width,device,batch,export=False):
    cfg.require(data.role==("train" if export else "validation"),"Wrong inference split")
    net.eval()
    n=len(data.ids)
    stride=batch*width
    local=np.zeros(((n+stride-1)//stride,batch,134 if export else 6),np.float32)
    for j,start in enumerate(range(rank*batch,n,stride)):
        ix=np.arange(start,min(n,start+batch))
        if export:
            x=torch.cat(one.with_embedding(net,data,ix,device),dim=1)
        else:
            x=base.logits(net,data,ix,device)
        local[j,:len(ix)]=x.cpu().numpy()
    if width>1:
        local=gather_blocks(local,rank,width,device)
        if rank:
            return None
    a=local.reshape(-1,local.shape[-1])[:n]
    cfg.require(np.isfinite(a).all(),"Nonfinite predictions")
    return a


def sync(device,width):
    if device.type=="cuda":
        torch.cuda.synchronize(device)
    if width>1:
        dist.barrier()
    return perf_counter()


def train_epoch(net,student,ema,train,opt,device,stage,banks,matching,r,epoch,rank,width):
    net.train()
    order=sampling.order(train,r,epoch)
    steps=len(order)//cfg.BATCH
    slices=groups(stage,rank,width)
    layers,states=speed.buffers(student.native)
    total=torch.zeros((),device=device,dtype=torch.float64)
    started=sync(device,width)
    for j,rows in enumerate(order.reshape(steps,cfg.BATCH),1):
        step=(epoch-1)*steps+j
        opt.param_groups[0]["lr"]=base.lr(r,step,steps)
        opt.zero_grad(set_to_none=True)
        before=torch.cat(states) if width>1 else None
        for i,sl in enumerate(slices):
            with net.no_sync() if width>1 and i+1<len(slices) else nullcontext():
                term=loss(net,train,rows[sl],device,stage,banks,matching,r,step,steps,sl.start)/len(slices)
                term.backward()
            total+=term.detach()
        if width>1:
            bench.merge(layers,states,before,rank,width,len(slices))
        nn.utils.clip_grad_norm_(student.parameters(),float("inf"),error_if_nonfinite=True)
        opt.step()
        average(ema,student.native)
        if rank==0 and j%100==0:
            print(stage,"epoch",epoch,"batch",j,"/",steps,"elapsed",round(perf_counter()-started,1),flush=True)
    elapsed=sync(device,width)-started
    if width>1:
        dist.all_reduce(total)
        bench.agree(student,device)
        bench.agree(ema,device)
    cfg.require(torch.isfinite(total).item() and all(int(m.num_batches_tracked)==epoch*len(order)//r["microbatch"]
                 for m in layers),"Nonfinite loss or wrong BN update count")
    return float(total)/(steps*width),elapsed


def save_bank(path,train,values):
    targets,mean,scale=objectives.standardize(values[:,6:])
    a=dict(identities=train.ids,labels=train.labels,targets=targets,mean=mean,scale=scale,logits=values[:,:6])
    objectives.teacher_bank(train,a,"cpu")
    return files.save_arrays(path/"train.npz",a)


def execute(rank,width,device,stage,path,task,scratch,refs,bank_path=None):
    r=task["recipe"]
    train,val,banks=four.mapped(scratch,refs,stage,device,public=True)
    matching=(objectives.OfflineMatching(train,banks["OFFLINE"][0],r["contrastive"])
              if stage=="DE000" else None)
    # Only DE000 keeps the Offline embedding, its normalized keys and
    # logits on each device. Exercise their full footprint during qualification.
    if stage=="DE000" and r.get("soft3_probe") and device.type=="cuda":
        remaining=cfg.SCALE_SIZE["train"]-len(train.ids)
        probe_reserve=torch.empty((remaining,128+128+6),device=device,dtype=torch.float32)
    random.seed(cfg.SEED)
    np.random.seed(cfg.SEED)
    torch.manual_seed(cfg.SEED)
    student=four.Student(stage,r).to(device)
    net=student if width==1 else DistributedDataParallel(
        student,device_ids=[rank],broadcast_buffers=False,gradient_as_bucket_view=True)
    ema=deepcopy(student.native).eval().requires_grad_(False)
    opt=torch.optim.AdamW(student.parameters(),lr=r["peak_lr"],betas=tuple(r["betas"]),
                          weight_decay=r["weight_decay"],eps=r["eps"])
    torch.manual_seed(cfg.SEED+rank)
    models={"raw":student.native,"ema":ema}
    rows,states,scores=[],{},{}
    batch=min(r["microbatch"],32)
    for epoch in range(1,r["epochs"]+1):
        loss_value,seconds=train_epoch(net,student,ema,train,opt,device,stage,banks,matching,
                                       r,epoch,rank,width)
        start=sync(device,width)
        predictions={m:infer(model,val,rank,width,device,batch) for m,model in models.items()}
        elapsed=sync(device,width)-start
        control=torch.zeros(3,dtype=torch.int32,device=device)
        if rank==0:
            metrics={m:reporting.metrics(val.labels,z) for m,z in predictions.items()}
            rows.append(c.publish(path/f"epoch_{epoch:02d}.json","EPOCH",
                        dict(stage=task["content_hash"]),epoch=epoch,train_seconds=seconds,
                        validation_seconds=elapsed,train_loss=loss_value,
                        exposure=sampling.evidence(train,r,epoch),**metrics))
            print(stage,epoch,"train s",round(seconds,2),"validation s",round(elapsed,2),
                  "raw/EMA AUC",*(metrics[m]["macro_ovr_auc"] for m in cfg.READOUTS),flush=True)
            for i,m in enumerate(cfg.READOUTS):
                if inputs.best(rows,m)["epoch"]==epoch:
                    control[i]=1
                    scores[m]=predictions[m]
            control[-1]=int(inputs.stopped(rows))
        if width>1:
            dist.broadcast(control,0)
        flags=control.tolist()
        for i,m in enumerate(cfg.READOUTS):
            if flags[i]:
                states[m]={k:t.detach().cpu().clone() for k,t in models[m].state_dict().items()}
        if flags[-1]:
            break

    index,tokens=bench.longest(train)
    if r["mode"]=="mini":
        # Stress the production backward after selection. Never step or export this state.
        net.train()
        opt.zero_grad(set_to_none=True)
        ix=sampling.order(train,r,1)[:r["microbatch"]].copy()
        ix[0]=index
        stress=loss(net,train,ix,device,stage,banks,matching,r,1,1,0)
        stress.backward()
        nn.utils.clip_grad_norm_(student.parameters(),float("inf"),error_if_nonfinite=True)
        opt.zero_grad(set_to_none=True)
    selected={}
    for mode in cfg.READOUTS:
        name=mode+".pt"
        if rank==0:
            checkpoint=files.save_state(path/name,states[mode])
            states[mode]=files.load_state(path,checkpoint,name)
        student.native.load_state_dict(states[mode],strict=True)
        if width>1:
            bench.agree(student.native,device)
        check=infer(student.native,val,rank,width,device,batch)
        if rank==0:
            cfg.require(np.allclose(check,scores[mode],rtol=1e-5,atol=1e-5),"Checkpoint replay differs")
            pred=files.save_arrays(path/(mode+".npz"),dict(ids=val.ids,labels=val.labels,
                                                          pt=val.pt,logits=scores[mode]))
            selected[mode]=dict(epoch=inputs.best(rows,mode)["epoch"],checkpoint=checkpoint,predictions=pred)
    bank=None
    start=sync(device,width)
    if stage in cfg.EXPORT:
        student.native.load_state_dict(states["raw"])
        values=infer(student.native,train,rank,width,device,batch,export=True)
        if rank==0:
            bank=save_bank(bank_path or path,train,values)
    elapsed=sync(device,width)-start
    reserved=total=0
    if device.type=="cuda":
        reserved=torch.cuda.max_memory_reserved(device)
        total=torch.cuda.get_device_properties(device).total_memory
        if width>1:
            peaks=torch.tensor([reserved,-total],dtype=torch.int64,device=device)
            dist.all_reduce(peaks,op=dist.ReduceOp.MAX)
            reserved,negative=peaks.tolist()
            total=-negative
    if rank==0:
        print(stage,"max reserved GiB",round(reserved/2**30,3),"longest",tokens,flush=True)
        c.publish(path/"fit.json","FIT",dict(stage=task["content_hash"],
                  epochs=[row["content_hash"] for row in rows]),stage=stage,job=task["job"],
                  selected=selected,bank=bank,export_seconds=elapsed,longest_train=tokens,
                  peak_reserved=reserved,card_bytes=total,stopped=inputs.stopped(rows))


def worker(rank,card,stage,path,task,scratch,refs,bank_path=None):
    _,width,model=cfg.CARDS[card]
    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device=torch.device("cuda",rank)
    cfg.require(torch.cuda.device_count()==width and model in torch.cuda.get_device_name(device),
                "Wrong GPU allocation")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if width>1:
        dist.init_process_group("nccl",init_method=(scratch/"comm").as_uri(),rank=rank,
                                world_size=width,timeout=timedelta(minutes=20))
    try:
        execute(rank,width,device,stage,path,task,scratch,refs,bank_path)
    finally:
        if width>1:
            dist.destroy_process_group()


def scratch_parent(layout,stage):
    if layout not in cfg.SCALE:
        return None
    # One read-only mapping shared by all four workers. The 60 GiB job
    # allocation includes the RAM-backed fallback and model processes.
    need=(32 if stage=="CONCAT" else 22)*2**30
    for path in (Path(tempfile.gettempdir()),Path("/dev/shm")):
        if path.is_dir() and shutil.disk_usage(path).free>need:
            return path
    raise OSError(f"Need {need//2**30} GiB available on a node-local filesystem")


def fit(root,spec,view,stage,card,local=None):
    path=inputs.folder(root,view,stage)
    path.mkdir(parents=True,exist_ok=False)
    cfg.require(card in cfg.CARDS,"Invalid card")
    parent=local or scratch_parent(spec["layout"],stage)
    if spec["layout"] in cfg.DIRECTW:
        from .directw_retry import scratch_directory
        parent=scratch_directory(inputs.cache_bytes(spec,stage,inputs.sources(root,spec,view,stage)))
    print("Staging",view,stage,card,flush=True)
    start=perf_counter()
    with tempfile.TemporaryDirectory(prefix="six_",dir=parent) as directory:
        scratch=Path(directory)
        refs=inputs.cache(root,spec,view,stage,scratch,local)
        training_recipe=recipe(spec,stage)
        if spec["layout"] in ("soft3mini","soft3retrymini") and stage=="DE000":
            training_recipe["soft3_probe"]=True
        task=c.publish(path/"stage.json","STAGE",inputs.parents(root,spec,view,stage),
                       stage=stage,view=None if stage=="OFFLINE" else view,
                       job=c.stage_job(root,spec,view,stage),recipe=training_recipe,card=card,
                       environment=base._runtime(),cache_seconds=perf_counter()-start,
                       scratch_bytes=sum(ref["bytes"] for ref in refs.values()))
        args=(card,stage,path,task,scratch,refs,inputs.bank_folder(root,spec,view,stage,local))
        if cfg.CARDS[card][1]==1:
            worker(0,*args)
        else:
            torch.multiprocessing.spawn(worker,args,nprocs=cfg.CARDS[card][1],join=True)
    inputs.result(root,spec,view,stage)
