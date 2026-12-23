"""Fixed-checkpoint, paired development comparisons. No quality-based gates."""
from __future__ import annotations
import numpy as np

from ..jetclass2_trigger import population, recovery, recovery_report, data as d
from ..run3_pilot import contracts as files, reporting
from . import contracts as c, design as cfg, inputs, views


def fmt(x,digits=2):
    return "n/a" if x is None else f"{x:.{digits}f}"


def regions(y,pt,scores):
    out={"inclusive":recovery_report.region(y,scores)}
    for label,(lo,hi) in population.BINS.items():
        ix=(pt>=lo)&(pt<hi)
        counts=np.bincount(y[ix],minlength=6)
        out[label]=(recovery_report.region(y[ix],{k:z[ix] for k,z in scores.items()})
                    if np.all(counts) else dict(unresolved=True,counts=counts.tolist()))
    return out


def render(view,results):
    lines=[f"Public JetClass-II   {view}   development validation   one seed",
           "OFFLINE is shared. CONCAT and DE050 use privileged inputs.",
           "M0HLT, DirectKD and DE000 consume only this trigger view at inference."]
    for mode,readout in results.items():
        lines.append(f"\n{mode.upper()}   independent AUC-selected epochs")
        lines.append("Model        Epoch   Accuracy   Macro AUC       CE")
        for stage,epoch in readout["epochs"].items():
            m=readout["regions"]["inclusive"]["metrics"][stage]
            lines.append(f"{stage:<12} {epoch:>4} {m['accuracy']:10.6f} {m['macro_ovr_auc']:11.8f} {m['cross_entropy']:9.5f}")
        for name,section in readout["regions"].items():
            if section.get("unresolved"):
                lines.append(f"\n{name} missing classes   counts {section['counts']}")
                continue
            lines.extend([f"\nOffline pT {name}   {section['metrics']['M0HLT']['rows']:,} jets",
                        "Metric             M0HLT     OFFLINE    DirectKD       DE000    KD rec%    DE rec%  QCD pass H/O/K/D"])
            for key,row in section["comparison"].items():
                values="".join(f"{fmt(row['values'][k],2 if 'passing' in row else 7):>12}"
                               for k in ("M0HLT","OFFLINE","DirectKD","DE000"))
                rec="".join(f"{fmt(row['recovery_pct'][k]):>11}" for k in ("DirectKD","DE000"))
                lines.append(f"{key:<12}{values}{rec}  "+"/".join(map(str,row.get("passing",[]))))
    lines.extend(["Recovery (%) = 100 * (student - M0HLT)/(OFFLINE - M0HLT).",
                  "n/a marks zero background passes or unavailable recovery including nonpositive gaps.",
                  "Bin thresholds use signal and QCD in the same bin. The 1000+ bin is extrapolation."])
    return "\n".join(lines)+"\n"


def compare(root,spec,view,local=None):
    fits={k:inputs.result(root,spec,view,k) for k in cfg.TEACHERS}
    histories={k:inputs.history(root,spec,view,k)[1] for k in fits}
    orders={}
    for stage,rows in histories.items():
        for row in rows:
            key=row["exposure"]["identity_order_sha256"]
            cfg.require(orders.setdefault(row["epoch"],key)==key,"TRAIN draws differ")
        path=inputs.folder(root,view,stage,spec)
        if stage in cfg.EXPORT:
            files.verified(inputs.bank_folder(root,spec,view,stage,local),fits[stage]["bank"],"train.npz")
    meta={}
    results={}
    for mode in cfg.READOUTS:
        scores,epochs={},{}
        for stage,fit in fits.items():
            path=inputs.folder(root,view,stage,spec)
            sel=fit["selected"][mode]
            epochs[stage]=sel["epoch"]
            files.verified(path,sel["checkpoint"],mode+".pt")
            a=inputs.read_npz(path,sel["predictions"],mode+".npz")
            for key in ("ids","pt","labels"):
                cfg.require(np.array_equal(meta.setdefault(key,a[key]),a[key]),"Unpaired validation")
            scores[stage]=a["logits"]
        cfg.require(np.bincount(meta["labels"]).tolist()==spec["membership"]["quotas"]["validation"]
                    and len(np.unique(meta["ids"],axis=0))==len(meta["ids"]),"Wrong validation population")
        by_bin=regions(meta["labels"],meta["pt"],scores)
        for stage,m in by_bin["inclusive"]["metrics"].items():
            recovery._compare_metrics(histories[stage][epochs[stage]-1][mode],m,"")
        results[mode]=dict(epochs=epochs,regions=by_bin)
    folder=root/view
    owner=view if cfg.bundled(spec["layout"]) else view+"_report"
    diagnostic=views.read(root,spec,view,"hlt")["summary"]
    path=folder/"results.txt"
    c.atomic(path,render(view,results).encode())
    return c.publish(folder/"results.json","REPORT",dict(spec=spec["content_hash"],
                     **{k:f["content_hash"] for k,f in fits.items()}),view=view,
                     job=c.job_for(root,spec,owner),results=results,diagnostics=diagnostic,
                     text=files.ref(path),pairing={k:c.digest(a.tobytes()) for k,a in meta.items()})


def summary_views(root,spec):
    for view in cfg.strategies(spec["layout"]):
        yield root,spec,view
    if spec["layout"]=="directw":
        from .directw_retry import retained
        yield from retained(spec)
    if spec["layout"]=="weaker":
        from . import revision
        old=revision.original(spec)
        for view in cfg.RETAINED:
            yield revision.ROOT,old,view


def summary(root,spec):
    lines=["Public JetClass-II | development validation | one seed | exploratory",
           "Linear R50 recovery (%) for DE000 and DirectKD with matched readouts.",
           "View       Readout  Student     Acc rec   AUC rec"+"".join(f"{name:>10}" for name in d.NAMES[1:])]
    parent=dict(spec=spec["content_hash"])
    resources={}
    pairing=None
    if spec["layout"] in ("weaker","directw"):
        lines.insert(1,"W marks weaker replacements. Crowd and Combined retain the original settings.")
    for folder,run,view in summary_views(root,spec):
        obj=c.read_record(folder/view/"results.json","REPORT")
        owner=view if cfg.bundled(run["layout"]) else view+"_report"
        cfg.require(obj["view"]==view and obj["job"]==c.job_for(folder,run,owner)
                    and obj["parents"]["spec"]==run["content_hash"]
                    and pairing in (None,obj["pairing"]),"Report lineage mismatch")
        pairing=obj["pairing"]
        files.verified(folder/view,obj["text"],"results.txt")
        parent[view]=obj["content_hash"]
        for stage in cfg.TEACHERS:
            fit=inputs.result(folder,run,view,stage)
            cfg.require(fit["content_hash"]==obj["parents"][stage],"Changed fit")
            task,rows=inputs.history(folder,run,view,stage)
            if stage=="OFFLINE":
                cfg.require(parent.setdefault("OFFLINE",fit["content_hash"])==fit["content_hash"],
                            "Inconsistent shared baseline")
            resources[cfg.task(view,stage)]=dict(card=task["card"],stage=stage,peak=fit["peak_reserved"],
                    total=fit["card_bytes"],tokens=fit["longest_train"],scratch=task["scratch_bytes"],
                    train=rows[-1]["train_seconds"],validation=rows[-1]["validation_seconds"],
                    export=fit["export_seconds"],epochs=len(rows))
        for mode in cfg.READOUTS:
            comparison=obj["results"][mode]["regions"]["inclusive"]["comparison"]
            for student in ("DE000","DirectKD"):
                metrics=["accuracy","macro_ovr_auc"]+["R50/"+n for n in d.NAMES[1:]]
                lines.append(f"{view:<11}{mode:<9}{student:<9}"+"".join(
                    f"{fmt(comparison[k]['recovery_pct'][student]):>10}" for k in metrics))
    lines.extend(["n/a indicates unavailable recovery. See each strategy's results.txt for denominators.",
                  "Miniature outputs only check execution." if cfg.is_mini(spec["layout"]) else
                  "Do not select detector realism by recovery. The test set is sealed."])
    path=root/"results.txt"
    c.atomic(path,("\n".join(lines)+"\n").encode())
    print(path.read_text(),flush=True)
    return c.publish(root/"summary.json","SUMMARY",parent,job=c.job_for(root,spec,"summary"),
                     resources=resources,text=files.ref(path))
