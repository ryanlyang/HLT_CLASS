"""Hydra compute entry points. Only miniature preparation builds all views in one job."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from . import contracts as c, design as cfg


def build_pair(root,spec,bundle,project,view):
    from . import views
    for kind in ("hlt","half"):
        views.prepare(root,spec,bundle,project,view,kind,1)


def run(project,root,task,key,card):
    spec=c.read_record(root/"spec.json","SPEC")
    layout=spec["layout"]
    mini=cfg.is_mini(layout)
    cfg.require(spec==c.specification(project,layout,key,spec["parents"]["qualification"])
                and root==Path(cfg.BASE)/"runs"/("six_"+key[:16]+"_r1")/layout
                and os.environ["SLURM_JOB_ID"]==c.job_for(root,spec,task)
                and (cfg.plan(layout)[task][0] or "cpu")==card,"Wrong worker binding")
    if not mini:
        from .controller import check_authorization
        check_authorization(root,spec)
    if layout in cfg.DIRECTW:
        from . import directw_retry
        if not mini:
            if task=="prepare":
                return directw_retry.validate_payloads(root,spec)
            directw_retry.check_receipt(root,spec)
        if card!="cpu":
            from .soft3_retry import probe
            probe(card)
    if layout in cfg.RETRY:
        from . import soft3_retry
        if not mini:
            if task=="prepare":
                return soft3_retry.validate_payloads(root,spec)
            soft3_retry.check_receipt(root,spec)
        if card!="cpu":
            soft3_retry.probe(card)
    bundle=Path(cfg.BASE)/"datasets"/("public_"+cfg.BUNDLE[:16])
    if layout in cfg.IP_LAYOUTS and task in cfg.IP_CUTS:
        from .ipsafe import ladder
        ladder(project,root,bundle,spec,task,card)
        return
    if task=="prepare" or task.endswith(("_views","_half")):
        from . import views
        if task=="prepare":
            if layout in cfg.WEAK_LAYOUTS or layout in cfg.IP_LAYOUTS:
                from .revision import validate_offline
                validate_offline(None if mini else spec)
            if not cfg.reuse_offline(layout):
                views.prepare(root,spec,bundle,project,None,"offline",8)
            if mini and layout not in cfg.IP_LAYOUTS:
                with ProcessPoolExecutor(max_workers=6) as pool:
                    jobs=[pool.submit(build_pair,root,spec,bundle,project,v) for v in cfg.strategies(layout)]
                    for job in jobs:
                        job.result()
        else:
            view,kind=task.split("_")
            views.prepare(root,spec,bundle,project,view,"hlt" if kind=="views" else "half",8)
        return
    if task=="summary" or task.endswith("_report"):
        from . import report
        if task=="summary":
            report.summary(root,spec)
        else:
            report.compare(root,spec,task.split("_")[0])
        return
    from . import training
    if task=="OFFLINE":
        training.fit(root,spec,cfg.strategies(layout)[0],task,card)
    elif mini:
        from . import report
        for stage in cfg.STAGES:
            training.fit(root,spec,task,stage,card)
        report.compare(root,spec,task)
    else:
        view,stage=task.split("_")
        training.fit(root,spec,view,stage,card)
