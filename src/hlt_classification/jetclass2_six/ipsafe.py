"""IPSafe diagnostics and single-node execution for the public 500k ladders."""
from __future__ import annotations

import io
from pathlib import Path
import shutil
import tempfile

from . import contracts as c, design as cfg


def load(folder):
    """Execute only the supplied, pinned IPSafe revision and original model."""
    import numpy as np
    from ..jetclass2_trigger import data
    path=folder/"make_trigger_view.py"
    script=path.read_bytes()
    payload=(folder/"trigger_track_model.npz").read_bytes()
    cfg.require(c.digest(script)==cfg.IP_SCRIPT and c.digest(payload)==data.MODEL,
                "IPSafe script or model differs")
    namespace={"__name__":"loukas_ipsafe","__file__":str(path)}
    exec(compile(script,str(path),"exec"),namespace)
    with np.load(io.BytesIO(payload),allow_pickle=False) as f:
        return namespace,dict(f)


def measure(totals,fields,new,info):
    """Count original charged tracks before any sampler. Never pass fate to a fit."""
    import awkward as ak
    import numpy as np
    def read(k):
        return ak.to_numpy(ak.flatten(fields["part_"+k]))
    charged=read("charge")!=0
    pt=np.hypot(read("px").astype(float),read("py").astype(float))
    displaced=charged & (pt<5) & (np.abs(read("d0val").astype(float))>.1)
    kept=charged & (ak.to_numpy(ak.flatten(new["part_fate"]))<2)
    cfg.require(info["off_trk"]==charged.sum() and
                kept.sum()==charged.sum()-info["lost_model"]-info["lost_extra"] and
                kept.sum()==ak.sum(new["hlt_part"]["charge"]!=0),"Track accounting differs")
    row=dict(offline_tracks=info["off_trk"],lost_model=info["lost_model"],
             lost_extra=info["lost_extra"],low_displaced=displaced.sum(),
             kept_low_displaced=(displaced & kept).sum())
    for k,v in row.items():
        totals[k]=totals.get(k,0)+int(v)


def ratio(hlt,offline):
    if hlt is None or offline is None or offline<=0:
        return "n/a"
    return f"{hlt/offline:.4f}"


def baseline(root,spec,view,trigger):
    from . import inputs
    offline=inputs.result(root,spec,view,"OFFLINE")
    student=inputs.result(root,spec,view,"M0HLT")
    lines=[f"Public JetClass-II {view} | development validation",
           "Selected by macro AUC. Ratios compare R50 at the same readout.",
           "Readout   Class       OFFLINE      M0HLT    HLT/Offline"]
    for mode in cfg.READOUTS:
        def metrics(stage,fit):
            rows=inputs.history(root,spec,view,stage)[1]
            return rows[fit["selected"][mode]["epoch"]-1][mode]["R50"]
        h,o=metrics("M0HLT",student),metrics("OFFLINE",offline)
        for label in ("X_bb","X_cc","X_ss","X_qq","X_gg"):
            a,b=h[label]["rejection"],o[label]["rejection"]
            def show(x):
                return "censored" if x is None else f"{x:.2f}"
            lines.append(f"{mode:<10}{label:<9}{show(b):>10}{show(a):>11}{ratio(a,b):>13}")
    for role,stats in trigger["summary"].items():
        n=stats["offline_tracks"]
        lines.append(f"{role} tracks {n}, lost to model {stats['lost_model']}, "
                     f"extra {stats['lost_extra']}, retained low-pT displaced "
                     f"{stats['kept_low_displaced']}/{stats['low_displaced']}")
    text="\n".join(lines)+"\n"
    print(text,flush=True)
    c.atomic(root/view/"baseline.txt",text.encode())
    c.publish(root/view/"baseline.json","IP_BASELINE",
              dict(spec=spec["content_hash"],offline=offline["content_hash"],
                   hlt=student["content_hash"],trigger=trigger["content_hash"]),
              view=view,job=c.job_for(root,spec,view),text_sha256=c.digest(text.encode()))


def local_parent(mini):
    needed=(3 if mini else 14)*2**30
    for path in (Path(tempfile.gettempdir()),Path("/dev/shm")):
        if path.is_dir() and shutil.disk_usage(path).free>needed:
            return path
    raise OSError("Insufficient node-local scratch for IPSafe")


def ladder(project,root,bundle,spec,view,card):
    from . import views, training, report
    cfg.require(view in cfg.IP_CUTS and spec["layout"] in cfg.IP_LAYOUTS and card=="1080",
                "Wrong IPSafe ladder")
    mini=cfg.is_mini(spec["layout"])
    with tempfile.TemporaryDirectory(prefix="jc_ip_",dir=local_parent(mini)) as tmp:
        local=Path(tmp)
        def produce(kind):
            return views.prepare(root,spec,bundle,project,view,kind,1 if mini else 4,local)
        trigger=produce("hlt")
        for stage in cfg.IP_ORDER:
            if stage=="DE050":
                produce("half")
            training.fit(root,spec,view,stage,card,local)
            if stage=="M0HLT":
                baseline(root,spec,view,trigger)
        report.compare(root,spec,view,local)
