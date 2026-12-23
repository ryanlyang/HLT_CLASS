"""Construct deterministic HLT proxies and paired privileged intermediates."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from time import perf_counter
import awkward as ak
import numpy as np

from ..jetclass2_trigger import data as d, public_data as src, public_views as pv
from ..run3_pilot import contracts as files
from . import design as cfg, membership


def ip_grid(values, steps):
    raw = values.copy()
    charged = raw[:,4] != 0
    for col,step in zip((10,12),steps,strict=True):
        raw[charged,col] = np.rint(raw[charged,col].astype(float)/step)*step
        valid = charged & (raw[:,col+1]>0)
        raw[valid,col+1] = np.hypot(raw[valid,col+1].astype(float), step/np.sqrt(12))
    return d.reader.Particles(raw).values


def trigger(a, recipe, flip, name, diagnostics=None):
    """Restrict the input record to particles and offline axes for construction."""
    rules = cfg.rules(name)
    script, model = recipe
    p = dict(script["PARAMS"], **script["PRESETS"][rules["preset"]])
    p.update(rules["overrides"])
    chunks = []
    for first in range(0,len(a["pt"]),1024):
        end = min(first+1024, len(a["pt"]))
        off = a["offsets"][first:end+1]
        n = np.diff(off)
        fields = {"part_"+k:ak.unflatten(v,n) for k,v in zip(
            src.FIELDS,a["values"][:,off[0]:off[-1]],strict=True)}
        fields.update({"jet_"+k:a[k][first:end] for k in ("eta","phi","pt")})
        fields["jet_nparticles"] = n
        new,info = script["transform"](ak.Array(fields),p,script["GROUPS"],1.,None,flip,model)
        if diagnostics is not None:
            from .ipsafe import measure
            measure(diagnostics,fields,new,info)
        cfg.require(np.all(new["hlt_matched"]), f"Empty {name} jet")
        lengths, raw = d.pack(new["hlt_part"],"",new["hlt_jet_nparticles"])
        if rules["ip_steps_mm"] is not None:
            raw = ip_grid(raw, rules["ip_steps_mm"])
        chunks.append((lengths,raw))
    return dict(offsets=np.cumsum(np.r_[0,np.concatenate([n for n,_ in chunks])],dtype=np.int64),
                values=np.concatenate([v for _,v in chunks]).T)


def stats(a):
    raw = a["values"]
    charged = raw[4]!=0
    return dict(jets=len(a["pt"]), particles=raw.shape[1], charged=int(charged.sum()),
                nonzero_d0=int(np.count_nonzero(raw[10,charged])),
                energy=float(raw[3].sum(dtype=np.float64)))


def stored(folder, row, kind=None):
    ref = row["payload"]
    file = files.verified(folder,pv.payload(ref),f"{kind or folder.name}_{row['index']:03d}.npz")
    with np.load(file,allow_pickle=False) as f:
        a = dict(f)
    verify(a,row)
    return a


def verify(a,row):
    cfg.require(row["role"] in d.ROLES and
                np.array_equal(a["entries"],d.split_registry.unpack_entries(row["mask"],100000)) and
                np.bincount(a["labels"],minlength=6).tolist()==row["counts"] and
                len(a["pt"])==len(a["entries"])==len(a["labels"])==len(a["offsets"])-1 and
                np.isfinite(a["pt"]).all() and a["offsets"][0]==0 and
                (np.diff(a["offsets"])>0).all() and a["values"].shape==(14,a["offsets"][-1]),
                "Invalid selected payload")
    d.reader.Particles(a["values"].T)


@lru_cache(maxsize=1)
def recipe(folder, ipsafe=False):
    if ipsafe:
        from .ipsafe import load
        return load(folder)
    return d.load_recipe(folder)


def make(args):
    bundle, project, root, kind, view, row, source, offrow, hrow, offline_folder = args
    i = row["index"]
    diagnostics={}
    if kind=="offline" and offline_folder==bundle:
        # Full SoftW uses the exact development payload. The new manifest
        # lives in this run, while its arrays stay in the read-only bundle.
        ref=dict(source["payload"],particles=source["particles"],maximum=source["maximum"])
        a=stored(bundle,dict(row,payload=ref),"offline")
        cfg.require(a["offsets"][-1]==ref["particles"] and np.diff(a["offsets"]).max()==ref["maximum"],
                    "Public particle count mismatch")
        return dict(row,payload=ref,diagnostics=stats(a))
    if kind=="offline":
        with np.load(pv.offline_path(bundle,source),allow_pickle=False) as f:
            original = dict(f)
        ids = d.split_registry.unpack_entries(row["mask"],100000)
        a = pv.slice_rows(original,np.searchsorted(original["entries"],ids))
    else:
        parent = stored(offline_folder,offrow,"offline")
        if kind=="half":
            hlt = stored(root/view/"hlt",hrow)
            cfg.require(all(np.array_equal(hlt[k],parent[k]) for k in ("entries","labels","pt")),
                        "Unpaired teacher views")
            result = pv.halfway(parent,hlt,cfg.BUNDLE,i)
            cfg.require(np.array_equal(result["offsets"],hlt["offsets"]),"Changed HLT cardinality")
        else:
            ip=view in cfg.IP_CUTS
            result = trigger(parent,recipe(project/"recipe",ip),source["flip"],view,
                             diagnostics if ip else None)
        a = dict(result,**{k:parent[k] for k in ("entries","labels","pt")})
    verify(a,row)
    folder = root/kind if kind=="offline" else root/view/kind
    ref = d._save(folder/f"{kind}_{i:03d}.npz",**a)
    return dict(row,payload=dict(ref,particles=int(a["offsets"][-1]),
                                maximum=int(np.diff(a["offsets"]).max())),diagnostics={**stats(a),**diagnostics})


def folder_for(root,view,kind,spec=None):
    if kind=="offline" and view is None and spec and cfg.reuse_offline(spec["layout"]):
        from .revision import ROOT
        return ROOT/"offline"
    cfg.require((view in cfg.VIEWS+cfg.WEAK+tuple(cfg.IP_CUTS) and kind in ("hlt","half")) or
                (view is None and kind=="offline"),"Unexpected view")
    return root/kind if view is None else root/view/kind


def payload_folder(root,view,kind,spec,local=None):
    if spec["layout"]=="soft3retry":
        from . import soft3_retry
        return payload_folder(soft3_retry.ROOT,view,kind,soft3_retry.original(spec),local)
    if local is not None and kind!="offline":
        cfg.require(spec["layout"] in cfg.IP_LAYOUTS and view in cfg.IP_CUTS,"Unexpected local view")
        return folder_for(local,view,kind)
    if spec["layout"]=="soft3" and kind=="offline":
        return Path(cfg.BASE)/"datasets"/("public_"+cfg.BUNDLE[:16])
    return folder_for(root,view,kind,spec)


def owner(spec,view,kind):
    if spec["layout"] in cfg.IP_LAYOUTS and kind!="offline":
        return view
    if cfg.is_mini(spec["layout"]) or kind=="offline":
        return "prepare"
    return view+("_views" if kind=="hlt" else "_half")


def read(root,spec,view,kind):
    from .contracts import read_record, job_for
    if spec["layout"]=="soft3retry":
        from . import soft3_retry
        obj=read(soft3_retry.ROOT,soft3_retry.original(spec),view,kind)
        cfg.require(obj["content_hash"]==soft3_retry.VIEWS[kind],"Changed SoftW view")
        return obj
    if cfg.reuse_offline(spec["layout"]) and kind=="offline":
        from . import revision
        return read(revision.ROOT,revision.original(spec),view,kind)
    folder = folder_for(root,view,kind)
    obj = read_record(folder/"manifest.json","VIEW")
    parents = {"spec":spec["content_hash"]}
    if kind!="offline":
        parents["offline"] = read(root,spec,None,"offline")["content_hash"]
    if kind=="half":
        parents["hlt"] = read(root,spec,view,"hlt")["content_hash"]
    cfg.require(obj["parents"]==parents and obj["view"]==view and obj["collection"]==kind and
                obj["job"]==job_for(root,spec,owner(spec,view,kind)) and
                [{k:r[k] for k in ("index","mask","counts","role")} for r in obj["rows"]]
                ==spec["membership"]["rows"],"View lineage mismatch")
    return obj


def prepare(root,spec,bundle,project,view,kind,workers,local=None):
    from .contracts import publish, job_for
    started = perf_counter()
    folder = folder_for(root,view,kind)
    folder.mkdir(parents=True,exist_ok=False)
    manifest = src.registered(bundle,cfg.BUNDLE)
    scaled=spec["layout"] in cfg.SCALE
    selection = d.read(project/"membership.json",cfg.PREFIX+"MEMBERSHIP/v1",
                       cfg.SCALE_MEMBERSHIP if scaled else cfg.MEMBERSHIP)
    cfg.require(membership.validate(selection,manifest,cfg.is_mini(spec["layout"]),scaled)==spec["membership"],
                "Changed membership")
    parents = {"spec":spec["content_hash"]}
    rows = spec["membership"]["rows"]
    off = hlt = [None]*len(rows)
    if kind!="offline":
        previous = read(root,spec,None,"offline")
        parents["offline"],off = previous["content_hash"],previous["rows"]
    if kind=="half":
        previous = read(root,spec,view,"hlt")
        parents["hlt"],hlt = previous["content_hash"],previous["rows"]
    offline_folder = payload_folder(root,None,"offline",spec)
    if spec["layout"]=="soft3":
        cfg.require(offline_folder==bundle,"Unexpected public source")
    cfg.require((local is not None)==(spec["layout"] in cfg.IP_LAYOUTS and kind!="offline"),
                "Unexpected view storage")
    args = [(bundle,project,local or root,kind,view,r,manifest["shards"][r["index"]],o,h,offline_folder)
            for r,o,h in zip(rows,off,hlt,strict=True)]
    with (ProcessPoolExecutor(max_workers=workers) if workers>1 else nullcontext()) as executor:
        output = []
        for r in (executor.map(make,args) if executor else map(make,args)):
            output.append(r)
            print(view,kind,len(output),"/",len(rows),round(perf_counter()-started,1),"s",flush=True)
    if spec["layout"]=="directw":
        from .directw_retry import check_rebuild
        check_rebuild(spec,kind,output)
    totals = {}
    for role in d.ROLES:
        items = [r for r in output if r["role"]==role]
        totals[role]={k:sum(r["diagnostics"][k] for r in items) for k in items[0]["diagnostics"]}
    print(view,kind,totals,flush=True)
    publish(folder/"manifest.json","VIEW",parents,rows=output,view=view,collection=kind,
            summary=totals,seconds=perf_counter()-started,job=job_for(root,spec,owner(spec,view,kind)))
    return read(root,spec,view,kind)
