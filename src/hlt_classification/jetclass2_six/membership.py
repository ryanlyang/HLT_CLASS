"""One registered TRAIN/validation subsample of the verified public inputs."""
from __future__ import annotations
import numpy as np
from ..jetclass2_trigger import public_data as src, public_views as pv, data as d
from . import design as cfg


def choose(manifest, scaled=False):
    choices = {}
    for j, (role, goal) in enumerate((cfg.SCALE_SIZE if scaled else cfg.SIZE).items()):
        shards = [(i,sum(r["counts"])) for i,r in enumerate(manifest["files"])
                  if r["source"]["role"] == role]
        if scaled:
            cfg.require(sum(n for _,n in shards)==goal, "Incomplete development population")
            choices.update({i:np.arange(n) for i,n in shards})
            continue
        rng = np.random.default_rng([cfg.SEED, j, 620])
        selected = np.sort(rng.choice(sum(n for _,n in shards), goal, replace=False))
        start = 0
        for i,n in shards:
            choices[i] = selected[(selected >= start) & (selected < start+n)]-start
            start += n
    return choices


def encode(ids, labels, role, i):
    return dict(role=role,index=i,counts=np.bincount(labels,minlength=6).tolist(),
                mask=d.split_registry.pack_entries(ids, 100_000))


def summary(rows):
    quotas = {role:np.sum([r["counts"] for r in rows if r["role"]==role], axis=0).tolist()
              for role in d.ROLES}
    return dict(rows=rows,quotas=quotas)


def freeze(bundle, scaled=False):
    manifest = src.registered(bundle,cfg.BUNDLE)
    ix = choose(manifest, scaled)
    full, parts = [], {}
    for i,s in enumerate(manifest["shards"]):
        row = manifest["files"][i]
        with np.load(pv.offline_path(bundle,s),allow_pickle=False) as a:
            entries, y, offsets = a["entries"],a["labels"],a["offsets"]
        cfg.require(np.array_equal(entries,src.unpack(row)) and len(entries)==len(y)
                    and np.bincount(y,minlength=6).tolist()==row["counts"]
                    and offsets[-1]==s["particles"], "Original membership mismatch")
        ids, labels = entries[ix[i]],y[ix[i]]
        parts[i] = (s["role"], ids, labels, np.diff(offsets)[ix[i]])
        full.append(encode(ids,labels,s["role"],i))
    # Compact GPU qualification uses a subset of the science selection,
    # including both split maxima. Keep the full negative pool sizes.
    mini = []
    for role in d.ROLES:
        need = 960 if role=="train" else 96
        sources = [i for i,t in parts.items() if t[0]==role]
        top = max(sources,key=lambda i:parts[i][3].max())
        order = [top]+[i for i in sources if i!=top]
        left = np.full(6,need)
        for i in order:
            _,ids,y,lengths = parts[i]
            rng = np.random.default_rng([cfg.SEED,i,621])
            picks = []
            for k in range(6):
                pool = np.flatnonzero(y==k)
                if not left[k] or not len(pool):
                    continue
                pool = rng.permutation(pool)
                if i==top and k==y[lengths.argmax()]:
                    pos = int(np.flatnonzero(pool==lengths.argmax())[0])
                    pool[0],pool[pos] = pool[pos],pool[0]
                chosen = pool[:left[k]]
                picks.extend(chosen)
                left[k] -= len(chosen)
            if picks:
                ix0 = np.sort(picks)
                mini.append(encode(ids[ix0], y[ix0],role,i))
            if not np.any(left):
                break
        cfg.require(not np.any(left),"Insufficient miniature classes")
    return d.record("SIX_MEMBERSHIP",dict(bundle=cfg.BUNDLE),full=summary(full),
                    mini=summary(sorted(mini,key=lambda r:r["index"])),seed=cfg.SEED)


def validate(m, original, mini, scaled=False):
    cfg.require(m["parents"]=={"bundle":cfg.BUNDLE} and not m["final_test_accessed"]
                and m["seed"]==cfg.SEED,"Unknown membership")
    picks = choose(original, scaled)
    full = m["full"]["rows"]
    cfg.require([r["index"] for r in full]==list(range(len(original["files"]))),"Missing sources")
    for i,row in enumerate(full):
        f=original["files"][i]
        cfg.require(row["role"]==f["source"]["role"] and
                    (not scaled or (row["counts"]==f["counts"] and row["mask"]==f["mask"])) and
                    np.array_equal(src.unpack(f)[picks[i]],d.split_registry.unpack_entries(row["mask"],100000)),
                    "Wrong public rows")
    item = m["mini" if mini else "full"]
    seen = set()
    for r in item["rows"]:
        i=r["index"]
        cfg.require(i not in seen and 0<=i<len(full) and r["role"]==full[i]["role"] and
                    r["role"] in d.ROLES,"Unexpected source or split")
        seen.add(i)
        entries=d.split_registry.unpack_entries(r["mask"],100000)
        cfg.require(len(entries)==sum(r["counts"]) and
                    np.isin(entries,d.split_registry.unpack_entries(full[i]["mask"],100000)).all(),
                    "Foreign development identities")
    cfg.require(summary(item["rows"])==item and
                {k:sum(v) for k,v in item["quotas"].items()}==cfg.design("mini" if mini else
                    ("soft3" if scaled else "preferred"))["counts"],
                "Membership counts differ")
    return item
