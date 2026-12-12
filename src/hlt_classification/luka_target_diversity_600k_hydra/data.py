"""Shared preparation and task-scoped loaders; source/roles stay authenticated."""
from pathlib import Path
import numpy as np

from hlt_classification.cms_proxy_ladder.views import match_particles
from . import contracts as c,artifacts as a,registry as r
from . import reader,physical_cache,tree_cache,inputs
from .physics import hybrid,union


def prepare(population, output, *, source_hash, technical=False):
    c.validate(population.manifest,"POPULATION_BINDING",technical=technical)
    root = Path(output); root.mkdir(parents=True,exist_ok=True)
    conv = c.artifact("CONVENTIONS",parents=dict(population=population.manifest["content_hash"]),
        technical=technical,legacy=population.manifest["conventions"],
        physical="TD600K_zero_pt_retained_mass_tolerance_1e-6",native_frontend="literature_context.transform.build_inputs",
        tree="full_exclusive_CA_FP64_multiset_ties",tree_statistics="full_TRAIN_splits_before_primary_selection")
    a.publish(root,"conventions.json",conv)
    base_parents = dict(source=source_hash,population=population.manifest["content_hash"],conventions=conv["content_hash"])
    cached = {}; manifests = {}; trees_by_role = {}
    def cache(view,role,records,parents):
        folder = root/view/role
        metadata = population.arrays(role)
        if not folder.exists():
            physical_cache.build(folder,records,view=view,role=role,identities=metadata["identities"],labels=metadata["labels"],parents=parents,technical=technical)
        # An existing partial directory fails closed, never existence-based reuse.
        result = physical_cache.Cache(folder,view=view,role=role,identities=metadata["identities"],labels=metadata["labels"],parents=parents,technical=technical)
        cached[view,role] = result
        manifests[view+"_"+role] = dict(manifest=a.reference(root,f"{view}/{role}/physical_cache.json"),
            content_hash=result.manifest["content_hash"],parents=parents)
        return result
    for role in ("train","validation"):
        for view,side in (("D000","hlt"),("OFFLINE","offline")):
            records = ((rid,label,value[side]) for rid,label,value in reader.selected(population,role,sides=(side,)))
            cache(view,role,records,base_parents)
        h,o = cached["D000",role],cached["OFFLINE",role]
        if not np.array_equal(h.identities,o.identities) or not np.array_equal(h.labels,o.labels):
            raise ValueError("Paired physical endpoints differ")
        parents = dict(base_parents,hlt=h.manifest["content_hash"],offline=o.manifest["content_hash"])
        def derived(view):
            for i in range(len(h)):
                hp,op = h.particle(i),o.particle(i)
                p = union(hp,op) if view == "CONCAT" else hybrid(hp,op,match_particles(hp,op))
                if len(p) != (len(hp)+len(op) if view == "CONCAT" else len(hp)):
                    raise ValueError("Derived view lost source support")
                yield bytes(h.identities[i]),int(h.labels[i]),p
        for view in ("U100","CONCAT"): cache(view,role,derived(view),parents)
        tree_root = root/"trees"/role
        tp = dict(source=source_hash,physical=o.manifest["content_hash"])
        normalization = None if role == "train" else trees_by_role["train"].manifest["normalization"]
        if normalization is not None: tp["normalization"] = normalization["content_hash"]
        if not tree_root.exists(): tree_cache.build(tree_root,o,parents=tp,normalization=normalization,technical=technical)
        tc = tree_cache.Cache(tree_root,o,parents=tp,normalization_hash=normalization["content_hash"] if normalization else None,technical=technical)
        trees_by_role[role] = tc
        manifests["trees_"+role] = dict(manifest=a.reference(root,f"trees/{role}/tree_cache.json"),content_hash=tc.manifest["content_hash"],parents=tp)
    value = c.artifact("INPUTS",parents=base_parents,technical=technical,caches=manifests,
        counts={role:len(population.arrays(role)["labels"]) for role in ("train","validation")},
        roles=["train","validation"],views=["D000","OFFLINE","U100","CONCAT"],native_features=17,
        complete_constituents=True,final_test_reader=False)
    return a.publish(root,"inputs.json",value)


class TaskInputs:
    def __init__(self, root, population, task, role, *, source_hash, technical=False):
        c.role(role)
        self.task,self.definition,self.role = task,r.cell(task),role
        self.root = Path(root)
        self.manifest = c.validate(a.read(root,"inputs.json"),"INPUTS",technical=technical)
        v = self.manifest
        if v["parents"]["source"] != source_hash or v["parents"]["population"] != population.manifest["content_hash"]:
            raise ValueError("Inputs source/population differs")
        conv = c.validate(a.read(root,"conventions.json"),"CONVENTIONS",dict(population=population.manifest["content_hash"]),technical=technical)
        if v["parents"]["conventions"] != conv["content_hash"] or conv["legacy"] != population.manifest["conventions"]:
            raise ValueError("Input units/validity conventions differ")
        if (v["roles"] != ["train","validation"] or v["views"] != ["D000","OFFLINE","U100","CONCAT"]
                or v["native_features"] != 17 or v["complete_constituents"] is not True or v["final_test_reader"] is not False
                or v["counts"] != {role:len(population.arrays(role)["labels"]) for role in ("train","validation")}):
            raise ValueError("Inputs capability/cardinality contract differs")
        row = self.definition
        self.kind = row.get("bank") if row["role"] == "teacher" else None
        views = ["D000"] if row["role"] == "student" else ["D000","OFFLINE"] if self.kind == "F" else ["U100"] if self.kind == "U" else ["CONCAT"] if self.kind == "C" else ["OFFLINE"]
        self.caches = {}
        metadata = population.arrays(role)
        self.identities,self.labels,self.pt = (metadata[n] for n in ("identities","labels","pt"))
        for view in views:
            entry = v["caches"][view+"_"+role]
            path = a.authenticate(root,entry["manifest"])
            cache = physical_cache.Cache(path.parent,view=view,role=role,identities=self.identities,labels=self.labels,parents=entry["parents"],technical=technical)
            if cache.manifest["content_hash"] != entry["content_hash"]: raise ValueError("Input producer manifest differs")
            self.caches[view] = cache
        self.tree_cache = None
        if self.kind in ("T01","T02","T03","T04","T05"):
            entry = v["caches"]["trees_"+role]
            path = a.authenticate(root,entry["manifest"])
            norm_hash = entry["parents"].get("normalization")
            self.tree_cache = tree_cache.Cache(path.parent,self.caches["OFFLINE"],parents=entry["parents"],normalization_hash=norm_hash,technical=technical)
            if self.tree_cache.manifest["content_hash"] != entry["content_hash"]: raise ValueError("Tree producer manifest differs")

    def __len__(self): return len(self.labels)

    def batch(self,indices,*,device="cpu"):
        indices = np.asarray(indices)
        if (indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
                or np.any(indices < 0) or np.any(indices >= len(self))):
            raise ValueError("Invalid task input indices")
        if self.tree_cache is not None: return self.tree_cache.batch(indices,device=device)
        if self.kind in {f"T{i:02d}" for i in range(6,12)}:
            ps = [self.caches["OFFLINE"].particle(int(i)) for i in indices]
            return inputs.teacher_batch(ps,self.kind,device=device)
        if self.kind == "F":
            batch = self.caches["D000"].batch(indices,device=device)
            batch.update({"context_"+name:value for name,value in self.caches["OFFLINE"].batch(indices,device=device).items()})
            return batch
        return next(iter(self.caches.values())).batch(indices,device=device)
